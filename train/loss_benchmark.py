import torch
import torch.nn.functional as F
import triton
import triton.language as tl
import pandas as pd
from tabulate import tabulate
import time # Using time for simpler comparison alongside do_bench
from flash_attn.ops.triton.cross_entropy import cross_entropy_loss
import triton

# Ensure we have a GPU
if not torch.cuda.is_available():
    print("CUDA not available. Exiting.")
    exit()

DEVICE = torch.device("cuda:0")
DTYPE = torch.float16 # Use float16 for better performance comparison typical in DL

# ---- PyTorch Implementation ----

def infonce_loss_pytorch(query, keys, temperature):
    """
    Calculates InfoNCE loss using PyTorch operations.

    Args:
        query (torch.Tensor): Query embeddings (B, D)
        keys (torch.Tensor): Key embeddings (B, D). keys[i] is positive for query[i].
        temperature (float): Temperature scaling factor.

    Returns:
        torch.Tensor: Scalar loss value.
    """
    B, D = query.shape
    assert keys.shape == (B, D), "Keys must have the same shape as queries"
    assert query.device == keys.device == DEVICE, f"Tensors must be on the same CUDA device,{query.device} {keys.device} {DEVICE}"
    assert query.dtype == keys.dtype == DTYPE, f"Tensors must have dtype {DTYPE}"

    # Normalize embeddings (important for cosine similarity via dot product)
    query = F.normalize(query, p=2, dim=-1)
    keys = F.normalize(keys, p=2, dim=-1)

    # Calculate similarity logits
    # (B, D) @ (D, B) -> (B, B)
    logits = torch.matmul(query, keys.T)

    # Scale by temperature
    logits /= temperature

    # Create labels: target index is 'i' for query 'i' (diagonal)
    labels = torch.arange(B, device=DEVICE)

    # Calculate cross-entropy loss
    loss = F.cross_entropy(logits, labels)
    return loss

def infonce_loss_triton(query, keys, temperature):
    """
    Calculates InfoNCE loss using PyTorch operations.

    Args:
        query (torch.Tensor): Query embeddings (B, D)
        keys (torch.Tensor): Key embeddings (B, D). keys[i] is positive for query[i].
        temperature (float): Temperature scaling factor.

    Returns:
        torch.Tensor: Scalar loss value.
    """
    B, D = query.shape
    assert keys.shape == (B, D), "Keys must have the same shape as queries"
    assert query.device == keys.device == DEVICE, f"Tensors must be on the same CUDA device,{query.device} {keys.device} {DEVICE}"
    assert query.dtype == keys.dtype == DTYPE, f"Tensors must have dtype {DTYPE}"

    # Normalize embeddings (important for cosine similarity via dot product)
    query = F.normalize(query, p=2, dim=-1)
    keys = F.normalize(keys, p=2, dim=-1)

    # Calculate similarity logits
    # (B, D) @ (D, B) -> (B, B)
    # logits = torch.matmul(query, keys.T)
    triton.ops.matmul
    # Scale by temperature
    logits /= temperature

    # Create labels: target index is 'i' for query 'i' (diagonal)
    labels = torch.arange(B, device=DEVICE)

    # Calculate cross-entropy loss

    loss = cross_entropy_loss(logits, labels)[0]

    return torch.mean(loss)

# ---- Comparison ----

def benchmark(fn, *args, warmup=10, rep=100):
    """Basic timing function"""
    # Warmup
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()

    # Timing
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(rep):
        fn(*args)
    end_event.record()
    torch.cuda.synchronize()

    elapsed_ms = start_event.elapsed_time(end_event)
    avg_ms = elapsed_ms / rep
    return avg_ms

# Use triton's benchmarking utility for potentially more robust results
@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['B'],  # Batch Size
        x_vals=[512, 1024, 2048, 4096, 8192], # Example batch sizes
        line_arg='provider',
        line_vals=['pytorch', 'triton'],
        line_names=['PyTorch', 'Triton'],
        styles=[('blue', '-'), ('green', '-')],
        ylabel='ms',
        plot_name='infonce-loss-benchmark',
        args={'D': 768, 'temp': 0.07, 'dtype': DTYPE}, # Fixed dimension and temp
    ))
def benchmark_triton(B, D, temp, provider, dtype):
    query = torch.randn(B, D, device=DEVICE, dtype=dtype)
    keys = torch.randn(B, D, device=DEVICE, dtype=dtype)

    if provider == 'pytorch':
        ms = benchmark(infonce_loss_pytorch, query, keys, temp)
    elif provider == 'triton':
        ms = benchmark(infonce_loss_triton, query, keys, temp)
    else:
        raise ValueError("Unknown provider")
    # returning latency (ms)
    return ms


print(f"Using Device: {DEVICE}")
print(f"Using DType: {DTYPE}\n")

# --- Consistency Check ---
print("--- Consistency Check ---")
B_test, D_test = 1024, 512
temp_test = 0.1
torch.manual_seed(42)
query_test = torch.randn(B_test, D_test, device=DEVICE, dtype=DTYPE)
keys_test = torch.randn(B_test, D_test, device=DEVICE, dtype=DTYPE)

loss_pytorch = infonce_loss_pytorch(query_test, keys_test, temp_test)
# Run autotuning for the Triton kernel first
print("Running Triton Autotuning (takes a moment)...")
infonce_loss_triton(query_test, keys_test, temp_test)
print("Autotuning complete.")
loss_triton = infonce_loss_triton(query_test, keys_test, temp_test)

print(f"PyTorch Loss: {loss_pytorch.item():.6f}")
print(f"Triton Loss:  {loss_triton.item():.6f}")
print(loss_pytorch.dtype,loss_triton.dtype)
print(f"Losses Close: {torch.allclose(loss_pytorch, loss_triton.to(torch.float16), atol=1e-3, rtol=1e-3)}") # Use slightly relaxed tolerance for FP16
print("-" * 25, "\n")


# --- Speed Benchmark ---
print("--- Speed Benchmark ---")
# Running the benchmark defined with triton.testing.perf_report
# This will print results and potentially save a plot.
benchmark_triton.run(print_data=True, show_plots=False) # Set show_plots=True to see a graph if matplotlib is installed

# Alternative manual benchmark loop for clearer table output here:
results = []
dims = [
    (512, 512),
    (1024, 768),
    (2048, 768),
    (4096, 768),
    (8192, 768),
]
temp_bench = 0.07

for B, D in dims:
    print(f"Benchmarking B={B}, D={D}...")
    query = torch.randn(B, D, device=DEVICE, dtype=DTYPE)
    keys = torch.randn(B, D, device=DEVICE, dtype=DTYPE)

    # Ensure autotuning has run for this size if needed (or rely on previous runs)
    infonce_loss_triton(query[:128,:], keys[:128,:], temp_bench) # Small run to ensure kernel compiled/tuned

    time_pytorch = benchmark(infonce_loss_pytorch, query, keys, temp_bench)
    time_triton = benchmark(infonce_loss_triton, query, keys, temp_bench)

    results.append({
        "Batch Size (B)": B,
        "Dimension (D)": D,
        "PyTorch Time (ms)": f"{time_pytorch:.3f}",
        "Triton Time (ms)": f"{time_triton:.3f}",
        "Speedup (Triton/PyTorch)": f"{time_pytorch / time_triton:.2f}x" if time_triton > 0 else "N/A"
    })
    torch.cuda.empty_cache() # Clear cache between large allocations


print("\nBenchmark Results:")
df = pd.DataFrame(results)
print(tabulate(df, headers='keys', tablefmt='pipe', showindex=False))