from functools import partial
from transformers import AutoTokenizer
import numpy as np
import json
import datasets
import re
import os
from torch.cuda import device_count
from arg_parser import parse_args
from tqdm import tqdm
from map_func import * # Assuming map_func contains make_query, split_query, make_response, merge_by_replace, merge_by_add, merge_by_append
from loguru import logger
import torch
import contextlib
import gc
import ray # Needed for shutdown

# --- Environment Setup ---
os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0' # Adjust if using different GPUs
os.environ['SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN']='1'

# --- Helper Functions ---
def shutdown(llm):
    """Safely shuts down the LLM engine and releases resources."""
    if llm is None:
        logger.warning("Attempted to shutdown a None LLM object.")
        return
    logger.info(f"Shutting down LLM engine: {type(llm)}")
    from vllm.distributed.parallel_state import (
        destroy_model_parallel,
        destroy_distributed_environment,
    )
    # SGLang shutdown is simpler, often just deleting the engine is enough if using default Ray backend
    # VLLM requires more explicit cleanup
    if args.inference_backend == 'vllm':
        destroy_model_parallel()
        destroy_distributed_environment()
        with contextlib.suppress(AssertionError):
            torch.distributed.destroy_process_group()
    
    # Generic cleanup
    try:
      if hasattr(llm, 'llm_engine'):
          del llm.llm_engine
    except Exception as e:
        logger.warning(f"Error deleting llm_engine: {e}")

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    # Ray shutdown might be too aggressive if other Ray tasks are running,
    # but often necessary if the LLM engine initialized Ray internally.
    # Consider making this conditional or removing if causing issues elsewhere.
    # ray.shutdown() # Comment out if causing issues or managed externally

def generate(llm, dataset, sampling_params, backend):
    """Generates text using the specified backend."""
    logger.info(f"Starting generation with {backend} for {len(dataset)} prompts...")
    if backend == 'sglang':
        # Assuming 'input_ids' is always the key after mapping
        outputs = llm.generate(input_ids=dataset['input_ids'], sampling_params=sampling_params)
    elif backend == 'vllm':
        # Assuming 'input_ids' is always the key after mapping
        outputs = llm.generate(prompt_token_ids=dataset['input_ids'], sampling_params=sampling_params)
    else:
         raise ValueError(f"Unsupported backend: {backend}")

    logger.info("Generation process done.")
    return outputs

def initialize(model_name, model_path, backend):
    """Initializes the LLM engine based on the backend."""
    # --- Determine TP Size ---
    # Reduced default TP size for broader compatibility, adjust as needed
    if model_name in {'GLM-4-32B-0414','Gemma-3-27b-it'}:
         # These might require specific TP settings based on your hardware
         tp_size = min(device_count(), 4) # Example: Use up to 4 GPUs if available
         logger.info(f"Model {model_name} detected, setting tp_size={tp_size}")
    else:
         tp_size = min(device_count(), 4) # Default to TP=4 or less if fewer GPUs
         logger.info(f"Using default tp_size={tp_size}")

    if tp_size == 0:
        raise RuntimeError("No CUDA devices found or specified for TP size.")
    
    # --- DP Size (VLLM specific, SGLang handles internally) ---
    # dp_size = device_count() // tp_size # Only relevant if DP is used/supported well
    # if dp_size == 0 and device_count() > 0 : dp_size = 1 # Ensure dp_size is at least 1 if GPUs exist

    # --- Initialize LLM ---
    llm = None
    if backend == 'sglang':
        import sglang as sgl # Import here to avoid dependency if not used
        logger.info(f"Initializing SGLang engine: model={model_path}, tp={tp_size}") # dp_size managed by SGLang
        # Increase context length if needed, log settings
        context_length = 32768
        logger.info(f"SGLang settings: context_length={context_length}, show_time_cost=True, log_requests=True, enable_metrics=True")
        llm = sgl.Engine(
            model_path=model_path,
            tp_size=tp_size,
            # dp_size=dp_size, # SGLang often manages DP automatically or implicitly
            context_length=context_length,
            show_time_cost=True,
            log_requests=True,
            enable_metrics=True,
            decode_log_interval=1 # Logs decode progress every token (can be verbose)
        )
    elif backend == 'vllm':
        from vllm import LLM # Import here
        logger.info(f"Initializing VLLM engine: model={model_path}, tp={tp_size}")
        # VLLM DP support might vary; using only TP is safer unless DP is confirmed working well
        # If using multiple GPUs, tensor_parallel_size should ideally be device_count() if no DP
        effective_tp_size = device_count() # Use all available GPUs for TP in VLLM by default
        logger.warning(f"VLLM uses tensor_parallel_size={effective_tp_size} (all available GPUs). Ensure this is intended.")
        max_model_len = 32768
        llm = LLM(
            model=model_path,
            tensor_parallel_size=effective_tp_size,
            enable_prefix_caching=True, 
            task='generate', # Usually inferred
            max_model_len=max_model_len,
            dtype='bfloat16', # Or 'float16' depending on model/GPU
            # gpu_memory_utilization=0.9, # Adjust if needed
            # enforce_eager=True # Use if encountering CUDA errors, might be slower
        )
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    logger.info(f"{backend} engine initialized successfully.")
    return llm

def extract_from_outputs(outputs, tokenizer, backend):
    """Extracts text and completion tokens from model outputs."""
    output_text = []
    completion_tokens = []
    if not outputs:
        logger.warning("Received empty outputs list.")
        return output_text, completion_tokens

    if backend == 'sglang':
        output_text = [item['text'] for item in outputs]
        completion_tokens = [item['meta_info']['completion_tokens'] for item in outputs]
    elif backend == 'vllm':
        output_text = [item.outputs[0].text for item in outputs]
        # Calculate completion tokens manually if not provided directly
        # This is an approximation; actual token count depends on exact tokenization nuances
        # Consider using len(item.outputs[0].token_ids) if available and accurate
        try:
             # Use token IDs if available (more accurate)
             completion_tokens = [len(item.outputs[0].token_ids) for item in outputs]
             logger.info("Extracted completion tokens from VLLM token IDs.")
        except (AttributeError, IndexError):
             logger.warning("VLLM output token IDs not found, approximating completion tokens using tokenizer.")
             # Fallback: tokenize the output text
             # Note: This might not perfectly match the internal token count used by VLLM.
             tokenized_outputs = tokenizer(output_text, add_special_tokens=False) # Avoid adding BOS/EOS again
             completion_tokens = [len(ids) for ids in tokenized_outputs.input_ids]

    return output_text, completion_tokens

# --- Main Execution ---
if __name__=="__main__":
    args = parse_args()

    query_model_name = args.query_model_name
    response_model_name = args.response_model_name # Make sure this is parsed correctly
    output_dir = args.output_dir
    turn = args.turn
    
    # Parse start and end lists
    try:
        start_list = list(map(int, args.start.split(',')))
        end_list = list(map(int, args.end.split(',')))
        if len(start_list) != len(end_list):
            raise ValueError("The number of start indices must match the number of end indices.")
        if not start_list:
            raise ValueError("Start and end indices cannot be empty.")
    except Exception as e:
        logger.error(f"Error parsing start/end arguments: {e}")
        logger.error("Please provide start and end as comma-separated integers (e.g., --start 0,100 --end 100,200)")
        exit(1)

    num_slices = len(start_list)
    logger.info(f"Processing {num_slices} slices:")
    for i in range(num_slices):
        logger.info(f"  Slice {i+1}/{num_slices}: Start={start_list[i]}, End={end_list[i]}")

    print("Parsed Arguments:")
    print(args) # Print parsed args for verification






    # --- Process Each Slice ---
    for i in range(num_slices):
        current_start = start_list[i]
        current_end = end_list[i]
        slice_str = f'{current_start}-{current_end}'
        logger.info(f"--- Processing Slice {i+1}/{num_slices} ({slice_str}) ---")

        # --- Define Paths for the current slice ---
        slice_output_dir = os.path.join(output_dir, f'{query_model_name}-{response_model_name}', turn)
        slice_final_output_path = os.path.join(slice_output_dir, slice_str)
        slice_query_cache_dir = os.path.join(args.cache_dir, query_model_name, turn, slice_str)
        
        os.makedirs(slice_output_dir, exist_ok=True) # Ensure turn directory exists
        os.makedirs(slice_query_cache_dir, exist_ok=True) # Ensure cache directory exists

        dataset_slice = None # Holds the data for the current slice

        
        print(slice_final_output_path)

        final_data_check = datasets.load_from_disk(slice_final_output_path)

        prompt_price_for_1m_tokens = 0.30  # $2 per 1M prompt tokens
        completion_price_for_1m_tokens = 0.88 # $6 per 1M completion tokens

        # 2. 计算每个 token 的价格
        prompt_price_per_token = prompt_price_for_1m_tokens / 1_000_000
        completion_price_per_token = completion_price_for_1m_tokens / 1_000_000

        # 3. 计算总的 tokens 数量
        total_prompt_tokens = sum(item['prompt_tokens'] for item in final_data_check)
        total_completion_tokens = sum(item['completion_tokens'] for item in final_data_check)

        # 4. 计算总费用
        total_prompt_cost = total_prompt_tokens * prompt_price_per_token
        total_completion_cost = total_completion_tokens * completion_price_per_token
        total_cost = total_prompt_cost + total_completion_cost

        # 5. 获取数据条目总数
        num_items = len(final_data_check)

        # 6. 计算平均每条的费用
        average_cost_per_item = 0
        if num_items > 0:
            average_cost_per_item = total_cost / num_items
        else:
            print("数据为空，无法计算平均值。")

        # --- 输出结果 (与上面 Pandas 版本相同) ---
        print(f"--- 统计结果 ---")
        print(f"数据总条数: {num_items}")
        print(f"总 Prompt Tokens: {total_prompt_tokens}")
        print(f"总 Completion Tokens: {total_completion_tokens}")
        print("-" * 20)
        print(f"Prompt Token 单价 (每 1M): ${prompt_price_for_1m_tokens}")
        print(f"Completion Token 单价 (每 1M): ${completion_price_for_1m_tokens}")
        print("-" * 20)
        print(f"总费用: ${total_cost:.6f}")
        print(f"平均每条费用: ${average_cost_per_item:.6f}")

        if num_items > 0:
            average_prompt_tokens = total_prompt_tokens / num_items
            average_completion_tokens = total_completion_tokens / num_items
            print("-" * 20)
            print(f"平均每条 Prompt Tokens: {average_prompt_tokens:.2f}")
            print(f"平均每条 Completion Tokens: {average_completion_tokens:.2f}")
        
        breakpoint()