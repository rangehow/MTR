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

def generate(llm, dataset, sampling_params, backend,tokenizer):
    """Generates text using the specified backend."""
    logger.info(f"Starting generation with {backend} for {len(dataset)} prompts...")
    if backend == 'sglang':
        # Assuming 'input_ids' is always the key after mapping
        outputs = llm.generate(input_ids=dataset['input_ids'], sampling_params=sampling_params)
    elif backend == 'vllm':
        # Assuming 'input_ids' is always the key after mapping
        
        input_text = tokenizer.batch_decode(dataset['input_ids'],clean_up_tokenization_spaces=False)
        import pdb
        pdb.set_trace()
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

    # --- Backend Check ---
    if args.inference_backend not in ['sglang', 'vllm']:
        logger.error(f"Please set correct backend in ['sglang','vllm'], got: {args.inference_backend}")
        exit(1)
    logger.info(f"Using backend: {args.inference_backend}")

    # --- Initialize Tokenizers (once) ---
    logger.info(f"Loading query tokenizer: {args.query_model_path}")
    query_tokenizer = AutoTokenizer.from_pretrained(args.query_model_path)
    logger.info(f"Loading response tokenizer: {args.response_model_path}")
    response_tokenizer = AutoTokenizer.from_pretrained(args.response_model_path)

    # --- Define Sampling Parameters (once) ---
    if args.inference_backend == 'sglang':
        sampling_params = {"temperature": 0.8, "top_p": 0.95, 'max_new_tokens': 8192}
    elif args.inference_backend == 'vllm':
        from vllm import SamplingParams # Import here
        # Consider making stop tokens configurable or model-specific
        # The stop token ID 255022 seems specific to Command-R? Be careful.
        stop_token_ids = [255022]
        logger.warning(f"Using specific stop_token_ids={stop_token_ids} for VLLM. Verify this is correct for {response_model_name}.")
        sampling_params = SamplingParams(temperature=0.8, top_p=0.95, max_tokens=8192, stop_token_ids=stop_token_ids)
        
    # --- Initialize LLMs (once, before loop) ---
    query_llm = None
    response_llm = None
    try:
        logger.info(f"Initializing Query LLM: {query_model_name}")
        # query_llm = initialize(query_model_name, args.query_model_path, args.inference_backend)
        
        # logger.info(f"Initializing Response LLM: {response_model_name}")
        # response_llm = initialize(response_model_name, args.response_model_path, args.inference_backend)
        response_llm = query_llm
    except Exception as e:
        logger.error(f"Failed to initialize LLMs: {e}")
        shutdown(query_llm) # Attempt cleanup
        shutdown(response_llm)
        exit(1)


    # --- Load Base Dataset Source (if needed for Turn 1) ---
    base_dataset_source = None
    if args.turn == '1':
        try:
            logger.info(f"Loading base dataset for Turn 1 from: {args.dataset_path}")
            # Load just the structure initially, selection happens per slice
            base_dataset_source = datasets.load_from_disk(args.dataset_path)
            logger.info(f"Base dataset loaded successfully. Total rows: {len(base_dataset_source)}")
        except Exception as e:
            logger.error(f"Failed to load base dataset from {args.dataset_path}: {e}")
            shutdown(query_llm)
            shutdown(response_llm)
            exit(1)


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

        # === Query Generation Phase ===
        query_generation_required = True
        try:
            # Check if intermediate query generation results exist for this slice
            logger.info(f"[{slice_str}] Checking for cached query data in: {slice_query_cache_dir}")
            dataset_slice = datasets.load_from_disk(slice_query_cache_dir)
            logger.success(f"[{slice_str}] Found and loaded cached query data from {slice_query_cache_dir}. Skipping query generation.")
            query_generation_required = False
        except Exception as e:
            logger.warning(f"[{slice_str}] No cached query data found or error loading ({type(e).__name__}). Will generate queries.")
            
            # Load the necessary data portion for query generation
            try:
                if args.turn == '1':
                    if base_dataset_source is None:
                         raise ValueError("Base dataset source not loaded for Turn 1.")
                    logger.info(f"[{slice_str}] Selecting range {current_start}:{current_end} from base dataset.")
                    if current_start >= len(base_dataset_source) or current_end > len(base_dataset_source) or current_start >= current_end:
                         raise IndexError(f"Invalid range [{current_start}:{current_end}] for base dataset size {len(base_dataset_source)}")
                    dataset_slice = base_dataset_source.select(range(current_start, current_end))
                else:
                    # Load the corresponding slice from the previous turn's *final* output
                    prev_turn_slice_path = os.path.join(output_dir, f'{query_model_name}-{response_model_name}', f'{int(turn)-1}', slice_str)
                    logger.info(f"[{slice_str}] Loading data from previous turn slice: {prev_turn_slice_path}")
                    dataset_slice = datasets.load_from_disk(prev_turn_slice_path)
                
                logger.info(f"[{slice_str}] Data loaded/selected. Size: {len(dataset_slice)} rows.")

            except Exception as load_err:
                logger.error(f"[{slice_str}] Failed to load or select data for query generation: {load_err}")
                logger.error(f"[{slice_str}] Skipping this slice.")
                continue # Move to the next slice

        # Generate queries if required (and data was loaded successfully)
        if query_generation_required and dataset_slice is not None:
            try:
                logger.info(f"[{slice_str}] Preparing prompts for query generation...")
                # Ensure 'make_query' uses 'query_tokenizer'
                dataset_slice = dataset_slice.map(partial(make_query, tokenizer=query_tokenizer), num_proc=1, load_from_cache_file=False)
                # logger.info(f"[{slice_str}] Sample query prompt input: {query_tokenizer.decode(dataset_slice[0]['input_ids'])}") # Log sample input

                logger.info(f"[{slice_str}] Generating queries using {query_model_name}...")
                query_outputs = generate(query_llm, dataset_slice, sampling_params, args.inference_backend,query_tokenizer)

                logger.info(f"[{slice_str}] Extracting query outputs...")
                # Use query_tokenizer here for VLLM token count fallback if needed
                output_text, completion_tokens = extract_from_outputs(query_outputs, query_tokenizer, args.inference_backend)

                # --- Process and Save Query Results ---
                logger.info(f"[{slice_str}] Adding query results to dataset...")
                if 'completion_tokens' not in dataset_slice.column_names:
                    dataset_slice = dataset_slice.add_column(name='completion_tokens', column=completion_tokens)
                else:
                    # Replace if exists (e.g., from previous failed run)
                    dataset_slice = dataset_slice.map(partial(merge_by_replace, key='completion_tokens', data=completion_tokens), with_indices=True, desc=f"[{slice_str}] Updating completion_tokens")

                dataset_slice = dataset_slice.add_column(name='raw_question', column=output_text)
                
                logger.info(f"[{slice_str}] Splitting generated questions...")
                # Ensure 'split_query' removes columns as intended
                columns_to_remove_after_split = ['input_ids', 'raw_question']
                # Handle potential 'selected_did' if it exists from Turn 1 base data
                if 'selected_did' in dataset_slice.column_names:
                      columns_to_remove_after_split.append('selected_did')
                
                dataset_slice = dataset_slice.map(split_query, load_from_cache_file=False, remove_columns=columns_to_remove_after_split, desc=f"[{slice_str}] Splitting queries")
                
                origin_dataset_size = len(dataset_slice)
                logger.info(f"[{slice_str}] Filtering out failed query generations (ground_truth_document_idx == -1)...")
                dataset_slice = dataset_slice.filter(lambda x: x.get('ground_truth_document_idx', -1) != -1, num_proc=min(os.cpu_count(), 16), desc=f"[{slice_str}] Filtering failures")
                filtered_count = origin_dataset_size - len(dataset_slice)
                if filtered_count > 0:
                    logger.warning(f'[{slice_str}] {filtered_count} queries were filtered out due to generation failures.')
                
                if len(dataset_slice) == 0:
                     logger.error(f"[{slice_str}] No valid queries generated after filtering. Skipping response generation for this slice.")
                     # Optionally save the empty dataset to cache anyway to prevent re-running query gen
                     dataset_slice.save_to_disk(slice_query_cache_dir)
                     logger.info(f"[{slice_str}] Saved empty filtered dataset to cache: {slice_query_cache_dir}")
                     continue # Skip to next slice

                logger.info(f"[{slice_str}] Saving processed query data to cache: {slice_query_cache_dir}")
                dataset_slice.save_to_disk(slice_query_cache_dir)
                logger.success(f"[{slice_str}] Query generation and caching complete.")

            except Exception as query_err:
                 logger.error(f"[{slice_str}] Error during query generation phase: {query_err}")
                 # Decide whether to continue to next slice or halt
                 logger.error(f"[{slice_str}] Skipping response generation for this slice due to query error.")
                 continue # Move to next slice

        # === Response Generation Phase ===
        if dataset_slice is None or len(dataset_slice) == 0:
             logger.warning(f"[{slice_str}] Skipping response generation as there is no valid data (either not loaded or filtered out).")
             continue # Move to next slice

        response_generation_required = True
        # try:
        #     # Check if final results for this slice already exist
        #     logger.info(f"[{slice_str}] Checking for final output data in: {slice_final_output_path}")
        #     final_data_check = datasets.load_from_disk(slice_final_output_path)
        #     logger.success(f"[{slice_str}] Found final output data in {slice_final_output_path}. Skipping response generation.")
        #     response_generation_required = False
        #     del final_data_check # Release memory
        # except Exception as e:
        #     logger.warning(f"[{slice_str}] No final output data found or error loading ({type(e).__name__}). Will generate responses.")

        if response_generation_required:
            try:
                logger.info(f"[{slice_str}] Preparing prompts for response generation...")
                # Ensure 'make_response' uses 'response_tokenizer'
                # It should operate on the 'dataset_slice' loaded/generated above
                dataset_slice = dataset_slice.map(partial(make_response, tokenizer=response_tokenizer), num_proc=1, load_from_cache_file=False)
                # logger.info(f"[{slice_str}] Sample response prompt input: {response_tokenizer.decode(dataset_slice[0]['input_ids'])}")

                logger.info(f"[{slice_str}] Generating responses using {response_model_name}...")
                response_outputs = generate(response_llm, dataset_slice, sampling_params, args.inference_backend,response_tokenizer)

                logger.info(f"[{slice_str}] Extracting response outputs...")
                # Use response_tokenizer here for VLLM token count fallback if needed
                output_text, completion_tokens = extract_from_outputs(response_outputs, response_tokenizer, args.inference_backend)

                # --- Process and Save Final Results ---
                logger.info(f"[{slice_str}] Adding response results to dataset...")
                # Add response completion tokens (summing with query tokens if desired, or just add as response_completion_tokens)
                # Assuming merge_by_add sums the new list with the existing 'completion_tokens' column
                dataset_slice = dataset_slice.map(partial(merge_by_add, key='completion_tokens', data=completion_tokens), with_indices=True, desc=f"[{slice_str}] Adding response completion_tokens")

                logger.info(f"[{slice_str}] Formatting response text...")
                formatted_output_text = []
                for text in output_text:
                    # Simple formatting, adjust if needed (e.g., removing CoT markers)
                    if '\n</think>\n\n' in text:
                       formatted_output_text.append({'role': 'assistant', 'content': text.split('\n</think>\n\n', 1)[-1]})
                    else:
                       formatted_output_text.append({'role': 'assistant', 'content': text})
                
                logger.info(f"[{slice_str}] Appending formatted responses to messages...")
                # Ensure 'merge_by_append' correctly appends to the 'messages' list
                # Ensure necessary columns are removed correctly
                columns_to_remove_after_response = ['input_ids']
                if 'query' in dataset_slice.column_names: # Remove 'query' if it exists
                     columns_to_remove_after_response.append('query')

                dataset_slice = dataset_slice.map(partial(merge_by_append, key='messages', data=formatted_output_text), with_indices=True, remove_columns=columns_to_remove_after_response, desc=f"[{slice_str}] Merging responses into messages")

                logger.info(f"[{slice_str}] Saving final processed data to: {slice_final_output_path}")
                dataset_slice.save_to_disk(slice_final_output_path)
                logger.success(f"[{slice_str}] Response generation and saving complete.")

            except Exception as response_err:
                logger.error(f"[{slice_str}] Error during response generation phase: {response_err}")
                # Log error but continue to next slice

        # --- Cleanup for the slice ---
        logger.info(f"--- Finished Slice {i+1}/{num_slices} ({slice_str}) ---")
        del dataset_slice # Attempt to free memory
        gc.collect()
