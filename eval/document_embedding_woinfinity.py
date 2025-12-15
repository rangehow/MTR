import asyncio
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
import os
import torch
from torch.cuda import device_count
import numpy as np
import datasets
from loguru import logger
import argparse
from rich import progress
from datasets.distributed import split_dataset_by_node
from transformers import AutoModel,DataCollatorWithPadding,AutoTokenizer,AutoConfig
from torch.utils.data import DataLoader


def last_token_pool(last_hidden_states, attention_mask ):
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]

def embedding_worker(model_path,model_name, dataset, rank, world_size, _progress, task_id):

    device = torch.device(f'cuda:{rank}')
    origin_dataset = split_dataset_by_node(dataset, rank, world_size)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path,torch_dtype='auto',trust_remote_code=True).to(device)
    model.eval()



    # 仅保留 input_ids 列
    dataset_processed = origin_dataset.remove_columns([col for col in origin_dataset.column_names if col != 'input_ids'])

    collate_fn = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)


    if 'qwen' in model_name.lower():
        batch_size = 64 
    else:
        batch_size = 128

    dataloader = DataLoader(dataset_processed, batch_size=batch_size, collate_fn=collate_fn, pin_memory=True, num_workers=4,prefetch_factor=2)

    # --- 修改开始 ---
    all_embeddings_list  = [] # 存储最终在 CPU 上的结果列表
    gpu_batch_results = []       # 临时存储 GPU 上的批次结果张量
    batches_processed_since_clear = 0
    batches_to_accumulate = 200  
    with torch.inference_mode():
        total_batches = len(dataloader)
        for i, batch in enumerate(dataloader):
            batch = batch.to(device)
            outputs = model(**batch)

            if 'qwen' in model_name.lower():
                outputs = last_token_pool(outputs.last_hidden_state, batch['attention_mask'])
            else:
                outputs = outputs[0][:, 0]
            
            # 将当前批次的结果（仍在 GPU 上）添加到临时列表
            gpu_batch_results.append(outputs.detach()) # Detach from computation graph
            batches_processed_since_clear += 1

            if batches_processed_since_clear >= batches_to_accumulate or (i + 1) == total_batches:
                if gpu_batch_results:
                    concatenated_gpu_results = torch.cat(gpu_batch_results, dim=0)
                    all_embeddings_list.append(concatenated_gpu_results.cpu().numpy())
                    gpu_batch_results = []  # Clear GPU tensor list
                    batches_processed_since_clear = 0
                    # Optional: if memory is extremely tight, you might consider torch.cuda.empty_cache()
                    # But it can slow things down, so use judiciously.
                    # torch.cuda.empty_cache()

  
                _progress[task_id] = {"progress": i + 1, "total": total_batches}
        
        # The condition `(i + 1) == total_batches` ensures any remaining gpu_batch_results are processed
        # in the last iteration of the loop. So, the redundant check after the loop is not strictly needed.

    if not all_embeddings_list:
        # This could happen if the dataloader was technically not empty but produced no actual batches
        # or if all batches led to empty gpu_batch_results (highly unlikely with standard models).
        print(f"Warning: all_embeddings_list is empty on rank {rank} after processing. Returning empty NumPy array.")
        return np.array([])

    # Concatenate all collected numpy arrays
    final_embeddings_np = np.concatenate(all_embeddings_list, axis=0)
    
    # Optional: Clean up model and tokenizer from GPU memory if this worker is done
    del model
    del tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return final_embeddings_np






def tokenize(instance,tokenizer,max_length):

    token = tokenizer.encode(instance['text'],truncation=True, max_length=max_length)
    return {'input_ids': token}


def get_embedding(dataset, model_path,model_name,max_length):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    # max_position_embeddings
    config = AutoConfig.from_pretrained(model_path)
    try:
        max_position_embeddings = config.max_position_embeddings
    except Exception as e:
        logger.warning(e)
        max_position_embeddings = max_length
    
    max_length = min(max_length,max_position_embeddings)

    dataset = dataset.map(partial(tokenize, tokenizer=tokenizer,max_length=max_length), num_proc=64,load_from_cache_file=False)
    num_processes = device_count()
    args_list = [(model_path,model_name, dataset, rank, num_processes) for rank in range(num_processes)]

    with progress.Progress(
        "[progress.description]{task.description}",
        progress.BarColumn(),
        "[progress.percentage]{task.percentage:>3.0f}%",
        progress.TimeRemainingColumn(),
        progress.TimeElapsedColumn(),
        refresh_per_second=1,
    ) as progress_bar:
        futures = []

        with multiprocessing.Manager() as manager:
            _progress = manager.dict()
            overall_progress_task = progress_bar.add_task("[green]All jobs progress:")

            with ProcessPoolExecutor() as executor:
                for i in range(num_processes):
                    task_id = progress_bar.add_task(f"task {i}", visible=False)
                    func = partial(embedding_worker, _progress=_progress,task_id = task_id)
                    futures.append(executor.submit(func, *args_list[i]))

            
                while (n_finished := sum(future.done() for future in futures)) < len(futures):
                    progress_bar.update(
                        overall_progress_task, completed=n_finished, total=len(futures)
                    )
                    for task_id, update_data in _progress.items():
                        latest = update_data["progress"]
                        total = update_data["total"]
                        progress_bar.update(
                            task_id,
                            completed=latest,
                            total=total,
                            visible=latest < total,
                        )

        # 收集结果
        results = []
        for future in futures:
            results.append(future.result())
        results = np.concatenate(results, axis=0)

        return results
    


def parse_dataset(dataset_str):
    if dataset_str.endswith('.tsv'):
        # 尝试读取TSV文件
        dataset = datasets.load_dataset("csv", data_files=dataset_str, delimiter="\t", num_proc=32)['train']
    elif dataset_str.endswith('.jsonl'):
        # 读取jsonl文件
        dataset = datasets.load_dataset("json", data_files=dataset_str)
    else:
        dataset = datasets.load_from_disk(dataset_str)
    
    return dataset




def parse_args():
    parser = argparse.ArgumentParser(description='Embedding Generation Script')

    parser.add_argument('--embedding_output_path', type=str, required=True)
    # --- 接收参数作为字符串 ---
    parser.add_argument('--embedding_model_path', type=str, required=True)
    parser.add_argument('--embedding_model_name', type=str, required=True)
    parser.add_argument('--dataset_path', type=str, required=True)
    parser.add_argument('--dataset_name', type=str, required=True)

    

    return parser.parse_args()



if __name__=='__main__':

    args = parse_args()
    
    multiprocessing.set_start_method('spawn')
    embedding_model_path_list = args.embedding_model_path.split(',')
    embedding_model_name_list = args.embedding_model_name.split(',')
    dataset_path_list = args.dataset_path.split(',')
    dataset_name_list = args.dataset_name.split(',')

    
    for model_path,model_name in zip(embedding_model_path_list,embedding_model_name_list):

        engine_count = device_count() # 假设 device_count() 函数可用


        for dataset_path,dataset_name in zip(dataset_path_list,dataset_name_list):
            logger.info(dataset_name)
            embedding_output_dir = os.path.join(args.embedding_output_path,dataset_name)
            os.makedirs(embedding_output_dir, exist_ok=True) # 确保目录存在以便检查文件
            output_file = os.path.join(embedding_output_dir, f"document_{model_name}.npy")
            dataset = parse_dataset(dataset_path)
            
            # if dataset_name=='qrecc':
            #     max_len=-1
            #     for i, d in enumerate(dataset):
            #         current_len = len(d['text'])
            #         if current_len > max_len:
            #             max_len = current_len
            #             max_index = i
            #             longest_item = d # Store the dictionary itself
                # breakpoint()

            if os.path.exists(output_file):
                logger.success(f"发现已存在的嵌入文件: {output_file}")
                
            else:
                embeddings = get_embedding(dataset,model_path,model_name,max_length = 8192 if dataset_name.lower()=='mtr' else 512)

                
                # 4. 保存新计算的嵌入
                logger.info(f"正在保存嵌入到: {output_file}")
  
                np.save(output_file, embeddings)
 
        torch.cuda.empty_cache()