import argparse
import json
import os
import numpy as np
from loguru import logger
import faiss
import datasets
from metrics import *

# ... (前面的代码保持不变，从 try...except... 到 parse_args() 都一样) ...

# faiss的gpu断言异常是从c++层抛出，这意味着没法从try catch接住，如果用户完全不需要使用gpu，我建议直接把这段代码替换成ngpus=0
# 我这里只能借助torch的检测简单的防止一下，但是需要注意在torch正确安装，faiss-gpu没有正确安装的时候仍然可能直接退出！
try:
    from torch.cuda import device_count
    if device_count() > 0:
        ngpus = faiss.get_num_gpus()
        gpu_resources = []
        for i in range(ngpus):
            res = faiss.StandardGpuResources()
            gpu_resources.append(res)
        logger.info(f"FAISS: Found {ngpus} GPUs.")
    else:
        ngpus = 0
        logger.info("FAISS: No GPUs found by PyTorch, using CPU for FAISS.")
except Exception as e:
    logger.warning(f"FAISS: Error during GPU detection: {e}. Defaulting to CPU.")
    ngpus = 0

def make_vres_vdev(ngpus, gpu_resources, i0=0, i1=-1):
    "Return vectors of device ids and resources useful for gpu_multiple"
    vres = faiss.GpuResourcesVector()
    vdev = faiss.Int32Vector()
    if i1 == -1:
        i1 = ngpus
    for i in range(i0, i1):
        vdev.push_back(i)
        vres.push_back(gpu_resources[i])
    return vres, vdev

def move_index_to_gpu(index: faiss.Index) -> faiss.Index:
    """
    将FAISS索引移动到GPU（如果可用）
    """
    if ngpus > 0:
        co = faiss.GpuMultipleClonerOptions()
        co.shard = True
        vres, vdev = make_vres_vdev(ngpus, gpu_resources)
        gpu_index = faiss.index_cpu_to_gpu_multiple(vres, vdev, index, co)
        logger.info("FAISS索引已成功移动到GPU。")
        return gpu_index
    else:
        logger.info("没有可用的GPU，使用CPU索引。")
        return index

def parse_dataset(dataset_str):
    if dataset_str.endswith('.tsv'):
        dataset = datasets.load_dataset("csv", data_files=dataset_str, delimiter="\t", num_proc=32)['train']
    elif dataset_str.endswith('.jsonl'):
        dataset = datasets.load_dataset("json", data_files=dataset_str, num_proc=32)['train']
    else:
        dataset = datasets.load_from_disk(dataset_str)
    return dataset

def parse_args():
    parser = argparse.ArgumentParser(description='Embedding Generation Script')
    parser.add_argument('--index_output_path', type=str, required=True)
    parser.add_argument('--embedding_model_name', type=str, required=True)
    parser.add_argument('--domain_map_path', type=str, required=True)
    parser.add_argument('--dataset_name', type=str, required=True)
    parser.add_argument('--query_dataset_path', type=str, required=True)
    parser.add_argument('--embedding_output_path', type=str, required=True)
    parser.add_argument('--results_save_dir', type=str, help="Directory to save test results and skip if exists.")
    return parser.parse_args()


if __name__ == '__main__':
    # ... (前面的主函数逻辑保持不变，直到计算指标之前) ...
    args = parse_args()
    os.makedirs(args.results_save_dir, exist_ok=True)
    embedding_model_name_list = args.embedding_model_name.split(',')
    domain_map_path_list = args.domain_map_path.split(',')
    dataset_name_list = args.dataset_name.split(',')
    query_dataset_path_list = args.query_dataset_path.split(',')

    for model_name in embedding_model_name_list:
        for domain_map_path, dataset_name, query_dataset_path in zip(domain_map_path_list, dataset_name_list, query_dataset_path_list):
            if domain_map_path.lower() == "full":
                domain_identifier = "full"
            else:
                domain_identifier = os.path.splitext(os.path.basename(domain_map_path))[0]
            
            result_filename = f"results_{model_name}_{dataset_name}_{domain_identifier}.json"
            result_filepath = os.path.join(args.results_save_dir, result_filename)

            if os.path.exists(result_filepath):
                logger.info(f"Results for {model_name} on {dataset_name} with domain {domain_identifier} already exist. Skipping.")
                continue

            logger.info(f"Running test for: Model={model_name}, Dataset={dataset_name}, DomainMap={domain_map_path} ({domain_identifier})")
            
            index_save_path = os.path.join(args.index_output_path, dataset_name, f'{model_name}.idx')
            embedding_output_dir = os.path.join(args.embedding_output_path, dataset_name)
            embedding_file = os.path.join(embedding_output_dir, f"query_{model_name}.npy")

            try:
                index = faiss.read_index(index_save_path)
                logger.info(f'{dataset_name}索引内元素数量{index.ntotal}')
                embedding = np.load(embedding_file)
                
                query_dataset = parse_dataset(query_dataset_path)

                if 'test' in query_dataset:
                    query_dataset = query_dataset['test']
                elif 'dev' in query_dataset:
                    query_dataset = query_dataset['dev']
                
                gold_idx = []
                for item in query_dataset:
                    ground_truth_ctx = item['ground_truth_ctx']
                    if 'index' in ground_truth_ctx:
                        gold_idx.append(ground_truth_ctx['index'])
                    elif "document_idx" in ground_truth_ctx:
                        gold_idx.append(ground_truth_ctx['document_idx'])
                
                if not gold_idx:
                    logger.warning(f"No gold_idx found for {dataset_name}. Skipping evaluation.")
                    continue

                I = None
                if domain_map_path.lower() != "full":
                    # ... (domain search 逻辑保持不变) ...
                    with open(domain_map_path) as f:
                        domain_map = json.load(f)
                    
                    domain_to_indices_map = {}
                    doc_col = 'document' if 'document' in query_dataset.column_names else 'domain'
                    if doc_col not in query_dataset.column_names:
                        logger.error(f"Cannot find 'document' or 'domain' column in query dataset {query_dataset_path}")
                        continue

                    for i, doc_val in enumerate(query_dataset[doc_col]):
                        if doc_val not in domain_to_indices_map:
                            domain_to_indices_map[doc_val] = (i, i)
                        else:
                            domain_to_indices_map[doc_val] = (domain_to_indices_map[doc_val][0], i)
                    
                    list_I_sel = []
                    query_order_map = [] 
                    
                    processed_domains = set()
                    for doc_val in query_dataset[doc_col]:
                        if doc_val in processed_domains:
                            continue
                        processed_domains.add(doc_val)
                        
                        domain_key_in_query = doc_val
                        if domain_key_in_query not in domain_map:
                            logger.warning(f"Domain '{domain_key_in_query}' from query data not found in domain_map. Skipping.")
                            continue

                        sel = faiss.IDSelectorRange(domain_map[domain_key_in_query][0], domain_map[domain_key_in_query][1])
                        params = faiss.SearchParameters(sel=sel)
                        
                        query_start_idx, query_end_idx = domain_to_indices_map[domain_key_in_query]
                        sub_embedding = embedding[query_start_idx : query_end_idx + 1]
                        
                        if sub_embedding.shape[0] == 0:
                            continue

                        D_sel, I_sel = index.search(sub_embedding, k=20, params=params)
                        list_I_sel.append(I_sel)
                        query_order_map.extend(range(query_start_idx, query_end_idx + 1))

                    if not list_I_sel:
                        logger.error(f"No valid domains found for search. Cannot compute metrics.")
                        I = np.array([[]])
                    else:
                        temp_I = np.vstack(list_I_sel)
                        I = np.empty_like(temp_I)
                        sort_indices = np.argsort(query_order_map)
                        I = temp_I[sort_indices]

                else: # Full search
                    index_to_search = move_index_to_gpu(index)
                    D, I = index_to_search.search(embedding, k=20)
                
                metrics_results = {}
                if I is not None and I.shape[0] > 0 and gold_idx and len(I) == len(gold_idx):
                    # --- 这里是核心修改区域 ---
                    
                    # 1. 正常计算评估指标
                    metrics_results['recall@20'] = recall(I.tolist(), gold_idx, 20)
                    metrics_results['recall@5'] = recall(I.tolist(), gold_idx, 5)
                    metrics_results['mrr@20'] = mrr(I.tolist(), gold_idx, 20)
                    metrics_results['mrr@5'] = mrr(I.tolist(), gold_idx, 5)
                    metrics_results['ndcg@20'] = ndcg(I.tolist(), gold_idx, 20)
                    metrics_results['ndcg@5'] = ndcg(I.tolist(), gold_idx, 5)
                    
                    # 2. 【修改】识别并只保存检索失败的查询【序号】
                    failed_query_indexes = []
                    top_k_for_failure_check = 20 # 以 recall@20 为标准检查失败案例
                    
                    for i in range(len(gold_idx)):
                        retrieved_ids = I[i][:top_k_for_failure_check]
                        actual_gold_id = gold_idx[i]

                        # 检查正确答案是否在召回结果中，如果不在，就只记录序号
                        if actual_gold_id not in retrieved_ids:
                            failed_query_indexes.append(i)
                    
                    # 3. 【修改】将失败案例的【序号列表】添加到最终结果中
                    metrics_results['failed_query_indexes_at_20'] = failed_query_indexes
                    metrics_results['num_failed_queries_at_20'] = len(failed_query_indexes)

                    # 4. 添加其他元数据
                    metrics_results['model_name'] = model_name
                    metrics_results['dataset_name'] = dataset_name
                    metrics_results['domain_map_file'] = os.path.basename(domain_map_path) if domain_map_path.lower() != "full" else "full"
                    metrics_results['domain_identifier_for_filename'] = domain_identifier
                
                elif I is None or I.shape[0] == 0:
                    logger.error(f"Search results 'I' are empty or None. Cannot calculate metrics.")
                    metrics_results['error'] = "Search results I were empty or None."
                elif not gold_idx:
                    logger.error(f"gold_idx is empty. Cannot calculate metrics.")
                    metrics_results['error'] = "gold_idx was empty."
                elif len(I) != len(gold_idx):
                    logger.error(f"Mismatch between length of I ({len(I)}) and gold_idx ({len(gold_idx)}). Cannot calculate metrics.")
                    metrics_results['error'] = f"Length mismatch: I ({len(I)}), gold_idx ({len(gold_idx)})"

                with open(result_filepath, 'w', encoding='utf-8') as f_out:
                    json.dump(metrics_results, f_out, indent=4, ensure_ascii=False)
                logger.info(f"Results saved to {result_filepath}")

            except FileNotFoundError as e:
                logger.error(f"File not found error for {model_name}, {dataset_name}, {domain_identifier}: {e}")
            except Exception as e:
                logger.error(f"An unexpected error occurred for {model_name}, {dataset_name}, {domain_identifier}: {e}")

    logger.info("All tests completed.")