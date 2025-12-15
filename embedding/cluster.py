import gc
import sys
from tqdm import tqdm
import argparse
import pickle
from collections import OrderedDict, defaultdict
import statistics
from pathlib import Path
import random
from multiprocessing import Pool
import multiprocessing
import numpy as np
import time
import json
import os
from rich.progress import track
import datasets
from loguru import logger
random.seed(0)


# def jaccard_similarity(set1, set2):
#     intersection = set1.intersection(set2)
#     union = set1.union(set2)
#     return len(intersection) / len(union)


# def generate_ngrams(text, n=5):
#     ngrams = set()
#     for i in range(len(text) - n + 1):
#         ngram = text[i : i + n]
#         ngrams.add(ngram)
#     return ngrams


# def ngram_similarity(doc1, doc2, n):
#     ngrams_doc1 = generate_ngrams(doc1, n)
#     ngrams_doc2 = generate_ngrams(doc2, n)
#     return jaccard_similarity(ngrams_doc1, ngrams_doc2)



def _process_cluster_chunk(args):
    """
    处理一个包含多个 cluster_idx 的 chunk。

    Args:
        args (tuple): 包含 chunk_of_indices (list), dataset 对象引用,
                      和 all_cluster_docs (完整的 cluster2docs 列表) 的元组。

    Returns:
        list: 包含该 chunk 中所有成功处理的聚类结果的字典列表。
              如果 chunk 处理中发生严重错误，可能返回空列表。
    """
    chunk_indices, dataset, all_cluster_docs = args
    results_for_chunk = []
    try:
        # 在工作进程内部迭代处理分配到的 cluster_idx
        for cluster_idx in chunk_indices:
            # 从完整的 all_cluster_docs 中获取当前聚类的文档索引
            cluster_doc_indices = all_cluster_docs[cluster_idx]
            # 执行数据选择和转换
            cluster_data = dataset.select(cluster_doc_indices).to_list()
            
            if len(cluster_data)==0:
                logger.error(f'这个idx获取到的ctx是0,cluster_idx{cluster_idx},cluster_doc_indices{cluster_doc_indices}')
                

            for i, doc_dict in enumerate(cluster_data):
                doc_index = cluster_doc_indices[i]
                doc_dict['document_idx'] = doc_index
            results_for_chunk.append({'cluster_idx': cluster_idx, 'ctxs': cluster_data})
        return results_for_chunk # 返回这个 chunk 的所有结果
    except Exception as e:
        # 记录错误，但尝试让其他 chunk 继续
        print(f"Error processing chunk starting with index {chunk_indices[0] if chunk_indices else 'N/A'}: {e}")
        # 返回空列表或部分成功的结果（如果适用）
        # 返回空列表更安全，表示此 chunk 失败
        return []



class sort_class:
    def __init__(self, cluster_size, dataset, neighbors,cluster_dataset_output_dir):
        self.dataset = dataset
        self.knns = neighbors
        self.num_docs = len(dataset)
        self.seen_docs = set()
        self.unseen_docs = set(range(self.num_docs))
        print(f"num docs: {self.num_docs}")
        self.cluster_dataset_output_dir=cluster_dataset_output_dir
        # 拼接文档的时候还会根据相似度滤除一下
        self.doc_sim_threshold = 0.85
        self.n = 3  # n-gram


        self.cluster_size = cluster_size
        self.cur_k = None
        self.filter_docs = []
        self.cluster2docs = defaultdict(list)
        self.doc2cluster = {}



    def check_cluster_sizes(self):
        oversized_clusters = []
        for cluster_id, docs in self.cluster2docs.items():
            if len(docs) > self.cluster_size:
                oversized_clusters.append(cluster_id)

        if oversized_clusters:
            print(f"以下簇的大小超过了限制 {self.cluster_size}:")
            for cluster_id in oversized_clusters:
                print(f"簇 {cluster_id}: {len(self.cluster2docs[cluster_id])} 个文档")
        else:
            print(f"所有簇的大小都不超过限制 {self.cluster_size}")

    def sort(self):

        cluster_id = 0
        # 小心这里，不算1的话第一个chunk会超出cluster_size
        cur_cluster_len = 1

        self.cur_k = self.unseen_docs.pop()
        self.cluster2docs[cluster_id].append(self.cur_k)
        self.doc2cluster[self.cur_k] = cluster_id
        self.seen_docs.add(self.cur_k)

        with tqdm(total=self.num_docs - 1,desc='sort') as pbar:
            while self.unseen_docs:
                knn = self.knns[self.cur_k, :]
                first_doc = self.output_first_doc_knn(knn)
                if (first_doc is None) or (cur_cluster_len >= self.cluster_size):

                    self.cur_k = self.unseen_docs.pop()
                    cluster_id += 1
                    cur_cluster_len = 0
                else:
                    self.cur_k = first_doc
                    self.unseen_docs.remove(self.cur_k)

                self.cluster2docs[cluster_id].append(self.cur_k)
                self.doc2cluster[self.cur_k] = cluster_id
                cur_cluster_len += 1
                self.seen_docs.add(self.cur_k)
                pbar.update(1)
        print("合并前簇的数量：", len(self.cluster2docs))
        self.analysis()

    def output_first_doc_knn_not_in_the_cluster(self, knn, cluster_id):
        for k in knn:
            if k != -1:
                k_cluster = self.doc2cluster[k]

                while (
                    k_cluster != cluster_id
                ):
                    return k, k_cluster

        return None, None

    def check_all_docs_assigned(self, cluster2docs):
        all_docs = set()
        for cluster in cluster2docs.values():
            all_docs.update(cluster)

        all_docs = sorted(all_docs)

        
        print(f"文档总数是 {len(all_docs)}")

        for i, doc in enumerate(all_docs):
            if i != doc:
                print(f"缺失的文档索引：从 {i} 到 {doc - 1}")
                return False

        print("所有文档索引都已分配")
        return True


    def analysis(self):
        print("\n--- 簇大小分布分析 ---")

        cluster_sizes = [len(docs) for docs in self.cluster2docs.values()]

        if not cluster_sizes:
            print("合并后没有剩余的簇可供分析。")
            return # 或者处理这种情况

        cluster_sizes_np = np.array(cluster_sizes)

        min_size = np.min(cluster_sizes_np)
        max_size = np.max(cluster_sizes_np)
        mean_size = np.mean(cluster_sizes_np)
        median_size = np.median(cluster_sizes_np) # 中位数（50分位点）

        # 计算其他分位点 (例如 25%, 75%, 90%, 95%)
        percentile_25 = np.percentile(cluster_sizes_np, 25)
        percentile_75 = np.percentile(cluster_sizes_np, 75)
        percentile_90 = np.percentile(cluster_sizes_np, 90)
        percentile_95 = np.percentile(cluster_sizes_np, 95)

        print(f"合并后簇的总数: {len(self.cluster2docs)}")
        print(f"最小簇大小: {min_size}")
        print(f"最大簇大小: {max_size}")
        print(f"平均簇大小: {mean_size:.2f}") # 保留两位小数
        print(f"簇大小中位数 (50分位点): {median_size}")
        print(f"簇大小25分位点: {percentile_25}")
        print(f"簇大小75分位点: {percentile_75}")
        print(f"簇大小90分位点: {percentile_90}")
        print(f"簇大小95分位点: {percentile_95}")
        print("-----------------------")

    def merge(self):
        # self.cluster2docs = pickle_load(f"{self.output_file}/cluster2docs.pk")
        # self.doc2cluster = pickle_load(f"{self.output_file}/doc2cluster.pk")

        merged_clusters_num = 0

        # 因为要在迭代中删除self.cluster2docs的东西所以得迭代copy
        # 使用 list() 包裹 keys() 是为了在迭代时安全地修改原始字典
        for cluster in tqdm(list(self.cluster2docs.keys())):
            # 检查簇是否存在（可能在前一次迭代中被合并进来了）
            if cluster not in self.cluster2docs:
                continue

            cluster_docs = self.cluster2docs[cluster]

            if len(cluster_docs) < self.cluster_size:
                merged_clusters_num += 1
                # print(merged_clusters_num)
                # 如果发现了一个小于预设长度的簇，就拆散这个簇，找到里面每个元素
                for doc in cluster_docs:
                    # bp()
                    knn = self.knns[doc, :]

                    top1k, top1k_cluster = self.output_first_doc_knn_not_in_the_cluster(
                        knn, cluster
                    )
                    # bp()

                    # 确保目标簇仍然存在，可能在其他小簇处理时被删除
                    if top1k_cluster in self.cluster2docs:
                        k_cluster_docs = self.cluster2docs[top1k_cluster]

                        # 确保 top1k 仍在目标簇中
                        if top1k in k_cluster_docs:
                            k_cluster_docs.insert(k_cluster_docs.index(top1k), doc)

                            # update the cluster
                            self.cluster2docs[top1k_cluster] = k_cluster_docs
                            self.doc2cluster[doc] = top1k_cluster
                        else:
                             # 如果 top1k 不在了，找一个 fallback 策略，例如添加到目标簇末尾
                             self.cluster2docs[top1k_cluster].append(doc)
                             self.doc2cluster[doc] = top1k_cluster
                    else:
                        # 如果目标簇都不存在了，这通常不应该发生在一个稳定的系统里
                        # 但作为健壮性考虑，可以决定如何处理这个文档
                        # 例如：创建一个新簇（虽然这违背了合并小簇的目的），或者找下一个最近的簇
                        # 这里为了简化，我们假设目标簇总是存在的或者可以找到替代
                        print(f"Warning: Target cluster {top1k_cluster} not found for doc {doc}. Skipping doc.")
                        # 或者你可以实现一个更复杂的查找下一个目标簇的逻辑
                        # pass # Or handle the unassigned doc

                # 完成小簇内所有文档的迁移后，删除这个小簇的 entry
                del self.cluster2docs[cluster]

        print(
            f"merged_clusters_num:{merged_clusters_num}, 合并后剩余待重新编号的簇数量: {len(self.cluster2docs)}"
        )

        # --- 开始重新编号 ---
        print("Starting cluster re-indexing...")
        new_cluster2docs = {}
        new_doc2cluster = {}
        current_new_id = 0

        # 获取剩余的旧簇 ID，并排序（可选，排序是为了让新 ID 有序对应旧 ID）
        # 不排序也可以，但新旧 ID 映射关系会比较随机
        remaining_old_cluster_ids = sorted(self.cluster2docs.keys())

        for old_cluster_id in tqdm(remaining_old_cluster_ids, desc="Re-indexing clusters"):
            docs_in_cluster = self.cluster2docs[old_cluster_id]
            new_cluster2docs[current_new_id] = docs_in_cluster

            # 更新这些文档的 doc2cluster 映射到新的簇 ID
            for doc in docs_in_cluster:
                new_doc2cluster[doc] = current_new_id

            current_new_id += 1

        # 用新的连续编号的簇数据替换旧的
        self.cluster2docs = new_cluster2docs
        self.doc2cluster = new_doc2cluster

        print(f"Re-indexing complete. Final number of clusters: {len(self.cluster2docs)}")
        # --- 重新编号结束 ---

        # 完备性检查
        self.analysis()

        self.check_all_docs_assigned(self.cluster2docs)
        

    def output_first_doc_knn(self, knn):

        for k in knn:
            if k not in self.seen_docs and k != -1:
                return k
        return None

    
    # def write_docs(self):
        

    #     new_dataset_list=[]
    #     for cluster_idx in tqdm(range(len(self.cluster2docs))):
    #         cluster_data=self.dataset.select(self.cluster2docs[cluster_idx]).to_list()
    #         new_dataset_list.append({'cluster_idx':cluster_idx,'data':cluster_data})
        
    #     new_dataset = datasets.Dataset.from_list(new_dataset_list)
    #     new_dataset.save_to_disk(self.cluster_dataset_output_dir,num_proc=64)

    def write_docs(self, num_data_prep_processes=None, num_save_processes=64):
        """
        使用多进程并行准备聚类数据（按进程分块），然后保存。

        Args:
            num_data_prep_processes (int, optional): 用于准备数据的进程数。
                                                    默认为 CPU 核心数。
            num_save_processes (int, optional): 传递给 save_to_disk 的进程数。
                                                默认为 64。
        """
        if num_data_prep_processes is None:
            try:
                num_data_prep_processes = multiprocessing.cpu_count()
            except NotImplementedError:
                num_data_prep_processes = 4
            print(f"Using {num_data_prep_processes} processes for data preparation (defaulting to CPU count).")
        else:
            print(f"Using {num_data_prep_processes} processes for data preparation.")

        num_clusters = len(self.cluster2docs)

        if num_clusters == 0:
            print("No clusters to process.")
            # 可能需要创建一个空的 Dataset 或直接返回
            empty_dataset = datasets.Dataset.from_dict({}) # 或者适合你 schema 的空结构
            print(f"Saving empty dataset structure to {self.cluster_dataset_output_dir}...")
            empty_dataset.save_to_disk(self.cluster_dataset_output_dir, num_proc=1)
            print("Finished.")
            return

        # 确保进程数不超过聚类数
        num_data_prep_processes = min(num_data_prep_processes, num_clusters)
        if num_data_prep_processes <= 0:
             num_data_prep_processes = 1 # 至少需要一个进程

        # 1. 将 cluster_idx 分成 num_data_prep_processes 个块
        all_indices = list(range(num_clusters))
        # 使用步进方式分块，通常能更均匀地分配工作量
        chunks = [all_indices[i::num_data_prep_processes] for i in range(num_data_prep_processes)]
        # 过滤掉可能的空块（例如进程数大于聚类数时）
        chunks = [chunk for chunk in chunks if chunk]

        print(f"Divided {num_clusters} clusters into {len(chunks)} chunks for processing.")

        # 2. 准备传递给工作函数的参数列表
        #    每个任务现在包含一个索引列表（chunk）和共享数据
        #    注意：现在需要传递完整的 self.cluster2docs 给每个进程
        tasks = [(chunk, self.dataset, self.cluster2docs) for chunk in chunks]

        results_list_of_lists = []
        # 3. 创建进程池并执行任务
        print("Starting parallel data preparation (chunked)...")
        with multiprocessing.Pool(processes=num_data_prep_processes) as pool:
            # 使用 imap_unordered 仍然可以获得一些负载均衡的好处，即使任务是大块
            # tqdm 现在迭代的是 chunk 的数量
            results_iterator = pool.imap_unordered(_process_cluster_chunk, tasks)
            for chunk_result in tqdm(results_iterator, total=len(tasks), desc="Processing chunks in parallel"):
                # 4. 收集结果（每个结果是处理一个 chunk 后返回的列表）
                if chunk_result: # 过滤掉处理失败返回的空列表
                    results_list_of_lists.append(chunk_result)

        print("Parallel data preparation finished.")

        # 5. 合并结果列表 (Flatten the list of lists)
        print("Merging results from chunks...")
        final_results_unordered = [item for sublist in results_list_of_lists for item in sublist]

        # 6. 如果需要保持原始顺序，则对结果进行排序
        print("Sorting final results...")
        final_results_sorted = sorted(final_results_unordered, key=lambda x: x['cluster_idx'])

        # 7. 创建最终的 Dataset 对象
        print("Creating final dataset from prepared data...")
        if not final_results_sorted:
             print("Warning: No data was successfully processed.")
             new_dataset = datasets.Dataset.from_dict({}) # 创建空数据集
        else:
            new_dataset = datasets.Dataset.from_list(final_results_sorted)

        # 8. 保存数据集
        print(f"Saving dataset in parallel to {self.cluster_dataset_output_dir} using {num_save_processes} processes...")
        new_dataset.save_to_disk(self.cluster_dataset_output_dir, num_proc=num_save_processes)
        print("Chunked parallel version finished.")

def get_cluster_dataset(cluster_dataset_output_dir,neighbors,dataset,cluster_size):
    Path(cluster_dataset_output_dir).mkdir(parents=True, exist_ok=True)

    sort_member = sort_class(
        cluster_size=cluster_size,
        dataset=dataset, 
        neighbors=neighbors,
        cluster_dataset_output_dir=cluster_dataset_output_dir,
    )

    sort_member.sort()
    sort_member.merge()
    sort_member.write_docs()

if __name__ == "__main__":
    ...
    

    
    
    