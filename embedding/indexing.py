import numpy as np
import faiss
import os
from tqdm import tqdm
import argparse
import concurrent.futures
import logging
import shutil

# 设置日志配置
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)



def create_directory(directory_path):
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        logging.info(f"目录 {directory_path} 已创建。")
    else:
        logging.info(f"目录 {directory_path} 已存在。")



def initialize_faiss_index(embedding_dim: int) -> faiss.Index:
    index = faiss.IndexFlatL2(embedding_dim)
    # index = faiss.IndexPQ(embedding_dim,16,16)
    return index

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

def move_index_to_gpu(index: faiss.Index, ngpus, gpu_resources) -> faiss.Index:
    """
    将FAISS索引移动到GPU（如果可用）
    """
    if ngpus > 0:
        co = faiss.GpuMultipleClonerOptions()
        co.shard = True
        vres, vdev = make_vres_vdev(ngpus, gpu_resources)
        gpu_index = faiss.index_cpu_to_gpu_multiple(vres, vdev, index, co)
        logging.info("FAISS索引已成功移动到GPU。")
        return gpu_index
    else:
        logging.warning("没有可用的GPU，使用CPU索引。")
        return index




# 搜索最近邻并缓存结果
def search_nearest_neighbors(vectors, index, top_k, per_query_batch_size):
    total_batches = (len(vectors) + per_query_batch_size - 1) // per_query_batch_size

    result =[]
    with tqdm(total=total_batches, desc="Searching nearest neighbors", leave=False) as pbar:
        for _, i in enumerate(range(0, len(vectors), per_query_batch_size)):
            batch = vectors[i:i+per_query_batch_size]
            _, indices = index.search(batch, top_k)
            # 将结果保存为 numpy 数组
            batch_results = indices.astype(np.int32)
            # 定义临时文件路径
            result.append(batch_results)
            pbar.update(1)
    
    return np.vstack(result)


# 处理缓冲区中的向量
def process_embeddings(embeddings, ngpus, gpu_resources, top_k, per_query_batch_size, embedding_dim, output_dir,model_name):
    
    # 创建FAISS索引
    index = initialize_faiss_index(embedding_dim)
    index = move_index_to_gpu(index, ngpus, gpu_resources)
    # index.train(embeddings)
    index.add(embeddings)

    logging.info(f"索引创建完成。总共索引了 {index.ntotal} 个向量。")

    nearest_neighbor_indices = search_nearest_neighbors(
        embeddings,
        index,
        top_k=top_k,
        per_query_batch_size=per_query_batch_size,
    )

    # --- FIX: 保存结果 ---
    final_output_file = os.path.join(output_dir, f"{model_name}_nearest_neighbors.npy")
    logging.info(f"将最近邻索引保存到: {final_output_file}")
    np.save(final_output_file, nearest_neighbor_indices) # 使用 np.save 保存

    logging.info("处理完成。")
    return nearest_neighbor_indices



def get_neighbors_from_faiss_index(topk,query_batch_size,index_output_dir,embeddings,model_name):

    # output_file = os.path.join(index_output_dir, f"{model_name}_nearest_neighbors.npy")
    # if os.path.exists(output_file):
    #     print(f"发现已存在的嵌入文件: {output_file}")
    #     print("正在加载嵌入...")
    #     try:
    #         results = np.load(output_file, allow_pickle=True) # 添加 allow_pickle=True 以防万一保存时用了它
    #         print("嵌入加载成功。")
    #         return results
    #     except Exception as e:
    #         print(f"加载文件 {output_file} 时出错: {e}")
    #         print("将重新计算嵌入。")
    #         # 如果加载失败，则继续执行后续计算逻辑

    # 初始化 FAISS GPU 资源
    ngpus = faiss.get_num_gpus()
    logging.info(f"Number of GPUs: {ngpus}")
    
    gpu_resources = []
    for _ in range(ngpus):
        res = faiss.StandardGpuResources()
        gpu_resources.append(res)

    # 创建输出目录
    create_directory(index_output_dir)

        
    nearest_neighbor_indices = process_embeddings(
        embeddings=embeddings, 
        ngpus=ngpus, 
        gpu_resources=gpu_resources, 
        top_k=topk, 
        per_query_batch_size=query_batch_size, 
        embedding_dim=embeddings.shape[-1],
        output_dir=index_output_dir,
        model_name=model_name
    )
    return nearest_neighbor_indices


if __name__ == "__main__":
    ngpus = faiss.get_num_gpus()
    logging.info(f"Number of GPUs: {ngpus}")
