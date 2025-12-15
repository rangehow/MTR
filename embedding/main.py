
import os

import numpy as np
from arg_parser import parse_args  # 导入我们写的参数解析器


from functools import partial
from utils import parse_dataset

from cluster import get_cluster_dataset

def main():
    # 解析参数
    args = parse_args()
    
    dataset = parse_dataset(args.processed_dataset_path)
    
    neighbor_output_file = os.path.join(args.index_output_dir, f"{args.model_name}_nearest_neighbors.npy")

    nearest_neighbor_indices = None # 初始化结果变量

    # --- 核心修改部分：在 main 函数中检查 FAISS 结果缓存 ---
    if os.path.exists(neighbor_output_file):
        print(f"发现已存在的近邻索引文件: {neighbor_output_file}")
        print("正在加载近邻索引...")
        try:
            # 直接加载缓存的近邻索引结果
            nearest_neighbor_indices = np.load(neighbor_output_file, allow_pickle=True)
            print("近邻索引加载成功。")
            # 如果加载成功，我们就不需要计算 embeddings 和运行 get_neighbors_from_faiss_index 的计算部分了

        except Exception as e:
            # 如果加载失败，则需要重新计算
            print(f"加载文件 {neighbor_output_file} 时出错: {e}")
            print("将重新计算近邻索引。")
            nearest_neighbor_indices = None # 加载失败，确保标志位为 None，触发后续计算


    if nearest_neighbor_indices is None:
        
        embeddings=None
        output_file = os.path.join(args.embedding_output_dir, f"{args.model_name}.npy")

        # 2. 检查文件是否存在
        if os.path.exists(output_file):
            print(f"发现已存在的嵌入文件: {output_file}")
            print("正在加载嵌入...")
            try:
                embeddings = np.load(output_file, allow_pickle=True) # 添加 allow_pickle=True 以防万一保存时用了它
                print(embeddings.shape)
                print(len(dataset))
                print("嵌入加载成功。")

            except Exception as e:
                print(f"加载文件 {output_file} 时出错: {e}")
                print("将重新计算嵌入。")
                embeddings = None

        else:
            from _vllm_embedding import get_embedding
            embeddings = get_embedding(args.model_name,dataset,args.embedding_model,args.embedding_output_dir)
        
        if embeddings is None:
            from _vllm_embedding import get_embedding
            embeddings = get_embedding(args.model_name,dataset,args.embedding_model,args.embedding_output_dir)


        from indexing import get_neighbors_from_faiss_index
        nearest_neighbor_indices = get_neighbors_from_faiss_index(args.topk,args.query_batch_size,args.index_output_dir,embeddings,args.model_name)

    cluster_dataset = get_cluster_dataset(cluster_dataset_output_dir=args.cluster_dataset_output_dir,neighbors=nearest_neighbor_indices,dataset=dataset,cluster_size=args.cluster_size)

    


if __name__ == '__main__':
    main()