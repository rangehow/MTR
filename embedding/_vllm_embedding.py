import os
import numpy as np
import torch
from vllm import LLM


def get_embedding(model_name, dataset, model_name_or_path, embedding_output_dir):
    """
    使用 vLLM 的 Embedding 模型计算或加载嵌入。

    Args:
        model_name (str): 模型标识名称（用于保存文件名）
        dataset (dict): 包含 'text' 键的字典，其值为待嵌入的文本列表
        model_name_or_path (str): Hugging Face 或本地模型路径
        embedding_output_dir (str): 嵌入结果保存目录

    Returns:
        numpy.ndarray: 文本嵌入数组
    """
    os.makedirs(embedding_output_dir, exist_ok=True)
    output_file = os.path.join(embedding_output_dir, f"{model_name}.npy")

    # 如果文件已存在则直接加载
    if os.path.exists(output_file):
        print(f"发现已有嵌入文件: {output_file}")
        try:
            embeddings = np.load(output_file, allow_pickle=True)
            print("已加载缓存嵌入。")
            return embeddings
        except Exception as e:
            print(f"加载失败，将重新计算: {e}")

    print(f"加载 vLLM 模型: {model_name_or_path}")
    model = LLM(model=model_name_or_path, task="embed")

    texts = dataset['text']
    if not texts:
        print("警告: 输入 dataset['text'] 为空。")
        return np.array([])

    print(f"共 {len(texts)} 条文本，开始计算嵌入...")
    outputs = model.embed(texts)
    embeddings = torch.tensor([o.outputs.embedding for o in outputs]).numpy()

    print(f"嵌入计算完成，形状: {embeddings.shape}")

    # 保存结果
    np.save(output_file, embeddings)
    print(f"已保存嵌入至: {output_file}")

    return embeddings
