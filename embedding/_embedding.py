import asyncio
import os
from infinity_emb import AsyncEngineArray, EngineArgs, AsyncEmbeddingEngine
import torch
from torch.cuda import device_count
import numpy as np




def split_sentences(sentences, engine_count):
    # Split sentences into `engine_count` chunks
    avg_len = len(sentences) // engine_count
    chunks = [sentences[i * avg_len: (i + 1) * avg_len] for i in range(engine_count)]
    # If there are leftovers, add them to the last chunk
    if len(sentences) % engine_count != 0:
        chunks[-1].extend(sentences[engine_count * avg_len:])
    return chunks


async def embed_text(engine: AsyncEmbeddingEngine, sentences_chunk: list): 
    async with engine:
        embeddings, _ = await engine.embed(sentences=sentences_chunk)
    return embeddings

async def run_parallel_embeddings(array,sentences,engine_count):
    # Split the sentences into chunks for each engine
    sentence_chunks = split_sentences(sentences, engine_count)

    tasks = []
    # Create a task for each engine, passing the respective chunk of sentences
    for i in range(engine_count):

        tasks.append(embed_text(array[i], sentence_chunks[i]))
        
    # Wait for all embeddings to complete
    results = await asyncio.gather(*tasks)

    combined_embeddings = np.concatenate([result for result in results], axis=0)
    
    return combined_embeddings



def get_embedding(model_name, dataset, model_name_or_path, embedding_output_dir):
    """
    获取或加载指定模型的文本嵌入。

    如果嵌入文件已存在，则直接加载。否则，计算嵌入并保存。

    Args:
        model_name (str): 用于标识模型的名称，也将用于生成文件名。
        dataset (dict): 包含 'text' 键的数据集，其值为文本列表或数组。
        model_name_or_path (str): 模型的名称或路径，传递给嵌入引擎。
        embedding_output_dir (str): 保存嵌入文件的目录。

    Returns:
        numpy.ndarray: 计算或加载得到的嵌入向量数组。
    """

    # 1. 确定输出文件的完整路径
    # 先创建目录，确保路径检查时目录存在 (如果目录不存在，os.path.exists 会返回 False)
    # 或者，可以把 makedirs 放在保存前，这里只构造路径字符串
    os.makedirs(embedding_output_dir, exist_ok=True) # 确保目录存在以便检查文件
    output_file = os.path.join(embedding_output_dir, f"{model_name}.npy")

    # 2. 检查文件是否存在
    if os.path.exists(output_file):
        print(f"发现已存在的嵌入文件: {output_file}")
        print("正在加载嵌入...")
        try:
            results = np.load(output_file, allow_pickle=True) # 添加 allow_pickle=True 以防万一保存时用了它
            print("嵌入加载成功。")
            return results
        except Exception as e:
            print(f"加载文件 {output_file} 时出错: {e}")
            print("将重新计算嵌入。")
            # 如果加载失败，则继续执行后续计算逻辑

    # 3. 如果文件不存在或加载失败，则计算嵌入
    print(f"未找到或无法加载嵌入文件: {output_file}")
    print("开始计算嵌入...")

    engine_count = device_count() # 假设 device_count() 函数可用

    print('嵌入模型名:', model_name)

    # 载入数据集 (假设 dataset['text'] 是需要嵌入的文本列表)
    texts_to_embed = dataset['text']
    if not texts_to_embed:
        print("警告：输入数据集的 'text' 字段为空。")
        # 可以选择返回空数组或引发错误
        return np.array([])

    # Set up multiple engines (one for each GPU)
    array = AsyncEngineArray.from_args([
        EngineArgs(
            batch_size= 32 if 'qwen' in model_name else 256,
            model_name_or_path=model_name_or_path,
            engine="torch",
            embedding_dtype="float32", # 通常嵌入是 float32
            dtype="auto", # 模型加载时的数据类型
            device='cuda',
            device_id=f'{i}',
            served_model_name=f'model_{i}'
        ) for i in range(engine_count)
    ])

    
    # 运行并行嵌入计算
    print("正在运行嵌入计算...")
    results = asyncio.run(run_parallel_embeddings(array, texts_to_embed, engine_count))
    print("嵌入计算完成。")

    print(f"嵌入结果预览 (形状): {results.shape if isinstance(results, np.ndarray) else '非Numpy数组'}") # 可以取消注释查看形状
    torch.cuda.empty_cache() 
    # 4. 保存新计算的嵌入
    print(f"正在保存嵌入到: {output_file}")
    try:
        # 确保目录存在 (如果之前没有创建)
        os.makedirs(embedding_output_dir, exist_ok=True)
        np.save(output_file, results)
        print("嵌入保存成功。")
    except Exception as e:
        print(f"保存文件 {output_file} 时出错: {e}")
        # 即使保存失败，也返回计算结果
        
    return results



