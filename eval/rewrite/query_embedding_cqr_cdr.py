import asyncio
import os
from infinity_emb import AsyncEngineArray, EngineArgs, AsyncEmbeddingEngine
import torch
from torch.cuda import device_count
import numpy as np
import datasets
from loguru import logger
from transformers import AutoTokenizer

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



def get_embedding(array, dataset):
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


    texts_to_embed = dataset['text']
    if not texts_to_embed:
        logger.error("输入数据集的 'text' 字段为空。")
 
        return np.array([])

    # 运行并行嵌入计算
    print("正在运行嵌入计算...")
    results = asyncio.run(run_parallel_embeddings(array, texts_to_embed, engine_count))
    print("嵌入计算完成。")

    print(f"嵌入结果预览 (形状): {results.shape if isinstance(results, np.ndarray) else '非Numpy数组'}") # 可以取消注释查看形状
    
    
        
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


import argparse

def parse_args():
    parser = argparse.ArgumentParser(description='Embedding Generation Script')

    parser.add_argument('--embedding_output_path', type=str, required=True)
    # --- 接收参数作为字符串 ---
    parser.add_argument('--embedding_model_path', type=str, required=True)
    parser.add_argument('--embedding_model_name', type=str, required=True)
    parser.add_argument('--dataset_path', type=str, required=True)
    parser.add_argument('--dataset_name', type=str, required=True)
    
    

    return parser.parse_args()


async def cleanup_resources():
    print("Stopping array asynchronously...")
    if hasattr(array, 'astop') and callable(array.astop):
        await array.astop()  # Now 'await' is inside an 'async def' function
    else:
        print("Warning: 'array' object does not have a callable 'astop' method.")
    logger.info("Array stopped.")


# ----------------------------------------------------------------------------------------------------------
# The implementation here is migrated from the Neurips24 ChatQA repository: 
# https://huggingface.co/nvidia/dragon-multiturn-query-encoder/blob/main/evaluation/dataset.py

def formate_with_topic(instance):
    
    messages=instance['messages']

    text =""


    for message in messages[-3:]:
        if message['role'] == 'user':
            text+= f"User: this is a question about {instance['topic']}. {message['content']}\n" 
        else:
            text+= f"Agent: {message['content']}\n" 

    return {'text':text.strip()}



def formate(instance):
    
    messages=instance['messages']
    text =""
    for message in messages[-5:]:
        if message['role'] == 'user':
            text+= f"User: {message['content']}\n" 
        else:
            text+= f"Agent: {message['content']}\n" 
    return {'text':text.strip()}
# ----------------------------------------------------------------------------------------------------------
def formate_mtr(instance):
    
    messages=instance['messages']
    text =""
    for message in messages[:-1]:
        if message['role'] == 'user':
            text+= f"User: {message['content']}\n" 
        else:
            text+= f"Agent: {message['content']}\n" 
    return {'text':text.strip()}


if __name__=='__main__':

    args = parse_args()
    

    embedding_model_path_list = args.embedding_model_path.split(',')
    embedding_model_name_list = args.embedding_model_name.split(',')
    dataset_path_list = args.dataset_path.split(',')
    dataset_name_list = args.dataset_name.split(',')

    
    for model_path,model_name in zip(embedding_model_path_list,embedding_model_name_list):

        engine_count = device_count() # 假设 device_count() 函数可用
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        array = AsyncEngineArray.from_args([
            EngineArgs(
                batch_size= 32 if 'qwen' in model_name.lower() else 256,
                model_name_or_path=model_path,
                engine="torch",
                embedding_dtype="float32", 
                dtype="auto", # 模型加载时的数据类型
                device='cuda',
                device_id=f'{i}',
                model_warmup=False,
                served_model_name=f'model_{i}'
            ) for i in range(engine_count)
        ])

        for dataset_path,dataset_name in zip(dataset_path_list,dataset_name_list):

            embedding_output_dir = os.path.join(args.embedding_output_path,dataset_name)
            os.makedirs(embedding_output_dir, exist_ok=True) # 确保目录存在以便检查文件
            output_file = os.path.join(embedding_output_dir, f"query_{model_name}.npy")
            dataset = parse_dataset(dataset_path)


            # if os.path.exists(output_file):
            #     logger.success(f"发现已存在的嵌入文件: {output_file}")
            if False:
                ...
            else:
                try:
                    try:
                        dataset = dataset['dev']
                    except:
                        dataset = dataset['test']
                except:
                    ...
                
                if dataset_name == 'topiocqa':
                    dataset = dataset.map(formate_with_topic)
                elif 'mtr' in dataset_name.lower():
                    dataset = dataset.map(formate_mtr)
                else:
                    dataset = dataset.map(formate)

                print(dataset[4]['text'])
 
                embeddings = get_embedding(array,dataset)

                
                # 4. 保存新计算的嵌入
                logger.info(f"正在保存嵌入到: {output_file}")
  
                np.save(output_file, embeddings)
 

        asyncio.run(cleanup_resources())
        torch.cuda.empty_cache()