"""
由于查询数据集体量比较小，我们没有在这里使用数据并行，仅仅采用了流水线并行。
"""
import asyncio
import os
import torch
from torch.cuda import device_count
import numpy as np
import datasets
from loguru import logger
from transformers import AutoTokenizer,AutoModel
from torch.utils.data import DataLoader



def get_embedding(query_encoder,tokenizer,dataset):

    text = dataset['text']

    dataloader = DataLoader(text,batch_size=1024)
    query_embs=[]
    with torch.inference_mode():
        for batch in dataloader:


            query_ids = tokenizer(batch, max_length=query_encoder.config.max_position_embeddings, truncation=True,return_tensors="pt",padding=True)
            q_emb = query_encoder(input_ids=query_ids.input_ids, attention_mask=query_ids.attention_mask)
            q_emb = q_emb.last_hidden_state[:, 0, :]
            query_embs.append(q_emb)
            

    query_embs = torch.cat(query_embs, dim=0).cpu().numpy()   # (num_query, hidden_dim)
    
    
        
    return query_embs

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
        query_encoder = AutoModel.from_pretrained(model_path,trust_remote_code=True,device_map='auto')
        query_encoder.eval()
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
                elif 'mtr' in dataset_name.lower() :
                    dataset = dataset.map(formate_mtr)
                else:
                    dataset = dataset.map(formate)

                print(dataset[4]['text'])
 
                embeddings = get_embedding(query_encoder,tokenizer,dataset)

                
                # 4. 保存新计算的嵌入
                logger.info(f"正在保存嵌入到: {output_file}")
  
                np.save(output_file, embeddings)


        del query_encoder
        torch.cuda.empty_cache()