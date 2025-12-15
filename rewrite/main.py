from functools import partial

from transformers import AutoTokenizer
import numpy as np
import json
import datasets
import re
import os
from torch.cuda import device_count

from tqdm import tqdm
from map_func import *
from loguru import logger
import torch
import argparse


os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0' # 为了加速sglang编译指定的，这个版本仅限于A100，https://en.wikipedia.org/wiki/CUDA
os.environ['SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN']='1'


def generate(llm,dataset,sampling_params):
    if args.inference_backend == 'sglang':
        outputs = llm.generate(input_ids=dataset['input_ids'], sampling_params=sampling_params)
    elif args.inference_backend == 'vllm':
        # 看函数定义似乎是说未来prompt_token_ids会deprecated，后面版本的用户需要自行注意这一点了
        outputs = llm.generate(prompt_token_ids=dataset['input_ids'], sampling_params=sampling_params)

    logger.info("generation process done")
    return outputs

def initialize(model_name,model_path):
    if model_name in {'GLM-4-32B-0414','Gemma-3-27b-it'}:
        tp_size=2
    else:
        tp_size=4

    dp_size=device_count()//tp_size
    if args.inference_backend == 'sglang':
        llm = sgl.Engine(model_path=model_path,tp_size=tp_size,dp_size=dp_size,context_length=32768,show_time_cost=True,log_requests=True,enable_metrics=True,decode_log_interval=1)
    elif args.inference_backend == 'vllm':
        # TODO: VLLM now supports dp in a very bad status,we have to mannually fix this
        llm = LLM(model=model_path,tensor_parallel_size=device_count(),enable_prefix_caching=True,task='generate',max_model_len=32768,dtype='bfloat16')

    return llm

def extract_from_outputs(tokenizer):
    if args.inference_backend == 'sglang':
        output_text=[item['text'] for item in outputs]
        completion_tokens=[item['meta_info']['completion_tokens'] for item in outputs]
    elif args.inference_backend == 'vllm':
        # 看函数定义似乎是说未来prompt_token_ids会deprecated，后面版本的用户需要自行注意这一点了
        output_text=[item.outputs[0].text for item in outputs]
        completion_tokens= tokenizer(output_text,return_length=True).length

    return output_text,completion_tokens


import argparse

def parse_args():
    parser=argparse.ArgumentParser()
    parser.add_argument('--rewrite_model_name')
    parser.add_argument('--rewrite_model_path')

    parser.add_argument('--inference_backend')
    parser.add_argument('--output_dir')
    parser.add_argument('--dataset_path')

    return parser.parse_args()

if __name__=="__main__":
    args=parse_args()


    os.makedirs(args.output_dir, exist_ok=True)
    print(args)

    if args.inference_backend == 'sglang':
        import sglang as sgl
    elif args.inference_backend == 'vllm':
        from vllm import LLM, SamplingParams
    else:
        logger.error(f"please set correcnt backend in ['sglang','vllm'], now {args.inference_backend}")
        assert False
    
    tokenizer = AutoTokenizer.from_pretrained(args.rewrite_model_path)
    dataset_list=[]

    if args.inference_backend == 'sglang':
        logger.info("Run sglang backend")
        sampling_params = {"temperature": 0.8,"top_p": 0.95,'max_new_tokens':8192}
    elif args.inference_backend == 'vllm':
        logger.info("Run vllm backend")
        # BUG 
        logger.warning("注意！这里用了一个极其tricky的方法,command-a这款模型会输出<|END_RESPONSE|><EOS>,从而最后的text都会包含这个，所以这里强制设置了他，但是这可能对其他词表大小达到250k级别的模型解码造成影响（概率应该比较小）")
        sampling_params = SamplingParams(temperature=0.8,top_p=0.95,max_tokens=8192,stop_token_ids=[255022])
    


    try:
        dataset = datasets.load_from_disk(os.path.join(args.output_dir,args.rewrite_model_name))
        logger.info(f"rewrite过了，不必重新rewrite")
    except Exception as e:
        logger.warning(e)
        
        dataset = datasets.load_from_disk(args.dataset_path)
        # we gradually reformate the 8 turn
        llm = initialize(args.rewrite_model_name,args.rewrite_model_path)
        for i in range(8):
            if i==0 or i==4:
                continue

            specific_turn_dataset = dataset.select(range(i,len(dataset),8))
            specific_turn_dataset = specific_turn_dataset.map(partial(make_rewrite,tokenizer=tokenizer),num_proc=8,load_from_cache_file=False)


            logger.info(tokenizer.decode(specific_turn_dataset[0]['input_ids']))
        
            outputs=generate(llm,specific_turn_dataset,sampling_params)
        

            # outputs = [{'text':"[1] ?",'meta_info':{"completion_tokens":2}},{'text':"[1] ?",'meta_info':{"completion_tokens":2}}]
        
            output_text,completion_tokens=extract_from_outputs(tokenizer)

            # output_text =[f"fuck{i}" for i in range(len(specific_turn_dataset))]
            # print(len(output_text))
            dataset = dataset.map(partial(replace_query_for_specific_turn,data=output_text,turn=i),with_indices=True,desc="替换messages",batched=False,num_proc=1)
            

        dataset.save_to_disk(os.path.join(args.output_dir,args.rewrite_model_name))
        
        
