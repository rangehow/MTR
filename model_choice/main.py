from functools import partial

from transformers import AutoTokenizer
import numpy as np
import json
import datasets
import re
import os
from torch.cuda import device_count
from arg_parser import parse_args
from tqdm import tqdm
from map_func import *
from loguru import logger
from answerable import judge_answerable,find_document,judge_atomic,judge_explicit_reference,judge_response_faithful,judge_response_quality
import shutil
import tempfile
import time

os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0'
os.environ['SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN']='1'

def initialize(model_name,model_path):
    if model_name in {'GLM-4-32B-0414','Gemma-3-27b-it'}:
        tp_size=2
    else:
        tp_size=4

    dp_size=device_count()//tp_size
    if args.inference_backend == 'sglang':
        llm = sgl.Engine(model_path=model_path,tp_size=tp_size,dp_size=dp_size,context_length=32768,show_time_cost=True,log_requests=True,enable_metrics=True,decode_log_interval=1)
    elif args.inference_backend == 'vllm':
        llm = LLM(model=model_path,tensor_parallel_size=device_count(),enable_prefix_caching=True,task='generate',max_model_len=32768,dtype='bfloat16')

    return llm

if __name__=="__main__":
    args=parse_args()
    tested_model_name = args.tested_model_name
    output_dir_base = args.output_dir
    turn = args.turn
    start=args.start
    end=args.end

    logger.debug(args)

    if args.inference_backend == 'sglang':
        import sglang as sgl
    elif args.inference_backend == 'vllm':
        from vllm import LLM, SamplingParams
    else:
        logger.error(f"please set correcnt backend in ['sglang','vllm'], now {args.inference_backend}")
        assert False

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)

    if args.inference_backend == 'sglang':
        assert False,"暂未支持，请不要使用这个后端，如果确实需要，请自行补完sglang结构化输出的内容"
        sampling_params = {"temperature": 0,'max_new_tokens':1024}
    elif args.inference_backend == 'vllm':
        logger.info("Run vllm backend")
        logger.warning("注意！这里用了一个极其tricky的方法,command-a这款模型会输出<|END_RESPONSE|><EOS>,从而最后的text都会包含这个，所以这里强制设置了他，但是这可能对其他词表大小达到250k级别的模型解码造成影响（概率应该比较小）")
        sampling_params = SamplingParams(temperature=0,max_tokens=1024,stop_token_ids=[255022])

    # --- 主要修改开始 (采用统一数据源逻辑) ---

    tasks_config = {
        'judge_answerable': ('answerable_score', judge_answerable),
        'find_document': ('tag_score', find_document),
        'judge_response_faithful': ('faithful_score', judge_response_faithful),
        'judge_respnse_quality': ('quality_score', judge_response_quality),
    }

    # 统一的输出目录
    output_dir = os.path.join(output_dir_base, f'{args.judge_model_name}-{args.tested_model_name}')
    
    # 统一的输入源路径 (所有任务都基于这个原始数据)
    source_data_path = os.path.join(args.input_dir, f'{tested_model_name}-{tested_model_name}', turn, f'{start}-{end}')

    # 1. 统一加载数据集：优先从输出目录加载，否则从源路径加载
    try:
        main_dataset = datasets.load_from_disk(output_dir)
        logger.info(f"Successfully loaded existing dataset from: {output_dir}")
    except Exception:
        logger.info(f"No existing dataset found at {output_dir}. Loading from source: {source_data_path}")
        if not os.path.exists(source_data_path):
            logger.error(f"Source data path does not exist: {source_data_path}. Aborting.")
            exit(1)
        main_dataset = datasets.load_from_disk(source_data_path)

    llm = None  # 延迟加载LLM
    scores_were_calculated = False # 跟踪是否有任何分数被计算

    # 2. 循环检查并计算所有缺失的分数
    for function_name, (score_col_name, scoring_func) in tasks_config.items():
        score_exists = score_col_name in main_dataset.column_names
        reason_exists = f'{score_col_name}_reason' in main_dataset.column_names

        # 同样保留对 tag_score 的强制重新计算逻辑
        if not score_exists or not reason_exists or score_col_name == 'tag_score':
            scores_were_calculated = True
            logger.info(f"Missing '{score_col_name}' or its reason. Calculation needed.")

            # 仅在需要时初始化LLM
            if llm is None:
                logger.info("Initializing LLM for scoring...")
                llm = initialize(args.judge_model_name, args.model_path)
            
            logger.info(f"Calling function '{function_name}' to calculate '{score_col_name}'...")
            
            # **核心修改**: 评分函数直接操作 main_dataset
            # 注意：你需要确保你的评分函数 `scoring_func` 现在接收 `main_dataset` 并返回修改后的 `main_dataset`
            # 示例: def judge_answerable(dataset, llm, ...): 
            #           scores = ... # calculate scores from dataset
            #           return dataset.add_column('answerable_score', scores)
            # 你的旧函数签名是 scoring_func(dataset, llm, ..., record_dataset, ...)，现在应该简化
            # 为了兼容你可能未展示的函数代码，我们假设函数签名变为 scoring_func(dataset_to_process, llm, ..., score_col_name)
            # 并返回一个带新列的数据集
            main_dataset = scoring_func(main_dataset, llm, sampling_params, tokenizer, args, score_col_name)

            logger.info(f"Finished calculating '{score_col_name}'.")
        else:
            logger.debug(f"Score column '{score_col_name}' already exists. Skipping.")

    # 3. 如果有任何更新，则执行最终的原子保存
    if scores_were_calculated:
        logger.info(f"Scores have been updated. Saving the final dataset to {output_dir}")
        # 这里使用你原来的原子保存逻辑，非常棒
        os.makedirs(output_dir, exist_ok=True)
        temp_dir = tempfile.mkdtemp(dir=os.path.dirname(output_dir) or '.')
        try:
            main_dataset.save_to_disk(temp_dir)
            if os.path.exists(output_dir):
                shutil.rmtree(output_dir)
            shutil.move(temp_dir, output_dir)
            logger.info(f"Dataset successfully saved to {output_dir}")
        except Exception as e:
            logger.error(f"Failed to save dataset: {e}")
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir) # 清理临时文件
        # finally中的清理逻辑可以根据你的需要保留
    else:
        logger.info("All scores already exist. No updates were made.")