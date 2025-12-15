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
import torch



os.environ['TORCH_CUDA_ARCH_LIST'] = '8.0' # 为了加速torch编译指定的，这个版本仅限于A100，https://en.wikipedia.org/wiki/CUDA
os.environ['SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN']='1'

def shutdown(llm):
    from vllm.distributed.parallel_state import (
        destroy_model_parallel,
        destroy_distributed_environment,
    )

    import contextlib
    import gc
    import ray
    import torch
    destroy_model_parallel()
    destroy_distributed_environment()
    del llm.llm_engine
    del llm
    with contextlib.suppress(AssertionError):
        torch.distributed.destroy_process_group()
    gc.collect()
    torch.cuda.empty_cache()
    ray.shutdown()

def generate(llm,dataset,sampling_params,tokenizer):
    if args.inference_backend == 'sglang':
        outputs = llm.generate(input_ids=dataset['input_ids'], sampling_params=sampling_params)
    elif args.inference_backend == 'vllm':
        # 这个写法是因为0.10版本开始prompt_token_id已经被废弃了。
        input_text = tokenizer.batch_decode(dataset['input_ids'])
        outputs = llm.generate(input_text, sampling_params=sampling_params)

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
        llm = LLM(model=model_path,tensor_parallel_size=device_count(),enable_prefix_caching=True,task='generate',max_model_len=32768,dtype='bfloat16',max_num_seqs=64)

    return llm

def extract_from_outputs(tokenizer):
    if args.inference_backend == 'sglang':
        output_text=[item['text'] for item in outputs]
        completion_tokens=[item['meta_info']['completion_tokens'] for item in outputs]
    elif args.inference_backend == 'vllm':
        output_text=[item.outputs[0].text.strip() for item in outputs]
        completion_tokens= tokenizer(output_text,return_length=True).length

    return output_text,completion_tokens

if __name__ == "__main__":
    args = parse_args()
    query_model_name = args.query_model_name
    output_dir = args.output_dir
    max_turn = int(args.turn)   # <-- turn 代表最大轮数
    start = int(args.start)
    end = int(args.end)

    print(args)

    # ===== 检测当前已经生成到哪一轮 =====
    exp_dir = os.path.join(output_dir, f'{args.query_model_name}-{args.response_model_name}')
    if os.path.exists(exp_dir):
        existing_turns = []
        for d in os.listdir(exp_dir):
            if not d.isdigit():
                continue
            turn_dir = os.path.join(exp_dir, d, f"{start}-{end}")
            if os.path.exists(os.path.join(turn_dir, "dataset_info.json")):
                existing_turns.append(int(d))
        current_turn = max(existing_turns) if existing_turns else 0
    else:
        os.makedirs(exp_dir, exist_ok=True)
        current_turn = 0

    if current_turn >= max_turn:
        logger.info(f"已经生成到第 {current_turn} 轮，目标 {max_turn} 轮，无需继续。")
        exit(0)

    logger.info(f"检测到目前生成到第 {current_turn} 轮，将继续生成 {current_turn + 1} ~ {max_turn} 轮")

    # ===== 初始化后端 =====
    if args.inference_backend == 'sglang':
        import sglang as sgl
        sampling_params = {"temperature": 0.8, "top_p": 0.95, "max_new_tokens": 8192}
    elif args.inference_backend == 'vllm':
        from vllm import LLM, SamplingParams
        sampling_params = SamplingParams(
            temperature=0.8,
            top_p=0.95,
            max_tokens=8192,
            stop_token_ids=[255022],
        )
    else:
        logger.error(f"请设置正确的 inference_backend，当前为 {args.inference_backend}")
        assert False

    # ===== 初始化 tokenizer 与模型 =====
    query_tokenizer = AutoTokenizer.from_pretrained(args.query_model_path)
    llm = initialize(args.query_model_name, args.query_model_path)

    # ===== 安全 add_column 封装 =====
    def safe_add_column(dataset, name, data):
        if name in dataset.column_names:
            dataset = dataset.remove_columns([name])
        return dataset.add_column(name=name, column=data)

    # ===== 主循环，从下一个 turn 继续 =====
    for turn in range(current_turn + 1, max_turn + 1):
        logger.info(f"\n========== 开始生成第 {turn} 轮 ==========")
        output_path = os.path.join(output_dir, f'{args.query_model_name}-{args.response_model_name}', str(turn), f'{start}-{end}')
        cache_dir = os.path.join(args.cache_dir, args.query_model_name, str(turn), f'{start}-{end}')
        os.makedirs(cache_dir, exist_ok=True)
        os.makedirs(output_path, exist_ok=True)

        # 如果该轮已存在，直接跳过
        if os.path.exists(os.path.join(output_path, "dataset_info.json")):
            logger.info(f"第 {turn} 轮已存在，跳过")
            continue

        # ====== 加载或构造数据 ======
        try:
            dataset = datasets.load_from_disk(cache_dir)
            logger.info(f"复用缓存 {cache_dir}")
        except Exception:
            if turn == 1:
                dataset = datasets.load_from_disk(args.dataset_path).select(range(start, end))
            else:
                last_turn_dataset = os.path.join(
                    output_dir,
                    f'{args.query_model_name}-{args.response_model_name}',
                    f'{turn - 1}',
                    f'{start}-{end}',
                )
                dataset = datasets.load_from_disk(last_turn_dataset)

            # 生成 query
            dataset = dataset.map(partial(make_query, tokenizer=query_tokenizer), num_proc=1, load_from_cache_file=False)
            outputs = generate(llm, dataset, sampling_params, query_tokenizer)
            output_text, completion_tokens = extract_from_outputs(query_tokenizer)

            dataset = safe_add_column(dataset, 'completion_tokens', completion_tokens)
            dataset = safe_add_column(dataset, 'raw_question', output_text)
            dataset = dataset.map(split_query, load_from_cache_file=False, remove_columns=['selected_did','input_ids','raw_question'])
            dataset = dataset.filter(lambda x: x['ground_truth_document_idx'] != -1, num_proc=64)
            dataset.save_to_disk(cache_dir)

        # ====== response 阶段 ======
        if args.query_model_name != args.response_model_name:
            shutdown(llm)
            llm = initialize(args.response_model_name, args.response_model_path)

        try:
            dataset = datasets.load_from_disk(output_path)
            logger.info(f"第 {turn} 轮已完全生成过，跳过")
            continue
        except Exception:
            pass

        response_tokenizer = AutoTokenizer.from_pretrained(args.response_model_path)
        dataset = dataset.map(partial(make_response, tokenizer=response_tokenizer), num_proc=1)
        outputs = generate(llm, dataset, sampling_params, response_tokenizer)
        output_text, completion_tokens = extract_from_outputs(response_tokenizer)

        dataset = dataset.map(partial(merge_by_add, key='completion_tokens', data=completion_tokens), with_indices=True)

        formatted = [
            {
                'role': 'assistant',
                'content': t.split('\n</think>\n\n')[-1] if '\n</think>\n\n' in t else t
            }
            for t in output_text
        ]
        dataset = dataset.map(partial(merge_by_append, key='messages', data=formatted),
                              with_indices=True, remove_columns=['input_ids', 'query'])

        dataset.save_to_disk(output_path)
        logger.info(f"✅ 第 {turn} 轮生成完成并保存至 {output_path}")
        torch.cuda.empty_cache()

    logger.info("🎉 所有轮次生成完成！")

