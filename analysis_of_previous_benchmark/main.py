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
import shutil  # 导入 shutil 模块来删除目录
import shutil
import tempfile
import time # 可选，用于生成更独特的临时目录名的一部分


import os
os.environ['VLLM_ALLOW_LONG_MAX_MODEL_LEN'] = '1'

def initialize(model_name,model_path):
    if model_name in {'GLM-4-32B-0414','Gemma-3-27b-it'}:
        tp_size=2
    else:
        tp_size=4

    dp_size=device_count()//tp_size
    if args.inference_backend == 'sglang':
        llm = sgl.Engine(model_path=model_path,tp_size=tp_size,dp_size=dp_size,context_length=50000,show_time_cost=True,log_requests=True,enable_metrics=True,decode_log_interval=1)
    elif args.inference_backend == 'vllm':
        # TODO: VLLM now supports dp in a very bad status,we have to mannually fix this
        llm = LLM(model=model_path,tensor_parallel_size=device_count(),enable_prefix_caching=True,task='generate',max_model_len=60000,dtype='bfloat16')

    return llm


if __name__=='__main__':

    args = parse_args()

    avaliable_dataset = ['qrecc'] # 'doc2dial','inscit',,'quac','topiocqa','coral'
    # avaliable_dataset = ['new_coral']
    if args.inference_backend == 'sglang':
        import sglang as sgl
    elif args.inference_backend == 'vllm':
        from vllm import LLM, SamplingParams
    else:
        logger.error(f"please set correcnt backend in ['sglang','vllm'], now {args.inference_backend}")
        assert False

    if args.inference_backend == 'sglang':
        assert False,"暂未支持，请不要使用这个后端，如果确实需要，请自行补完sglang结构化输出的内容"
        logger.info("Run sglang backend")
        sampling_params = {"temperature": 0,'max_new_tokens':1024}
    elif args.inference_backend == 'vllm':
        # logger.info("Run vllm backend")
        # BUG 
        logger.warning("注意！这里用了一个极其tricky的方法,command-a这款模型会输出<|END_RESPONSE|><EOS>,从而最后的text都会包含这个，所以这里强制设置了他，但是这可能对其他词表大小达到250k级别的模型解码造成影响（概率应该比较小）")

        # from vllm.sampling_params import GuidedDecodingParams
        # from pydantic import BaseModel, Field
        # from enum import Enum
        # class JustificationRatingOutput(BaseModel):
        #     Justification: str = Field(description="The explanation or reasoning.")
        #     # You can make Rating more specific, e.g., int, float, or an Enum
        #     Rating: str = Field(description="The overall rating (1-5).")
        #     # If using the Enum:
        #     # Rating: RatingValue = Field(description="The overall rating.")

        # # Get the JSON schema from the model
        # json_schema_justification = JustificationRatingOutput.model_json_schema()

        # # Create guided decoding parameters using the JSON schema
        # guided_decoding_params_json_justification = GuidedDecodingParams(json=json_schema_justification)

        # sampling_params = SamplingParams(temperature=0,max_tokens=1024,stop_token_ids=[255022],guided_decoding=guided_decoding_params_json_justification)

        sampling_params = SamplingParams(temperature=0,max_tokens=1024,stop_token_ids=[255022])

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    
    


    for dataset_name in avaliable_dataset:
        output_dir = os.path.join(args.output_dir,f'{args.judge_model_name}_{dataset_name}')
        if dataset_name =='coral' or dataset_name=='new_coral':
            dataset = datasets.load_from_disk(args.coral_dir)
        else:
            dataset = datasets.load_dataset(args.chatrag_bench_dir,dataset_name)
            logger.info(dataset_name)

            if 'test' in dataset:
                dataset = dataset['test']
            else:
                dataset = dataset['dev']

            dataset = dataset.map(mock_chatrag,load_from_cache_file=False)

        # partial detect( only 1st turns )
        # idx=[]
        # for i in range(len(dataset)):
        #     if len(dataset[i]['messages'])==2:
        #         idx.append(i)
        # dataset = dataset.select(idx)
        

        if args.target == 'query':
            scoring_config = {
                'find_document':('tag_score',find_document),
                'judge_answerable': ('answerable_score', judge_answerable),
                
                # 'judge_atomic':('atomic_score',judge_atomic),
                # 'judge_explicit_reference':('reference_score',judge_explicit_reference),
            }
        elif args.target == 'response':

            scoring_config = {
                'judge_response_faithful':('faithful_score',judge_response_faithful),
                'judge_respnse_quality':('quality_score',judge_response_quality),
            }

        try:
            record_dataset = datasets.load_from_disk(output_dir)
        except Exception as e:
            record_dataset = dataset

        missing_scores_found = False
        for function_name, (score_col_name, scoring_func) in scoring_config.items():
            if score_col_name not in record_dataset.column_names:
                missing_scores_found = True
                logger.info(f"Score column '{score_col_name}' not found. Calculation needed.")
            
            if f'{score_col_name}_reason' not in record_dataset.column_names:

                try:
                    if llm is None:
                        logger.info("Initializing LLM for scoring...")
                        llm = initialize(args.judge_model_name,args.model_path)
                except:
                    llm = initialize(args.judge_model_name,args.model_path)
            else:
                logger.debug(f"Score column '{score_col_name}' already exists. Skipping llm initialization.")
            logger.info(f"Calling function '{function_name}' (mapped to {scoring_func.__name__}) to calculate '{score_col_name}'...")
            
            # dirty code just for debug usage
            try:
                print(llm)
                record_dataset = scoring_func(dataset, llm, sampling_params, tokenizer, args, record_dataset, score_col_name)
            except:
                record_dataset = scoring_func(dataset, None, sampling_params, tokenizer, args, record_dataset, score_col_name)
            logger.info(f"Finished calculating '{score_col_name}'.")



        if missing_scores_found:
            os.makedirs(output_dir,exist_ok=True)
            print(f"检测到缺失分数，准备更新数据集于: {output_dir}")

            temp_dir = None  # 初始化临时目录变量
            move_successful = False # 标记移动是否成功，用于决定是否清理临时目录

            try:
                
                parent_dir = os.path.dirname(output_dir) or '.' # 获取父目录，如果output_dir是顶级则为'.'
                temp_dir_name = os.path.basename(output_dir) + f"_temp_{int(time.time())}"
                temp_dir = os.path.join(parent_dir, temp_dir_name)

                # 确保临时目录不存在，以防万一 (mkdtemp 通常会保证唯一，但自定义名字需要检查)
                if os.path.exists(temp_dir):
                    shutil.rmtree(temp_dir) # 如果确定是上次失败留下的，可以删除

                # os.makedirs(temp_dir) # 如果使用自定义名字，需要创建目录
                # 改用 tempfile.mkdtemp 更佳，它原子地创建目录
                temp_dir = tempfile.mkdtemp(suffix="_dataset_update", prefix=os.path.basename(output_dir) + "_", dir=parent_dir)

                # 2. 将新数据集保存到临时目录
                try:
   
                    record_dataset.save_to_disk(temp_dir)

                except Exception as e:
                    print(f"错误：保存数据集到临时目录 '{temp_dir}' 时发生错误: {e}")
                    # 如果保存失败，应该抛出异常，终止整个过程，并在 finally 中清理临时目录
                    raise RuntimeError(f"保存到临时目录失败: {e}") from e

                # 3. (原子操作的关键部分开始) 检查并删除旧的数据集目录
                if os.path.exists(output_dir):
                    # 确保目标路径确实是一个目录 (防止误删文件)
                    if os.path.isdir(output_dir):
                        
                        try:
                            shutil.rmtree(output_dir)
                        except OSError as e:
                            print(f"错误：无法删除旧目录 '{output_dir}'. 原因: {e}")
                            # 如果删除失败，这是关键错误，新数据无法移入，需要终止
                            raise RuntimeError(f"删除旧目录失败: {e}") from e
                    else:
                        # 如果 output_dir 存在但不是目录，这也是一个问题
                        raise RuntimeError(f"错误：目标路径 '{output_dir}' 已存在但不是一个目录。")

                # 4. 将临时目录移动 (重命名) 到最终位置
                # shutil.move 在同一文件系统下通常是原子操作 (快速重命名)
                try:
                   
                    shutil.move(temp_dir, output_dir)
                    move_successful = True # 标记移动成功
                except Exception as e:
                    print(f"错误：无法将临时目录 '{temp_dir}' 移动到 '{output_dir}'. 原因: {e}")
                    print(f"重要提示：新数据集可能仍保留在临时目录 '{temp_dir}' 中。")
                    # 如果移动失败，也需要终止
                    raise RuntimeError(f"移动临时目录失败: {e}") from e

            except Exception as e:
                # 捕获在保存、删除或移动过程中抛出的任何异常
                print(f"数据集更新过程中发生严重错误，操作已中断: {e}")
                # 可以在这里添加更详细的错误报告或日志记录

            finally:
                # 5. 清理：如果临时目录仍然存在且移动未成功，则删除它
                # 检查 temp_dir 是否已创建 (非 None)，是否仍然存在，并且移动操作没有成功完成
                if temp_dir and os.path.exists(temp_dir) and not move_successful:
                    print(f"正在清理失败操作留下的临时目录: {temp_dir}")
                    try:
                        shutil.rmtree(temp_dir)
                        print(f"已成功清理临时目录: {temp_dir}")
                    except OSError as e:
                        # 清理失败也需要记录，因为可能占用磁盘空间
                        print(f"警告：清理临时目录 '{temp_dir}' 时出错: {e}")
                # elif move_successful:
                    # print("移动成功，临时目录已成为最终目录，无需清理。")


        else:
            print("未检测到缺失分数，跳过更新数据集。")
        


    