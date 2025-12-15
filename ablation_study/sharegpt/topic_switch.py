import argparse
import json
import os
import time
from typing import List, Dict

import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# --- 全局常量和变量 ---
SYSTEM_PROMPT = """You are an expert conversation analyst. Your task is to determine if a user's latest message introduces a significant topic switch away from the preceding conversation.
Analyze the conversation history and the user's latest turn. You MUST respond in a strict JSON format.

Your JSON output must contain two keys:
{
  "reason": "string",          // A brief explanation for your decision.
  "is_topic_switch": boolean  // Set to true if it's a topic switch, otherwise false.
}

Guidelines for your decision:
- A generalization from a specific topic to a broader one (e.g., from 'how to grill a steak' to 'what are your cooking skills') can be considered a topic switch.
- A completely unrelated topic (e.g., switching from 'Python programming' to 'what's the weather like today') is a clear topic switch."""

# 聊天模板额外增加的token的近似值（例如 `[INST]`, `\n`, `<s>` 等）
# 这是一个保守的估计，可以根据具体模型微调
TEMPLATE_TOKEN_BUFFER_PER_MESSAGE = 10

# 全局变量，用于 dataset.map 的子进程访问
tokenizer = None
role_mapping = {'human': 'user', 'gpt': 'assistant'}
MODEL_MAX_LENGTH = 40960
SAFE_MAX_LENGTH = int(MODEL_MAX_LENGTH * 0.9)


def generate_prompts_for_conversation_batched(examples: Dict[str, List]) :
    """
    处理一个批次的对话数据，为其生成所有需要的prompts和元数据。

    此函数采用“从后往前”的截断策略，对于每个用户回合，都优先保留最新的历史记录。
    同时，它针对性能进行了优化，通过对单次对话内的所有消息进行批处理tokenization来避免重复计算。
    它还包含了对单条消息过长情况的检查，避免生成越界的prompt。

    Args:
        examples (Dict[str, List]):
            一个字典，通常来自 Hugging Face Datasets，包含 'id' 和 'conversations' 字段。
            'conversations' 可以是两种格式：
            1. List[Dict]: [{'from': 'human', 'value': '...'}, {'from': 'gpt', 'value': '...'}]
            2. Dict[str, List]: {'from': ['human', 'gpt'], 'value': ['...', '...']}

    Returns:
        Dict[str, List[List[Any]]]:
            一个字典，包含 'prompts' 和 'metadata' 两个键。
            'prompts': 一个列表的列表，外层列表对应批次中的每个对话，内层列表包含该对话生成的所有有效prompts。
            'metadata': 结构与 'prompts' 相同，存储每个prompt对应的元数据。
    """
    # 假设这些变量是全局可访问的或作为参数传入
    global tokenizer, role_mapping, SYSTEM_PROMPT, SAFE_MAX_LENGTH, TEMPLATE_TOKEN_BUFFER_PER_MESSAGE

    batch_prompts = []
    batch_metadata = []

    conv_ids = examples['id']
    all_conversations_in_batch = examples['conversations']

    for i in range(len(conv_ids)):
        conv_id = conv_ids[i]
        messages_raw = all_conversations_in_batch[i]

        prompts_for_one_conv = []
        metadata_for_one_conv = []

        # --- 数据格式标准化 ---
        if isinstance(messages_raw, dict) and 'from' in messages_raw and 'value' in messages_raw:
            roles = messages_raw.get('from', [])
            values = messages_raw.get('value', [])
            messages = [{"from": r, "value": v} for r, v in zip(roles, values)]
        elif isinstance(messages_raw, list):
            messages = messages_raw
        else:
            # 如果格式不正确，则跳过此对话
            batch_prompts.append([])
            batch_metadata.append([])
            continue

        # --- 核心优化点：对单个对话中的所有消息文本进行一次性批处理编码 ---
        all_texts = [SYSTEM_PROMPT] + [msg.get('value', '') for msg in messages]
        try:
            # 使用 add_special_tokens=False 来获取纯文本的 token 长度
            token_lengths = [len(enc) for enc in tokenizer(all_texts, add_special_tokens=False).input_ids]
        except Exception as e:
            print(f"Warning: Tokenization failed for conv_id {conv_id}. Skipping. Error: {e}")
            batch_prompts.append([])
            batch_metadata.append([])
            continue
            
        system_prompt_len = token_lengths[0]
        message_lengths = token_lengths[1:]
        # --- 核心优化点结束 ---

        # 遍历所有消息，为每个 "user" 回合生成一个 prompt
        for msg_idx in range(len(messages)):
            current_turn = messages[msg_idx]
            current_role_raw = current_turn.get('from')
            current_role = role_mapping.get(current_role_raw)

            # 只为 user 的发言生成 prompt
            if current_role != 'user':
                continue

            current_content = current_turn.get('value', '')
            if not current_content:
                continue
            
            # === 从后往前构建逻辑的核心 ===

            # 1. 计算“骨架”长度：System Prompt + 当前 User 消息 + 必要的模板token开销
            current_turn_len = message_lengths[msg_idx]
            current_total_len = system_prompt_len + current_turn_len + (TEMPLATE_TOKEN_BUFFER_PER_MESSAGE * 2)

            # --- 新增的修复逻辑 ---
            # 检查“骨架”本身是否已经超长。如果是，则直接跳过此条消息，不为其生成prompt。
            # 这是为了防止单条用户消息本身就导致越界。
            if current_total_len > SAFE_MAX_LENGTH:
                # 您可以取消下面这行注释来查看哪些消息被跳过了，方便调试
                # print(f"Warning: Skipping message {msg_idx} in conv_id {conv_id} because its base length ({current_total_len}) exceeds the safe limit ({SAFE_MAX_LENGTH}).")
                continue
            # --- 修复逻辑结束 ---

            # 2. 从当前消息的前一个开始，向前回溯历史消息，直到塞满上下文窗口
            history_indices_to_include = []
            for hist_idx in range(msg_idx - 1, -1, -1):
                history_msg_len = message_lengths[hist_idx]
                
                # 检查加上这条历史消息后是否会超长
                if current_total_len + history_msg_len + TEMPLATE_TOKEN_BUFFER_PER_MESSAGE > SAFE_MAX_LENGTH:
                    # 如果空间不够，则停止添加更早的历史
                    break
                
                # 如果空间足够，则累加长度，并将索引加入列表
                current_total_len += history_msg_len + TEMPLATE_TOKEN_BUFFER_PER_MESSAGE
                history_indices_to_include.append(hist_idx)

            # 3. 倒序添加的索引需要反转，以恢复时间顺序
            history_indices_to_include.reverse()

            # 4. 构建最终的 payload 并生成 prompt
            final_history = [
                {"role": role_mapping.get(messages[j]['from']), "content": messages[j]['value']}
                for j in history_indices_to_include
            ]
            
            current_turn_payload = [
                {"role": "system", "content": SYSTEM_PROMPT}
            ] + final_history + [
                {"role": "user", "content": current_content}
            ]

            final_prompt_str = tokenizer.apply_chat_template(
                current_turn_payload, tokenize=False, add_generation_prompt=True
            )
            
            prompts_for_one_conv.append(final_prompt_str)
            metadata_for_one_conv.append({
                "conv_id": conv_id, 
                "message_index": msg_idx, 
                "message_content": current_content
            })
        batch_prompts.append(prompts_for_one_conv)
        batch_metadata.append(metadata_for_one_conv)

    return {"prompts": batch_prompts, "metadata": batch_metadata}


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="Detect topic switches in conversations using vLLM.")
    parser.add_argument("--dataset_path", type=str, required=True, help="Path to the directory containing the ShareGPT JSON files.")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save the output JSONL file.")
    parser.add_argument("--model_name", type=str, required=True, help="Name of the model to use from Hugging Face Hub.")
    parser.add_argument("--max_conversations", type=int, default=None, help="Maximum number of conversations to process. Default is all.")
    parser.add_argument("--num_proc", type=int, default=None, help="Number of processes for dataset.map(). Defaults to available CPUs.")
    parser.add_argument("--map_batch_size", type=int, default=1000, help="Batch size for dataset.map() processing.")
    return parser.parse_args()

def load_sharegpt_dataset(path: str, max_samples: int = None):
    """加载ShareGPT数据集"""
    dataset = load_dataset(path, split='train')
    if max_samples:
        return dataset.select(range(min(max_samples, len(dataset))))
    return dataset

def process_and_save_results(outputs, metadata_list: List[Dict], output_file: str):
    """解析vLLM的输出并保存结果"""
    print(f"正在解析 {len(outputs)} 个结果并保存到 '{output_file}'...")
    switch_count = 0
    with open(output_file, 'w', encoding='utf-8') as f:
        for i, output in enumerate(tqdm(outputs, desc="Parsing Results")):
            metadata = metadata_list[i]
            generated_text = output.outputs[0].text.strip()
            if generated_text and not generated_text.startswith('{'): generated_text = '{' + generated_text
            if generated_text and not generated_text.endswith('}'): generated_text += '}'
            try:
                analysis_result = json.loads(generated_text)
                if analysis_result.get("is_topic_switch", False):
                    switch_count += 1
                    result_entry = {
                        "conv_id": metadata["conv_id"],
                        "message_index": metadata["message_index"],
                        "content": metadata["message_content"],
                        "is_topic_switch": True,
                        "reason": analysis_result.get("reason", "N/A")
                    }
                    f.write(json.dumps(result_entry, ensure_ascii=False) + '\n')
            except json.JSONDecodeError:
                print(f"\n警告: 无法解析JSON. 元数据: {metadata}, 模型输出: '{generated_text}'")
    print(f"处理完成。共检测到 {switch_count} 次话题切换。")
    return switch_count

def main():
    """主执行函数"""
    global tokenizer, MODEL_MAX_LENGTH, SAFE_MAX_LENGTH
    
    args = parse_arguments()
    start_time = time.time()
    
    if not torch.cuda.is_available():
        print("错误: CUDA is not available. vLLM 需要 GPU 环境。")
        exit(1)
    tensor_parallel_size = torch.cuda.device_count()
    print(f"检测到 {tensor_parallel_size} 个可用GPU，将设置 tensor_parallel_size={tensor_parallel_size}")

    print("正在加载分词器...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    SAFE_MAX_LENGTH = int(MODEL_MAX_LENGTH * 0.9)
    print(f"模型最大Token长度: {MODEL_MAX_LENGTH}, 安全截断阈值: {SAFE_MAX_LENGTH}")

    dataset = load_sharegpt_dataset(args.dataset_path, args.max_conversations)
    num_conversations = len(dataset)
    
    num_proc = args.num_proc if args.num_proc else os.cpu_count()
    print(f"开始使用 dataset.map 并行生成prompts (使用 {num_proc} 个进程, 批大小: {args.map_batch_size})...")
    
    # --- 核心改动：使用 batched=True 和新的批处理函数 ---
    processed_dataset = dataset.map(
        generate_prompts_for_conversation_batched,
        batched=True,
        batch_size=args.map_batch_size,
        num_proc=num_proc,
    
        desc="Generating prompts in batched mode"
    )
    
    print("正在从数据集中整理 prompts 和 metadata...")
    all_prompts = [prompt for example in tqdm(processed_dataset, desc="Flattening prompts") for prompt in example['prompts']]
    all_metadata = [meta for example in tqdm(processed_dataset, desc="Flattening metadata") for meta in example['metadata']]
    
    if not all_prompts:
        print("没有生成任何检测任务，脚本退出。请检查数据集格式或内容。")
        return
        
    print(f"总共为 {num_conversations} 个对话生成了 {len(all_prompts)} 个检测任务。")

    print("正在加载vLLM模型...")
    llm = LLM(
        model=args.model_name, 
        trust_remote_code=True, 
        tensor_parallel_size=tensor_parallel_size,
        max_model_len=MODEL_MAX_LENGTH,
        enable_prefix_caching=True
    )
    print("模型加载完成。")

    sampling_params = SamplingParams(temperature=0.0, max_tokens=150, stop=["}"])
    print("开始使用vLLM进行批量推理...")
    inference_start_time = time.time()
    outputs = llm.generate(all_prompts, sampling_params)
    print(f"推理完成，耗时: {time.time() - inference_start_time:.2f} 秒。")

    switch_count = process_and_save_results(outputs, all_metadata, args.output_file)
    
    total_time = time.time() - start_time
    print("\n--- 最终总结报告 ---")
    print(f"总耗时: {total_time:.2f} 秒")
    print(f"分析的对话总数: {num_conversations}")
    print(f"分析的用户发言总数: {len(all_prompts)}")
    print(f"检测到的话题切换总数: {switch_count}")
    if len(all_prompts) > 0:
        switch_rate = (switch_count / len(all_prompts)) * 100
        print(f"话题切换率 (按用户发言计): {switch_rate:.2f}%")
    
if __name__ == "__main__":
    main()