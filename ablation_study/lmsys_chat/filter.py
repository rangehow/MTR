import argparse
import torch
import os
from datasets import load_from_disk, load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from tqdm import tqdm

# 将分类任务的指令清晰地定义为 System Prompt
SYSTEM_PROMPT = """You are an expert data analyst. Your task is to classify a conversation as "knowledge-intensive" or "not knowledge-intensive".

A "knowledge-intensive" conversation is one where the user is genuinely seeking factual information or explanation about the world, such as history, science, technology, art, culture, etc. The focus is on acquiring established knowledge.

The following are NOT "knowledge-intensive":
- Coding or programming questions.
- Mathematical problem-solving.
- Creative writing, poetry, or storytelling.
- Simple greetings, chit-chat, or personal opinions without a factual basis.
- Instructions to summarize, translate, or rephrase text without seeking new knowledge."""

# User Prompt 的模板，将待分类的对话包裹其中
USER_PROMPT_WRAPPER = """Please classify the following conversation. Respond with only "Yes" or "No".

--- Conversation to Classify ---
{conversation_text}
--- End of Conversation ---"""

def format_conversation_to_string(conversation_list):
    """将对话列表格式化为简单的、人类可读的字符串。"""
    return "\n".join(f"{turn['role'].capitalize()}: {turn['content']}" for turn in conversation_list)

def main(args):
    # 自动检测并设置张量并行大小
    if not torch.cuda.is_available():
        raise EnvironmentError("未检测到 CUDA，此脚本需要 GPU 环境。")
    tensor_parallel_size = torch.cuda.device_count()
    print(f"检测到 {tensor_parallel_size} 个 GPU，将用于张量并行。")

    # --- 1. 加载数据集和 Tokenizer ---
    print(f"正在从 {args.dataset_path} 加载数据集...")
    if not os.path.exists(args.dataset_path):
        raise FileNotFoundError(f"数据集路径不存在: {args.dataset_path}")
    dataset = load_dataset(args.dataset_path)['train']
    
    print(f"正在加载 Tokenizer: {args.model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    print(f"数据集和 Tokenizer 加载完成。总样本数: {len(dataset)}")

    # --- 2. 规则筛选（多轮对话） ---
    print(f"正在筛选多轮对话 (消息数 > {args.multi_turn_threshold})...")
    multi_turn_data = dataset.filter(
        lambda x: len(x['conversation']) > args.multi_turn_threshold and len(x['conversation']) % 2 == 0,
        num_proc=os.cpu_count()
    )
    print(f"找到 {len(multi_turn_data)} 条多轮对话。")

    if len(multi_turn_data) == 0:
        print("未找到符合条件的多轮对话数据，程序退出。")
        return

    # --- 3. 【重构】使用 map 并行处理 Prompts ---
    # 定义一个函数，用于被 map 调用
    def format_and_tokenize_example(example):
        conversation_str = format_conversation_to_string(example['conversation'])
        classification_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_WRAPPER.format(conversation_text=conversation_str)}
        ]
        prompt_tokens = tokenizer.apply_chat_template(
            classification_messages,
            tokenize=True,
            add_generation_prompt=True
        )
        prompt  = tokenizer.apply_chat_template(
            classification_messages,
            tokenize=False,
            add_generation_prompt=True
        )
        return {"prompt_tokens": prompt_tokens, "prompt_length": len(prompt_tokens),'prompt':prompt}

    print("正在使用 map 函数并行格式化和 tokenize 所有对话...")
    # 使用 map 添加 prompt_tokens 和 prompt_length 两列
    processed_data = multi_turn_data.map(
        format_and_tokenize_example,
        num_proc=64,
        desc="格式化与Tokenize"
    )

    # --- 4. 【重构】使用 filter 筛选长度 ---
    print(f"正在根据长度 (<= {args.max_prompt_length} tokens) 进行筛选...")
    original_count = len(processed_data)
    filtered_by_length_data = processed_data.filter(
        lambda x: x['prompt_length'] <= args.max_prompt_length,
        num_proc=os.cpu_count()
    )
    print(f"长度筛选完成。从 {original_count} 条对话中，筛选出 {len(filtered_by_length_data)} 条符合长度要求的 prompts。")

    if len(filtered_by_length_data) == 0:
        print("未找到符合长度条件的对话，程序退出。")
        return

    # --- 5. 初始化 vLLM 并执行推理 ---
    print(f"正在初始化 vLLM 模型: {args.model_id}...")
    llm = LLM(
        model=args.model_id,
        tensor_parallel_size=tensor_parallel_size,
        trust_remote_code=True,
        max_model_len=args.max_prompt_length, # 留出生成空间
    )
    sampling_params = SamplingParams(temperature=0, max_tokens=10) # 分类任务通常只需要很短的输出

    # 从数据集中直接提取 tokenized prompts 列表
    prompts_to_process = filtered_by_length_data['prompt']

    print(f"将 {len(prompts_to_process)} 个请求提交给 vLLM 进行分类，请稍候...")
    outputs = llm.generate(prompts_to_process, sampling_params=sampling_params,use_tqdm=True)
    print("vLLM 推理完成。")

    # --- 6. 处理结果并筛选最终数据 ---
    # 【重构】直接将分类结果作为新列添加到数据集中
    classifications = [output.outputs[0].text.strip().lower() for output in outputs]
    final_data_before_filter = filtered_by_length_data.add_column("classification_result", classifications)

    # 根据分类结果进行最终筛选
    print("正在根据 LLM 分类结果 ('yes') 筛选最终数据集...")
    final_dataset = final_data_before_filter.filter(
        lambda x: x['classification_result'].startswith("yes"),
        num_proc=os.cpu_count()
    )
    print(f"分类完成。共找到 {len(final_dataset)} 条知识密集型对话。")
    
    if len(final_dataset) == 0:
        print("未筛选出任何知识密集型对话。")
        return
        
    # 【可选】清理掉添加的临时列，只保留原始数据结构
    final_dataset = final_dataset.remove_columns(['prompt_tokens', 'prompt_length', 'classification_result'])

    # --- 7. 保存最终的数据集 ---
    print(f"正在将最终数据集 ({len(final_dataset)} 条) 保存到 {args.output_path}...")
    final_dataset.save_to_disk(args.output_path)
    
    print("所有操作完成！")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="使用 LLM 筛选知识密集型多轮对话数据。")
    parser.add_argument("--dataset_path", type=str, required=True, help="本地 Hugging Face 数据集的路径。")
    parser.add_argument("--output_path", type=str, required=True, help="筛选后数据集的保存路径。")
    parser.add_argument("--model_id", type=str, required=True, help="用于分类的 VLLM 模型 ID。")
    parser.add_argument("--multi_turn_threshold", type=int, default=3, help="定义多轮对话的最小消息数。")
    parser.add_argument("--max_prompt_length", type=int, default=40960, help="筛选时允许的最大 prompt token 长度。")
    
    cli_args = parser.parse_args()
    main(cli_args)