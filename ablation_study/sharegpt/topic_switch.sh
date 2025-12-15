#!/bin/bash

# --- Configuration ---
# 设置你的配置变量。所有的路径和参数都在这里定义。
cd /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/ablation_study/sharegpt
# 遇到错误立即退出
set -e

# 激活环境和设置必要的环境变量 (这些针对环境的 export 是必要的)
export NUMEXPR_MAX_THREADS=1000
source /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/.bashrc
mamba activate sglang
echo "HF_HOME is set to: $HF_HOME"
export WANDB_DISABLED=true
# 1. 数据集目录: 包含 sg_90k_part1.json 和 sg_90k_part2.json 文件的目录
# !!! 请确保此路径对你的运行环境是可访问的 !!!
export DATASET_PATH="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/BERT_TRAINING_SERVICE/platform/dataset/liyucheng/ShareGPT90K/main"

# 2. 输出文件: 保存检测结果的JSONL文件路径
export OUTPUT_FILE="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/ablation_study/sharegpt/result/topic_switch_results.jsonl"

# 3. 模型名称: Hugging Face Hub上的模型标识符
export MODEL_NAME="/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/Qwen/Qwen3-0.6B/main"
# MODEL_ID=""
# /mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/Qwen/Qwen3-235B-A22B-Instruct-2507/main
# 4. 最大对话数 (可选): 用于快速测试。设置为空字符串""或注释掉以处理所有对话。
# export MAX_CONVERSATIONS="100" # 例如，先用100条对话测试

# --- Execution ---
# 下面的部分通常不需要修改

# 检查DATASET_PATH是否存在
if [ ! -d "$DATASET_PATH" ]; then
    echo "错误: 数据集路径 '$DATASET_PATH' 不存在或不是一个目录。"
    exit 1
fi

# 构建命令行参数
CMD_ARGS="--dataset_path $DATASET_PATH \
          --output_file $OUTPUT_FILE \
          --model_name $MODEL_NAME"

# 如果设置了MAX_CONVERSATIONS，则将其添加到参数中
if [ -n "$MAX_CONVERSATIONS" ]; then
    CMD_ARGS="$CMD_ARGS --max_conversations $MAX_CONVERSATIONS"
fi

echo "=================================================="
echo "开始话题切换检测..."
echo "  - 模型: $MODEL_NAME"
echo "  - 数据集路径: $DATASET_PATH"
echo "  - 输出文件: $OUTPUT_FILE"
echo "  - 处理对话数: ${MAX_CONVERSATIONS:-全部}"
echo "=================================================="

# 执行Python脚本
# vLLM会自动使用所有可见的GPU，我们会在Python脚本中设置tensor_parallel_size
python topic_switch.py $CMD_ARGS

# 检查脚本是否成功执行
if [ $? -eq 0 ]; then
    echo "=================================================="
    echo "脚本成功执行！"
    echo "结果已保存到: $OUTPUT_FILE"
    echo "=================================================="
else
    echo "=================================================="
    echo "脚本执行失败！"
    echo "=================================================="
fi