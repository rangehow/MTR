#!/bin/bash

# --- 环境设置区 ---
# 根据你的脚本，切换到工作目录
cd /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/ablation_study/lmsys_chat
# 遇到错误立即退出
set -e

# 激活环境和设置必要的环境变量 (这些针对环境的 export 是必要的)
export NUMEXPR_MAX_THREADS=1000
source /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/.bashrc
mamba activate sglang
echo "HF_HOME is set to: $HF_HOME"
export WANDB_DISABLED=true

# --- 参数配置区 (使用本地 Shell 变量) ---

# 1. Hugging Face lmsys-chat-1m 数据集在本地的路径
DATASET_PATH="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/BERT_TRAINING_SERVICE/platform/dataset/lmsys/lmsys-chat-1m/main"

# 2. 筛选后数据集的保存路径 (脚本会自动创建该目录)
OUTPUT_PATH="./filtered_data/lmsys-chat-1m-knowledge-multiturn"

# 3. 用于分类的 LLM 模型 ID
MODEL_ID="/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/Qwen/Qwen3-235B-A22B-Instruct-2507/main"
# MODEL_ID="/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/Qwen/Qwen3-0.6B/main"
# 4. 多轮对话的最小消息数
MULTI_TURN_THRESHOLD=4

# --- 脚本执行区 ---

# 检查 CUDA 是否可用，并获取 GPU 数量
if ! command -v nvidia-smi &> /dev/null
then
    echo "错误: nvidia-smi 未找到。请确保你已安装 NVIDIA 驱动。"
    exit 1
fi

NUM_GPUS=$(nvidia-smi --query-gpu=count --format=csv,noheader | head -n 1)
if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -eq 0 ]; then
    echo "错误: 未检测到 NVIDIA GPU。"
    exit 1
fi

echo "检测到 $NUM_GPUS 个 GPU。"
echo "开始执行数据筛选任务..."
echo "================================="
echo "数据集路径: $DATASET_PATH"
echo "输出路径: $OUTPUT_PATH"
echo "使用模型: $MODEL_ID"
echo "Tensor Parallel Size: $NUM_GPUS"
echo "多轮对话阈值: $MULTI_TURN_THRESHOLD"
echo "================================="

# 使用 python 执行筛选脚本，并将 Shell 变量作为命令行参数传递
python filter.py \
    --dataset_path "$DATASET_PATH" \
    --output_path "$OUTPUT_PATH" \
    --model_id "$MODEL_ID" \
    --multi_turn_threshold "$MULTI_TURN_THRESHOLD"

echo "任务完成。筛选后的数据已保存至 $OUTPUT_PATH"