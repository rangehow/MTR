#!/bin/bash
cd /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/analysis_of_previous_benchmark
# 加载环境 (保持不变)
source /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/.bashrc
mamba activate sglang

set -e

# --- 从配置文件加载模型信息 ---
# 假设配置文件和脚本在同一目录，或者提供完整路径
CONFIG_FILE="models.conf"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: 配置文件 '$CONFIG_FILE' 未找到！"
    exit 1
fi

# 其他变量 (保持不变)
output_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/chatrag"
inference_backend='vllm'
chatrag_benchmark_dir='/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/BERT_TRAINING_SERVICE/platform/dataset/nvidia/ChatRAG-Bench/main'
coral_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/new_coral_hf"

judge_model_name="$1"
target="$2"
# --- Helper function to list models from config ---
list_available_models() {
  # 忽略空行和注释行，然后用 cut 提取等号前的内容
  grep -v '^[[:space:]]*$' "$CONFIG_FILE" | grep -v '^[[:space:]]*#' | cut -d'=' -f1
}

# --- Helper function to get model path from config ---
# $1: model name
# $2: config file path
get_model_path() {
  local name="$1"
  local file="$2"
  # 使用 grep 查找以 "name=" 开头的行 (确保精确匹配)
  # 使用 head -n 1 防止同名重复配置 (取第一个)
  # 使用 cut 提取等号后的所有内容 (路径)
  local line=$(grep "^${name}=" "$file" | head -n 1)
  if [ -n "$line" ]; then
    # 从第一个等号开始提取后面的所有内容
    echo "${line#*=}"
  else
    echo "" # 未找到则返回空字符串
  fi
}



# 获取模型路径
model_path=$(get_model_path "$judge_model_name" "$CONFIG_FILE")

# 检查模型路径是否找到
if [ -n "$model_path" ]; then
  echo "Using model: $judge_model_name"
  echo "Model path: $model_path"

  # 执行 Python 脚本
  python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/analysis_of_previous_benchmark/main.py \
    --model_path "$model_path" \
    --output_dir "$output_dir" \
    --inference_backend "$inference_backend" \
    --judge_model_name $judge_model_name \
    --target $target \
    --chatrag-bench-dir $chatrag_benchmark_dir\
    --coral-dir $coral_dir

else
  # 如果未找到模型路径
  echo "Error: 未找到名为 '$judge_model_name' 的模型。"
  echo "可用模型名称包括："
  while IFS= read -r model_name; do
      echo "- $model_name"
  done < <(list_available_models)
  exit 1
fi

echo "脚本执行完毕。"