#!/bin/bash

# 加载环境 (保持不变)
source /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/.bashrc
mamba activate sglang


# --- 从配置文件加载模型信息 ---
# 假设配置文件和脚本在同一目录，或者提供完整路径
CONFIG_FILE="models.conf"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: 配置文件 '$CONFIG_FILE' 未找到！"
    exit 1
fi




# 其他变量 (保持不变)
dataset_path="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/cluster_dataset"
output_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/mtr"
cache_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/cache"
inference_backend='vllm'
query_model_name="$1"
turn="$2"
start="$3"
end="$4"
response_model_name="$5"
last_turn_dataset="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/mtr/Llama-4-Scout-17B-16E-Instruct-Llama-4-Scout-17B-16E-Instruct/1/0-999"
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


# 检查参数
if [ -z "$query_model_name" ] || [ -z "$start" ] || [ -z "$end" ] || [ -z "$turn" ]; then
  echo "Error: 请提供要使用的模型名称、起始值、结束值和轮次作为参数。"
  echo "可用模型名称包括："
  while IFS= read -r model_name; do
      echo "- $model_name"
  done < <(list_available_models) # 使用进程替换读取模型列表
  exit 1
fi

# 获取模型路径
query_model_path=$(get_model_path "$query_model_name" "$CONFIG_FILE")
response_model_path=$(get_model_path "$response_model_name" "$CONFIG_FILE")


# 执行 Python 脚本
python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/generate/main.py \
  --dataset_path "$dataset_path" \
  --query_model_name "$query_model_name" \
  --query_model_path "$query_model_path" \
  --response_model_name $response_model_name \
  --response_model_path $response_model_path \
  --output_dir "$output_dir" \
  --start "$start" \
  --end "$end" \
  --turn "$turn" \
  --cache_dir "$cache_dir" \
  --inference_backend "$inference_backend" \
  --last_turn_dataset $last_turn_dataset