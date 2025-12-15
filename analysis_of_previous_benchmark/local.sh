#!/bin/bash

# --- 配置 ---

MAIN_SCRIPT_PATH="main.sh"    # 指向你的 main.sh 脚本
target="response"

# -------------

# --- 模型列表 (直接使用名称字符串) ---
declare -a model_list=(
  # "Qwen3-235B"
  "GLM-4-32B-0414"
  # "Gemma-3-27b-it"
  # "Mistral-Large-Instruct-2411"
  # "Qwen2.5-72B-Instruct"
  # "Llama-4-Scout-17B-16E-Instruct"
  # "Athene-V2-Chat"
  # "Command-a"
  
)
# ---------------------------------


 # 检查 main.sh 是否存在
if [ ! -f "$MAIN_SCRIPT_PATH" ]; then
    echo "错误：主脚本 '$MAIN_SCRIPT_PATH' 未找到。"
    exit 1
fi

# 用于存储生成的临时 hope 文件名
declare -a temp_hope_files=()
# 用于存储后台任务的 PID
declare -a bg_pids=()


# 直接遍历模型名称列表
for model_name in "${model_list[@]}"; do
  echo "- ${model_name}"
done
echo "---"

# 外层循环：第一个模型
for model_name_1 in "${model_list[@]}"; do
  # 内层循环：第二个模型
  


    bash ${MAIN_SCRIPT_PATH} ${model_name_1} ${target}





     echo "---" # 每个任务提交后加分隔线

done # 外层循环结束