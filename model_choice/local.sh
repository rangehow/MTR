#!/bin/bash

# --- 配置 ---
HOPE_TEMPLATE="template.hope" # 指向你的 HOPE 模板文件
MAIN_SCRIPT_PATH="main.sh"    # 指向你的 main.sh 脚本
TURN=1
START=0
END=999
TARGET="response"
# -------------

# --- 模型列表 (直接使用名称字符串) ---
declare -a model_list=(
  "Mistral-Large-Instruct-2411"
  "Qwen2.5-72B-Instruct"
  "Gemma-3-27b-it"
  "Llama-4-Scout-17B-16E-Instruct"
  "Athene-V2-Chat"
  "Command-a"
  "GLM-4-32B-0414"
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

echo "准备为以下模型列表中的所有配对并发提交 HOPE 任务 (Turn=${TURN}, Start=${START}, End=${END}):"
printf -- "- %s\n" "${model_list[@]}"

echo "---"

# 外层循环：第一个模型
for model_name_1 in "${model_list[@]:0:3}"; do
  # 内层循环：第二个模型
  # for model_name_2 in "${model_list[@]}"; do


    bash ${MAIN_SCRIPT_PATH} ${model_name_1} ${TURN} ${START} ${END} "Mistral-Large-Instruct-2411" ${TARGET}

    

  done # 内层循环结束
done # 外层循环结束

