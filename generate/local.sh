#!/bin/bash

# --- 配置 ---
MAIN_SCRIPT_PATH="main.sh"    # 指向你的 main.sh 脚本
TURN=1
START=0
END=999
# -------------

# --- 模型列表 (直接使用名称字符串) ---
declare -a model_list=(
# "Gemma-3-27b-it"
  "Mistral-Large-Instruct-2411"
#   "Qwen2.5-72B-Instruct"
#   "Llama-4-Scout-17B-16E-Instruct"
#   "Athene-V2-Chat"
#   "Command-a"
#   "GLM-4-32B-0414"
)
# ---------------------------------

# 检查 main.sh 是否存在
if [ ! -f "$MAIN_SCRIPT_PATH" ]; then
    echo "错误：主脚本 '$MAIN_SCRIPT_PATH' 未找到。"
    exit 1
fi

echo "准备为以下模型并发执行任务 (Turn=${TURN}, Start=${START}, End=${END}):"
# 直接遍历模型名称列表
for model_name in "${model_list[@]}"; do
  echo "- ${model_name}"
done
echo "---"

# 用于存储后台任务的 PID (可选，用于更精细的控制或错误检查)
declare -a bg_pids=()

# 外层循环：第一个模型
for model_name_1 in "${model_list[@]}"; do
  # 内层循环：第二个模型
  for model_name_2 in "${model_list[@]}"; do
    worker_command="bash ${MAIN_SCRIPT_PATH} \"${model_name_1}\" ${TURN} ${START} ${END} \"${model_name_2}\""

    echo "正在后台执行任务 for ${model_name_1} vs ${model_name_2}..."
    echo "执行的命令: ${worker_command}"
    
    # 直接在后台执行命令
    eval "$worker_command"
    
    if [ $? -eq 0 ]; then
        bg_pids+=($!)
        echo "任务 for '${model_name_1}' vs '${model_name_2}' 已在后台执行 (PID: $!)。"
    else
        echo "警告：为模型对 '${model_name_1}' vs '${model_name_2}' 启动后台任务失败。"
    fi
  done
done

echo "---"
echo "所有模型的任务已提交到后台执行。"
echo "等待所有后台任务完成..."

wait

echo "所有后台进程已结束。"

# 检查 wait 命令的退出状态（如果任何后台任务失败，wait 会返回非零值）
wait_exit_status=$?
if [ $wait_exit_status -ne 0 ]; then
    echo "警告：至少一个后台任务执行时遇到错误 (wait 退出状态: $wait_exit_status)。"
fi

echo "所有任务处理完成。"