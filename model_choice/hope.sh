#!/bin/bash

# --- 配置 ---
HOPE_TEMPLATE="template.hope" # 指向你的 HOPE 模板文件
MAIN_SCRIPT_PATH="main.sh"    # 指向你的 main.sh 脚本
TURN=1
START=0
END=999
TARGET="query"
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

# 检查模板文件是否存在
if [ ! -f "$HOPE_TEMPLATE" ]; then
    echo "错误：HOPE 模板文件 '$HOPE_TEMPLATE' 未找到。"
    exit 1
fi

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
for model_name_1 in "${model_list[@]}"; do
  # 内层循环：第二个模型
  for model_name_2 in "${model_list[@]}"; do


    worker_command="bash ${MAIN_SCRIPT_PATH} \"${model_name_1}\" ${TURN} ${START} ${END} \"${model_name_2}\" ${TARGET}"

    # 为两个模型名称创建安全的文件名部分
    safe_model_name_1=$(echo "${model_name_1}" | tr -cd '[:alnum:]_-')
    if [ -z "$safe_model_name_1" ]; then
        safe_model_name_1="model1_$(date +%s%N)_${RANDOM}"
    fi
    safe_model_name_2=$(echo "${model_name_2}" | tr -cd '[:alnum:]_-')
    if [ -z "$safe_model_name_2" ]; then
        safe_model_name_2="model2_$(date +%s%N)_${RANDOM}"
    fi

    # 构造包含两个模型名称的临时 hope 文件名
    temp_hope_file="choice_${safe_model_name_1}_vs_${safe_model_name_2}.hope"

    # 使用 sed 从模板生成临时的 .hope 文件
    sed "s#^worker.script = .*#worker.script = ${worker_command}#" "${HOPE_TEMPLATE}" > "${temp_hope_file}"

    if [ $? -ne 0 ]; then
        echo "错误：为模型对 '${model_name_1}' vs '${model_name_2}' 生成 HOPE 文件 '${temp_hope_file}' 失败。"
        rm -f "${temp_hope_file}"
        continue # 继续处理下一个模型对
    fi

    echo "为模型对 '${model_name_1}' vs '${model_name_2}' 生成了临时 HOPE 文件: ${temp_hope_file}"
    echo "将要执行的命令: ${worker_command}"

    # 提交 HOPE 任务到后台执行
    echo "正在后台提交任务 for ${model_name_1} vs ${model_name_2}..."
    hope run "${temp_hope_file}" &

    if [ $? -eq 0 ]; then
        bg_pids+=($!)
        temp_hope_files+=("${temp_hope_file}")
        echo "任务 for '${model_name_1}' vs '${model_name_2}' 已提交到后台 (PID: $!)。"
    else
        echo "警告：为模型对 '${model_name_1}' vs '${model_name_2}' 提交任务到后台失败。请检查命令或环境。"
        rm -f "${temp_hope_file}"
    fi
     echo "---" # 每个任务提交后加分隔线

  done # 内层循环结束
done # 外层循环结束


echo "---"
echo "所有模型对的 HOPE 任务已提交到后台。"
echo "总共提交了 ${#bg_pids[@]} 个任务。"
echo "等待所有后台任务完成..."

wait

echo "所有后台 HOPE 进程已结束。"
echo "注意：这仅表示 'hope run' 命令本身执行完毕，不保证所有 HOPE 任务都成功。请检查 HOPE 系统日志或状态获取详细结果。"

# 检查 wait 命令的退出状态（如果任何后台任务失败，wait 会返回非零值）
wait_exit_status=$?
if [ $wait_exit_status -ne 0 ]; then
    echo "警告：至少一个后台 HOPE 任务执行时遇到错误 (wait 退出状态: $wait_exit_status)。"
fi

echo "正在清理临时 HOPE 文件 (${#temp_hope_files[@]} 个)..."
cleaned_count=0
for tmp_file in "${temp_hope_files[@]}"; do
  if [ -f "$tmp_file" ]; then
    # echo "删除: ${tmp_file}" # 可以取消注释以查看每个删除的文件
    rm "$tmp_file"
    ((cleaned_count++))
  else
    echo "警告: 临时文件 ${tmp_file} 未找到，可能已被删除或未成功创建。"
 fi
done
echo "已尝试清理 ${cleaned_count} 个临时文件。"

echo "脚本执行完毕。"