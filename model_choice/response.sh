#!/bin/bash

# ==============================
# HOPE 批量任务提交脚本
# 模型1 循环遍历, 模型2 固定或通过命令行指定
# ==============================

# --- 基本配置 ---
HOPE_TEMPLATE="template.hope" # 指向你的 HOPE 模板文件
MAIN_SCRIPT_PATH="main.sh"    # 指向你的 main.sh 脚本
TURN=1
START=0
END=499
# ----------------

# --- 模型列表 (用于 model_name_1 循环) ---
declare -a model_list=(
  "Mistral-Large-Instruct-2411"
  "Qwen2.5-72B-Instruct"
  "Gemma-3-27b-it"
  "Llama-4-Scout-17B-16E-Instruct"
  "Athene-V2-Chat"
  "Command-a"
  "GLM-4-32B-0414"
)
# -----------------------------------------

# --- 固定的第二模型 (可通过命令行参数覆盖) ---
FIXED_MODEL_2="Qwen3-235B-A22B-Instruct-2507"

# 支持命令行传参：例如 ./run_hope_tasks.sh "Gemma-3-27b-it"
if [ $# -ge 1 ]; then
    FIXED_MODEL_2="$1"
    echo ">>> 使用命令行指定的 model_name_2: ${FIXED_MODEL_2}"
else
    echo ">>> 使用默认的 model_name_2: ${FIXED_MODEL_2}"
fi
# -------------------------------------------------

# 检查模板和主脚本文件是否存在
if [ ! -f "$HOPE_TEMPLATE" ]; then
    echo "错误：HOPE 模板文件 '$HOPE_TEMPLATE' 未找到。"
    exit 1
fi

if [ ! -f "$MAIN_SCRIPT_PATH" ]; then
    echo "错误：主脚本 '$MAIN_SCRIPT_PATH' 未找到。"
    exit 1
fi

# 初始化数组
declare -a temp_hope_files=()
declare -a bg_pids=()

echo "==============================================="
echo "准备为以下模型循环提交 HOPE 任务:"
printf -- "- %s\n" "${model_list[@]}"
echo "固定对比模型: ${FIXED_MODEL_2}"
echo "Turn=${TURN}, Start=${START}, End=${END}"
echo "==============================================="

# 外层循环: model_name_1 变化, model_name_2 固定
for model_name_1 in "${model_list[@]}"; do
  model_name_2="${FIXED_MODEL_2}"

  worker_command="bash ${MAIN_SCRIPT_PATH} \"${model_name_1}\" ${TURN} ${START} ${END} \"${model_name_2}\" ${TARGET}"

  # 生成安全文件名
  safe_model_name_1=$(echo "${model_name_1}" | tr -cd '[:alnum:]_-')
  [ -z "$safe_model_name_1" ] && safe_model_name_1="model1_$(date +%s%N)_${RANDOM}"

  safe_model_name_2=$(echo "${model_name_2}" | tr -cd '[:alnum:]_-')
  [ -z "$safe_model_name_2" ] && safe_model_name_2="model2_$(date +%s%N)_${RANDOM}"

  temp_hope_file="choice_${safe_model_name_1}_vs_${safe_model_name_2}.hope"

  # 从模板生成 hope 文件
  sed "s#^worker.script = .*#worker.script = ${worker_command}#" "${HOPE_TEMPLATE}" > "${temp_hope_file}"
  if [ $? -ne 0 ]; then
      echo "❌ 错误：生成 ${temp_hope_file} 失败。"
      rm -f "${temp_hope_file}"
      continue
  fi

  echo "✅ 生成: ${temp_hope_file}"
  echo "执行命令: ${worker_command}"

  # 后台提交任务
  hope run "${temp_hope_file}" &
  if [ $? -eq 0 ]; then
      bg_pids+=($!)
      temp_hope_files+=("${temp_hope_file}")
      echo "🚀 任务提交成功 (${model_name_1} vs ${model_name_2}) PID=$!"
  else
      echo "⚠️ 提交失败: ${model_name_1} vs ${model_name_2}"
      rm -f "${temp_hope_file}"
  fi
  echo "-----------------------------------------------"

done

echo "等待所有后台任务完成..."
wait
echo "✅ 所有 HOPE 进程已结束。"

# 清理临时文件
echo "清理临时文件..."
for tmp_file in "${temp_hope_files[@]}"; do
  [ -f "$tmp_file" ] && rm "$tmp_file"
done
echo "🧹 清理完成。"

echo "🎯 脚本执行完毕。"
