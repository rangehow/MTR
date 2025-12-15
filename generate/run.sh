#!/bin/bash
cd /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/generate
# --- 配置 ---
HOPE_TEMPLATE="template.hope" # 指向你的 HOPE 模板文件
MAIN_SCRIPT_PATH="main.sh"    # 指向你的 main.sh 脚本
TURN=4                        # 固定 Turn 参数

# 全局任务范围
GLOBAL_START=0
GLOBAL_END=6047 # 示例：总范围从 0 到 999999 (1M)

# 每个任务的长度
TASK_LENGTH=500

# 要提交的任务总数
NUM_TASKS=1 # 例如：提交 5 个长度为 10000 的任务

# dataset_path="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/cluster_dataset/finance_filtered"
# output_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/finance_filtered"
# cache_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/finance_filtered_cache"

dataset_path="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/cluster_dataset/finance_unfiltered"
output_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/finance_unfiltered"
cache_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/finance_unfiltered_cache"

# --- 固定模型名称 ---
# query_model_name="Mistral-Large-Instruct-2411"
# response_model_name="Mistral-Large-Instruct-2411"  

query_model_name="Qwen3-235B-A22B-Instruct-2507"
response_model_name="Qwen3-235B-A22B-Instruct-2507"  

# ------------------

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

# 计算总范围大小
TOTAL_RANGE_SIZE=$((GLOBAL_END - GLOBAL_START + 1))

# 检查任务长度是否小于总范围大小
if [ "$TASK_LENGTH" -le 0 ]; then
    echo "错误：任务长度 ($TASK_LENGTH) 必须大于 0。"
    exit 1
fi
if [ "$TASK_LENGTH" -gt "$TOTAL_RANGE_SIZE" ]; then
    echo "错误：任务长度 ($TASK_LENGTH) 大于总范围大小 ($TOTAL_RANGE_SIZE)。无法提交任务。"
    exit 1
fi

# 计算所有任务总共占用的长度
TOTAL_TASKS_LENGTH=$((TASK_LENGTH * NUM_TASKS))

# 计算可用空间 (总范围大小减去所有任务占用的长度)
AVAILABLE_SPACE=$((TOTAL_RANGE_SIZE - TASK_LENGTH)) # 可用的起始点范围大小

# 如果任务数量大于可用的起始点数量
if [ "$NUM_TASKS" -gt $((AVAILABLE_SPACE + 1)) ]; then
    echo "警告：指定的任务数量 ($NUM_TASKS) 大于不重叠放置长度为 $TASK_LENGTH 的任务所需的总范围可提供的起始点数量 ($((AVAILABLE_SPACE + 1)))。"
    echo "可能导致任务范围重叠或无法提交指定数量的任务。请检查 GLOBAL_START, GLOBAL_END, TASK_LENGTH 和 NUM_TASKS 设置。"
fi


if [ "$NUM_TASKS" -gt 1 ]; then
   INTERVAL_SIZE=$(( (GLOBAL_END - GLOBAL_START - TASK_LENGTH + 1) / (NUM_TASKS - 1) ))
else
   INTERVAL_SIZE=0 # 对于单个任务，间隔为0
fi
if [ "$NUM_TASKS" -gt 1 ] && [ "$INTERVAL_SIZE" -lt 1 ]; then
    INTERVAL_SIZE=1 # 最小间隔为1，允许任务紧挨着
    echo "警告：计算出的间隔小于1，强制设置为1。任务将高度重叠。"
fi

# 用于存储生成的临时 hope 文件名
declare -a temp_hope_files=()
# 用于存储后台任务的 PID
declare -a bg_pids=()
# 计数器，用于统计实际提交的任务数量
submitted_task_count=0
# 计数器，用于统计跳过的任务数量
skipped_task_count=0

echo "准备为模型对 '${query_model_name}' vs '${response_model_name}' 提交分散 HOPE 任务 (Turn=${TURN}):"
echo "总范围: ${GLOBAL_START}-${GLOBAL_END}, 每段任务长度: ${TASK_LENGTH}, 计划任务数量: ${NUM_TASKS}"
echo "计算出的任务起始点之间的间隔 (大致): ${INTERVAL_SIZE}"
echo "提交逻辑：当目标目录不存在或为空时提交，当目标目录存在且非空时跳过。"
echo "---"

# 循环提交指定数量的任务
for i in $(seq 0 $((NUM_TASKS - 1))); do
    # 计算当前任务的起始位置
    current_start=$((GLOBAL_START + i * INTERVAL_SIZE))

    # 计算当前任务的结束位置 (包含)
    current_end=$((current_start + TASK_LENGTH - 1))

    # 安全检查：确保结束位置不超过全局结束位置
    if [ ${current_end} -gt ${GLOBAL_END} ]; then
         echo "警告：任务 ${i} 计算出的结束位置 ${current_end} 超过了全局结束位置 ${GLOBAL_END}。调整为 ${GLOBAL_END}。"
         current_end=${GLOBAL_END}
         current_length=$((current_end - current_start + 1))
         if [ "$current_length" -le 0 ]; then
             echo "错误：调整后任务 ${i} 的起始位置 ${current_start} 大于或等于结束位置 ${current_end}。跳过此任务。"
             skipped_task_count=$((skipped_task_count + 1))
             continue
         fi
         if [ "$current_length" -ne "$TASK_LENGTH" ]; then
             echo "注意：任务 ${i} 的实际长度调整为 ${current_length}。"
         fi
    fi
    if [ ${current_start} -gt ${current_end} ]; then
        echo "错误：任务 ${i} 的最终起始位置 ${current_start} 大于结束位置 ${current_end}。跳过此任务。"
        skipped_task_count=$((skipped_task_count + 1))
        continue
    fi


    # --- 检查：目标目录是否存在且非空？ ---
    target_dir="${output_dir}/${query_model_name}-${response_model_name}/${TURN}/${current_start}-${current_end}"
    echo "检查任务 ${i} (范围 ${current_start}-${current_end}), 目标目录: ${target_dir} ..."

    # 条件：如果目录存在 且 (&&) 目录非空 (-n "$(find...)")，则跳过
    if [ -d "$target_dir" ] && [ -n "$(find "$target_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
        echo "跳过任务 ${i} (范围 ${current_start}-${current_end}): 目录 '${target_dir}' 已存在且非空。"
        skipped_task_count=$((skipped_task_count + 1))
        continue # 跳到下一个循环迭代
    else
        # 否则（目录不存在 或 目录存在但为空），提交任务
        echo "条件满足，准备提交任务 ${i} (范围 ${current_start}-${current_end})..."

        # 构造 worker.script 命令
        worker_command="bash ${MAIN_SCRIPT_PATH} \"${query_model_name}\" ${TURN} ${current_start} ${current_end} \"${response_model_name}\" ${dataset_path} ${output_dir} ${cache_dir}"

        # 为模型名称创建安全的文件名部分
        safe_model1=$(echo "${query_model_name}" | tr -cd '[:alnum:]_-')
        [ -z "$safe_model1" ] && safe_model1="model1_$(date +%s%N)_${RANDOM}"
        safe_model2=$(echo "${response_model_name}" | tr -cd '[:alnum:]_-')
        [ -z "$safe_model2" ] && safe_model2="model2_$(date +%s%N)_${RANDOM}"

        # 构造临时 hope 文件名
        temp_hope_file="work_${safe_model1}_${safe_model2}_task${i}_${current_start}_${current_end}.hope"

        # 使用 sed 生成临时的 .hope 文件
        sed "s#^worker.script = .*#worker.script = ${worker_command}#" "${HOPE_TEMPLATE}" > "${temp_hope_file}"

        if [ $? -ne 0 ]; then
            echo "错误：为任务 ${i} 生成 HOPE 文件 '${temp_hope_file}' 失败。"
            skipped_task_count=$((skipped_task_count + 1)) # 视为跳过
            continue
        fi

        echo "为任务 ${i} 生成了临时 HOPE 文件: ${temp_hope_file}"
        echo "将要执行的命令: ${worker_command}"

        # 提交 HOPE 任务到后台
        echo "正在后台提交任务 ${i} for range ${current_start}-${current_end}..."
        hope run "${temp_hope_file}" &

        if [ $? -eq 0 ]; then
            bg_pids+=($!)
            temp_hope_files+=("${temp_hope_file}")
            submitted_task_count=$((submitted_task_count + 1))
            echo "任务 ${i} for range ${current_start}-${current_end} 已提交 (PID: $!)。"
        else
            echo "警告：为任务 ${i} 提交任务到后台失败。"
            skipped_task_count=$((skipped_task_count + 1)) # 提交失败也算跳过
            # 清理失败的临时文件
            rm -f "${temp_hope_file}"
        fi
    fi
    # --- 检查结束 ---

done

echo "---"
echo "循环结束。共计划 ${NUM_TASKS} 个任务。"
echo "实际提交了 ${submitted_task_count} 个任务。"
echo "跳过了 ${skipped_task_count} 个任务 (因目录非空、范围错误或提交失败)。"

if [ ${#bg_pids[@]} -gt 0 ]; then
    echo "等待所有 ${#bg_pids[@]} 个后台任务完成..."
    wait
    wait_exit_status=$?
    echo "所有后台 HOPE 进程已结束。"
    echo "注意：这仅表示 'hope run' 命令本身执行完毕，不保证所有 HOPE 任务都成功。"

    if [ $wait_exit_status -ne 0 ]; then
        echo "警告：至少一个后台 HOPE 任务执行时遇到错误 (wait 退出状态: $wait_exit_status)。"
    fi

    echo "正在清理临时 HOPE 文件 (${#temp_hope_files[@]} 个)..."
    for tmp_file in "${temp_hope_files[@]}"; do
      if [ -f "$tmp_file" ]; then
        # echo "删除: ${tmp_file}" # 可以取消注释以查看详细删除信息
        rm "$tmp_file"
      else
        echo "警告: 临时文件 ${tmp_file} 未找到，可能已被删除或未成功创建。"
      fi
    done
    echo "临时文件清理完毕。"
else
    echo "没有任务被提交到后台执行。"
fi

echo "脚本执行完毕。"