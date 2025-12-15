#!/bin/bash

# --- 配置 ---

PYTHON_SCRIPT_PATH="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/generate/main_local.py" # Python 脚本路径
TURN=1                        # 固定 Turn 参数

# 全局任务范围
GLOBAL_START=0
GLOBAL_END=1000 # 示例：总范围从 0 到 119999

# 每个任务的长度
TASK_LENGTH=1000

# 要生成的任务区间总数
NUM_TASKS=1 # 例如：生成 25 个长度为 400 的任务区间

dataset_path="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/cluster_dataset/finance_filtered"
# dataset_path="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/cluster_dataset/finance_unfiltered"
output_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/finance_filtered"
cache_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/finance_filteredcache"

query_model_name="Mistral-Large-Instruct-2411" # 第一个固定模型名称
response_model_name="Mistral-Large-Instruct-2411"       # 第二个固定模型名称
inference_backend=vllm
# --- 配置文件与模型路径 ---
CONFIG_FILE="models.conf"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "错误: 配置文件 '$CONFIG_FILE' 未找到！"
    exit 1
fi

# --- Helper function to get model path from config ---
# $1: model name
# $2: config file path
get_model_path() {
  local name="$1"
  local file="$2"
  # Use grep to find line starting with "name=" (ensure exact match)
  # Use head -n 1 to prevent duplicate config (take first one)
  # Use cut to extract everything after the equals sign (path)
  local line=$(grep "^${name}=" "$file" | head -n 1)
  if [ -n "$line" ]; then
    # Extract everything after the first equals sign
    echo "${line#*=}"
  else
    echo "" # Return empty string if not found
  fi
}

# --- 从环境变量获取模型名称和后端 (!!! 确保这些变量已设置 !!!) ---
# 例如，在运行脚本前执行:
# export query_model_name="Llama-4-Scout-17B-16E-Instruct"
# export response_model_name="Llama-4-Scout-17B-16E-Instruct"
# export inference_backend="vllm"

# 检查必要的环境变量
if [ -z "$query_model_name" ] || [ -z "$response_model_name" ] || [ -z "$inference_backend" ]; then
    echo "错误: 请设置环境变量 query_model_name, response_model_name, 和 inference_backend."
    # 如果需要，可以添加列出可用模型的逻辑
    # echo "配置文件 '$CONFIG_FILE' 中可用的模型名称包括:"
    # grep -o '^[^=]*' "$CONFIG_FILE" | sed 's/ //g' # 简单示例
    exit 1
fi

# 获取模型路径
query_model_path=$(get_model_path "$query_model_name" "$CONFIG_FILE")
response_model_path=$(get_model_path "$response_model_name" "$CONFIG_FILE")

# 检查模型路径是否获取成功
if [ -z "$query_model_path" ]; then
    echo "错误: 未能在 '$CONFIG_FILE' 中找到模型 '$query_model_name' 的路径。"
    exit 1
fi
if [ -z "$response_model_path" ]; then
    echo "错误: 未能在 '$CONFIG_FILE' 中找到模型 '$response_model_name' 的路径。"
    exit 1
fi
echo "使用 Query Model: $query_model_name (路径: $query_model_path)"
echo "使用 Response Model: $response_model_name (路径: $response_model_path)"
echo "使用 Backend: $inference_backend"

# --- 计算和检查 ---
TOTAL_RANGE_SIZE=$((GLOBAL_END - GLOBAL_START + 1))

if [ "$TASK_LENGTH" -le 0 ]; then
    echo "错误：任务长度 ($TASK_LENGTH) 必须大于 0。"
    exit 1
fi

if [ "$NUM_TASKS" -le 0 ]; then
    echo "错误：任务数量 ($NUM_TASKS) 必须大于 0。"
    exit 1
fi


if [ "$TASK_LENGTH" -gt "$TOTAL_RANGE_SIZE" ]; then
    echo "警告：任务长度 ($TASK_LENGTH) 大于总范围大小 ($TOTAL_RANGE_SIZE)。将只生成一个任务。"
    NUM_TASKS=1
fi

# 计算间隔大小 (逻辑与之前类似)
AVAILABLE_START_POINTS=$((GLOBAL_END - GLOBAL_START - TASK_LENGTH + 1))
if [ "$AVAILABLE_START_POINTS" -lt 0 ]; then
     AVAILABLE_START_POINTS=0
fi

INTERVAL_SIZE=0
if [ "$NUM_TASKS" -gt 1 ]; then
    if [ "$AVAILABLE_START_POINTS" -gt 0 ]; then
        INTERVAL_SIZE=$(( AVAILABLE_START_POINTS / (NUM_TASKS - 1) ))
    else
        INTERVAL_SIZE=0
        echo "警告：总范围只能容纳一个任务的起始点。所有 $NUM_TASKS 个任务将从 $GLOBAL_START 开始，导致重叠。"
    fi
    if [ "$INTERVAL_SIZE" -lt 1 ] && [ "$AVAILABLE_START_POINTS" -gt 0 ]; then
        INTERVAL_SIZE=1
        echo "警告：计算出的间隔小于1，强制设置为1。任务可能高度重叠。"
    fi
elif [ "$NUM_TASKS" -eq 1 ]; then
    INTERVAL_SIZE=0
fi

# --- 收集所有 start 和 end 值 ---
all_starts=() # 用于存储所有 start 值的数组
all_ends=()   # 用于存储所有 end 值的数组

echo "正在计算任务区间..."
for i in $(seq 0 $((NUM_TASKS - 1))); do
    # 计算当前任务的起始位置
    current_start=$((GLOBAL_START + i * INTERVAL_SIZE))
    if [ "$i" -eq 0 ]; then
        current_start=$GLOBAL_START # 确保第一个从 GLOBAL_START 开始
    fi

    # 防止起始点超出范围
    max_start=$((GLOBAL_END - TASK_LENGTH + 1))
    if [ "$current_start" -gt "$max_start" ]; then
        echo "信息：任务 ${i} 的计算起始点 ${current_start} 超出允许的最大起始点 ${max_start}。调整为 ${max_start}。"
        current_start=$max_start
    fi

    # 计算当前任务的结束位置
    current_end=$((current_start + TASK_LENGTH - 1))

    # 确保结束位置不超过 GLOBAL_END
    if [ ${current_end} -gt ${GLOBAL_END} ]; then
         echo "警告：任务 ${i} 计算出的结束位置 ${current_end} 超过了全局结束位置 ${GLOBAL_END}。调整为 ${GLOBAL_END}。"
         current_end=${GLOBAL_END}
    fi

    # 确保 start <= end
    if [ ${current_start} -gt ${current_end} ]; then
        echo "错误：调整后任务 ${i} 的起始位置 ${current_start} 大于结束位置 ${current_end}。跳过此无效区间。"
        continue
    fi
    
    target_dir="${output_dir}/${query_model_name}-${response_model_name}/${TURN}/${current_start}-${current_end}"
    # if [ -d "$target_dir" ] && [ -n "$(find "$target_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]; then
    #     echo "跳过任务 ${i} (范围 ${current_start}-${current_end}): 目录 '${target_dir}' 已存在且非空。"
    #     continue # 跳到下一个循环迭代
    # fi
    # 将有效的 start 和 end 添加到各自的数组中
    all_starts+=("$current_start")
    all_ends+=("$current_end")
done

# --- 将 start 和 end 数组转换为逗号分隔的字符串参数 ---
if [ ${#all_starts[@]} -gt 0 ]; then # 检查是否生成了有效区间
    # 使用 printf 和 %s, 来连接数组元素，最后用 % 来移除末尾逗号
    starts_arg=$(printf "%s," "${all_starts[@]}")
    starts_arg="${starts_arg%,}" # 移除末尾的逗号

    ends_arg=$(printf "%s," "${all_ends[@]}")
    ends_arg="${ends_arg%,}" # 移除末尾的逗号
else
    starts_arg=""
    ends_arg=""
fi

# --- 调用 Python 脚本一次 ---
if [ -n "$starts_arg" ] && [ -n "$ends_arg" ]; then # 检查字符串是否非空
    echo "准备调用 Python 脚本，生成的区间数量: ${#all_starts[@]}"
    echo "传递的 --start 参数: $starts_arg"
    echo "传递的 --end 参数: $ends_arg"

    python "$PYTHON_SCRIPT_PATH" \
        --dataset_path "$dataset_path" \
        --query_model_name "$query_model_name" \
        --query_model_path "$query_model_path" \
        --response_model_name "$response_model_name" \
        --response_model_path "$response_model_path" \
        --output_dir "$output_dir" \
        --start "$starts_arg" \
        --end "$ends_arg" \
        --turn "$TURN" \
        --cache_dir "$cache_dir" \
        --inference_backend "$inference_backend"

    echo "Python 脚本调用完成。"

else
    echo "错误：未能生成任何有效的任务区间。未调用 Python 脚本。"
    exit 1
fi