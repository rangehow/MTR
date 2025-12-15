#!/bin/bash

# 确保脚本在遇到错误时退出
set -e

# --- 配置 ---
CSV_FILE="scores_qrecc.csv"

HF_DATASET_PATHS=(
    "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/chatrag/Athene-V2-Chat_qrecc"
    "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/chatrag/Gemma-3-27b-it_qrecc"
    "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/chatrag/GLM-4-32B-0414_qrecc"
    "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/chatrag/Llama-4-Scout-17B-16E-Instruct_qrecc"
    "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/chatrag/Mistral-Large-Instruct-2411_qrecc"
    "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/chatrag/Qwen2.5-72B-Instruct_qrecc"
    "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/chatrag/Command-a_qrecc"
)

PYTHON_SCRIPT="main.py" # 使用新的 Python 脚本名称
PYTHON_EXECUTABLE="python3"

# 可选: HuggingFace DatasetDict split 偏好 (传递给 Python 脚本)
# 如果你的 HF 数据集是 DatasetDicts，并且你想一致地使用例如 'train' split
# 你可以通过 --hf_preferred_splits 参数传递。Python 脚本的默认值是 ['train', 'validation', 'test']
HF_SPLIT_ARGS="--hf_preferred_splits train" # 示例: 只用 'train'，或者 "train validation test" 按顺序尝试
# HF_SPLIT_ARGS="" # 如果默认值可以，或者数据集不是 DatasetDict，则留空

# --- 配置结束 ---

# 检查 Python 脚本是否存在
if [ ! -f "${PYTHON_SCRIPT}" ]; then
    echo "错误: Python 脚本 '${PYTHON_SCRIPT}' 未找到！"
    exit 1
fi

# 检查 CSV 文件是否存在
if [ ! -f "${CSV_FILE}" ]; then
    echo "错误: CSV 文件 '${CSV_FILE}' 未找到！"
    exit 1
fi

# 检查 HF_DATASET_PATHS 是否为空
if [ ${#HF_DATASET_PATHS[@]} -eq 0 ]; then
    echo "错误: Hugging Face 数据集路径列表 (HF_DATASET_PATHS) 为空！"
    exit 1
fi

# 验证所有 HF 数据集路径是否至少是目录 (Python 脚本会做更详细的加载检查)
for hf_path in "${HF_DATASET_PATHS[@]}"; do
    if [ ! -d "${hf_path}" ]; then
        echo "警告: Hugging Face 数据集目录 '${hf_path}' 未找到！脚本将尝试继续，但 Python 端可能会失败。"
        # 如果希望严格检查，可以在这里退出: exit 1
    fi
done

echo "========================================"
echo "开始聚合评估..."
echo "CSV 文件: ${CSV_FILE}"
echo "Hugging Face 数据集数量: ${#HF_DATASET_PATHS[@]}"
echo "Python 脚本: ${PYTHON_SCRIPT}"
if [ -n "$HF_SPLIT_ARGS" ]; then
    echo "HF Split 参数: ${HF_SPLIT_ARGS}"
fi
echo "----------------------------------------"

# 执行 Python 脚本，传递 CSV 文件路径和所有 HF 数据集路径
# HF_DATASET_PATHS 数组被展开为独立的参数
# ${HF_SPLIT_ARGS} 如果非空则被包含
# shellcheck disable=SC2086 # 我们希望 $HF_SPLIT_ARGS 被分割
${PYTHON_EXECUTABLE} "${PYTHON_SCRIPT}" "${CSV_FILE}" "${HF_DATASET_PATHS[@]}" ${HF_SPLIT_ARGS}

EXIT_CODE=$?
if [ $EXIT_CODE -ne 0 ]; then
    echo "----------------------------------------"
    echo "Python 脚本执行失败，退出码: $EXIT_CODE"
    echo "========================================"
    exit $EXIT_CODE
fi

echo "----------------------------------------"
echo "Python 脚本执行完毕。"
echo "========================================"