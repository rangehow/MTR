#!/bin/bash

# 定义文件路径变量
TSV_FILE="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/dataset/full_wiki_segments.tsv"
INPUT_JSON="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/dataset/ChatRAG-Bench/main/data/topiocqa/dev.json"
OUTPUT_JSON="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/dataset/ChatRAG-Bench/main/data/topiocqa/modified_dev.json"

# 检查 Python 脚本是否存在
PYTHON_SCRIPT="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/sundries/add_gold_idx_to_topiocqa.py"
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "错误: Python 脚本 '$PYTHON_SCRIPT' 未找到。"
    echo "请确保它与此 shell 脚本在同一目录中，或者提供正确的路径。"
    exit 1
fi

# 执行 Python 脚本并传递参数
echo "开始执行 Python 脚本..."
python "$PYTHON_SCRIPT" "$TSV_FILE" "$INPUT_JSON" "$OUTPUT_JSON"

# 检查 Python 脚本的退出状态
if [ $? -eq 0 ]; then
    echo "Python 脚本执行成功。"
else
    echo "Python 脚本执行失败。"
fi