#!/bin/bash
source /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/.bashrc
mamba activate faiss
cd /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/eval
# --- 配置 ---
embedding_output_path='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/embedding'
index_output_path='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/index'
# --- Embedding Model Arrays ---
# 使用 declare -a 明确声明为数组（可选，但更清晰）

declare -a embedding_model_name=(
    # "gte-Qwen2-7B-instruct"
    # "stella_en_400m_v5"
    # "DocChat-Context"
    "bge-large-en-v1.5"
    # "modernbert-base"
    # "chatqa-modernbert-base"
    # "mtr-modernbert-base"
    "ChatQA-Context"
)

# --- Dataset Arrays ---
declare -a dataset_name=(
    # "mtr"
    # "doc2dial"
    # "qrecc"
    # "quac"
    # "topiocqa"
    "mtr_finance_filtered"
    "mtr_finance_unfiltered"
)

# --- 准备逗号分隔的数据集字符串 (这些对于每次 Python 调用都是相同的) ---

dataset_name_str=$(IFS=,; echo "${dataset_name[*]}")


echo "--- 开始循环执行 Embedding 脚本 ---"

# --- 使用 for 循环遍历 embedding 模型 ---
num_models=${#embedding_model_name[@]}
for (( i=0; i<num_models; i++ )); do
    # 获取当前循环的模型路径和名称
    current_model_name="${embedding_model_name[i]}"

    echo "-----------------------------------------"
    echo "--- 正在处理模型: $current_model_name ---"
    echo "-----------------------------------------"

    # --- 为当前模型执行 Python 脚本 ---
    python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/eval/document_index.py \
        --embedding_output_path "$embedding_output_path" \
        --embedding_model_name "$current_model_name" \
        --dataset_name "$dataset_name_str" \
        --index_output_path $index_output_path

    # 检查 Python 脚本的退出状态 (可选)
    if [ $? -ne 0 ]; then
        echo "警告：模型 $current_model_name 的 Python 脚本执行失败！"
        # 你可以在这里决定是继续下一个模型还是退出脚本
        # exit 1 # 如果希望在出错时停止，取消此行的注释
    fi
    echo # 输出一个空行以分隔不同模型的输出
done

echo "--- 所有模型处理完毕 ---"
echo "--- 脚本执行结束 ---"