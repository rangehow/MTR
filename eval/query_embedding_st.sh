#!/bin/bash

# --- 配置 ---
embedding_output_path='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/embedding'
# 定义一个清晰的分隔符，确保它不会出现在您的名称或路径中
# 使用 ::: 作为分隔符，比单个冒号更不容易冲突
DELIMITER=":::"

# --- Embedding Model Info (Name${DELIMITER}Path 格式) ---
declare -a embedding_model_info=(
    # "gte-Qwen2-7B-instruct${DELIMITER}/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/Alibaba-NLP/gte-Qwen2-7B-instruct/main"
    # "stella_en_400m_v5${DELIMITER}/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/dunzhang/stella_en_400M_v5/main"
    # "DocChat-Context${DELIMITER}/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/cerebras/Dragon-DocChat-Query-Encoder/main"
    "bge-large-en-v1.5${DELIMITER}/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/models/bge-large-en-v1.5"
    # "modernbert-base${DELIMITER}/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/Alibaba-NLP/gte-modernbert-base/main"
    # "chatqa-modernbert-base${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/model/chatrag_moderbert_base/checkpoint-52"
    # "mtr-modernbert-base${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/model/mtr_moderbert_base/checkpoint-48"
    "ChatQA-Context${DELIMITER}/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/nvidia/dragon-multiturn-query-encoder/main"
)

# --- Dataset Info (Name${DELIMITER}Path 格式) ---
declare -a dataset_info=(
    # "mtr${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/mtr_test"
    # "topiocqa${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/topiocqa"
    # "doc2dial${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/doc2dial"
    # "qrecc${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/qrecc"
    # "quac${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/quac"
    "mtr_finance_filtered${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/finance_filtered-final"
    "mtr_finance_unfiltered${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/finance_unfiltered-final"
)

# --- 准备逗号分隔的数据集字符串 (这些对于每次 Python 调用都是相同的) ---
# 我们需要从 dataset_info 中提取名称和路径，然后构建逗号分隔的字符串
dataset_path_list=""
dataset_name_list=""

for ds_info_str in "${dataset_info[@]}"; do
    # 使用 Bash 参数扩展来分割字符串，更安全高效
    ds_name="${ds_info_str%%${DELIMITER}*}"
    ds_path="${ds_info_str#*${DELIMITER}}"

    if [ -z "$dataset_name_list" ]; then
        dataset_name_list="$ds_name"
        dataset_path_list="$ds_path"
    else
        dataset_name_list="${dataset_name_list},$ds_name"
        dataset_path_list="${dataset_path_list},$ds_path"
    fi
done

echo "--- 开始循环执行 Embedding 脚本 ---"

# --- 使用 for 循环遍历 embedding 模型 ---
# (删除了不必要的长度检查，因为我们现在直接迭代 embedding_model_info)

for model_info_str in "${embedding_model_info[@]}"; do
    # 使用 Bash 参数扩展来分割字符串
    current_model_name="${model_info_str%%${DELIMITER}*}"
    current_model_path="${model_info_str#*${DELIMITER}}"

    echo "-----------------------------------------"
    echo "--- 正在处理模型: $current_model_name ---"
    echo "    路径: $current_model_path"
    echo "    数据集名称: $dataset_name_list"
    echo "    数据集路径: $dataset_path_list"
    echo "-----------------------------------------"

    # --- 为当前模型执行 Python 脚本 ---
    python query_embedding_st.py \
        --embedding_output_path "$embedding_output_path" \
        --embedding_model_path "$current_model_path" \
        --embedding_model_name "$current_model_name" \
        --dataset_path "$dataset_path_list" \
        --dataset_name "$dataset_name_list"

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