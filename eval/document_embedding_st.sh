#!/bin/bash
source /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/.bashrc
mamba activate sglang
cd /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/eval

# --- 配置 ---
embedding_output_path='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/embedding'
# 定义一个清晰的分隔符，确保它不会出现在您的名称或路径中
# 使用 ::: 作为分隔符，比单个冒号更不容易冲突
DELIMITER=":::"

# --- Embedding Model Info (Name${DELIMITER}Path 格式) ---
declare -a embedding_model_info=(
    # "gte-Qwen2-7B-instruct${DELIMITER}/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/Alibaba-NLP/gte-Qwen2-7B-instruct/main"
    # "stella_en_400m_v5${DELIMITER}/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/dunzhang/stella_en_400M_v5/main"
    # "DocChat-Context${DELIMITER}/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/cerebras/Dragon-DocChat-Context-Encoder/main"
    "bge-large-en-v1.5${DELIMITER}/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/models/bge-large-en-v1.5"
    # "modernbert-base${DELIMITER}/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/Alibaba-NLP/gte-modernbert-base/main"
    # "chatqa-modernbert-base${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/model/chatrag_moderbert_base/checkpoint-52"
    # "mtr-modernbert-base${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/model/mtr_moderbert_base/checkpoint-48"
    "ChatQA-Context${DELIMITER}/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/nvidia/dragon-multiturn-context-encoder/main"
)

# --- Dataset Info (Name${DELIMITER}Path 格式) ---
declare -a dataset_info=(
    # "doc2dial${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/doc2dial_document"
    # "qrecc${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/qrecc_document"
    # "quac${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/quac_document"
    # "mtr${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/processed_dataset"
    # "topiocqa${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/topiocqa_document"
    "mtr_finance_filtered${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/processed_finance_filtered"
    "mtr_finance_unfiltered${DELIMITER}/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/processed_finance_unfiltered"
)

# --- 准备逗号分隔的数据集字符串 ---
# 1. 从 dataset_info 解析出单独的路径和名称数组
declare -a temp_dataset_paths=()
declare -a temp_dataset_names=()

for item in "${dataset_info[@]}"; do
    # 解析名称: ${string%%delimiter*} (删除从右边起的第一个 delimiter 及其后的所有内容)
    current_dataset_name="${item%%${DELIMITER}*}"
    # 解析路径: ${string#*delimiter} (删除从左边起的第一个 delimiter 及其前的所有内容)
    current_dataset_path="${item#*${DELIMITER}}"
    
    temp_dataset_names+=("$current_dataset_name")
    temp_dataset_paths+=("$current_dataset_path")
done

# 2. 将解析出的数组转换为逗号分隔的字符串
dataset_path_str=$(IFS=,; echo "${temp_dataset_paths[*]}")
dataset_name_str=$(IFS=,; echo "${temp_dataset_names[*]}")

# 可选：检查 dataset_path_str 和 dataset_name_str 是否正确生成
# echo "Debug: dataset_path_str = $dataset_path_str"
# echo "Debug: dataset_name_str = $dataset_name_str"

# --- 检查 embedding_model_info 是否为空 (如果需要至少一个模型) ---
if [ ${#embedding_model_info[@]} -eq 0 ]; then
    echo "错误：没有定义任何 embedding 模型信息 (embedding_model_info为空)！"
    exit 1
fi
# --- 检查 dataset_info 是否为空 (如果需要至少一个数据集) ---
if [ ${#dataset_info[@]} -eq 0 ]; then
    echo "错误：没有定义任何数据集信息 (dataset_info为空)！"
    exit 1
fi


echo "--- 开始循环执行 Embedding 脚本 ---"

# --- 使用 for 循环遍历 embedding 模型 ---
for model_entry in "${embedding_model_info[@]}"; do
    # 解析当前模型的名称和路径
    current_model_name="${model_entry%%${DELIMITER}*}"
    current_model_path="${model_entry#*${DELIMITER}}"

    echo "-----------------------------------------"
    echo "--- 正在处理模型: $current_model_name ---"
    echo "     路径: $current_model_path"
    echo "-----------------------------------------"

    # --- 为当前模型执行 Python 脚本 ---
    python document_embedding_st.py \
        --embedding_output_path "$embedding_output_path" \
        --embedding_model_path "$current_model_path" \
        --embedding_model_name "$current_model_name" \
        --dataset_path "$dataset_path_str" \
        --dataset_name "$dataset_name_str"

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