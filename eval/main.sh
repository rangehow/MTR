#!/bin/bash
source /mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/ruanjunhao04/env/.bashrc
conda activate faiss
cd /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/eval

# --- 配置 ---
embedding_output_path='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/embedding'
index_output_path='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/index'
results_save_dir='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/eval_results'
declare -a embedding_model_name=(
    "ChatQA-Context"
    # "DocChat-Context"
    # "chatqa-modernbert-base"
    # "mtr-modernbert-base"
    # "gte-Qwen2-7B-instruct"
    # "stella_en_400m_v5"
    # "modernbert-base"
    "bge-large-en-v1.5"
)

# --- Dataset "Tuples" ---
# 每个元素是一个字符串，格式为: "domain_map_path;query_dataset_path;dataset_name"
# 使用分号 (;) 作为分隔符。确保你的路径或名称中不包含分号。
declare -a dataset_configs=(
    # "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/doc2dial_document/domain_map.json;/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/doc2dial;doc2dial"
    # "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/qrecc_document/domain_map.json;/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/qrecc;qrecc"
    # "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/quac_document/domain_map.json;/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/quac;quac"
    # "full;/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/topiocqa;topiocqa"
    # "full;/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/mtr_test;mtr"
    "full;/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/finance_filtered-final;mtr_finance_filtered"
    "full;/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/finance_unfiltered-final;mtr_finance_unfiltered"
)

# --- 从 "dataset_configs" 中提取并构建各个列表 ---
declare -a temp_domain_map_paths=()
declare -a temp_query_dataset_paths=()
declare -a temp_dataset_names=()

for config_str in "${dataset_configs[@]}"; do
    # 跳过空行或被注释掉的行（如果用户在数组定义中以 # 开头注释）
    # 注意：Bash数组定义中 # 开头的行已经是注释了，这里主要是为了处理可能通过其他方式引入的空字符串
    if [[ -z "$config_str" ]]; then
        continue
    fi

    # 保存并临时修改IFS以用分号分割
    OLD_IFS="$IFS"
    IFS=';'
    # 使用read将分割后的部分读入变量
    # -r 选项防止反斜杠被解释
    read -r current_domain_map current_query_dataset current_dataset_name <<< "$config_str"
    IFS="$OLD_IFS" # 恢复IFS

    temp_domain_map_paths+=("$current_domain_map")
    temp_query_dataset_paths+=("$current_query_dataset")
    temp_dataset_names+=("$current_dataset_name")
done

# --- 准备逗号分隔的数据集字符串 (这些对于每次 Python 调用都是相同的) ---
domain_map_path_str=$(IFS=,; echo "${temp_domain_map_paths[*]}")
dataset_name_str=$(IFS=,; echo "${temp_dataset_names[*]}")
query_dataset_path_str=$(IFS=,; echo "${temp_query_dataset_paths[*]}")


echo "--- 开始循环执行 评测 脚本 ---"
echo "Domain Map Paths: $domain_map_path_str" # 调试输出
echo "Dataset Names: $dataset_name_str"       # 调试输出
echo "Query Dataset Paths: $query_dataset_path_str" # 调试输出

# --- 使用 for 循环遍历 embedding 模型 ---
num_models=${#embedding_model_name[@]}
for (( i=0; i<num_models; i++ )); do
    # 获取当前循环的模型路径和名称
    current_model_name="${embedding_model_name[i]}"

    echo "-----------------------------------------"
    echo "--- 正在处理模型: $current_model_name ---"
    echo "-----------------------------------------"

    # --- 为当前模型执行 Python 脚本 ---
    python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/eval/main.py \
        --embedding_output_path "$embedding_output_path" \
        --embedding_model_name "$current_model_name" \
        --domain_map_path "$domain_map_path_str" \
        --dataset_name "$dataset_name_str" \
        --index_output_path "$index_output_path" \
        --query_dataset_path "$query_dataset_path_str"\
        --results_save_dir $results_save_dir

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