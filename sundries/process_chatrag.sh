#!/bin/bash

# Define your paths here
CHATRAG_BENCH_BASE_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/ruanjunhao04/dataset/ChatRAG-Bench/main"
OUTPUT_DATASETS_BASE_DIR="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets"
TOPIOCQA_MODIFY_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/dataset/ChatRAG-Bench/main/data/topiocqa/modified_dev.json"
topiocqa_doc_dir="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/dataset/full_wiki_segments.tsv"
# Ensure the output directory exists (optional, Python script can also create subdirs if needed)
# mkdir -p "${OUTPUT_DATASETS_BASE_DIR}" # Python os.makedirs will handle subdirectories

# Path to your python interpreter (if not in PATH or you want a specific one)
# PYTHON_EXE="/path/to/your/python3"


# Name of your python script
PYTHON_SCRIPT=/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/sundries/process_chatrag.py

echo "Running Python script: ${PYTHON_SCRIPT}"
echo "ChatRAG Bench Path: ${CHATRAG_BENCH_BASE_DIR}"
echo "Output Datasets Path: ${OUTPUT_DATASETS_BASE_DIR}"

# Execute the python script with the arguments
python ${PYTHON_SCRIPT} \
    --chatrag_bench_path "${CHATRAG_BENCH_BASE_DIR}" \
    --output_datasets_path "${OUTPUT_DATASETS_BASE_DIR}"\
    --topiocqa_modify_dir $TOPIOCQA_MODIFY_DIR \
    --topiocqa_doc_dir $topiocqa_doc_dir

echo "Script finished."