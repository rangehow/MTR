source /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/.bashrc
mamba activate sglang


dataset_path="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/cluster_dataset"
input_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/mtr"
cache_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/cache_trash"
start=0
end=999
coral_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/coral_hf"
# model_path=/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/THUDM/GLM-4-32B-0414/main
model_path=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/ruanjunhao04/models/Qwen2.5-1.5B-Instruct/main
judge_model_name=DEBUG
turn=1
inference_backend=vllm
chatrag_benchmark_dir='/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/BERT_TRAINING_SERVICE/platform/dataset/nvidia/ChatRAG-Bench/main'

output_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/chatrag"
python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/analysis_of_previous_benchmark/main.py \
    --model_path "$model_path" \
    --output_dir "$output_dir" \
    --inference_backend "$inference_backend" \
    --judge_model_name $judge_model_name \
    --target "query" \
    --chatrag-bench-dir $chatrag_benchmark_dir\
    --coral-dir $coral_dir