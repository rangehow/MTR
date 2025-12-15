source /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/.bashrc
mamba activate sglang


dataset_path="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/cluster_dataset"
input_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/mtr"
cache_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/cache_trash"
start=0
end=999
model_path=/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/mistralai/Mistral-Large-Instruct-2411/main
# model_path=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/ruanjunhao04/models/Qwen2.5-1.5B-Instruct/main
tested_model_name=Mistral-Large-Instruct-2411
judge_model_name=DEBUG
turn=1
inference_backend=vllm
output_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/choice"
python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/model_choice/main.py \
    --tested_model_name "$tested_model_name" \
    --model_path "$model_path" \
    --output_dir "$output_dir" \
    --input_dir "$input_dir" \
    --start "$start" \
    --end "$end" \
    --turn "$turn" \
    --inference_backend "$inference_backend" \
    --judge_model_name $judge_model_name \
    --target "response" 