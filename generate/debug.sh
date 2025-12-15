source /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/.bashrc
mamba activate sglang


dataset_path="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/cluster_dataset"
output_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/mtr"
cache_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/cache_trash"
start=8000
end=8399
query_model_path=/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/Qwen/Qwen2.5-1.5B-Instruct/main
response_model_path=/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/Qwen/Qwen2.5-1.5B-Instruct/main
query_model_name=Command-a
response_model_name=Gemma-3-27b-it
turn=2
inference_backend=vllm
python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/generate/main.py \
  --dataset_path "$dataset_path" \
  --query_model_name "$query_model_name" \
  --query_model_path "$query_model_path" \
  --response_model_name $response_model_name \
  --response_model_path $response_model_path \
  --output_dir "$output_dir" \
  --start "$start" \
  --end "$end" \
  --turn "$turn" \
  --cache_dir "$cache_dir" \
  --inference_backend "$inference_backend" \