# source /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/.bashrc
# mamba activate sglang

# embedding_model_dir='/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/intfloat/multilingual-e5-large-instruct/main'
embedding_model_dir=/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/Qwen/Qwen3-Embedding-8B/main


python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/embedding/main.py --embedding_model $embedding_model_dir --model_name gte-qwen3-8b --embedding_output_dir /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/embedding_health --processed_dataset_path /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/health_document_subset --topk 100 --index_output_dir /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/index_health --cluster_dataset_output_dir /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/cluster_dataset_health --cluster_size 8


# python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/embedding/main.py --embedding_model $embedding_model_dir --model_name me5-large --embedding_output_dir /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/embedding --processed_dataset_path /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/processed_dataset --topk 50 --index_output_dir /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/index --cluster_dataset_output_dir /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/cluster_dataset --cluster_size 8