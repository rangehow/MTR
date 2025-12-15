source /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/.bashrc
mamba activate sglang

# wiki_2025_dump="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/BERT_TRAINING_SERVICE/platform/dataset/NeuML/wikipedia-20250123/main"
finance_100k="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/IndustryCorpus2_finance_economics_100k"
finance_1m=/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/IndustryCorpus2_finance_economics_1m

# save_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/processed_dataset"
finance_save_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/processed_finance"

QUALITY_MODEL_PATH="/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/nvidia/quality-classifier-deberta/main"
FINEWEB_MODEL_PATH="/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/nvidia/nemocurator-fineweb-nemotron-4-edu-classifier/main"
python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/data_process/main.py --dataset_path $finance_1m --save_dir $finance_save_dir --quality_model_path $QUALITY_MODEL_PATH --fineweb_model_path $FINEWEB_MODEL_PATH