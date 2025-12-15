

unfiltered_dataset="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/processed_finance"
filtered_save_path="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/processed_finance_filtered"
sample_save_path="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/processed_finance_unfiltered"

python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/data_process/final_filter.py --dataset_path ${unfiltered_dataset} --save_path ${filtered_save_path} --sample_save_path ${sample_save_path}