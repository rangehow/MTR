model='/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/unsloth/Llama-3.3-70B-Instruct/main'
processed_dataset_path='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/processed_dataset'
sharegpt_path='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/BERT_TRAINING_SERVICE/platform/dataset/liyucheng/ShareGPT90K/main'
domain_result_path='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile'
coral_document_dir='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/coral/passage_corpus.json'
coral_dataset_dir='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/coral/test/test_conversation.json'
domain_classifier_path=/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/nvidia/domain-classifier/main
mtr_test_path='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/mtr_test'
mtr_train_path='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/mtr_train'
python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/statistic/main.py --model $model --processed_dataset_path $processed_dataset_path --sharegpt_path $sharegpt_path --domain_classifier_path $domain_classifier_path --domain_result_path $domain_result_path --coral_document_dir $coral_document_dir --coral_dataset_dir $coral_dataset_dir --mtr_test_path $mtr_test_path --mtr_train_path $mtr_train_path