dataset_dir='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/coral/test/new_test_conversation.json'
document_dir='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/coral/passage_corpus.json'
output_dir='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/new_coral_hf'
python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/analysis_of_previous_benchmark/process_coral.py --dataset_dir $dataset_dir --document_dir $document_dir --output_dir $output_dir