source /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/.bashrc
mamba activate sglang

chatrag_dataset='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/datasets/synthethisqa'
mtr_dataset='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/mtr_train'
output_dir="/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/model"


model_dir='/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/Alibaba-NLP/gte-modernbert-base/main'


# save_name='chatrag_moderbert_base'
# train_dataset_name='chatrag'


save_name='mtr_moderbert_base'
train_dataset_name='mtr'

torchrun --nproc-per-node 4 /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/train/train.py --train_dataset_name $train_dataset_name --save_name $save_name --model_dir $model_dir --chatrag_dataset $chatrag_dataset --mtr_dataset $mtr_dataset --output_dir $output_dir