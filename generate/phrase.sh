
cd /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/generate
source /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/.bashrc
mamba activate sglang
inference_backend='vllm'
# output_dir='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/mtr-bench-phrased'
# dataset_path='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/mtr-bench'


output_dir='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/finance_filtered_phrased'
dataset_path='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/finance_filtered-final'

phrase_model_name='Qwen3-235B-A22B-Instruct-2507'

CONFIG_FILE="models.conf"
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: 配置文件 '$CONFIG_FILE' 未找到！"
    exit 1
fi

get_model_path() {
  local name="$1"
  local file="$2"
  # 使用 grep 查找以 "name=" 开头的行 (确保精确匹配)
  # 使用 head -n 1 防止同名重复配置 (取第一个)
  # 使用 cut 提取等号后的所有内容 (路径)
  local line=$(grep "^${name}=" "$file" | head -n 1)
  if [ -n "$line" ]; then
    # 从第一个等号开始提取后面的所有内容
    echo "${line#*=}"
  else
    echo "" # 未找到则返回空字符串
  fi
}




# 获取模型路径
phrase_model_path=$(get_model_path "$phrase_model_name" "$CONFIG_FILE")


python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/generate/phrase.py \
    --phrase_model_name $phrase_model_name \
    --phrase_model_path $phrase_model_path \
    --dataset_path $dataset_path \
    --output_dir $output_dir \
    --inference_backend $inference_backend
