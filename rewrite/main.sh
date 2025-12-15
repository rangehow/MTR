inference_backend='vllm'
output_dir='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/mtr-rewrite'
dataset_path='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/mtr_test'

# 将模型名称改成数组
rewrite_model_names=('Qwen2.5-3B-Instruct' 
'Qwen2.5-7B-Instruct' 
'Qwen2.5-14B-Instruct'
'Qwen2.5-32B-Instruct'
'Qwen2.5-72B-Instruct'
)  # 可以按需增加模型名称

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

# 遍历模型名称数组并执行对应操作
for rewrite_model_name in "${rewrite_model_names[@]}"; do
    # 获取模型路径
    rewrite_model_path=$(get_model_path "$rewrite_model_name" "$CONFIG_FILE")
  
    if [ -z "$rewrite_model_path" ]; then
        echo "Error: 找不到模型 '$rewrite_model_name' 的路径！"
        continue
    fi
  
    # 执行 Python 脚本
    python /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/rewrite/main.py \
        --rewrite_model_name $rewrite_model_name \
        --rewrite_model_path $rewrite_model_path \
        --dataset_path $dataset_path \
        --output_dir $output_dir \
        --inference_backend $inference_backend
done
