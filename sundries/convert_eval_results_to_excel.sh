#!/bin/bash

# 设置 -e 参数，如果任何命令失败，脚本就会立即退出
set -e

# 定义Python脚本的名称
PYTHON_SCRIPT="convert_eval_results_to_excel.py"

# 检查Python脚本是否存在
if [ ! -f "$PYTHON_SCRIPT" ]; then
    echo "错误: Python脚本 '$PYTHON_SCRIPT' 未找到！请确保它与此shell脚本在同一目录。"
    exit 1
fi



# --- 示例 2: 指定不同的输入文件夹和输出文件名 ---
echo "--- 示例 2: 指定不同的输入文件夹和输出文件名 ---"
# 假设你的JSON文件在名为 'my_results_folder' 的子文件夹中
# 并且你想将结果输出到 'summary_report.xlsx'
# 注意: 你需要先创建 'my_results_folder' 并放入JSON文件进行测试
# mkdir -p my_results_folder
# cp results_*.json my_results_folder/ # 复制一些测试文件

# 示例命令 (请根据你的实际文件夹和文件名修改)
python "$PYTHON_SCRIPT" --input-dir /mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/eval_results --output-file summary_report.xlsx
echo "" # 换行

# 为了让这个示例在没有额外文件夹时也能运行，我们稍微修改一下
# 假设你有一些文件是 stats_*.json 格式
# echo "--- 示例 3: 指定不同的文件前缀和输出文件名 ---"
# # 你可以手动创建一些 stats_model_dataset.json 文件来测试这个例子
# # cp results_bge-large-en-v1.5_mtr-rewrite-7B.json stats_bge-large-en-v1.5_mtr-rewrite-7B.json # 创建一个示例文件
# python "$PYTHON_SCRIPT" --file-prefix stats_ --output-file model_dataset_results_stats.xlsx
# echo ""

echo "Shell 脚本执行完毕。"