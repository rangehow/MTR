#!/bin/bash

# 脚本名称：run_summary_generator.sh
# 用途：运行Python脚本，从指定目录的JSON文件生成Excel汇总。


# 从命令行参数获取输入目录和输出文件名
INPUT_DATA_DIR='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/eval_results/each_turn'
OUTPUT_EXCEL_FILE='turn.xlsx'

# Python脚本的名称 (假设与此shell脚本在同一目录，或在PATH中)
PYTHON_SCRIPT_NAME="extract_turn_excel.py"

# 检查Python脚本是否存在
if [ ! -f "$PYTHON_SCRIPT_NAME" ]; then
    echo "错误: Python脚本 '$PYTHON_SCRIPT_NAME' 未找到。"
    echo "请确保它与此shell脚本在同一目录，或者修改脚本中的路径。"
    exit 1
fi

# 检查输入目录是否存在
if [ ! -d "$INPUT_DATA_DIR" ]; then
    echo "错误: 输入目录 '$INPUT_DATA_DIR' 不存在。"
    exit 1
fi

echo "开始处理..."
echo "输入数据文件夹: $INPUT_DATA_DIR"
echo "输出Excel文件: $OUTPUT_EXCEL_FILE"

# 运行Python脚本
python "$PYTHON_SCRIPT_NAME" --input-dir "$INPUT_DATA_DIR" --output-excel "$OUTPUT_EXCEL_FILE"

# 检查Python脚本的退出状态
if [ $? -eq 0 ]; then
    echo "处理完成。Excel文件已生成: $OUTPUT_EXCEL_FILE"
else
    echo "Python脚本执行过程中发生错误。"
fi

exit 0