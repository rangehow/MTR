import os
import zipfile
from datasets import load_from_disk

# --- 配置参数 ---
DATASET_PATH = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/finance_choice/Command-a-Qwen3-235B-A22B-Instruct-2507"
SAMPLE_SIZE = 50
OUTPUT_ZIP_FILENAME = "sampled_finance_data.zip"
SAMPLED_DATASET_DIR = "sampled_finance_data"

def main():
    if not os.path.exists(DATASET_PATH):
        print(f"错误：数据集路径不存在 -> {DATASET_PATH}")
        return

    try:
        # --- 加载数据集 ---
        print(f"正在从 '{DATASET_PATH}' 加载数据集...")
        dataset = load_from_disk(DATASET_PATH)
        print(f"数据集加载成功！共有 {len(dataset)} 条记录。")

        # --- 抽样 ---
        sample_size = min(SAMPLE_SIZE, len(dataset))
        print(f"正在随机抽取 {sample_size} 条数据...")
        sampled_dataset = dataset.shuffle(seed=42).select(range(sample_size))
        print("抽样完成。")

        # --- 保存抽样数据 ---
        print(f"正在将抽样结果保存到 '{SAMPLED_DATASET_DIR}' ...")
        sampled_dataset.save_to_disk(SAMPLED_DATASET_DIR)
        print("保存完成。")

        # --- 打包整个文件夹 ---
        print(f"正在将文件夹 '{SAMPLED_DATASET_DIR}' 打包为 '{OUTPUT_ZIP_FILENAME}' ...")
        with zipfile.ZipFile(OUTPUT_ZIP_FILENAME, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(SAMPLED_DATASET_DIR):
                for file in files:
                    abs_path = os.path.join(root, file)
                    # 关键区别：rel_path 包含顶级文件夹名
                    rel_path = os.path.relpath(abs_path, start=os.path.dirname(SAMPLED_DATASET_DIR))
                    zipf.write(abs_path, rel_path)
        print(f"✅ 压缩完成：{OUTPUT_ZIP_FILENAME}")

    except Exception as e:
        print(f"❌ 处理过程中发生错误: {e}")

if __name__ == "__main__":
    main()
