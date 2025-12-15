import argparse
import pandas as pd
from datasets import load_from_disk, DatasetDict, Dataset
from scipy.stats import spearmanr, pearsonr
import sys
import os
import numpy as np

def calculate_and_print_correlations(series1, series2, name1, name2, dataset_name=""):
    """计算并打印两个 Series 之间的斯皮尔曼和皮尔斯相关系数。"""
    prefix = f"[{dataset_name}] " if dataset_name else ""

    if series1.empty or series2.empty:
        print(f"{prefix}错误: 一个或两个输入 Series 为空 ('{name1}' len: {len(series1)}, '{name2}' len: {len(series2)}). 无法计算相关性。")
        return

    if len(series1) != len(series2):
        print(f"{prefix}错误: 列 '{name1}' (长度 {len(series1)}) 和 '{name2}' (长度 {len(series2)}) 的长度不匹配。请确保数据行一一对应。")
        return

    s1_numeric = pd.to_numeric(series1, errors='coerce')
    s2_numeric = pd.to_numeric(series2, errors='coerce')

    valid_s1 = s1_numeric.notna()
    valid_s2 = s2_numeric.notna()
    combined_valid = valid_s1 & valid_s2

    s1_final = s1_numeric[combined_valid]
    s2_final = s2_numeric[combined_valid]
    
    num_valid_samples = len(s1_final)

    if num_valid_samples < 2:
        print(f"{prefix}警告: 在处理并对齐后，'{name1}' 和 '{name2}' 之间共同有效数据点 ({num_valid_samples}) 少于2个。无法计算相关性。")
        return

    spearman_corr, spearman_p = np.nan, np.nan # Initialize with NaN
    pearson_corr, pearson_p = np.nan, np.nan

    try:
        spearman_corr, spearman_p = spearmanr(s1_final, s2_final)
        print(f"{prefix}斯皮尔曼 (Spearman) 相关系数 - '{name1}' vs '{name2}': {spearman_corr:.4f} (p-value: {spearman_p:.4e}, 基于 {num_valid_samples} 个样本)")
    except Exception as e:
        print(f"{prefix}计算 '{name1}' vs '{name2}' 的斯皮尔曼相关系数时发生错误: {e}")

    try:
        if len(s1_final.unique()) < 2 or len(s2_final.unique()) < 2:
             print(f"{prefix}皮尔斯 (Pearson) 相关系数   - '{name1}' vs '{name2}': 无法计算，一列或两列值恒定 (基于 {num_valid_samples} 个样本)。")
        else:
            pearson_corr, pearson_p = pearsonr(s1_final, s2_final)
            print(f"{prefix}皮尔斯 (Pearson) 相关系数   - '{name1}' vs '{name2}': {pearson_corr:.4f} (p-value: {pearson_p:.4e}, 基于 {num_valid_samples} 个样本)")
    except Exception as e:
        print(f"{prefix}计算 '{name1}' vs '{name2}' 的皮尔斯相关系数时发生错误: {e}")

def get_scores_from_hf_dataset(hf_path, preferred_splits=['train', 'validation', 'test']):
    """
    加载 HF 数据集，提取 'faithful_score' 和 'quality_score'。
    如果它是 DatasetDict，则尝试获取首选的 split。
    返回包含这两列分数的 DataFrame，如果出错则返回 None。
    """
    dataset_short_name = os.path.basename(hf_path)
    print(f"  正在加载 HF 数据集: {dataset_short_name} (来自: {hf_path})")
    try:
        loaded_data = load_from_disk(hf_path)
        dataset_to_process = None
        split_used = "N/A"

        if isinstance(loaded_data, DatasetDict):
            # print(f"    '{dataset_short_name}' 是一个 DatasetDict。正在查找 splits: {preferred_splits}")
            found_split = False
            for split_name in preferred_splits:
                if split_name in loaded_data:
                    dataset_to_process = loaded_data[split_name]
                    split_used = split_name
                    print(f"    '{dataset_short_name}': 使用 split '{split_used}'")
                    found_split = True
                    break
            if not found_split:
                if loaded_data: # 如果有 splits 但没有一个是 preferred
                    first_split_name = list(loaded_data.keys())[0]
                    dataset_to_process = loaded_data[first_split_name]
                    split_used = first_split_name
                    print(f"    警告: '{dataset_short_name}' 未找到首选 split。使用第一个可用 split: '{split_used}'")
                else:
                    print(f"    错误: '{dataset_short_name}' 中的 DatasetDict 为空。")
                    return None
        elif isinstance(loaded_data, Dataset):
            # print(f"    '{dataset_short_name}' 是一个 Dataset。")
            dataset_to_process = loaded_data
            split_used = getattr(dataset_to_process, 'split', 'main') # Try to get split name if available
        else:
            print(f"    错误: 从 '{hf_path}' 加载的对象不是 Dataset 或 DatasetDict (类型: {type(loaded_data)})。")
            return None

        hf_df = dataset_to_process.to_pandas()
        
        required_cols = ['tag_score']
        missing_cols = [col for col in required_cols if col not in hf_df.columns]
        if missing_cols:
            print(f"    错误: 来自 '{dataset_short_name}' (split: {split_used}) 的数据集缺少列: {missing_cols}")
            return None
            
        return hf_df[required_cols]

    except Exception as e:
        print(f"    错误: 加载或处理 HF 数据集 '{hf_path}' 时出错: {e}")
        import traceback
        traceback.print_exc(file=sys.stderr) # Print full traceback for debugging
        return None

def main():
    parser = argparse.ArgumentParser(description="计算多个HF数据集的行平均分，并与CSV文件进行相关性分析及平均分报告。")
    parser.add_argument("csv_file_path", type=str, help="CSV 文件的路径。")
    parser.add_argument("hf_dataset_paths", type=str, nargs='+', help="一个或多个 Hugging Face 本地数据集的路径。")
    parser.add_argument("--hf_preferred_splits", type=str, nargs='+', default=['train', 'validation', 'test'],
                        help="如果HF路径指向DatasetDict，则按此顺序尝试使用这些split名称。")

    args = parser.parse_args()

    # 1. 加载 CSV 文件
    print(f"--- 正在加载 CSV 文件: {args.csv_file_path} ---")
    try:
        df_csv = pd.read_csv(args.csv_file_path)
        csv_cols_needed = ['document_correctness']
        if not all(col in df_csv.columns for col in csv_cols_needed):
            print(f"错误: CSV 文件 '{args.csv_file_path}' 缺少必要的列: {csv_cols_needed}")
            sys.exit(1)
        
        df_csv['document_correctness'] = pd.to_numeric(df_csv['document_correctness'], errors='coerce')
        num_rows_csv = len(df_csv)
        print(f"CSV 文件 '{os.path.basename(args.csv_file_path)}' 加载成功。形状: {df_csv.shape} (期望行数: {num_rows_csv})")

    except Exception as e:
        print(f"错误: 读取 CSV 文件 '{args.csv_file_path}' 时出错: {e}")
        sys.exit(1)

    # 2. 加载所有 HF 数据集并收集分数
    print(f"\n--- 正在加载和处理 {len(args.hf_dataset_paths)} 个 HF 数据集 ---")
    all_hf_faithful_scores_list = []
    all_hf_quality_scores_list = []
    successfully_processed_hf_count = 0

    for hf_path in args.hf_dataset_paths:
        scores_df = get_scores_from_hf_dataset(hf_path, preferred_splits=args.hf_preferred_splits)
        if scores_df is not None:
        #     if len(scores_df) != num_rows_csv:
        #         print(f"  警告: 数据集 '{os.path.basename(hf_path)}' 有 {len(scores_df)} 行, 但 CSV 有 {num_rows_csv} 行。跳过此数据集的聚合。")
        #         continue
            

            all_hf_quality_scores_list.append(pd.to_numeric(scores_df['tag_score'][:len(df_csv)], errors='coerce'))
            successfully_processed_hf_count += 1
        else:
            print(f"  由于错误，跳过数据集 '{os.path.basename(hf_path)}'。")

    if successfully_processed_hf_count == 0:
        print("\n错误: 没有 HF 数据集被成功处理或其行数与 CSV 不匹配。无法继续。")
        sys.exit(1)
    
    print(f"\n成功处理并对齐了 {successfully_processed_hf_count} 个 HF 数据集 (与 CSV 的 {num_rows_csv} 行对齐)。")

    # 3. 计算 HF 数据集的行平均分
    print("\n--- 正在计算 HF 数据集的行平均分 ---")
    # 将 Series列表 连接成 DataFrame，然后计算行均值
    # .mean(axis=1) 会在计算时自动忽略 NaN (skipna=True 是默认值)
    df_all_tag = pd.concat(all_hf_quality_scores_list, axis=1)

    # 为连接后的列提供唯一的名称，便于调试
    df_all_tag.columns = [f"tag_hf_{i}" for i in range(df_all_tag.shape[1])]

    avg_hf_tag_score_series = df_all_tag.mean(axis=1)

    
    print(f"已计算行平均 'faithful_score' (长度: {len(avg_hf_tag_score_series)})")

    df_aggregated_hf_scores = pd.DataFrame({
        'avg_hf_tag_score_series': avg_hf_tag_score_series,

    })

    # 4. 计算并打印总体平均分
    print("\n--- 总体平均分 ---")
    # CSV 平均分
    avg_csv_tag = df_csv['document_correctness'].mean() # mean() 默认忽略 NaN
    
    print(f"CSV 平均 'Quality':  {avg_csv_tag:.4f} (基于 {df_csv['document_correctness'].notna().sum()} 个有效条目)")

    # 聚合后的 HF 平均分
    avg_agg_hf_tag = df_aggregated_hf_scores['avg_hf_tag_score_series'].mean()
    print(f"聚合 HF 平均 'faithful_score': {avg_agg_hf_tag:.4f} (基于 {df_aggregated_hf_scores['avg_hf_tag_score_series'].notna().sum()} 个有效条目)")
    breakpoint()
    # 5. 计算聚合 HF 分数与 CSV 分数之间的相关性
    print("\n--- 相关性分析 (聚合后的 HF vs CSV) ---")
    calculate_and_print_correlations(
        df_aggregated_hf_scores['avg_hf_tag_score_series'],
        df_csv['document_correctness'],
        "聚合 HF 'average_faithful_score'",
        "CSV 'Faithful'",
        dataset_name="聚合HF_vs_CSV"
    )



    print("\nPython 脚本处理完成。")

if __name__ == "__main__":
    try:
        import pandas
        import datasets
        import scipy
        import numpy
    except ImportError as e:
        print(f"错误：缺少必要的 Python 库。请安装 pandas, datasets, scipy, numpy。")
        print(f"例如: pip install pandas datasets scipy numpy pyarrow")
        print(f"具体错误: {e}")
        sys.exit(1)
    main()