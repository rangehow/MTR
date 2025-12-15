import argparse
import pandas as pd
from datasets import load_from_disk, DatasetDict, Dataset
from scipy.stats import spearmanr, pearsonr, skew, kurtosis
import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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
    返回包含这两列分数的 DataFrame、数据集简称和使用的 split，如果出错则返回 None, None, None。
    """
    dataset_short_name = os.path.basename(hf_path)
    print(f"  正在加载 HF 数据集: {dataset_short_name} (来自: {hf_path})")
    try:
        loaded_data = load_from_disk(hf_path)
        dataset_to_process = None
        split_used = "N/A"

        if isinstance(loaded_data, DatasetDict):
            found_split = False
            for split_name in preferred_splits:
                if split_name in loaded_data:
                    dataset_to_process = loaded_data[split_name]
                    split_used = split_name
                    print(f"    '{dataset_short_name}': 使用 split '{split_used}'")
                    found_split = True
                    break
            if not found_split:
                if loaded_data: 
                    first_split_name = list(loaded_data.keys())[0]
                    dataset_to_process = loaded_data[first_split_name]
                    split_used = first_split_name
                    print(f"    警告: '{dataset_short_name}' 未找到首选 split。使用第一个可用 split: '{split_used}'")
                else:
                    print(f"    错误: '{dataset_short_name}' 中的 DatasetDict 为空。")
                    return None, None, None
        elif isinstance(loaded_data, Dataset):
            dataset_to_process = loaded_data
            split_used = getattr(dataset_to_process, 'split', 'main') 
        else:
            print(f"    错误: 从 '{hf_path}' 加载的对象不是 Dataset 或 DatasetDict (类型: {type(loaded_data)})。")
            return None, None, None

        hf_df = dataset_to_process.to_pandas()
        
        required_cols = ['faithful_score', 'quality_score']
        missing_cols = [col for col in required_cols if col not in hf_df.columns]
        if missing_cols:
            print(f"    错误: 来自 '{dataset_short_name}' (split: {split_used}) 的数据集缺少列: {missing_cols}")
            return None, None, None
            
        return hf_df[required_cols], dataset_short_name, split_used

    except Exception as e:
        print(f"    错误: 加载或处理 HF 数据集 '{hf_path}' 时出错: {e}")
        import traceback
        traceback.print_exc(file=sys.stderr) 
        return None, None, None

        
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
    返回包含这两列分数的 DataFrame、数据集简称和使用的 split，如果出错则返回 None, None, None。
    """
    dataset_short_name = os.path.basename(hf_path)
    print(f"  正在加载 HF 数据集: {dataset_short_name} (来自: {hf_path})")
    try:
        loaded_data = load_from_disk(hf_path)
        dataset_to_process = None
        split_used = "N/A"

        if isinstance(loaded_data, DatasetDict):
            found_split = False
            for split_name in preferred_splits:
                if split_name in loaded_data:
                    dataset_to_process = loaded_data[split_name]
                    split_used = split_name
                    print(f"    '{dataset_short_name}': 使用 split '{split_used}'")
                    found_split = True
                    break
            if not found_split:
                if loaded_data: 
                    first_split_name = list(loaded_data.keys())[0]
                    dataset_to_process = loaded_data[first_split_name]
                    split_used = first_split_name
                    print(f"    警告: '{dataset_short_name}' 未找到首选 split。使用第一个可用 split: '{split_used}'")
                else:
                    print(f"    错误: '{dataset_short_name}' 中的 DatasetDict 为空。")
                    return None, None, None
        elif isinstance(loaded_data, Dataset):
            dataset_to_process = loaded_data
            split_used = getattr(dataset_to_process, 'split', 'main') 
        else:
            print(f"    错误: 从 '{hf_path}' 加载的对象不是 Dataset 或 DatasetDict (类型: {type(loaded_data)})。")
            return None, None, None

        hf_df = dataset_to_process.to_pandas()
        
        required_cols = ['faithful_score', 'quality_score']
        missing_cols = [col for col in required_cols if col not in hf_df.columns]
        if missing_cols:
            print(f"    错误: 来自 '{dataset_short_name}' (split: {split_used}) 的数据集缺少列: {missing_cols}")
            return None, None, None
            
        return hf_df[required_cols], dataset_short_name, split_used

    except Exception as e:
        print(f"    错误: 加载或处理 HF 数据集 '{hf_path}' 时出错: {e}")
        import traceback
        traceback.print_exc(file=sys.stderr) 
        return None, None, None

def analyze_and_visualize_distributions(human_scores, llm_scores, score_type, score_range, plot_dir):
    """
    分析并可视化人类和LLM分数的分布差异。
    """
    print(f"\n--- 分数分布模式分析 ('{score_type}') ---")
    
    # 清理数据
    human_scores_clean = human_scores.dropna()
    llm_scores_clean = llm_scores.dropna()
    
    if len(human_scores_clean) < 2 or len(llm_scores_clean) < 2:
        print("警告: 有效数据点不足，无法进行分布分析。")
        return

    # 1. 统计指标
    print("  统计指标对比:")
    print(f"    指标          |   人类 (CSV)   |   聚合 LLM")
    print(f"    ----------------|----------------|----------------")
    print(f"    标准差 (Std Dev) |   {human_scores_clean.std():<14.4f} |   {llm_scores_clean.std():<14.4f}")
    print(f"    偏度 (Skewness)  |   {skew(human_scores_clean):<14.4f} |   {skew(llm_scores_clean):<14.4f}")
    print(f"    峰度 (Kurtosis)  |   {kurtosis(human_scores_clean):<14.4f} |   {kurtosis(llm_scores_clean):<14.4f}")
    print("-" * 50)

    # 2. 极端分数频率
    min_score, max_score = score_range
    human_min_freq = (human_scores_clean == min_score).mean()
    human_max_freq = (human_scores_clean == max_score).mean()
    llm_min_freq = (llm_scores_clean == min_score).mean()
    llm_max_freq = (llm_scores_clean == max_score).mean()
    
    print("  极端分数频率对比:")
    print(f"    分数频率      |   人类 (CSV)   |   聚合 LLM")
    print(f"    ----------------|----------------|----------------")
    print(f"    最低分 ({min_score}) 频率 |   {human_min_freq:<14.2%} |   {llm_min_freq:<14.2%}")
    print(f"    最高分 ({max_score}) 频率 |   {human_max_freq:<14.2%} |   {llm_max_freq:<14.2%}")
    print("-" * 50)

    # 3. 可视化
    plt.figure(figsize=(12, 7))
    sns.histplot(human_scores_clean, color="skyblue", label="Human (CSV) Scores", kde=True, stat="density", linewidth=0)
    sns.histplot(llm_scores_clean, color="salmon", label="Aggregated LLM Scores", kde=True, stat="density", linewidth=0)
    
    plt.title(f'Score Distribution Comparison for "{score_type}"', fontsize=16)
    plt.xlabel("Score", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.legend()
    plt.grid(axis='y', alpha=0.5)

    if not os.path.exists(plot_dir):
        os.makedirs(plot_dir)
    
    plot_filename = os.path.join(plot_dir, f"score_distribution_{score_type.lower()}.png")
    plt.savefig(plot_filename)
    plt.close()
    
    print(f"  分数分布对比图已保存至: {plot_filename}")

def main():
    parser = argparse.ArgumentParser(description="计算多个HF数据集的行平均分，并与CSV文件进行相关性分析及平均分报告。")
    parser.add_argument("csv_file_path", type=str, help="CSV 文件的路径。")
    parser.add_argument("hf_dataset_paths", type=str, nargs='+', help="一个或多个 Hugging Face 本地数据集的路径。")
    parser.add_argument("--hf_preferred_splits", type=str, nargs='+', default=['train', 'validation', 'test'],
                        help="如果HF路径指向DatasetDict，则按此顺序尝试使用这些split名称。")
    # --- 新增参数 ---
    parser.add_argument("--plot-dir", type=str, default="plots", help="保存生成图表的目录。")
    parser.add_argument("--score-range", type=int, nargs=2, default=[1, 5], metavar=('MIN', 'MAX'),
                        help="用于计算极端分数频率的分数范围 (例如: 1 5)。")


    args = parser.parse_args()

    # ... [原始代码的第1步和第2步保持不变] ...
    # 1. 加载 CSV 文件
    print(f"--- 正在加载 CSV 文件: {args.csv_file_path} ---")
    try:
        df_csv = pd.read_csv(args.csv_file_path)
        csv_cols_needed = ['Faithful', 'Quality']
        if not all(col in df_csv.columns for col in csv_cols_needed):
            print(f"错误: CSV 文件 '{args.csv_file_path}' 缺少必要的列: {csv_cols_needed}")
            sys.exit(1)
        
        df_csv['Faithful_numeric'] = pd.to_numeric(df_csv['Faithful'], errors='coerce')
        df_csv['Quality_numeric'] = pd.to_numeric(df_csv['Quality'], errors='coerce')
        num_rows_csv = len(df_csv)
        print(f"CSV 文件 '{os.path.basename(args.csv_file_path)}' 加载成功。形状: {df_csv.shape} (期望行数: {num_rows_csv})")

    except Exception as e:
        print(f"错误: 读取 CSV 文件 '{args.csv_file_path}' 时出错: {e}")
        sys.exit(1)

    # 2. 加载所有 HF 数据集，计算独立相关性，并收集分数用于聚合
    print(f"\n--- 正在加载、处理 HF 数据集并计算独立相关性 ---")
    all_hf_faithful_scores_list = []
    all_hf_quality_scores_list = []
    successfully_processed_hf_count = 0

    for hf_path in args.hf_dataset_paths:
        scores_df, hf_short_name, hf_split_used = get_scores_from_hf_dataset(hf_path, preferred_splits=args.hf_preferred_splits)
        
        if scores_df is None: # Error occurred, message already printed by get_scores_from_hf_dataset
            print(f"  由于错误，跳过数据集 '{os.path.basename(hf_path)}' 的独立分析和聚合。")
            continue

        if len(scores_df) != num_rows_csv:
            print(f"  警告: 数据集 '{hf_short_name}' (split: {hf_split_used}) 有 {len(scores_df)} 行, 但 CSV 有 {num_rows_csv} 行。跳过此数据集的独立分析和聚合。")
            continue
        
        # 将分数转换为数值类型以供使用
        current_hf_faithful_numeric = pd.to_numeric(scores_df['faithful_score'], errors='coerce')
        current_hf_quality_numeric = pd.to_numeric(scores_df['quality_score'], errors='coerce')

        # --- 新增：计算单个 HF 数据集与 CSV 的相关性 ---
        print(f"\n--- 相关性分析 (独立 HF '{hf_short_name}' vs CSV) ---")
        section_name_prefix = f"独立_{hf_short_name}_vs_CSV"
        calculate_and_print_correlations(
            current_hf_faithful_numeric,
            df_csv['Faithful_numeric'],
            f"HF '{hf_short_name}' faithful_score",
            "CSV 'Faithful'",
            dataset_name=section_name_prefix
        )
        calculate_and_print_correlations(
            current_hf_quality_numeric,
            df_csv['Quality_numeric'],
            f"HF '{hf_short_name}' quality_score",
            "CSV 'Quality'",
            dataset_name=section_name_prefix
        )
        # --- 独立相关性计算结束 ---

        all_hf_faithful_scores_list.append(current_hf_faithful_numeric)
        all_hf_quality_scores_list.append(current_hf_quality_numeric)
        successfully_processed_hf_count += 1
        print(f"  已处理并添加 '{hf_short_name}' (split: {hf_split_used}) 到聚合列表。")


    if successfully_processed_hf_count == 0:
        print("\n错误: 没有 HF 数据集被成功处理或其行数与 CSV 不匹配。无法继续进行聚合分析。")
        sys.exit(1)
    
    print(f"\n成功处理并对齐了 {successfully_processed_hf_count} 个 HF 数据集 (与 CSV 的 {num_rows_csv} 行对齐)，将进行聚合分析。")

    # 3. 计算 HF 数据集的行平均分
    print("\n--- 正在计算 HF 数据集的行平均分 (聚合) ---")
    df_all_faithful = pd.concat(all_hf_faithful_scores_list, axis=1)
    df_all_quality = pd.concat(all_hf_quality_scores_list, axis=1)
    avg_hf_faithful_score_series = df_all_faithful.mean(axis=1)
    avg_hf_quality_score_series = df_all_quality.mean(axis=1)
    
    df_aggregated_hf_scores = pd.DataFrame({
        'average_hf_faithful_score': avg_hf_faithful_score_series,
        'average_hf_quality_score': avg_hf_quality_score_series
    })

    # 4. 计算并打印总体平均分
    print("\n--- 总体平均分 (聚合分析) ---")
    # ... [原始代码的平均分打印部分] ...
    avg_csv_faithful = df_csv['Faithful_numeric'].mean() 
    avg_csv_quality = df_csv['Quality_numeric'].mean()
    print(f"CSV 平均 'Faithful': {avg_csv_faithful:.4f} (基于 {df_csv['Faithful_numeric'].notna().sum()} 个有效条目)")
    print(f"CSV 平均 'Quality':  {avg_csv_quality:.4f} (基于 {df_csv['Quality_numeric'].notna().sum()} 个有效条目)")

    avg_agg_hf_faithful = df_aggregated_hf_scores['average_hf_faithful_score'].mean()
    avg_agg_hf_quality = df_aggregated_hf_scores['average_hf_quality_score'].mean()
    print(f"聚合 HF 平均 'faithful_score': {avg_agg_hf_faithful:.4f} (基于 {df_aggregated_hf_scores['average_hf_faithful_score'].notna().sum()} 个有效条目)")
    print(f"聚合 HF 平均 'quality_score':  {avg_agg_hf_quality:.4f} (基于 {df_aggregated_hf_scores['average_hf_quality_score'].notna().sum()} 个有效条目)")


    # 5. 计算聚合 HF 分数与 CSV 分数之间的相关性
    print("\n--- 相关性分析 (聚合后的 HF vs CSV) ---")
    # ... [原始代码的相关性计算部分] ...
    calculate_and_print_correlations(
        df_aggregated_hf_scores['average_hf_faithful_score'],
        df_csv['Faithful_numeric'],
        "聚合 HF 'average_faithful_score'",
        "CSV 'Faithful'",
        dataset_name="聚合HF_vs_CSV"
    )

    calculate_and_print_correlations(
        df_aggregated_hf_scores['average_hf_quality_score'],
        df_csv['Quality_numeric'],
        "聚合 HF 'average_quality_score'",
        "CSV 'Quality'",
        dataset_name="聚合HF_vs_CSV"
    )

    # --- 6. 新增：深度分布模式分析 ---
    analyze_and_visualize_distributions(
        human_scores=df_csv['Faithful_numeric'],
        llm_scores=df_aggregated_hf_scores['average_hf_faithful_score'],
        score_type='Faithful',
        score_range=args.score_range,
        plot_dir=args.plot_dir
    )
    analyze_and_visualize_distributions(
        human_scores=df_csv['Quality_numeric'],
        llm_scores=df_aggregated_hf_scores['average_hf_quality_score'],
        score_type='Quality',
        score_range=args.score_range,
        plot_dir=args.plot_dir
    )

    print("\nPython 脚本处理完成。")

if __name__ == "__main__":
    try:
        import pandas, datasets, scipy, numpy, matplotlib, seaborn
    except ImportError as e:
        print(f"错误：缺少必要的 Python 库。请安装 pandas, datasets, scipy, numpy, matplotlib, seaborn。")
        print(f"例如: pip install pandas datasets scipy numpy matplotlib seaborn pyarrow")
        print(f"具体错误: {e}")
        sys.exit(1)
    main()