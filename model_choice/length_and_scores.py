# analyze_lengths.py

import datasets
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

# --- 配置 ---
# 设置你最终保存数据集的路径
# 例如: 'output/GLM-4-32B-0414-Gemma-3-27b-it'
OUTPUT_DIR = 'output/your_judge_model-your_tested_model'
TARGET_SCORE = 'answerable_score' # 你想分析的目标分数，例如 'answerable_score', 'faithful_score' 等

# --- 加载数据 ---
print(f"正在从 '{OUTPUT_DIR}' 加载数据集...")
try:
    final_dataset = datasets.load_from_disk(OUTPUT_DIR)
    print("数据集加载成功！")
    print("数据集信息:", final_dataset)
    print("列名:", final_dataset.column_names)
except FileNotFoundError:
    print(f"错误：在路径 '{OUTPUT_DIR}' 下找不到数据集。请检查路径是否正确。")
    exit()

# 转换为 Pandas DataFrame
df = final_dataset.to_pandas()

# --- 数据清洗和准备 ---
# 确保分数和长度列是数值类型
df[TARGET_SCORE] = pd.to_numeric(df[TARGET_SCORE], errors='coerce')
df['query_length'] = pd.to_numeric(df['query_length'], errors='coerce')
df['document_length'] = pd.to_numeric(df['document_length'], errors='coerce')
df['answer_length'] = pd.to_numeric(df['answer_length'], errors='coerce')

# 删除包含NaN值的行（如果存在解析失败的样本）
df.dropna(subset=[TARGET_SCORE, 'query_length', 'document_length', 'answer_length'], inplace=True)

print(f"\n--- 针对分数 '{TARGET_SCORE}' 的分析 ---")

# --- 分析 1: 查看不同分数下，长度的描述性统计 ---
print("\n按分数分组的长度统计信息:")
# 假设你的分数是离散的（例如 1, 2, 3, 4, 5）
length_stats = df.groupby(TARGET_SCORE)[['query_length', 'document_length', 'answer_length']].agg(['mean', 'median', 'std', 'count'])
print(length_stats)


# --- 分析 2: 可视化分析 ---
# 使用箱形图（Box Plot）来观察分布
plt.style.use('seaborn-v0_8-whitegrid')

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle(f'Token长度分布 vs. {TARGET_SCORE}', fontsize=16)

# Query Length
sns.boxplot(data=df, x=TARGET_SCORE, y='query_length', ax=axes[0])
axes[0].set_title('Query Length vs. Score')
axes[0].set_xlabel(f'{TARGET_SCORE}')
axes[0].set_ylabel('Query Token Length')

# Document Length
sns.boxplot(data=df, x=TARGET_SCORE, y='document_length', ax=axes[1])
axes[1].set_title('Document Length vs. Score')
axes[1].set_xlabel(f'{TARGET_SCORE}')
axes[1].set_ylabel('Total Document Token Length')
# 由于文档长度可能很长，使用对数刻度可能看得更清楚
# axes[1].set_yscale('log') 

# Answer Length
sns.boxplot(data=df, x=TARGET_SCORE, y='answer_length', ax=axes[2])
axes[2].set_title('Answer Length vs. Score')
axes[2].set_xlabel(f'{TARGET_SCORE}')
axes[2].set_ylabel('Answer Token Length')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
# 保存图像
analysis_img_path = os.path.join(OUTPUT_DIR, f'analysis_{TARGET_SCORE}_vs_lengths.png')
plt.savefig(analysis_img_path)
print(f"\n分析图已保存至: {analysis_img_path}")
plt.show()

# --- 分析 3: 相关性分析 ---
print("\n计算分数与长度之间的皮尔逊相关系数:")
correlation_matrix = df[[TARGET_SCORE, 'query_length', 'document_length', 'answer_length']].corr()
print(correlation_matrix)

# 绘制热力图
plt.figure(figsize=(8, 6))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of Scores and Lengths')
plt.show()