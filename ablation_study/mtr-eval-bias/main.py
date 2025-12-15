# -------------------------------------------------------------------
# Step 0: Import necessary libraries
# -------------------------------------------------------------------
import pandas as pd
import datasets
import numpy as np
import pingouin as pg  # 确保 pingouin 已导入

# -------------------------------------------------------------------
# Step 1: Load the dataset and convert to a Pandas DataFrame
# (这部分代码保持不变)
# -------------------------------------------------------------------
print("--- Step 1: Loading Dataset ---")
DATASET_PATH = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/chatrag/Command-a_qrecc"
# DATASET_PATH = ""
dataset = datasets.load_from_disk(DATASET_PATH)
df = dataset.to_pandas()
print(f"Dataset '{DATASET_PATH}' loaded successfully!")
print(f"Dataset size: {df.shape[0]} rows, {df.shape[1]} columns")
print("-" * 50)

# -------------------------------------------------------------------
# Step 2: Extract question and response lengths
# (这部分代码保持不变)
# -------------------------------------------------------------------
print("\n--- Step 2: Extracting Question and Response Lengths ---")
def get_content_length(messages, role):
    try:
        for message in messages:
            if isinstance(message, dict) and message.get('role') == role:
                content = message.get('content')
                return len(str(content)) if content else 0
        return None
    except TypeError:
        return None
df['question_length'] = df['messages'].apply(lambda x: get_content_length(x, 'user'))
df['response_length'] = df['messages'].apply(lambda x: get_content_length(x, 'assistant'))
print("Successfully created 'question_length' and 'response_length' columns.")
print("-" * 50)

# -------------------------------------------------------------------
# Step 3: Data inspection and cleaning
# (这部分代码保持不变)
# -------------------------------------------------------------------
print("\n--- Step 3: Data Inspection and Cleaning ---")
columns_of_interest = [
    'question_length', 
    'response_length', 
    'faithful_score', 
    'quality_score', 
    'answerable_score', 
    'tag_score'
]
analysis_df = df[columns_of_interest].dropna()
print(f"Cleaned dataset size for analysis: {analysis_df.shape[0]} rows")
print("\nDescriptive statistics:")
print(analysis_df.describe())
print("-" * 50)

# -------------------------------------------------------------------
# Step 4: Calculate Correlation Matrix with P-values (最终修正)
# -------------------------------------------------------------------
print("\n--- Step 4: Calculating Correlation with P-values ---")

# 关键修正：使用 pg.rcorr(dataframe) 而不是 dataframe.rcorr()
# 这将返回一个带有MultiIndex列的DataFrame，结构为 ('r', ...), ('p-val', ...)
corr_results = pg.rcorr(analysis_df, method='pearson')

# (可选) 打印原始结果以验证其结构
print("Raw output from pg.rcorr():")
print(corr_results)
print("-" * 50)

