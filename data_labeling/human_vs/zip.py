import random
import json
import os
import zipfile
from datasets import load_dataset, load_from_disk
from collections import defaultdict

# -----------------------------
# 数据加载
# -----------------------------
print("正在加载 qrecc 数据集...")
qrecc = load_dataset(
    "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-aipnlp/BERT_TRAINING_SERVICE/platform/dataset/nvidia/ChatRAG-Bench/main",
    "qrecc"
)["test"]["messages"]

print("正在加载 mtr 数据集...")
mtr = load_from_disk(
    "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/finance_filtered_phrased"
)["messages"]

# -----------------------------
# 1. 筛选并按轮次数量分组 (轮次 > 2)
# -----------------------------
print("正在按轮次对数据进行分组（轮次 > 2）...")

# qrecc 的轮次是奇数，直接按原样分组
qrecc_grouped = defaultdict(list)
for message in qrecc:
    if len(message) > 3:
        qrecc_grouped[len(message)].append(message)

# mtr 的轮次是偶数，我们需要去掉最后一个 message 来匹配 qrecc
mtr_grouped = defaultdict(list)
for message in mtr:
    # --- 核心修改点：去掉 mtr 的最后一个 message ---
    truncated_message = message[:-1]
    
    # 使用截断后的新长度进行判断和分组
    if len(truncated_message) > 3:
        mtr_grouped[len(truncated_message)].append(truncated_message)

# -----------------------------
# 2. 找到两个数据集中都存在的轮次数量
# -----------------------------
common_turn_counts = sorted(list(set(qrecc_grouped.keys()) & set(mtr_grouped.keys())))

if not common_turn_counts:
    print("错误：即使在对 mtr 数据进行截断后，依然没有找到轮次 > 2 且轮次数量相同的消息。")
    print(f"QReCC 可用轮次: {sorted(list(qrecc_grouped.keys()))}")
    print(f"MTR 截断后可用轮次: {sorted(list(mtr_grouped.keys()))}")
    exit()

print(f"找到的共同轮次数量: {common_turn_counts}")
for turn_count in common_turn_counts:
    print(f" - 轮次 {turn_count}: qrecc 中有 {len(qrecc_grouped[turn_count])} 条, mtr 中有 {len(mtr_grouped[turn_count])} 条 (截断后)")

# -----------------------------
# 3. 从匹配的组中随机组合 50 条
# -----------------------------
print("正在生成 50 条配对...")
pairs = []
# 避免在数据量少时重复抽样
possible_pairs = []
for turn_count in common_turn_counts:
    qrecc_samples = qrecc_grouped[turn_count]
    mtr_samples = mtr_grouped[turn_count]
    max_possible = min(len(qrecc_samples), len(mtr_samples))
    random.shuffle(mtr_samples)
    for i in range(max_possible):
        possible_pairs.append((qrecc_samples[i], mtr_samples[i], turn_count))

num_to_generate = min(50, len(possible_pairs))
if num_to_generate == 0:
    print("错误：虽然找到了共同轮次，但无法生成任何配对。")
    exit()

print(f"总共可以生成 {len(possible_pairs)} 对，将从中随机抽取 {num_to_generate} 对。")

selected_raw_pairs = random.sample(possible_pairs, num_to_generate)

for a, b, turn_count in selected_raw_pairs:
    if random.random() < 0.5:
        pairs.append({"left": a, "right": b, "human_side": "left", "turns": turn_count})
    else:
        pairs.append({"left": b, "right": a, "human_side": "right", "turns": turn_count})

# -----------------------------
# 4. 保存到文件夹
# -----------------------------
output_dir = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/ruanjunhao04/mtr/data_labeling/human_vs"
os.makedirs(output_dir, exist_ok=True)

json_path = os.path.join(output_dir, "messages.json")
with open(json_path, "w", encoding="utf-8") as f:
    json.dump(pairs, f, ensure_ascii=False, indent=2)

# 更新 README 文件以反映新的数据生成逻辑
readme_content = (
    f"{num_to_generate} 条随机组合的消息，用于人类 vs 模型盲测。\n"
    "数据生成规则：\n"
    "1. 只选用对话轮次 > 2 的数据。\n"
    "2. 'qrecc' (人类) 对话保持原样 (轮次为奇数)。\n"
    "3. 'mtr' (模型) 对话被截断，去掉了最后一个回答，使其轮次也变为奇数。\n"
    "4. 确保配对的 'left' 和 'right' 对话轮次数量完全相同。\n\n"
    "字段说明：\n"
    "left/right: 消息内容\n"
    "human_side: 哪一边是人类 ('qrecc')\n"
    "turns: 该配对的对话轮次数量\n"
)
with open(os.path.join(output_dir, "README.txt"), "w", encoding="utf-8") as f:
    f.write(readme_content)

# -----------------------------
# 5. 打包成 ZIP
# -----------------------------
zip_path = os.path.join(output_dir, "human_vs.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(json_path, arcname="messages.json")
    zf.write(os.path.join(output_dir, "README.txt"), arcname="README.txt")

print(f"\nZIP 文件生成完成：{zip_path}")