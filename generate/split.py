import datasets
import os
import argparse

def parse_args():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset_path')
    parser.add_argument('--output_dir')
    return parser.parse_args()



import math

def generate_spread_segments(total_length, num_segments):
    """
    在给定的总长度 (0 到 total_length-1) 内生成多段连续的索引。

    参数:
    total_length (int): 索引范围的上限 (不包含此值, 即索引从 0 到 total_length-1)。
    num_segments (int): 需要生成的段数。

    返回:
    list[list[int]]: 一个包含多段索引的列表。每段索引本身也是一个列表。
                     如果无法生成任何段（例如范围太小或段数为0），则返回空列表。
    """
    segment_len = 8

    if num_segments <= 0 or total_length < segment_len:
        return []

    # 计算最后一个可能的段的起始位置
    # 一个段从 s 开始，占据 s 到 s + segment_len - 1
    # 所以 s + segment_len - 1 < total_length  => s < total_length - segment_len + 1
    # 即 s <= total_length - segment_len
    # 这个 s 还必须是 segment_len (8) 的倍数
    max_valid_start_value = total_length - segment_len

    if max_valid_start_value < 0: # 即使从0开始也放不下一个段
        return []

    # 最大有效起始"块"的索引 (0代表从0开始, 1代表从8开始, 等等)
    # 例如: total_length=16, segment_len=8. max_valid_start_value=8. max_block_idx = 8 // 8 = 1. (可以从0或8开始)
    # total_length=15, segment_len=8. max_valid_start_value=7. max_block_idx = 7 // 8 = 0. (只能从0开始)
    # total_length=8, segment_len=8. max_valid_start_value=0. max_block_idx = 0 // 8 = 0. (只能从0开始)
    max_block_idx = max_valid_start_value // segment_len

    segments = []

    if num_segments == 1:
        # 如果只有一个段，且空间允许 (max_block_idx >= 0 保证了这点)
        # 总是从第一个有效位置 (0) 开始
        start_index = 0 
        segments.extend(list(range(start_index, start_index + segment_len)))
        return segments

    # 对于 num_segments > 1 的情况
    # 我们要在 0 到 max_block_idx 的范围内选取 num_segments 个点，并尽可能散开
    # 这类似于 np.linspace(0, max_block_idx, num_segments)
    for i in range(num_segments):
        # 计算理想的、可能是小数的块索引
        # 当 i=0时, ideal_fractional_block = 0
        # 当 i=num_segments-1时, ideal_fractional_block = max_block_idx
        if num_segments - 1 == 0: # 理论上不会到这里，因为 num_segments=1 已处理
            ideal_fractional_block = 0
        else:
            ideal_fractional_block = i * max_block_idx / (num_segments - 1)
        
        # 四舍五入到最近的整数块索引
        # Python 3 的 round() 对 .5 会取到最近的偶数，这里用 int(x + 0.5) 实现传统四舍五入（对正数）
        chosen_block_idx = int(ideal_fractional_block + 0.5)
        
        start_index = chosen_block_idx * segment_len
        
        # 确保生成的段不会超出范围 (理论上基于max_block_idx的计算已经保证了这点)
        if start_index + segment_len <= total_length:
            segments.extend(list(range(start_index, start_index + segment_len)))
        # else:
            # 如果由于某种原因（如极端的 num_segments 和 max_block_idx 组合导致舍入问题），
            # 计算出的段超出了范围，可以选择跳过或截断。
            # 但根据当前逻辑，这不应该发生，因为 chosen_block_idx <= max_block_idx，
            # 且 max_block_idx * segment_len + segment_len <= total_length。

    return segments



if __name__ == '__main__':

    
    args = parse_args()

    test_turn=1000
    dataset = datasets.load_from_disk(args.dataset_path)
    test_index = generate_spread_segments(len(dataset),test_turn)
    all_indices_set = set(range(len(dataset)))
    test_indices_set = set(test_index) # Convert test_index to a set for efficient difference

    train_indices_set = all_indices_set - test_indices_set
    train_index = sorted(list(train_indices_set)) # Convert back to a sorted list

    # dataset = dataset.train_test_split(test_size=0.1)
    train_dataset,test_dataset = dataset.select(train_index),dataset.select(test_index)
    breakpoint()
    train_dataset.save_to_disk(os.path.join(args.output_dir,'mtr_train'))
    test_dataset.save_to_disk(os.path.join(args.output_dir,'mtr_test'))