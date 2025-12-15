from collections import Counter # Counter 没用到，可以去掉
import datasets
from tqdm import tqdm
import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mtr-test-path', help="Path to the dataset disk location") # 添加 help 描述
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()

 
    dataset = datasets.load_from_disk(args.mtr_test_path)


    total_array_transitions = [] # 更清晰的变量名

    for i in tqdm(range(0, len(dataset) - 7, 8), desc="Processing chunks"): # 确保至少有8个元素可以构成一个完整的块
        # 对于每个8条数据的块
        id_mapping = {}  # 存储 original_local_did 到 new_id (块内ID) 的映射
        
        # 1. 首先为块内的第一个文档分配 new_id = 1
        first_doc_original_idx = dataset[i]['ground_truth_ctx']['document_idx']
        id_mapping[first_doc_original_idx] = 1
        
        previous_remapped_id = 1 # 第一个文档在块内的新 ID
        next_available_remapped_id = 2 #下一个可用的块内新 ID

        current_chunk_transitions = []

        # 遍历块中从第二个到第八个的文档 (共7次迭代，产生7个转换)
        for j in range(i, i + 8):
            if j >= len(dataset): # 以防万一，虽然外层循环应该处理了
                break
            
            current_doc_original_idx = dataset[j]['ground_truth_ctx']['document_idx']
            current_doc_remapped_id = -1 # 初始化

            if current_doc_original_idx in id_mapping:
                # 如果这个 document_idx 之前在这个块里出现过，使用它已有的 remapped_id
                current_doc_remapped_id = id_mapping[current_doc_original_idx]
            else:
                # 如果是新的 document_idx (在这个块内)，分配 next_available_remapped_id
                id_mapping[current_doc_original_idx] = next_available_remapped_id
                current_doc_remapped_id = next_available_remapped_id
                next_available_remapped_id += 1
            
            # 记录从上一个文档的 remapped_id 到当前文档的 remapped_id 的转换
            current_chunk_transitions.append((previous_remapped_id, current_doc_remapped_id))
            
            # 更新 previous_remapped_id 以备下次迭代使用
            previous_remapped_id = current_doc_remapped_id
        
        if current_chunk_transitions: # 只有当块中至少有两个元素时才添加
            total_array_transitions.append(current_chunk_transitions)

    print(len(total_array_transitions))

    # 假设所有子列表的长度都相同，并且等于第一个子列表的长度
    # 如果子列表长度可能不同，需要更复杂的处理或者zip会截断到最短的子列表
    num_positions = len(total_array_transitions[0]) # 应该是 8

    # 用于存储每个位置的 Counter 对象
    positional_counters = []

    # 方法1: 使用 zip(*...) 来"转置"数据
    # zip(*total_array_transitions) 会将:
    # [ [t1_pos0, t1_pos1, ...], [t2_pos0, t2_pos1, ...], ... ]
    # 转换为:
    # [ (t1_pos0, t2_pos0, ...), (t1_pos1, t2_pos1, ...), ... ]
    # 每一项都是一个元组，包含了所有子列表中对应位置的元素



   
    # transitions_by_position 的每个元素是一个元组，包含了特定位置上所有的转换
    # 例如, transitions_by_position[0] 是所有 chunk_transitions 的第一个 (int,int) 元组组成的元组
    transitions_by_position = list(zip(*total_array_transitions))

    for i, pos_transitions in enumerate(transitions_by_position):
        # pos_transitions 是一个元组，如 ((0,0), (0,0), (0,1), (0,0)) for position 0
        # Counter 可以直接处理这样的可迭代对象
        position_counts = Counter(pos_transitions)
        positional_counters.append(position_counts)

        print(f"\nTransition Counts for Position {i}:")
        if not position_counts:
            print("  No transitions recorded for this position.")
            continue
        for transition, count in position_counts.most_common():
            print(f"  {transition}: {count}")

    breakpoint()