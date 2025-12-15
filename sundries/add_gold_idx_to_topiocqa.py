import csv
import json
from tqdm import tqdm
import argparse

def main(tsv_file_path, input_json_path, output_with_index_path):
    """
    处理 TSV 和 JSON 文件，匹配 ground_truth_ctx 并输出更新后的 JSON。

    参数:
    tsv_file_path (str): TSV 文件的路径。
    input_json_path (str): 输入 JSON 文件的路径。
    output_with_index_path (str): 输出 JSON 文件的路径。
    """

    print(f"读取 TSV 文件：{tsv_file_path}")
    text_list = []

    try:
        with open(tsv_file_path, 'r', encoding='utf-8') as file:
            tsv_reader = csv.reader(file, delimiter='\t')
            try:
                header = next(tsv_reader)
            except StopIteration:
                print(f"错误：TSV 文件 {tsv_file_path} 为空或没有表头。")
                return
            
            try:
                text_index = header.index("text")
            except ValueError:
                print(f"错误：TSV 文件 {tsv_file_path} 的表头中未找到 'text' 列。")
                return

            for row in tsv_reader:
                if len(row) > text_index:
                    text_list.append(row[text_index])
                else:
                    print(f"警告：TSV 文件中的某一行数据列数少于 'text' 列的索引，已跳过。行内容: {row}")

    except FileNotFoundError:
        print(f"错误：TSV 文件未找到：{tsv_file_path}")
        return
    except Exception as e:
        print(f"读取 TSV 文件时发生错误：{e}")
        return

    print(f"加载输入 JSON 文件：{input_json_path}")
    try:
        with open(input_json_path, "r", encoding="utf-8") as f:
            input_list = json.load(f)
    except FileNotFoundError:
        print(f"错误：输入 JSON 文件未找到：{input_json_path}")
        return
    except json.JSONDecodeError:
        print(f"错误：输入 JSON 文件格式无效：{input_json_path}")
        return
    except Exception as e:
        print(f"加载输入 JSON 文件时发生错误：{e}")
        return

    wiki_dict = {text: idx for idx, text in enumerate(text_list)}

    print("匹配 ground_truth_ctx 的下标...")
    unmatched_count = 0

    for item in tqdm(input_list, desc="Processing input list"):
        item["document"] = "wiki"
        ground_truth_ctx = item.get("ground_truth_ctx", {})
        ctx = ground_truth_ctx.get("ctx", "")

        idx = wiki_dict.get(ctx, -1)
        ground_truth_ctx["index"] = idx
        if idx == -1:
            unmatched_count += 1

    print(f"未匹配的 ground_truth_ctx 数量: {unmatched_count}")

    try:
        with open(output_with_index_path, "w", encoding="utf-8") as f:
            json.dump(input_list, f, ensure_ascii=False, indent=4)
        print(f"更新后的数据已成功保存到：{output_with_index_path}")
    except Exception as e:
        print(f"写入输出 JSON 文件时发生错误：{e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="处理维基数据并更新 JSON 文件。")
    parser.add_argument("tsv_file", help="包含维基片段的 TSV 文件的路径。")
    parser.add_argument("input_json", help="输入的 JSON 文件的路径。")
    parser.add_argument("output_json", help="输出的带有索引的 JSON 文件的路径。")

    args = parser.parse_args()

    main(args.tsv_file, args.input_json, args.output_json)