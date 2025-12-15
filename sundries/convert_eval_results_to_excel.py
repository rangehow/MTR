import os
import json
import pandas as pd
import argparse

def main():
    # --- 设置参数解析 ---
    parser = argparse.ArgumentParser(description="Batch convert JSON result files to an Excel spreadsheet.")

    parser.add_argument(
        "-i", "--input-dir",
        type=str,
        default=".",
        help="Directory containing the JSON result files. Defaults to the current directory (.)."
    )
    parser.add_argument(
        "-o", "--output-file",
        type=str,
        default="model_dataset_results.xlsx",
        help="Name of the output Excel file. Defaults to 'model_dataset_results.xlsx'."
    )
    parser.add_argument(
        "-p", "--file-prefix",
        type=str,
        default="results_",
        help="Prefix of the JSON result files to process. Defaults to 'results_'."
    )
    parser.add_argument(
        "-s", "--file-suffix",
        type=str,
        default=".json",
        help="Suffix of the JSON result files to process. Defaults to '.json'."
    )

    # 解析命令行参数
    args = parser.parse_args()

    # --- 使用解析到的参数 ---
    json_directory = args.input_dir
    output_excel_file = args.output_file
    file_prefix = args.file_prefix
    file_suffix = args.file_suffix

    # --- 脚本逻辑 ---
    data_list = []
    processed_files_count = 0

    print(f"脚本参数:")
    print(f"  输入文件夹: '{json_directory}'")
    print(f"  输出文件: '{output_excel_file}'")
    print(f"  文件前缀: '{file_prefix}'")
    print(f"  文件后缀: '{file_suffix}'")
    print("-" * 20)

    if not os.path.isdir(json_directory):
        print(f"错误: 指定的输入文件夹 '{json_directory}' 不存在或不是一个目录。")
        return # 退出脚本

    print(f"正在查找文件夹 '{json_directory}' 下的 JSON 文件...")

    # 遍历文件夹下的所有文件
    for filename in os.listdir(json_directory):
        # 检查文件是否符合命名规则
        if filename.startswith(file_prefix) and filename.endswith(file_suffix):
            file_path = os.path.join(json_directory, filename)

            # 确保是文件
            if os.path.isfile(file_path):
                print(f"正在处理文件: {filename}")
                processed_files_count += 1
                try:
                    # 打开并读取 JSON 文件
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    # 提取需要的字段
                    # 使用 .get() 方法，即使某个字段不存在也不会出错，会返回 None
                    extracted_data = {
                        'model_name': data.get('model_name'),
                        'dataset_name': data.get('dataset_name'),
                        'recall@20': data.get('recall@20'),
                        'recall@5': data.get('recall@5'),
                        'mrr@20': data.get('mrr@20'),
                        'mrr@5': data.get('mrr@5'),
                        'ndcg@20': data.get('ndcg@20'),
                        'ndcg@5': data.get('ndcg@5'),
                        # 如果未来 JSON 里有其他你想添加的指标，可以在这里继续添加
                        # data.get('new_metric_name'): data.get('new_metric_name'),
                    }
                    data_list.append(extracted_data)

                except json.JSONDecodeError:
                    print(f"警告: 文件 {filename} 不是有效的 JSON 格式，已跳过。")
                except FileNotFoundError:
                    # Should not happen after os.listdir and os.path.isfile checks
                    print(f"警告: 文件 {filename} 未找到，已跳过。")
                except Exception as e:
                    print(f"处理文件 {filename} 时发生未知错误: {e}，已跳过。")

    print(f"处理完成，共找到并尝试处理 {processed_files_count} 个符合命名规则的文件。")

    if not data_list:
        print("没有找到符合条件或成功读取的 JSON 文件来生成 Excel。")
    else:
        # 将收集到的数据转换为 Pandas DataFrame
        df = pd.DataFrame(data_list)

        # 可以选择重新排列列的顺序，使其更易读
        desired_column_order = [
            'model_name',
            'dataset_name',
            'recall@20',
            'recall@5',
            'mrr@20',
            'mrr@5',
            'ndcg@20',
            'ndcg@5'
        ]
        # 过滤掉那些在数据中可能不存在的列（虽然我们上面用了get，但防止万一）
        existing_columns = [col for col in desired_column_order if col in df.columns]
        df = df[existing_columns]


        # 将 DataFrame 写入 Excel 文件
        try:
            df.to_excel(output_excel_file, index=False) # index=False 表示不把 DataFrame 的索引写入 Excel
            print(f"成功将数据保存到 Excel 文件: {output_excel_file}")
        except Exception as e:
            print(f"写入 Excel 文件时发生错误: {e}")

if __name__ == "__main__":
    main()