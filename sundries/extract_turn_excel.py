import os
import json
import pandas as pd
import glob
import argparse # For command-line arguments

def create_recall_summary_excel(folder_path, output_excel_name):
    """
    从指定文件夹中的JSON文件收集数据，并根据模型名称和轮数生成一个包含recall@20的Excel文件。

    参数:
    folder_path (str): 包含JSON数据文件的文件夹路径。
    output_excel_name (str): 输出的Excel文件名。
    """
    all_data_for_df = {} # 用于存储 {model_name: {round: recall@20}}

    # 查找文件夹下的所有文件（因为文件名就是模型名，可能没有特定扩展名）
    # 我们会在循环中尝试解析它们是否为JSON
    # 如果你知道所有文件都有.json后缀，可以使用:
    # files_to_process = glob.glob(os.path.join(folder_path, "*.json"))
    # 否则，处理文件夹下所有文件项
    
    print(f"Scanning folder: {folder_path}")
    files_in_dir = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]

    if not files_in_dir:
        print(f"文件夹 '{folder_path}' 中没有找到任何文件。")
        return

    parsed_file_count = 0
    for filename in files_in_dir:
        filepath = os.path.join(folder_path, filename)
        # 文件名即模型名 (去掉可能的.json后缀，如果你的文件名就是模型名且无后缀，这个也适用)
        model_name = os.path.splitext(filename)[0]
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            model_recalls = {} # 存储当前模型的 {round: recall@20}
            for round_key, metrics in data.items():
                if isinstance(metrics, dict) and "recall@20" in metrics:
                    try:
                        round_num = int(round_key) 
                        recall_value = metrics["recall@20"]
                        model_recalls[round_num] = recall_value
                    except ValueError:
                        print(f"警告: 文件 '{filename}' 中的轮数键 '{round_key}' 不是有效的数字。跳过此轮。")
                    except KeyError:
                         print(f"警告: 文件 '{filename}' 中轮数 '{round_key}' 的数据缺少 'recall@20'。跳过此轮。")
                # else:
                    # 顶层键不是预期的轮数数据结构
                    # print(f"信息: 文件 '{filename}' 中的键 '{round_key}' 不包含 recall@20。")

            if model_recalls:
                all_data_for_df[model_name] = model_recalls
                parsed_file_count += 1
                print(f"Processed '{filename}' (model: {model_name}) - found {len(model_recalls)} rounds.")
            # else:
                # print(f"信息: 文件 '{filename}' 中没有提取到有效的recall@20数据。")

        except json.JSONDecodeError:
            print(f"警告: 文件 '{filename}' 不是有效的JSON格式。跳过此文件。")
        except IsADirectoryError:
            print(f"警告: '{filename}' 是一个目录，跳过。") # Should not happen with os.path.isfile check
        except Exception as e:
            print(f"处理文件 '{filename}' 时发生错误: {e}。跳过此文件。")

    if not all_data_for_df:
        print("没有收集到任何数据来生成Excel文件。")
        return

    print(f"\nCollected data for {len(all_data_for_df)} models.")
    df = pd.DataFrame(all_data_for_df)
    df = df.sort_index() # Sort by round (row index)
    df.index.name = "Round"
    
    # Sort columns (model names) alphabetically for consistency
    df = df.reindex(sorted(df.columns), axis=1)
    
    try:
        df.to_excel(output_excel_name)
        print(f"成功创建Excel文件: '{output_excel_name}'，包含来自 {parsed_file_count} 个文件的数据。")
    except Exception as e:
        print(f"保存Excel文件 '{output_excel_name}' 时出错: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从JSON文件目录生成recall@20的Excel汇总表。")
    parser.add_argument(
        "--input-dir", 
        type=str, 
        required=True, 
        help="包含JSON数据文件的文件夹路径 (文件名即模型名)。"
    )
    parser.add_argument(
        "--output-excel", 
        type=str, 
        required=True, 
        help="输出的Excel文件名 (例如: summary.xlsx)。"
    )
    
    args = parser.parse_args()
    
    create_recall_summary_excel(args.input_dir, args.output_excel)