import argparse

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='加载数据集')
    
    parser.add_argument('--dataset_path', 
                       type=str, 
                       required=True,
                       help='数据集路径或名称（如 imdb 或 ./local/path）')
    
    parser.add_argument('--save_dir', 
                       type=str, 
                       required=True,
                       help='数据集路径或名称（如 imdb 或 ./local/path）')
    
    parser.add_argument('--max_length', 
                       type=int, 
                       default=2048,
                       help='数据集路径或名称（如 imdb 或 ./local/path）')
    
    parser.add_argument('--quality_model_path')
    parser.add_argument('--fineweb_model_path')
    
    return parser.parse_args()