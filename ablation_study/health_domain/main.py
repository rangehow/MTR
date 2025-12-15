import os
import json
import time
import multiprocessing
from functools import partial

import datasets
import torch
import numpy as np
from torch import nn
from torch.utils.data import DataLoader
from torch.cuda import device_count
from concurrent.futures import ProcessPoolExecutor

from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, AutoConfig, DataCollatorWithPadding
from huggingface_hub import PyTorchModelHubMixin
from datasets.distributed import split_dataset_by_node
from rich import progress
from loguru import logger
from collections import Counter

# --- 您提供的原始代码部分 (稍作修改) ---

class NvidiaClassifierModel(nn.Module, PyTorchModelHubMixin):
    def __init__(self, config):
        super(NvidiaClassifierModel, self).__init__()
        self.model = AutoModel.from_pretrained(config["base_model"], torch_dtype=torch.float16)
        self.dropout = nn.Dropout(config["fc_dropout"])
        self.fc = nn.Linear(self.model.config.hidden_size, len(config["id2label"]), dtype=torch.float16)

    def forward(self, input_ids, attention_mask):
        features = self.model(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        dropped = self.dropout(features)
        outputs = self.fc(dropped)
        return torch.softmax(outputs[:, 0, :], dim=1)

def tokenize(instance, tokenizer):
    # 假设每条数据都有一个'text'字段
    # 如果您的文本字段名不同, 请在这里修改 'text'
    token = tokenizer.encode(instance['text'], truncation=True, max_length=512)
    return {'input_ids': token, 'length': len(token)}

def generate_tag_by_classifier(model_path, dataset_slice, rank, world_size, _progress, task_id):
    """
    工作进程函数，在单个GPU上运行模型推理。
    注意：此函数现在接收一个已经排序和分割好的数据集切片。
    """
    device = torch.device(f'cuda:{rank}')
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = NvidiaClassifierModel.from_pretrained(model_path).to(device)
    model.eval()
    
    # 移除内部排序，因为数据已在主进程中全局排序
    dataset_processed = dataset_slice.remove_columns([col for col in dataset_slice.column_names if col not in ['input_ids', 'attention_mask']])
    collate_fn = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    
    # 可根据显存大小调整 batch_size
    batch_size = 128
    dataloader = DataLoader(dataset_processed, batch_size=batch_size, collate_fn=collate_fn, pin_memory=True, num_workers=0)

    gpu_batch_results = []
    with torch.inference_mode():
        total_batches = len(dataloader)
        for i, batch in enumerate(dataloader):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            gpu_batch_results.append(torch.argmax(outputs, dim=1).cpu())
            if _progress:
                 _progress[task_id] = {"progress": i + 1, "total": total_batches}
    
    # 将多个批次的结果拼接成一个Tensor
    return torch.cat(gpu_batch_results)


# --- 新的主逻辑函数 ---

def classify_and_filter_dataset(
    dataset_path: str, 
    model_path: str, 
    output_path: str,
    target_domain: str = "Health"
):
    """
    完整流程函数：加载数据、分类、筛选并保存。
    """
    logger.info("开始执行分类和筛选任务...")
    
    # 1. 加载模型配置和分词器
    logger.info(f"从 {model_path} 加载配置和分词器...")
    config = AutoConfig.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # 2. 加载和预处理数据集
    logger.info(f"从 {dataset_path} 加载数据集...")
    dataset = datasets.load_from_disk(dataset_path)
    
    logger.info("对数据集进行分词...")
    # 使用多进程加速分词
    tokenized_dataset = dataset.map(
        partial(tokenize, tokenizer=tokenizer), 
        num_proc=max(1, os.cpu_count() // 2), 
        load_from_cache_file=False
    )
    
    # 移除原始文本列以节省内存
    tokenized_dataset = tokenized_dataset.remove_columns([c for c in dataset.column_names if c != "text"])

    logger.info("按文本长度对数据集进行全局排序以优化推理效率...")
    # 全局排序是关键，确保后续结果能正确对齐
    sorted_dataset = tokenized_dataset.sort('length')

    # 3. 设置多GPU并行推理
    num_processes = device_count()
    if num_processes == 0:
        raise RuntimeError("未找到可用的CUDA设备，请检查环境。")
    logger.info(f"找到 {num_processes} 个可用GPU，开始并行推理...")

    with progress.Progress(
        "[progress.description]{task.description}",
        progress.BarColumn(),
        "[progress.percentage]{task.percentage:>3.0f}%",
        progress.TimeRemainingColumn(),
        progress.TimeElapsedColumn(),
        refresh_per_second=1,
    ) as progress_bar:
        futures = []
        with multiprocessing.Manager() as manager:
            _progress = manager.dict()
            overall_progress_task = progress_bar.add_task("[green]多GPU推理进度:", total=num_processes)
            
            with ProcessPoolExecutor(max_workers=num_processes) as executor:
                for i in range(num_processes):
                    # 将排序后的数据集按GPU数量分割
                    dataset_slice = split_dataset_by_node(sorted_dataset, rank=i, world_size=num_processes)
                    task_id = progress_bar.add_task(f"[cyan]GPU {i}", visible=False)
                    # 注意：传递的是 dataset_slice
                    future = executor.submit(
                        generate_tag_by_classifier, 
                        model_path, 
                        dataset_slice, 
                        i, 
                        num_processes, 
                        _progress, 
                        task_id
                    )
                    futures.append(future)

                while (n_finished := sum(future.done() for future in futures)) < len(futures):
                    progress_bar.update(overall_progress_task, completed=n_finished)
                    for task_id, update_data in _progress.items():
                        latest, total = update_data["progress"], update_data["total"]
                        progress_bar.update(task_id, completed=latest, total=total, visible=latest < total)
                    time.sleep(0.1)
                
                progress_bar.update(overall_progress_task, completed=len(futures), description="[bold green]推理完成 ✓")

    # 4. 收集并整合结果
    logger.info("正在收集所有GPU的预测结果...")
    results_from_gpus = [future.result() for future in futures]
    all_predictions = torch.cat(results_from_gpus, dim=0).tolist()
    
    # 检查预测结果数量是否与数据集大小匹配
    if len(all_predictions) != len(sorted_dataset):
        logger.error(f"预测结果数量 ({len(all_predictions)}) 与数据集大小 ({len(sorted_dataset)}) 不匹配！")
        return

    logger.info(f"已获得 {len(all_predictions)} 条预测结果。")

    # 5. 将预测结果添加回数据集并筛选
    logger.info("将预测标签添加为新列...")
    classified_dataset = sorted_dataset.add_column("predicted_label_id", all_predictions)
    
    # 打印类别分布统计（可选）
    predicted_domains = Counter(config.id2label[class_idx] for class_idx in all_predictions)
    logger.info(f"全量数据分类统计: {json.dumps(dict(predicted_domains), indent=2, ensure_ascii=False)}")
    
    # 获取 "Health" 对应的ID
    if target_domain not in config.label2id:
        logger.error(f"目标领域 '{target_domain}' 不在模型的标签中。可用标签: {list(config.label2id.keys())}")
        return
    
    health_label_id = config.label2id[target_domain]
    logger.info(f"目标领域 '{target_domain}' 对应的ID为: {health_label_id}")
    
    logger.info(f"开始筛选领域为 '{target_domain}' 的数据...")
    health_subset = classified_dataset.filter(
        lambda example: example['predicted_label_id'] == health_label_id,
        num_proc=max(1, os.cpu_count() // 2) # 多进程加速筛选
    )
    
    logger.info(f"筛选完成，共找到 {len(health_subset)} 条 '{target_domain}' 数据。")

    # 6. 保存结果
    logger.info(f"正在将筛选后的子集保存到本地路径: {output_path}")
    health_subset.save_to_disk(output_path)
    logger.info(f"[bold green]任务成功完成！筛选出的数据集已保存在 {output_path}[/bold green]")


if __name__ == '__main__':
    # --- 请在这里配置您的路径 ---
    # 1. 分类器模型所在的目录
    CLASSIFIER_MODEL_PATH = "/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/nvidia/domain-classifier/main"
    
    # 2. 需要被筛选的Hugging Face数据集目录
    INPUT_DATASET_PATH = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/processed_dataset"
    
    # 3. 筛选出的 "Health" 子集要保存到的本地路径 (请确保此目录不存在或为空)
    OUTPUT_HEALTH_SUBSET_PATH = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/mtr-data-dumps/health_document_subset"

    # --- 执行主函数 ---
    classify_and_filter_dataset(
        dataset_path=INPUT_DATASET_PATH,
        model_path=CLASSIFIER_MODEL_PATH,
        output_path=OUTPUT_HEALTH_SUBSET_PATH,
        target_domain="Health"
    )