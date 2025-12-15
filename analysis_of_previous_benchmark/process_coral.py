import json
import argparse
import datasets

def parse_args():

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_dir')
    parser.add_argument('--document_dir')
    parser.add_argument('--output_dir')
    return parser.parse_args()

if __name__=='__main__':
    args = parse_args()
    data = json.load(open(args.dataset_dir))

    document = datasets.load_dataset('json',data_files=args.document_dir)['train']
    document = document.rename_column("ref_id", "document_idx").rename_column("ref_string", "ctx")
    all_data = []
    for item in data:
        convs = item['turns']
        previous_messages=[]
        for turn in convs:
            previous_messages +=[{'content':turn['question'],'role':'user'},{'role':'assistant','content':turn['response']}]
            # 为了简单，我们只验证具有唯一gold document的数据。
            if len(turn['golden_docs_pids'])==1:
                temp_data={}
                temp_data['messages'] = previous_messages.copy()

                temp_data['ground_truth_document_idx'] = turn['golden_docs_pids']
                golden_docs_pid=turn['golden_docs_pids'][0]
                target_idx = golden_docs_pid-1
                temp_data['ground_truth_ctx'] = document[target_idx]

                # 从gold_document附近找7个组成共8个document给tag score用。
                num_ctxs_to_fetch = 8
                
                start_idx = target_idx - (num_ctxs_to_fetch // 2 - 1)
                end_idx = start_idx + num_ctxs_to_fetch

                # 调整边界：如果起始索引小于0
                if start_idx < 0:
                    start_idx = 0
                    end_idx = num_ctxs_to_fetch # 结束索引相应调整为所需数量
                # 调整边界：如果结束索引超出总数 (在检查起始边界之后)
                elif end_idx > len(document):
                    end_idx = len(document) # 结束索引设为总数
                    start_idx = len(document) - num_ctxs_to_fetch # 起始索引相应回退


                temp_data['ctxs'] = document.select(range(start_idx,end_idx)).to_list()
                all_data.append(temp_data)    

    dataset = datasets.Dataset.from_list(all_data)
    dataset.save_to_disk(args.output_dir)