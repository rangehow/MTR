from flask import Flask, render_template, request, redirect, url_for, jsonify
import datasets
import pandas as pd
import os
import math
import random # 确保导入 random 模块

app = Flask(__name__)

# --- 配置 ---
DATASET_PATH = r'/mnt/dolphinfs/ssd_pool/docker/user/hadoop-aipnlp/INS/ruanjunhao04/mtr/tempfile/choice/Mistral-Large-Instruct-2411-Mistral-Large-Instruct-2411' # 修改为你的数据集路径
SCORES_FILE = 'scores.csv'
ITEMS_PER_PAGE = 10
MAX_DISPLAY_DOCUMENTS = 8 

COLUMNS_TO_DISPLAY = ['original_id', 'messages']
SCORE_COLUMN_NAME = 'document_correctness'

# --- 数据加载和处理 ---
print(f"Loading dataset from {DATASET_PATH}...")
try:
    dataset = datasets.load_from_disk(DATASET_PATH)
    all_data = []
    for i, item in enumerate(dataset):
        new_item = {'original_id': str(item.get('id', i))}
        new_item['messages'] = item['messages']

        gold_doc_text = ""
        if item.get('ground_truth_ctx') and 'ctx' in item['ground_truth_ctx'] and item['ground_truth_ctx']['ctx'] is not None:
            gold_doc_text = str(item['ground_truth_ctx']['ctx'])
        new_item['gold_document'] = gold_doc_text 

        candidate_docs_texts = []
        if item.get('ctxs'):
            for x in item['ctxs']:
                if x and 'text' in x and x['text'] is not None:
                    candidate_docs_texts.append(str(x['text']))
        
        display_docs = []
        
        if gold_doc_text:
            display_docs.append(gold_doc_text)

        other_candidate_docs = [doc for doc in candidate_docs_texts if doc != gold_doc_text]
        
        unique_other_docs = []
        seen_other_docs = set()
        for doc in other_candidate_docs:
            if doc not in seen_other_docs:
                unique_other_docs.append(doc)
                seen_other_docs.add(doc)

        remaining_slots = MAX_DISPLAY_DOCUMENTS - len(display_docs)
        
        if remaining_slots > 0 and unique_other_docs:
            docs_to_add = unique_other_docs[:remaining_slots]
            display_docs.extend(docs_to_add)
            
        # --- 新增：随机化 display_docs 的顺序 ---
        # 使用 item的original_id（或其他稳定唯一标识符）作为种子，确保每次对同一个item的shuffle结果一致
        # 这样，如果用户之前选择了第 N 个选项，刷新页面后，之前选择的那个文档内容仍然在第 N 个位置（相对于这个item）
        # 注意：original_id 可能是字符串，需要转换为可用于seed的类型，或者取其哈希值。
        # 为了简单，如果original_id本身是数字字符串，可以直接转int；否则用hash。
        try:
            seed_val = int(new_item['original_id'])
        except ValueError:
            seed_val = hash(new_item['original_id'])
        
        random.seed(seed_val) # 为当前 item 设置随机种子
        random.shuffle(display_docs) # 原地打乱列表顺序
        # -----------------------------------------

        new_item['document'] = display_docs

        all_data.append(new_item)
    print(f"Dataset loaded with {len(all_data)} items.")
    # ... (optional print statements for debugging) ...

except Exception as e:
    print(f"Error loading dataset: {e}")
    all_data = []

# ... (rest of the app.py code remains the same) ...
def load_scores():
    """
    从CSV文件加载已有的分数和选择.
    Returns a dict: {original_id: {'selected_index': int, 'score': int}}
    """
    scores_data = {}
    if os.path.exists(SCORES_FILE):
        try:
            df = pd.read_csv(SCORES_FILE, dtype={'original_id': str})
            for _, row in df.iterrows():
                original_id = str(row['original_id'])
                selected_index_val = row.get('selected_document_index')
                score_val = row.get(SCORE_COLUMN_NAME)

                scores_data[original_id] = {
                    'selected_index': int(selected_index_val) if pd.notna(selected_index_val) else None,
                    'score': int(score_val) if pd.notna(score_val) else None
                }
        except pd.errors.EmptyDataError:
            return {}
        except Exception as e:
            print(f"Error loading scores: {e}")
            return {}
    return scores_data

def save_document_selection(item_id, selected_doc_index, score_value):
    """
    保存选择的文档索引和计算出的分数到CSV文件.
    selected_doc_index can be None if clearing selection.
    score_value will be 0 or 1, or None if clearing.
    """
    try:
        item_id_str = str(item_id)
        csv_columns = ['original_id', 'selected_document_index', SCORE_COLUMN_NAME]
        df = pd.DataFrame(columns=csv_columns)

        if os.path.exists(SCORES_FILE):
            try:
                df_existing = pd.read_csv(SCORES_FILE, dtype={'original_id': str})
                for col in csv_columns:
                    if col not in df_existing.columns:
                        df_existing[col] = pd.NA 
                df = df_existing[csv_columns] 
            except pd.errors.EmptyDataError:
                pass
            except Exception as e:
                print(f"Error reading scores file for saving: {e}")

        if 'original_id' in df.columns:
             df['original_id'] = df['original_id'].astype(str)

        sdi_to_save = int(selected_doc_index) if selected_doc_index is not None else pd.NA
        sv_to_save = int(score_value) if score_value is not None else pd.NA

        if item_id_str in df['original_id'].values:
            idx = df[df['original_id'] == item_id_str].index[0]
            df.loc[idx, 'selected_document_index'] = sdi_to_save
            df.loc[idx, SCORE_COLUMN_NAME] = sv_to_save
        else:
            new_row_data = {
                'original_id': item_id_str,
                'selected_document_index': sdi_to_save,
                SCORE_COLUMN_NAME: sv_to_save
            }
            new_row_df = pd.DataFrame([new_row_data], columns=csv_columns)
            df = pd.concat([df, new_row_df], ignore_index=True)
        
        df = df[csv_columns]
        df.to_csv(SCORES_FILE, index=False)
        print(f"Selection saved for {item_id_str}: selected_index={sdi_to_save}, score={sv_to_save}")
        return True
    except Exception as e:
        print(f"Error saving document selection: {e}")
        return False

@app.route('/', methods=['GET'])
def index():
    if not all_data:
        return "Error: Dataset could not be loaded or is empty. Check server logs."

    page = request.args.get('page', 1, type=int)
    total_items = len(all_data)
    total_pages = math.ceil(total_items / ITEMS_PER_PAGE) if ITEMS_PER_PAGE > 0 else 1
    page = max(1, min(page, total_pages))

    start_index = (page - 1) * ITEMS_PER_PAGE
    end_index = start_index + ITEMS_PER_PAGE
    page_items_on_page = [] # Renamed to avoid confusion with all_data
    # We need to re-apply the deterministic shuffle for items on the current page
    # The shuffle during initial data loading ensures all_data[*] has shuffled documents.
    # So we just take the slice.
    page_items_on_page = all_data[start_index:end_index]
    
    existing_scores_and_selections = load_scores()

    return render_template('index.html',
                           items=page_items_on_page, # Pass the correctly sliced items
                           columns_to_display=COLUMNS_TO_DISPLAY,
                           score_column_name=SCORE_COLUMN_NAME,
                           current_page=page,
                           total_pages=total_pages,
                           existing_scores_and_selections=existing_scores_and_selections)

@app.route('/select_document', methods=['POST'])
def select_document():
    data = request.get_json()
    item_id = data.get('item_id')
    selected_doc_idx_str = data.get('selected_doc_index') 

    if item_id is None or selected_doc_idx_str is None:
        return jsonify({'status': 'error', 'message': 'Missing item_id or selected_doc_index'}), 400

    try:
        selected_doc_idx = int(selected_doc_idx_str)
    except ValueError:
        return jsonify({'status': 'error', 'message': 'Invalid selected_doc_index format'}), 400

    # Find the item. Its 'document' list is already deterministically shuffled from data loading.
    current_item = next((item for item in all_data if item['original_id'] == str(item_id)), None)

    if not current_item:
        return jsonify({'status': 'error', 'message': 'Item not found'}), 404

    if not current_item['document']:
        return jsonify({'status': 'error', 'message': 'No documents available for selection in this item'}), 400
    
    if selected_doc_idx < 0 or selected_doc_idx >= len(current_item['document']):
        return jsonify({'status': 'error', 'message': 'Selected document index out of bounds'}), 400

    # The chosen_document_text is from the shuffled list at the selected index
    chosen_document_text = current_item['document'][selected_doc_idx]
    # The gold_document text is stored separately and is the ground truth
    gold_document_text = current_item['gold_document'] 

    is_correct = 0
    if gold_document_text: 
        if chosen_document_text == gold_document_text:
            is_correct = 1
    elif not chosen_document_text: 
        is_correct = 1

    if save_document_selection(item_id, selected_doc_idx, is_correct):
        return jsonify({
            'status': 'success',
            'message': 'Selection saved',
            'item_id': item_id,
            'selected_doc_index': selected_doc_idx, # This index is into the shuffled list
            'score': is_correct
        })
    else:
        return jsonify({'status': 'error', 'message': 'Failed to save selection'}), 500

if __name__ == '__main__':
    if not os.path.exists('templates'):
        os.makedirs('templates')

    if not os.path.exists('templates/index.html'):
         print("Warning: 'templates/index.html' not found. You need to create it.")
         with open('templates/index.html', 'w') as f:
             f.write("<h1>Placeholder index.html - Please create/update the correct one for document selection!</h1>")

    app.run(debug=True)