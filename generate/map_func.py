
import random
import re
from prompt import *
import seed_prompt
from loguru import logger

# topic ctxs answers ground_truth_ctx messages
def make_query(instances, tokenizer):
    ctx = instances['ctxs']
    
    # 保持原有逻辑，随机选择5个文档
    ctx = random.sample(ctx, k=5)

    document_list = [item['text'] for item in ctx]
    cleaned_documents = [re.sub(r'\[\d+\]', '', doc) for doc in document_list]
    document_str = '\n---\n'.join([f"[{i+1}] {doc}" for i, doc in enumerate(cleaned_documents)])

    selected_did = [item['document_idx'] for item in ctx]

    # 当没有历史消息时，逻辑保持不变
    if 'messages' not in instances or not instances['messages']:
        # 假设 seed_prompt.QUERY_WO_HISTORY 和 QUERY_WO_HISTORY 已定义
        SEED = random.choice(seed_prompt.QUERY_WO_HISTORY)
        PROMPT = QUERY_WO_HISTORY
        
        prompt = PROMPT.format_map({'SEED': SEED, 'DOCUMENTS': document_str})

        token_ids = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': '**Question:**\n['}],
            add_generation_prompt=False,
            continue_final_message=True
        )
        
    # 当有历史消息时，使用新的Prompt和逻辑
    else:
        # 使用新的Prompt和示例
        SEED = random.choice(seed_prompt.CONVERSATION_W_HISTORY)
        PROMPT = QUERY_W_HISTORY

        # <<< 主要修改开始 >>>
        # 1. 将历史消息格式化为完整的对话
        history_str = ""
        for message in instances['messages']:
            # 根据角色添加 "User: " 或 "Assistant: " 前缀
            role_prefix = "User" if message['role'] == 'user' else "Assistant"
            history_str += f"{role_prefix}: {message['content']}\n"
        # <<< 主要修改结束 >>>

        # 2. 填充新的Prompt模板
        prompt = PROMPT.format_map({
            'SEED': SEED, 
            'DOCUMENTS': document_str, 
            'HISTORY': history_str.strip() # 使用strip()移除末尾的换行符
        })
        
        # 3. 构建模型输入
        token_ids = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': '**Question:**\n['}],
            add_generation_prompt=False,
            continue_final_message=True
        )

    prompt_tokens = len(token_ids)
    
    return {'input_ids': token_ids, 'selected_did': selected_did, 'prompt_tokens': prompt_tokens}










def split_query(instance):
    """
    从实例中提取查询信息并构建消息列表。
    
    参数:
        instance: 包含原始问题和上下文信息的字典
        
    返回:
        dict: 包含以下键的字典:
            - ground_truth_document_idx: 真实文档索引
            - query: 提取的问题
            - ground_truth_ctx: 真实上下文
            - messages: 消息历史记录
    """
    # 初始化默认返回值
    result = {
        'ground_truth_document_idx': -1,
        'query': "drop",
        'ground_truth_ctx': None,
        'messages': []
    }
    
    # 处理原始文本
    text = instance.get('raw_question', '')
    if '\n</think>\n\n' in text:
        text = text.split('\n</think>\n\n')[-1]
    
    # 尝试提取问题和ID
    # pattern = r'\[(\d+)\]\s*(.+)'
    pattern = r'(\d+)\]\s*(.+)'
    matches = re.findall(pattern, text)
    
    if not matches:
        logger.warning(f'No pattern match found in text: {text}')
        return result
    
    try:
        did, query = matches[0]  # 取第一个匹配项
        result['query'] = query.strip()
        
        # 获取真实文档索引
        selected_dids = instance.get('selected_did', [])
        if selected_dids and did.isdigit():
            idx = int(did) - 1
            if 0 <= idx < len(selected_dids):
                result['ground_truth_document_idx'] = selected_dids[idx]
                
                # 查找对应上下文
                ctx_list = instance['ctxs']
                result['ground_truth_ctx'] = next(
                    (ctx for ctx in ctx_list 
                     if ctx.get('document_idx') == result['ground_truth_document_idx']),
                    None
                )
                assert result['ground_truth_ctx'] is not None
    except (IndexError, ValueError, KeyError) as e:
        logger.warning(f'Error processing instance: {e}, DID: {did}, Query: {query}')
    
    # 构建消息列表
    try:
        result['messages'] = instance['messages'] + [{'role': 'user', 'content': result['query']}]
    except KeyError:
        result['messages'] = [{'role': 'user', 'content': result['query']}]
    
    return result

def merge_by_add(instance,index,key,data):
    return {key:instance[key]+data[index]}

def merge_by_replace(instance,index,key,data):
    return {key:data[index]}

def merge_by_append(instance,index,key,data):
    # 只支持list
    return {key:instance[key]+[data[index]]}


def make_response(instances,tokenizer):
    
    ground_truth_document = instances['ground_truth_ctx']['text']
    document_str = re.sub(r'\[\d+\]', '', ground_truth_document) 

    prompt = RESPONSE.format_map({'DOCUMENTS':document_str,'QUESTION':instances['messages'][-1]['content']})

    # if 'messages' not in instances:
    #     token_ids = tokenizer.apply_chat_template([{'role':'user','content':prompt}],add_generation_prompt=True)
    # else:
    token_ids = tokenizer.apply_chat_template(instances['messages'][:-1]+[{'role':'user','content':prompt}],add_generation_prompt=True)

    prompt_tokens = len(token_ids) + instances['prompt_tokens']

    return {'input_ids':token_ids,'prompt_tokens':prompt_tokens}




def make_phrase(instances,tokenizer):


    
    PROMPT = PHRASE
        
    messages = instances['messages']
    input_str=""
    for message in messages[:-2]:
        if message['role']=='user':
            input_str+=f"[USER]: {message['content']}\n"
        else:
            input_str+=f"[ASSISTANT]: {message['content']}\n"
    input_str+=f"[The last query that need to be rewrite]: {messages[-2]['content']}"
    prompt = PROMPT.format_map({'MESSAGES':input_str})
    token_ids = tokenizer.apply_chat_template([{'role':'user','content':prompt},{'role':'assistant','content':'[Rewrite Query]:\n'}],add_generation_prompt=False,continue_final_message=True)
    
    return {'input_ids':token_ids}


def replace_query_for_specific_turn(instance,index,data,turn):

    messages = instance['messages']
    turn_for_messages = len(messages)//2-1

    dist_to_3 = abs(turn_for_messages - 3)
    dist_to_7 = abs(turn_for_messages - 7)

    # 如果距离相等，优先选择较小的值 (3)
    if dist_to_3 <= dist_to_7:
        more_close_value = 3
    else:
        more_close_value = 7

    if turn_for_messages<=more_close_value and turn_for_messages >=turn:
        real_index = index//8
        try:
            messages[turn*2]['content'] = data[real_index]
        except Exception as e:
            print(e)
            breakpoint()
    return {'messages':messages}

def merge_by_replace_for_specific_turn(instance,index,key,data,turn):
    if index % turn:
        real_index = (index-1)//7
        return {key:data[real_index]}