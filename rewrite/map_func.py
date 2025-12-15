

from prompt import *

from loguru import logger


def make_rewrite(instances,tokenizer):


    
    PROMPT = REWRITE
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