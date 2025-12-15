import re

def split_questions(text, cid):
    # 正则表达式匹配序号和问题
    
    if '\n</think>\n\n' in text:
        text = text.split('\n</think>\n\n')[-1]
    pattern = r'\[(\d+)\]\s*(.+?)\s*$'
    
    # 查找所有匹配的内容
    matches = re.findall(pattern, text, re.MULTILINE)

    result = []
    # 只保留一个
    for did, query in matches[:1]:
        result.append({'did': did, 'query': query.strip(), 'cid': cid})
    
    return result