import json
import gradio as gr
import ast
import os

# -----------------------------
# 读取本地数据
# -----------------------------
try:
    with open("messages.json", "r", encoding="utf-8") as f:
        pairs = json.load(f)
except FileNotFoundError:
    print("Warning: 'messages.json' not found. Using sample data.")
    pairs = [
        {"left": "[{'role': 'user', 'content': 'Hello'}]", "right": "[{'role': 'user', 'content': 'Hi'}]", "human_side": "left"},
        {"left": "[{'role': 'user', 'content': 'How are you?'}]", "right": "[{'role': 'user', 'content': 'What's up?'}]", "human_side": "right"}
    ]

# -----------------------------
# 状态保存与加载
# -----------------------------
STATE_FILE = "state.json"

try:
    with open(STATE_FILE, "r", encoding="utf-8") as f:
        state = json.load(f)
    print(f"成功加载进度：当前在第 {state['index'] + 1} 个。已完成 {len(state.get('results', []))} 个。")
except FileNotFoundError:
    state = {"index": 0, "results": []}
    print("未找到进度文件，从头开始。")

# -----------------------------
# 辅助函数
# -----------------------------
def format_for_chatbot(messages_data):
    try:
        messages = None
        if isinstance(messages_data, str):
            cleaned_str = messages_data.replace('\n', '\\n')
            messages = ast.literal_eval(cleaned_str)
        elif isinstance(messages_data, list):
            messages = messages_data
        else:
            raise TypeError(f"Unsupported data type for conversation: {type(messages_data)}")
        chat_history = []
        user_msg = None
        for msg in messages:
            if msg.get('role') == 'user':
                if user_msg is not None:
                    chat_history.append((user_msg, None))
                user_msg = msg.get('content')
            elif msg.get('role') == 'assistant':
                chat_history.append((user_msg, msg.get('content')))
                user_msg = None
        if user_msg is not None:
            chat_history.append((user_msg, None))
        return chat_history
    except Exception as e:
        print(f"Failed to process content. Error: {e}\nContent snippet: {str(messages_data)[:200]}...")
        return [("处理内容时出错 (Error processing content)", None)]

def save_state():
    """将当前状态保存到文件"""
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)

# ✅ 核心修改点在这里
def generate_summary_text(results_list):
    """根据已有的结果列表，生成概要分析文本"""
    if not results_list:
        return "尚未提交任何结果。"

    # 1. 拟人度分析 (猜对人类) - 这部分逻辑不变
    wins = sum(1 for r in results_list if r["human_result"] == "win")
    ties = sum(1 for r in results_list if r["human_result"] == "tie")
    loses = sum(1 for r in results_list if r["human_result"] == "lose")
    total_human = len(results_list)
    win_rate = (wins / total_human) * 100 if total_human > 0 else 0
    
    human_summary = f"""### 🤖 拟人度分析 (猜对人类)
- **猜对**: {wins} 次
- **猜错**: {loses} 次
- **平局**: {ties} 次
- **总计**: {total_human} 次
- **正确率**: {win_rate:.2f}%"""

    # 2. 质量偏好分析 - 修改此处的逻辑
    quality_chose_human = 0
    quality_chose_ai = 0
    quality_tie = 0

    for result in results_list:
        user_choice = result["quality_choice"]
        
        if user_choice == "tie":
            quality_tie += 1
            continue

        pair_index = result["index"]
        # 确保索引在有效范围内
        if pair_index < len(pairs):
            true_human_side = pairs[pair_index].get("human_side", "unknown")
            if true_human_side != "unknown":
                if user_choice == true_human_side:
                    quality_chose_human += 1
                else:
                    quality_chose_ai += 1
    
    quality_summary = f"""### 🏆 质量偏好分析
- **认为人类回答质量更高**: {quality_chose_human} 次
- **认为 AI 回答质量更高**: {quality_chose_ai} 次
- **认为质量持平**: {quality_tie} 次"""
    
    return f"{human_summary}\n\n{quality_summary}"


# -----------------------------
# Gradio 核心功能函数 (无需修改)
# -----------------------------
def show_next_pair():
    """准备并显示下一对对话，并加载当前概要"""
    if state["index"] >= len(pairs):
        return [("游戏结束!", None)], [("Game Over!", None)], "已完成所有对比", generate_summary_text(state["results"])
    
    pair = pairs[state["index"]]
    left_chat = format_for_chatbot(pair.get('left', '[]'))
    right_chat = format_for_chatbot(pair.get('right', '[]'))
    progress_text = f"进度: {state['index'] + 1}/{len(pairs)}"
    
    summary_text = generate_summary_text(state["results"])
    return left_chat, right_chat, progress_text, summary_text

def process_and_advance(human_choice_ui, quality_choice_ui):
    """处理用户选择，保存结果，并推进到下一对"""
    if not human_choice_ui or not quality_choice_ui:
        gr.Warning("请完成所有选择后再提交！")
        left_chat, right_chat, progress_text, summary_text = show_next_pair()
        return left_chat, right_chat, progress_text, summary_text, human_choice_ui, quality_choice_ui

    choice_map = {"左边": "left", "右边": "right", "平局": "tie"}
    human_choice = choice_map[human_choice_ui]
    quality_choice = choice_map[quality_choice_ui]

    pair = pairs[state["index"]]
    human_side = pair.get("human_side", "unknown")
    human_result = "tie"
    if human_choice == human_side:
        human_result = "win"
    elif human_choice != "tie":
        human_result = "lose"

    if not any(d.get('index') == state["index"] for d in state["results"]):
        state["results"].append({
            "index": state["index"],
            "human_choice": human_choice,
            "human_result": human_result,
            "quality_choice": quality_choice
        })
    
    state["index"] += 1
    save_state()
    print(f"进度已保存，下一项是第 {state['index'] + 1} 个。")
    
    summary_text = generate_summary_text(state["results"])

    if state["index"] >= len(pairs):
        with open("results.json", "w", encoding="utf-8") as f:
            final_summary = {
                "summary": {
                    "win": sum(r["human_result"] == "win" for r in state["results"]),
                    "tie": sum(r["human_result"] == "tie" for r in state["results"]),
                    "lose": sum(r["human_result"] == "lose" for r in state["results"])
                },
                "details": state["results"]
            }
            json.dump(final_summary, f, ensure_ascii=False, indent=2)

        final_message = "✅ 全部完成！最终结果已保存到 results.json"
        return (
            [("游戏结束!", "结果已保存到 results.json")],
            [("Game Over!", "Results have been saved to results.json")],
            final_message,
            summary_text,
            None, None
        )
    else:
        left_chat, right_chat, progress_text, summary_text = show_next_pair()
        return left_chat, right_chat, progress_text, summary_text, None, None

# -----------------------------
# Gradio 界面定义 (无需修改)
# -----------------------------
with gr.Blocks(theme=gr.themes.Soft(), title="猜猜哪边是人类写的！") as demo:
    gr.Markdown("# 🧠 猜猜哪边是人类写的！")
    gr.Markdown("请根据下面的两段对话，判断 **1. 哪个更像人类** 以及 **2. 哪个质量更高**。")
    progress = gr.Markdown()
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("## 👈 Left")
            left_chatbot = gr.Chatbot(label="左边对话", height=400, show_label=False)
        with gr.Column(scale=1):
            gr.Markdown("## 👉 Right")
            right_chatbot = gr.Chatbot(label="右边对话", height=400, show_label=False)
    with gr.Row():
        with gr.Column():
            human_choice = gr.Radio(
                ["左边", "右边", "平局"],
                label="1. 哪个更像人类写的？"
            )
        with gr.Column():
            quality_choice = gr.Radio(
                ["左边", "右边", "平局"],
                label="2. 哪个回答质量更高？"
            )
    submit_btn = gr.Button("✅ 提交并查看下一个", variant="primary")
    
    gr.Markdown("---")
    gr.Markdown("## 📊 实时概要分析")
    summary_output = gr.Markdown("正在加载统计数据...")

    demo.load(
        fn=show_next_pair,
        outputs=[left_chatbot, right_chatbot, progress, summary_output]
    )
    submit_btn.click(
        fn=process_and_advance,
        inputs=[human_choice, quality_choice],
        outputs=[left_chatbot, right_chatbot, progress, summary_output, human_choice, quality_choice]
    )

# -----------------------------
# 启动 Gradio
# -----------------------------
if __name__ == "__main__":
    demo.launch()