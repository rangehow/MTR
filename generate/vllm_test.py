from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

if __name__ == '__main__':
# Sample prompts.
    prompts = [
        "Which one is heavier, 10kg moon or 10kg sun?",
        "Tell me a short story about dream and Trump."
    ]

    model_dir = '/mnt/hdfs/zw04mlnn01/checkpoint/llm_platform/model/Qwen/Qwen3-32B/main'
    sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=32768)
    

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    messages_list=[]
    for prompt in prompts:
        messages = [
            {"role": "user", "content": prompt}
        ]
        messages_list.append(messages)
    et = False
    text = tokenizer.apply_chat_template(
        messages_list,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking= et# Switches between thinking and non-thinking modes. Default is True.
    )
    
    llm = LLM(model = model_dir,tensor_parallel_size=4,enable_prefix_caching=True)
    # Generate texts from the prompts. The output is a list of RequestOutput objects
    # that contain the prompt, generated text, and other information.
    outputs = llm.generate(prompt_token_id, sampling_params)
    # Print the outputs.
    print("\nGenerated Outputs:\n" + "-" * 60)
    for output in outputs:
        prompt = output.prompt
        generated_text = output.outputs[0].text
        print(f"Prompt:    {prompt!r}")
        print(f"Output:    {generated_text!r}")
        print("-" * 60)


