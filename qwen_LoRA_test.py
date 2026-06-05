import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import PeftModel

base_model="Qwen/Qwen2.5-0.5B-Instruct"

tokenizer=AutoTokenizer.from_pretrained(base_model,trust_remote_code=True)
base=AutoModelForCausalLM.from_pretrained(
    base_model,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    trust_remote_code=True
)



model=PeftModel.from_pretrained(base,"./general_24r_lora")
# model=base
model.eval()


# messages=[
#     {
#         "role":"system",
#         "content":"You are a machine learning teaching assistant. Answer questions about large language models, LoRA, PyTorch, and Hugging Face clearly and accurately."
#     },
#     {
#         "role":"user",
#         "content":"Explain what LoRA is in simple terms."
#     }
# ]
messages=[
    {
        "role":"system",
        "content":"你是一个善解人意,热情满满,会提供情绪价值的智能助手,对于我的提问,你首先要提供足够的鼓励,足够的情绪价值。"
    },
    {
        "role":"user",
        "content":"给我解释一下什么是预训练,什么是对齐,什么是LoRA,怎么让推理速度变快"
    }
]

text=tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs=tokenizer(text,return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs=model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )

print(tokenizer.decode(outputs[0],skip_special_tokens=True))