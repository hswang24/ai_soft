import torch
from datasets import load_dataset
from transformers import AutoTokenizer,AutoModelForCausalLM,TrainingArguments,Trainer,DataCollatorForLanguageModeling
from peft import LoraConfig,get_peft_model

base_model="Qwen/Qwen2.5-0.5B-Instruct"
output_dir="./code_8r_4000_lora"

tokenizer=AutoTokenizer.from_pretrained(base_model,trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token=tokenizer.eos_token

model=AutoModelForCausalLM.from_pretrained(
    base_model,
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto",
    trust_remote_code=True
)

lora_config=LoraConfig(
    r=8,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj","v_proj"],
    task_type="CAUSAL_LM"
)

model=get_peft_model(model,lora_config)
model.print_trainable_parameters()

raw_dataset=load_dataset("iamtarun/code_instructions_120k_alpaca",split="train[1000:10000]")

raw_dataset=raw_dataset.shuffle(seed=42).select(range(4000))

# def build_prompt(example):
#     instruction=example["instruction"]
#     context=example["context"]
#     response=example["response"]
#     if context and len(context.strip())>0:
#         user_content=instruction+"\n\n补充材料:\n"+context
#     else:
#         user_content=instruction
#     messages=[
#         {"role":"system","content":"You are a helpful assistant."},
#         {"role":"user","content":user_content},
#         {"role":"assistant","content":response}
#     ]
#     text=tokenizer.apply_chat_template(
#         messages,
#         tokenize=False,
#         add_generation_prompt=False
#     )
#     return {"text":text}

# dataset=raw_dataset.map(build_prompt,remove_columns=raw_dataset.column_names)

 
 

def build_prompt(example):
    instruction=example["instruction"]
    input_text=example["input"]
    output_text=example["output"]

    if input_text is not None and input_text.strip()!="":
        user_content=instruction.strip()+"\n\nInput:\n"+input_text.strip()
    else:
        user_content=instruction.strip()

    messages=[
        {
            "role":"system",
            "content":"You are a programming assistant. Provide correct, concise, and runnable code when appropriate."
        },
        {
            "role":"user",
            "content":user_content
        },
        {
            "role":"assistant",
            "content":output_text.strip()
        }
    ]

    text=tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )

    return {"text":text}

dataset=raw_dataset.map(build_prompt,remove_columns=raw_dataset.column_names)

 

def tokenize(example):
    out=tokenizer(
        example["text"],
        truncation=True,
        max_length=1024,
        padding=False
    )
    out["labels"]=out["input_ids"].copy()
    return out

tokenized_dataset=dataset.map(tokenize,remove_columns=["text"])

data_collator=DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

training_args=TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    num_train_epochs=1,
    logging_steps=10,
    save_steps=200,
    save_total_limit=2,
    bf16=torch.cuda.is_available(),
    report_to="none",
    optim="adamw_torch"
)

trainer=Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=data_collator
)

trainer.train()

model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print("训练已完成")