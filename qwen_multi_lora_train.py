import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DOMAIN_CHOICES = ["code", "medical", "finance", "math", "legal"]


def lora_name(domain, r, train_num):
    return f"lora_{domain}_{r}_{train_num}"


def get_torch_dtype(dtype):
    if dtype == "bf16":
        return torch.bfloat16
    if dtype == "fp16":
        return torch.float16
    return torch.float32


def get_gpu_memory():
    if not torch.cuda.is_available():
        return {
            "cuda_available": False,
            "peak_allocated_mb": 0,
            "peak_reserved_mb": 0,
            "current_allocated_mb": 0,
            "current_reserved_mb": 0,
        }
    return {
        "cuda_available": True,
        "peak_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_mb": torch.cuda.max_memory_reserved() / 1024**2,
        "current_allocated_mb": torch.cuda.memory_allocated() / 1024**2,
        "current_reserved_mb": torch.cuda.memory_reserved() / 1024**2,
    }


def dir_size_mb(path):
    path = Path(path)
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1024**2


def load_domain_dataset(domain, train_num, seed):
    if domain == "legal":
        dataset = load_dataset(
            "lawinstruct/lawinstruct",
            "LegalQA-legal_qa-1_english",
            split="train",
        )
    elif domain == "math":
        dataset = load_dataset("openai/gsm8k", "main", split="train")
    elif domain == "code":
        dataset = load_dataset("iamtarun/code_instructions_120k_alpaca", split="train")
    elif domain == "medical":
        dataset = load_dataset("lavita/ChatDoctor-HealthCareMagic-100k", split="train")
    elif domain == "finance":
        dataset = load_dataset("sujet-ai/Sujet-Finance-Instruct-177k", split="train")
    else:
        raise ValueError(f"Unsupported domain: {domain}")

    count = min(train_num, len(dataset))
    return dataset.shuffle(seed=seed).select(range(count))


def build_train_messages(example, domain):
    if domain == "legal":
        user_content = (
            str(example.get("instruction", "")).strip()
            + "\n\nLegal question:\n"
            + str(example.get("prompt", "")).strip()
        )
        assistant_content = str(example.get("answer", "")).strip()
        system_content = (
            "You are a legal-domain assistant for educational and research purposes. "
            "Answer legal questions clearly and in plain language. "
            "Do not present the response as professional legal advice."
        )
    elif domain == "math":
        user_content = str(example.get("question", "")).strip()
        assistant_content = str(example.get("answer", "")).strip()
        system_content = "You are a careful math reasoning assistant. Show concise reasoning and the final answer."
    elif domain == "code":
        instruction = str(example.get("instruction", "")).strip()
        input_text = str(example.get("input", "") or "").strip()
        user_content = instruction if not input_text else instruction + "\n\nInput:\n" + input_text
        assistant_content = str(example.get("output", "")).strip()
        system_content = "You are a programming assistant. Provide correct, concise, and runnable code when appropriate."
    elif domain == "medical":
        instruction = str(example.get("instruction", "")).strip()
        input_text = str(example.get("input", "") or "").strip()
        user_content = instruction if not input_text else instruction + "\n\nPatient question:\n" + input_text
        assistant_content = str(example.get("output", "")).strip()
        system_content = (
            "You are a medical information assistant. Provide safe educational information "
            "and recommend professional consultation when appropriate."
        )
    elif domain == "finance":
        dataset_system = str(example.get("system_prompt", "") or "").strip()
        user_prompt = str(example.get("user_prompt", "") or "").strip()
        inputs = str(example.get("inputs", "") or "").strip()
        user_parts = [p for p in [dataset_system, user_prompt or inputs] if p]
        user_content = "\n\n".join(user_parts)
        assistant_content = str(example.get("answer", "")).strip()
        system_content = "You are a finance-domain assistant. Be accurate, cautious, and clear about risk."
    else:
        raise ValueError(f"Unsupported domain: {domain}")

    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_content},
    ]


def main():
    parser = argparse.ArgumentParser(description="Train Qwen LoRA adapters for multiple domains.")
    parser.add_argument("--type", required=True, choices=DOMAIN_CHOICES, help="Domain type.")
    parser.add_argument("--r", required=True, type=int, help="LoRA rank.")
    parser.add_argument("--train_num", required=True, type=int, help="Number of training examples.")
    parser.add_argument("--base_model", default=BASE_MODEL)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--num_train_epochs", type=float, default=1)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="bf16")
    args = parser.parse_args()

    output_dir = lora_name(args.type, args.r, args.train_num)
    summary_file = f"{output_dir}_summary.json"

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = get_torch_dtype(args.dtype)
    if args.dtype == "bf16" and not torch.cuda.is_available():
        torch_dtype = torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True,
    )

    lora_config = LoraConfig(
        r=args.r,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    raw_dataset = load_domain_dataset(args.type, args.train_num, args.seed)

    def build_prompt(example):
        text = tokenizer.apply_chat_template(
            build_train_messages(example, args.type),
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    dataset = raw_dataset.map(build_prompt, remove_columns=raw_dataset.column_names)

    def tokenize(example):
        out = tokenizer(
            example["text"],
            truncation=True,
            max_length=args.max_length,
            padding=False,
        )
        out["labels"] = out["input_ids"].copy()
        return out

    tokenized_dataset = dataset.map(tokenize, remove_columns=["text"])
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        logging_steps=10,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=args.dtype == "bf16" and torch.cuda.is_available(),
        fp16=args.dtype == "fp16" and torch.cuda.is_available(),
        report_to="none",
        optim="adamw_torch",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )

    started_at = time.time()
    train_result = trainer.train()
    train_time_seconds = time.time() - started_at

    trainer.save_metrics("train", train_result.metrics)
    trainer.save_state()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    summary = {
        "type": args.type,
        "base_model": args.base_model,
        "lora_output_dir": output_dir,
        "r": args.r,
        "train_num": len(raw_dataset),
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "num_train_epochs": args.num_train_epochs,
        "train_time_seconds": train_time_seconds,
        "gpu_memory": get_gpu_memory(),
        "weight_dir_size_mb": dir_size_mb(output_dir),
        "train_metrics": train_result.metrics,
    }

    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Training finished.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
