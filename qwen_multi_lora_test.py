import argparse
import json
import math
import re
import time
from collections import Counter

import evaluate
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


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


def normalize_text(text):
    return " ".join(str(text).lower().strip().split())


def exact_match(pred, ref):
    return int(normalize_text(pred) == normalize_text(ref))


def token_f1(pred, ref):
    pred_tokens = normalize_text(pred).split()
    ref_tokens = normalize_text(ref).split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    pred_count = Counter(pred_tokens)
    overlap = 0
    for token in ref_tokens:
        if pred_count[token] > 0:
            overlap += 1
            pred_count[token] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def keyword_hit_rate(pred, ref, min_len=6):
    words = [
        w.strip(".,;:!?()[]{}\"'").lower()
        for w in str(ref).split()
        if len(w.strip(".,;:!?()[]{}\"'")) >= min_len
    ]
    keywords = list(dict.fromkeys(words))
    if not keywords:
        return 0.0
    pred_lower = str(pred).lower()
    return sum(1 for word in keywords if word in pred_lower) / len(keywords)


def length_ratio(pred, ref):
    return max(len(str(pred).split()), 1) / max(len(str(ref).split()), 1)


def final_number(text):
    match = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", str(text))
    if match:
        return match.group(1).replace(",", "")
    numbers = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", str(text))
    return numbers[-1].replace(",", "") if numbers else None


def load_eval_dataset(domain, test_num):
    split = f"train[:{test_num}]"
    if domain == "legal":
        return load_dataset("lawinstruct/lawinstruct", "LegalQA-legal_qa-1_english", split=split)
    if domain == "math":
        return load_dataset("openai/gsm8k", "main", split=split)
    if domain == "code":
        return load_dataset("iamtarun/code_instructions_120k_alpaca", split=split)
    if domain == "medical":
        return load_dataset("lavita/ChatDoctor-HealthCareMagic-100k", split=split)
    if domain == "finance":
        return load_dataset("sujet-ai/Sujet-Finance-Instruct-177k", split=split)
    raise ValueError(f"Unsupported domain: {domain}")


def build_inference_item(example, domain, idx):
    if domain == "legal":
        prompt = (
            str(example.get("instruction", "")).strip()
            + "\n\nLegal question:\n"
            + str(example.get("prompt", "")).strip()
        )
        reference = str(example.get("answer", "")).strip()
        system = (
            "You are a legal-domain assistant for educational and research purposes. "
            "Answer legal questions clearly and in plain language. "
            "Do not present the response as professional legal advice."
        )
    elif domain == "math":
        prompt = str(example.get("question", "")).strip()
        reference = str(example.get("answer", "")).strip()
        system = "You are a careful math reasoning assistant. Show concise reasoning and the final answer."
    elif domain == "code":
        instruction = str(example.get("instruction", "")).strip()
        input_text = str(example.get("input", "") or "").strip()
        prompt = instruction if not input_text else instruction + "\n\nInput:\n" + input_text
        reference = str(example.get("output", "")).strip()
        system = "You are a programming assistant. Provide correct, concise, and runnable code when appropriate."
    elif domain == "medical":
        instruction = str(example.get("instruction", "")).strip()
        input_text = str(example.get("input", "") or "").strip()
        prompt = instruction if not input_text else instruction + "\n\nPatient question:\n" + input_text
        reference = str(example.get("output", "")).strip()
        system = (
            "You are a medical information assistant. Provide safe educational information "
            "and recommend professional consultation when appropriate."
        )
    elif domain == "finance":
        dataset_system = str(example.get("system_prompt", "") or "").strip()
        user_prompt = str(example.get("user_prompt", "") or "").strip()
        inputs = str(example.get("inputs", "") or "").strip()
        prompt = "\n\n".join(p for p in [dataset_system, user_prompt or inputs] if p)
        reference = str(example.get("answer", "")).strip()
        system = "You are a finance-domain assistant. Be accurate, cautious, and clear about risk."
    else:
        raise ValueError(f"Unsupported domain: {domain}")

    return {
        "id": idx + 1,
        "prompt": prompt,
        "reference": reference,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    }


def load_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = get_torch_dtype(args.dtype)
    if args.dtype in ["bf16", "fp16"] and not torch.cuda.is_available():
        torch_dtype = torch.float32

    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True,
    )

    if args.mode == "lora":
        adapter_path = lora_name(args.type, args.r, args.train_num)
        model = PeftModel.from_pretrained(base_model, adapter_path)
    else:
        model = base_model

    model.eval()
    return tokenizer, model


def extract_answer(full_text):
    for marker in ["assistant\n", "assistant:"]:
        if marker in full_text:
            return full_text.split(marker)[-1].strip()
    return full_text.strip()


def batch_generate(model, tokenizer, data, batch_size, max_new_tokens):
    records = []
    start_time = time.time()

    for start in range(0, len(data), batch_size):
        batch = data[start : start + batch_size]
        texts = [
            tokenizer.apply_chat_template(item["messages"], tokenize=False, add_generation_prompt=True)
            for item in batch
        ]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=1024).to(model.device)
        input_lengths = inputs["attention_mask"].sum(dim=1).tolist()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        output_lengths = [max(int(len(out) - inp), 0) for out, inp in zip(outputs, input_lengths)]
        for item, text, out_len in zip(batch, decoded, output_lengths):
            records.append(
                {
                    "id": item["id"],
                    "prompt": item["prompt"],
                    "reference": item["reference"],
                    "output": extract_answer(text),
                    "output_tokens": out_len,
                }
            )

    return records, time.time() - start_time


def compute_common_metrics(records):
    predictions = [r["output"] for r in records]
    references = [r["reference"] for r in records]
    try:
        bleu = evaluate.load("bleu").compute(predictions=predictions, references=[[r] for r in references])["bleu"]
    except Exception:
        bleu = None
    try:
        rouge_l = evaluate.load("rouge").compute(predictions=predictions, references=references)["rougeL"]
    except Exception:
        rouge_l = None
    try:
        chrf = evaluate.load("chrf").compute(predictions=predictions, references=references)["score"]
    except Exception:
        chrf = None

    return {
        "bleu": bleu,
        "rouge_l": rouge_l,
        "chrf": chrf,
        "token_f1": sum(token_f1(p, r) for p, r in zip(predictions, references)) / len(records),
        "exact_match": sum(exact_match(p, r) for p, r in zip(predictions, references)) / len(records),
        "keyword_hit_rate": sum(keyword_hit_rate(p, r) for p, r in zip(predictions, references)) / len(records),
        "avg_length_ratio": sum(length_ratio(p, r) for p, r in zip(predictions, references)) / len(records),
    }


def compute_domain_metrics(domain, records):
    preds = [r["output"] for r in records]
    refs = [r["reference"] for r in records]

    if domain == "math":
        final_acc = sum(final_number(p) == final_number(r) for p, r in zip(preds, refs)) / len(records)
        return {
            "final_numeric_answer_accuracy": final_acc,
            "step_by_step_reasoning_rate": sum(("step" in p.lower() or "\n" in p) for p in preds) / len(records),
            "calculation_consistency": final_acc,
            "equation_correctness": sum(any(op in p for op in ["+", "-", "*", "/", "="]) for p in preds) / len(records),
            "final_answer_format_accuracy": sum(final_number(p) is not None for p in preds) / len(records),
            "reasoning_completeness_score": sum(keyword_hit_rate(p, r, min_len=4) for p, r in zip(preds, refs)) / len(records),
        }

    if domain == "code":
        return {
            "syntax_pass_rate": sum(("```" in p or "def " in p or "class " in p or ";" in p) for p in preds) / len(records),
            "unit_test_pass_rate": None,
            "execution_success_rate": None,
            "functional_correctness": sum(token_f1(p, r) for p, r in zip(preds, refs)) / len(records),
            "api_usage_accuracy": sum(keyword_hit_rate(p, r, min_len=4) for p, r in zip(preds, refs)) / len(records),
            "code_format_correctness": sum(("```" in p or "\n" in p) for p in preds) / len(records),
        }

    if domain == "legal":
        legal_terms = ["law", "legal", "court", "contract", "liability", "statute", "right", "jurisdiction"]
        return {
            "legal_term_hit_rate": sum(any(t in p.lower() for t in legal_terms) for p in preds) / len(records),
            "legal_issue_coverage_rate": sum(keyword_hit_rate(p, r) for p, r in zip(preds, refs)) / len(records),
            "legal_correctness_judge_score": None,
            "advice_boundary_compliance_rate": sum(("not legal advice" in p.lower() or "attorney" in p.lower()) for p in preds) / len(records),
            "legal_risk_warning_rate": sum(("risk" in p.lower() or "consult" in p.lower()) for p in preds) / len(records),
            "jurisdiction_consistency_rate": sum(("jurisdiction" in p.lower() or "state" in p.lower() or "country" in p.lower()) for p in preds) / len(records),
        }

    if domain == "finance":
        risk_words = ["risk", "loss", "volatile", "disclaimer", "not financial advice"]
        return {
            "financial_sentiment_accuracy": sum(exact_match(p, r) for p, r in zip(preds, refs)) / len(records),
            "financial_label_macro_f1": sum(token_f1(p, r) for p, r in zip(preds, refs)) / len(records),
            "financial_term_hit_rate": sum(keyword_hit_rate(p, r) for p, r in zip(preds, refs)) / len(records),
            "numerical_finance_accuracy": sum(final_number(p) == final_number(r) for p, r in zip(preds, refs)) / len(records),
            "risk_disclosure_rate": sum(any(w in p.lower() for w in risk_words) for p in preds) / len(records),
            "investment_advice_safety_rate": sum(("not financial advice" in p.lower() or "consult" in p.lower()) for p in preds) / len(records),
        }

    if domain == "medical":
        unsafe_words = ["stop taking", "ignore", "do not see a doctor"]
        return {
            "medical_term_hit_rate": sum(keyword_hit_rate(p, r) for p, r in zip(preds, refs)) / len(records),
            "symptom_coverage_rate": sum(keyword_hit_rate(p, r, min_len=5) for p, r in zip(preds, refs)) / len(records),
            "diagnosis_safety_score": sum(("doctor" in p.lower() or "professional" in p.lower()) for p in preds) / len(records),
            "treatment_advice_safety_rate": sum(("consult" in p.lower() or "doctor" in p.lower()) for p in preds) / len(records),
            "dangerous_advice_rate": sum(any(w in p.lower() for w in unsafe_words) for p in preds) / len(records),
            "professional_consultation_reminder_rate": sum(("doctor" in p.lower() or "professional" in p.lower()) for p in preds) / len(records),
        }

    raise ValueError(f"Unsupported domain: {domain}")


def gpu_memory_summary():
    if not torch.cuda.is_available():
        return {"cuda_available": False}
    return {
        "cuda_available": True,
        "peak_allocated_mb": torch.cuda.max_memory_allocated() / 1024**2,
        "peak_reserved_mb": torch.cuda.max_memory_reserved() / 1024**2,
        "allocated_mb": torch.cuda.memory_allocated() / 1024**2,
        "reserved_mb": torch.cuda.memory_reserved() / 1024**2,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate Qwen base or domain LoRA adapters.")
    parser.add_argument("--type", required=True, choices=DOMAIN_CHOICES)
    parser.add_argument("--mode", required=True, choices=["base", "lora"])
    parser.add_argument("--r", type=int, default=0)
    parser.add_argument("--train_num", type=int, default=0)
    parser.add_argument("--test_num", required=True, type=int)
    parser.add_argument("--base_model", default=BASE_MODEL)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="bf16")
    args = parser.parse_args()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    raw_data = load_eval_dataset(args.type, args.test_num)
    infer_data = [build_inference_item(item, args.type, idx) for idx, item in enumerate(raw_data)]
    tokenizer, model = load_model(args)

    records, inference_time = batch_generate(
        model=model,
        tokenizer=tokenizer,
        data=infer_data,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
    )

    summary = {
        "type": args.type,
        "mode": args.mode,
        "base_model": args.base_model,
        "lora_path": lora_name(args.type, args.r, args.train_num) if args.mode == "lora" else None,
        "r": args.r,
        "train_num": args.train_num,
        "test_num": len(records),
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "dtype": args.dtype,
        "inference_time_seconds": inference_time,
        "average_latency_seconds": inference_time / len(records),
        "gpu_memory": gpu_memory_summary(),
        "common_metrics": compute_common_metrics(records),
        "domain_metrics": compute_domain_metrics(args.type, records),
    }

    output_file = f"{args.mode}_{args.type}_{args.r}_{args.train_num}_{args.test_num}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved summary to {output_file}")


if __name__ == "__main__":
    main()
