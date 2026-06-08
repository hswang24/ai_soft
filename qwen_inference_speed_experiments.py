import argparse
import json
import time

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


def build_item(example, domain, idx):
    if domain == "legal":
        prompt = str(example.get("instruction", "")).strip() + "\n\nLegal question:\n" + str(example.get("prompt", "")).strip()
        reference = str(example.get("answer", "")).strip()
        system = "You are a legal-domain assistant for educational and research purposes."
    elif domain == "math":
        prompt = str(example.get("question", "")).strip()
        reference = str(example.get("answer", "")).strip()
        system = "You are a careful math reasoning assistant."
    elif domain == "code":
        instruction = str(example.get("instruction", "")).strip()
        input_text = str(example.get("input", "") or "").strip()
        prompt = instruction if not input_text else instruction + "\n\nInput:\n" + input_text
        reference = str(example.get("output", "")).strip()
        system = "You are a programming assistant."
    elif domain == "medical":
        instruction = str(example.get("instruction", "")).strip()
        input_text = str(example.get("input", "") or "").strip()
        prompt = instruction if not input_text else instruction + "\n\nPatient question:\n" + input_text
        reference = str(example.get("output", "")).strip()
        system = "You are a medical information assistant."
    elif domain == "finance":
        dataset_system = str(example.get("system_prompt", "") or "").strip()
        user_prompt = str(example.get("user_prompt", "") or "").strip()
        inputs = str(example.get("inputs", "") or "").strip()
        prompt = "\n\n".join(p for p in [dataset_system, user_prompt or inputs] if p)
        reference = str(example.get("answer", "")).strip()
        system = "You are a finance-domain assistant."
    else:
        raise ValueError(f"Unsupported domain: {domain}")

    return {
        "id": idx + 1,
        "reference": reference,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
    }


def normalize_text(text):
    return " ".join(str(text).lower().strip().split())


def token_f1(pred, ref):
    pred_tokens = normalize_text(pred).split()
    ref_tokens = normalize_text(ref).split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    overlap = sum(1 for token in pred_tokens if token in ref_tokens)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(pred, ref):
    return int(normalize_text(pred) == normalize_text(ref))


def keyword_hit_rate(pred, ref):
    words = [
        w.strip(".,;:!?()[]{}\"'").lower()
        for w in str(ref).split()
        if len(w.strip(".,;:!?()[]{}\"'")) >= 6
    ]
    keywords = list(dict.fromkeys(words))
    if not keywords:
        return 0.0
    pred_lower = str(pred).lower()
    return sum(1 for word in keywords if word in pred_lower) / len(keywords)


def length_ratio(pred, ref):
    return max(len(str(pred).split()), 1) / max(len(str(ref).split()), 1)


def extract_answer(full_text):
    for marker in ["assistant\n", "assistant:"]:
        if marker in full_text:
            return full_text.split(marker)[-1].strip()
    return full_text.strip()


def load_model(args):
    # 对于实验E4，需要把这里的 --dtype 改为 fp32 / fp16 / bf16。
    # 对于实验E5，需要把这里扩展为 load_in_8bit 或 load_in_4bit；当前脚本先保留 fp32/fp16/bf16 路径。
    # 对于实验E6，需要把这里的 attn_implementation 改为 default / sdpa / flash_attention_2。
    model_kwargs = {
        "torch_dtype": get_torch_dtype(args.dtype),
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if args.attention_backend != "default":
        model_kwargs["attn_implementation"] = args.attention_backend

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.base_model, **model_kwargs)
    if args.mode == "lora":
        model = PeftModel.from_pretrained(model, lora_name(args.type, args.r, args.train_num))
        # 对于实验E3，需要把这里的 --merge_lora 打开或关闭，比较 merge 前后的速度。
        if args.merge_lora:
            model = model.merge_and_unload()
    model.eval()
    return tokenizer, model


def generate_and_measure(model, tokenizer, data, args):
    outputs = []
    total_output_tokens = 0
    total_prefill_time = 0.0
    total_decode_time = 0.0
    oom_count = 0

    started_at = time.time()
    for start in range(0, len(data), args.batch_size):
        batch = data[start : start + args.batch_size]
        texts = [tokenizer.apply_chat_template(x["messages"], tokenize=False, add_generation_prompt=True) for x in batch]
        inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=args.max_length).to(model.device)
        input_lengths = inputs["attention_mask"].sum(dim=1).tolist()

        try:
            with torch.no_grad():
                prefill_started = time.time()
                _ = model(**inputs, use_cache=args.use_cache)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                total_prefill_time += time.time() - prefill_started

                decode_started = time.time()
                generated = model.generate(
                    **inputs,
                    # 对于实验E1，需要把这里的 --max_new_tokens 改成不同生成长度，例如 64 / 128 / 256 / 512。
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    # 对于实验E7，需要把这里的 --use_cache 改成 true 或 false。
                    use_cache=args.use_cache,
                    pad_token_id=tokenizer.eos_token_id,
                )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                total_decode_time += time.time() - decode_started
        except torch.cuda.OutOfMemoryError:
            oom_count += len(batch)
            torch.cuda.empty_cache()
            continue

        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        output_lengths = [max(int(len(out) - inp), 0) for out, inp in zip(generated, input_lengths)]
        total_output_tokens += sum(output_lengths)
        for item, text, out_len in zip(batch, decoded, output_lengths):
            outputs.append(
                {
                    "reference": item["reference"],
                    "output": extract_answer(text),
                    "output_tokens": out_len,
                }
            )

    total_time = time.time() - started_at
    return outputs, {
        "total_inference_time": total_time,
        "prefill_time": total_prefill_time,
        "decode_time": total_decode_time,
        "total_output_tokens": total_output_tokens,
        "oom_count": oom_count,
    }


def quality_metrics(records):
    if not records:
        return {}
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
    }


def memory_metrics(total_count, oom_count):
    if not torch.cuda.is_available():
        return {
            "peak_gpu_memory_mb": 0,
            "allocated_gpu_memory_mb": 0,
            "reserved_gpu_memory_mb": 0,
            "oom_rate": oom_count / max(total_count, 1),
        }
    return {
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 1024**2,
        "allocated_gpu_memory_mb": torch.cuda.memory_allocated() / 1024**2,
        "reserved_gpu_memory_mb": torch.cuda.memory_reserved() / 1024**2,
        "oom_rate": oom_count / max(total_count, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Qwen inference speed experiments E1-E7.")
    parser.add_argument("--experiment", required=True, choices=["E1", "E2", "E3", "E4", "E5", "E6", "E7"])
    parser.add_argument("--run_id", required=True, help="Experiment run number, used in output filename.")
    parser.add_argument("--type", required=True, choices=DOMAIN_CHOICES)
    parser.add_argument("--mode", choices=["base", "lora"], default="base")
    parser.add_argument("--r", type=int, default=0)
    parser.add_argument("--train_num", type=int, default=0)
    parser.add_argument("--test_num", type=int, default=50)
    parser.add_argument("--base_model", default=BASE_MODEL)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--merge_lora", action="store_true")
    parser.add_argument("--attention_backend", choices=["default", "sdpa", "flash_attention_2"], default="default")
    parser.add_argument("--use_cache", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    # 对于实验E2，需要把这里的 --batch_size 改成不同值，例如 1 / 2 / 4 / 8 / 16。
    # 对于实验E5，需要安装 bitsandbytes 后扩展 load_model 中的量化加载参数。

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    raw_data = load_eval_dataset(args.type, args.test_num)
    data = [build_item(item, args.type, idx) for idx, item in enumerate(raw_data)]
    tokenizer, model = load_model(args)
    records, timing = generate_and_measure(model, tokenizer, data, args)

    total_samples = len(records)
    total_time = timing["total_inference_time"]
    avg_output_length = sum(r["output_tokens"] for r in records) / max(total_samples, 1)
    avg_length_ratio = sum(length_ratio(r["output"], r["reference"]) for r in records) / max(total_samples, 1)

    summary = {
        "experiment": args.experiment,
        "run_id": args.run_id,
        "type": args.type,
        "mode": args.mode,
        "r": args.r,
        "train_num": args.train_num,
        "test_num": args.test_num,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "dtype": args.dtype,
        "merge_lora": args.merge_lora,
        "attention_backend": args.attention_backend,
        "use_cache": args.use_cache,
        "time_metrics": {
            "total_inference_time": total_time,
            "average_latency_per_sample": total_time / max(total_samples, 1),
            "prefill_time": timing["prefill_time"],
            "decode_time": timing["decode_time"],
        },
        "throughput_metrics": {
            "samples_per_second": total_samples / max(total_time, 1e-9),
            "tokens_per_second": timing["total_output_tokens"] / max(total_time, 1e-9),
        },
        "memory_metrics": memory_metrics(args.test_num, timing["oom_count"]),
        "output_length_metrics": {
            "average_output_length": avg_output_length,
            "average_length_ratio": avg_length_ratio,
            "truncation_rate": sum(r["output_tokens"] >= args.max_new_tokens for r in records) / max(total_samples, 1),
            "empty_output_rate": sum(not r["output"].strip() for r in records) / max(total_samples, 1),
        },
        "quality_metrics": quality_metrics(records),
    }

    output_file = f"{args.experiment}_{args.run_id}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved speed experiment summary to {output_file}")


if __name__ == "__main__":
    main()
