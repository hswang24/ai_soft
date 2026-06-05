import json
import math
import argparse
from pathlib import Path
from datasets import load_dataset
import torch
import evaluate
from transformers import AutoTokenizer,AutoModelForCausalLM
from peft import PeftModel


def load_jsonl(path):
    data=[]
    with open(path,"r",encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if line:
                data.append(json.loads(line))
    return data


def build_messages(item,system_prompt):
    return [
        {"role":"system","content":system_prompt},
        {"role":"user","content":item["prompt"]}
    ]


def build_inference_dataset(data,system_prompt):
    infer_data=[]
    for item in data:
        infer_data.append({
            "id":item["id"],
            "category":item.get("category","unknown"),
            "prompt":item["prompt"],
            "reference":item["reference"],
            "messages":build_messages(item,system_prompt)
        })
    return infer_data

def build_code_messages(item,system_prompt):
    instruction=item.get("instruction","")
    input_text=item.get("input","")

    if input_text is not None and input_text.strip()!="":
        user_content=instruction.strip()+"\n\nInput:\n"+input_text.strip()
    else:
        user_content=instruction.strip()

    return [
        {"role":"system","content":system_prompt},
        {"role":"user","content":user_content}
    ]


def build_code_inference_dataset(data,system_prompt):
    infer_data=[]

    for idx,item in enumerate(data):
        instruction=item.get("instruction","")
        input_text=item.get("input","")
        reference=item.get("output","")

        if input_text is not None and input_text.strip()!="":
            prompt=instruction.strip()+"\n\nInput:\n"+input_text.strip()
        else:
            prompt=instruction.strip()

        infer_data.append({
            "id":item.get("id",idx+1),
            "category":item.get("category","code"),
            "prompt":prompt,
            "reference":reference,
            "messages":build_code_messages(item,system_prompt)
        })

    return infer_data


def load_model(base_name,adapter_path=None,dtype="float16"):
    tokenizer=AutoTokenizer.from_pretrained(base_name,trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token=tokenizer.eos_token

    if dtype=="bf16":
        torch_dtype=torch.bfloat16
    elif dtype=="float16":
        torch_dtype=torch.float16
    else:
        torch_dtype=torch.float32

    base_model=AutoModelForCausalLM.from_pretrained(
        base_name,
        dtype=torch_dtype,
        device_map="auto",
        trust_remote_code=True
    )

    if adapter_path is not None and adapter_path.lower()!="none":
        model=PeftModel.from_pretrained(base_model,adapter_path)
    else:
        model=base_model

    model.eval()
    return tokenizer,model


def extract_assistant_answer(full_text):
    # Qwen decode 后可能包含 system/user/assistant 全部文本。
    # 这里尽量只截取最后 assistant 后面的内容。
    markers=["assistant\n","assistant:"]
    for m in markers:
        if m in full_text:
            return full_text.split(m)[-1].strip()
    return full_text.strip()


def batch_generate(model,tokenizer,infer_data,batch_size=4,max_new_tokens=128):
    outputs=[]

    for start in range(0,len(infer_data),batch_size):
        batch=infer_data[start:start+batch_size]

        texts=[
            tokenizer.apply_chat_template(
                item["messages"],
                tokenize=False,
                add_generation_prompt=True
            )
            for item in batch
        ]

        inputs=tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024
        ).to(model.device)

        with torch.no_grad():
            generated=model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id
            )

        decoded=tokenizer.batch_decode(generated,skip_special_tokens=True)

        for item,full_text in zip(batch,decoded):
            answer=extract_assistant_answer(full_text)
            outputs.append({
                "id":item["id"],
                "category":item["category"],
                "prompt":item["prompt"],
                "reference":item["reference"],
                "output":answer,
                "full_decoded":full_text
            })

    return outputs


def normalize_text(s):
    return " ".join(s.lower().strip().split())


def exact_match(pred,ref):
    return int(normalize_text(pred)==normalize_text(ref))


def token_f1(pred,ref):
    pred_tokens=normalize_text(pred).split()
    ref_tokens=normalize_text(ref).split()
    if len(pred_tokens)==0 or len(ref_tokens)==0:
        return 0.0

    common={}
    for t in pred_tokens:
        common[t]=common.get(t,0)+1

    overlap=0
    for t in ref_tokens:
        if common.get(t,0)>0:
            overlap+=1
            common[t]-=1

    if overlap==0:
        return 0.0

    precision=overlap/len(pred_tokens)
    recall=overlap/len(ref_tokens)
    return 2*precision*recall/(precision+recall)


def keyword_hit_rate(pred,ref):
    # 简单版：把 reference 中较长的词当作关键词，检查 output 是否命中。
    # 适合粗略衡量是否提到参考答案中的核心术语。
    ref_words=[
        w.strip(".,;:!?()[]{}\"'").lower()
        for w in ref.split()
    ]
    keywords=[]
    for w in ref_words:
        if len(w)>=6 and w not in keywords:
            keywords.append(w)

    if len(keywords)==0:
        return 0.0

    pred_lower=pred.lower()
    hits=sum(1 for w in keywords if w in pred_lower)
    return hits/len(keywords)


def length_ratio(pred,ref):
    pred_len=max(len(pred.split()),1)
    ref_len=max(len(ref.split()),1)
    return pred_len/ref_len


def compute_generation_metrics(records):
    predictions=[r["output"] for r in records]
    references=[r["reference"] for r in records]

    bleu=evaluate.load("bleu")
    rouge=evaluate.load("rouge")
    chrf=evaluate.load("chrf")

    bleu_score=bleu.compute(
        predictions=predictions,
        references=[[r] for r in references]
    )

    rouge_score=rouge.compute(
        predictions=predictions,
        references=references
    )

    chrf_score=chrf.compute(
        predictions=predictions,
        references=references
    )

    em_scores=[]
    f1_scores=[]
    keyword_scores=[]
    length_ratios=[]

    for pred,ref in zip(predictions,references):
        em_scores.append(exact_match(pred,ref))
        f1_scores.append(token_f1(pred,ref))
        keyword_scores.append(keyword_hit_rate(pred,ref))
        length_ratios.append(length_ratio(pred,ref))

    summary={
        "bleu":bleu_score["bleu"],
        "rouge1":rouge_score["rouge1"],
        "rouge2":rouge_score["rouge2"],
        "rougeL":rouge_score["rougeL"],
        "chrf":chrf_score["score"],
        "exact_match":sum(em_scores)/len(em_scores),
        "token_f1":sum(f1_scores)/len(f1_scores),
        "keyword_hit_rate":sum(keyword_scores)/len(keyword_scores),
        "avg_length_ratio":sum(length_ratios)/len(length_ratios)
    }

    for r,em,f1,kw,lr in zip(records,em_scores,f1_scores,keyword_scores,length_ratios):
        r["exact_match"]=em
        r["token_f1"]=f1
        r["keyword_hit_rate"]=kw
        r["length_ratio"]=lr

    return summary,records


def compute_reference_loss(model,tokenizer,infer_data,batch_size=2,max_length=1024):
    # 这个指标衡量模型对 reference answer 的预测能力。
    # 简化实现：把 prompt + reference 拼成完整 assistant 回复文本，然后算整体 LM loss。
    losses=[]

    for start in range(0,len(infer_data),batch_size):
        batch=infer_data[start:start+batch_size]

        texts=[]
        for item in batch:
            messages=[
                {"role":"system","content":item["messages"][0]["content"]},
                {"role":"user","content":item["prompt"]},
                {"role":"assistant","content":item["reference"]}
            ]
            text=tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )
            texts.append(text)

        inputs=tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length
        ).to(model.device)

        labels=inputs["input_ids"].clone()
        labels[inputs["attention_mask"]==0]=-100

        with torch.no_grad():
            out=model(**inputs,labels=labels)

        losses.append(out.loss.item())

    avg_loss=sum(losses)/len(losses)
    ppl=math.exp(avg_loss) if avg_loss<20 else float("inf")
    return avg_loss,ppl


def save_jsonl(records,path):
    with open(path,"w",encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r,ensure_ascii=False)+"\n")


def save_json(obj,path):
    with open(path,"w",encoding="utf-8") as f:
        json.dump(obj,f,ensure_ascii=False,indent=2)


def main():
    parser=argparse.ArgumentParser()
    # parser.add_argument("--eval_file",type=str,default="eval_questions_fixed.jsonl")
    parser.add_argument("--base_model",type=str,default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter_path",type=str,default="./code_8r_4000_lora")
    parser.add_argument("--output_file",type=str,default="eval_code_8r_4000_outputs.jsonl")
    parser.add_argument("--summary_file",type=str,default="eval_code_8r_4000_summary.json")
    parser.add_argument("--batch_size",type=int,default=4)
    parser.add_argument("--max_new_tokens",type=int,default=128)
    parser.add_argument("--dtype",type=str,default="float16",choices=["float16","bf16","float32"])
    parser.add_argument("--compute_loss",action="store_true")
    args=parser.parse_args()

    system_prompt=(
        "You are a machine learning teaching assistant. "
        "Answer clearly, accurately, and in the context of large language models when relevant."
    )

    system_prompt_code=(
    "You are a programming assistant. "
    "Provide correct, concise, and runnable code when appropriate."
)

    # raw_data=load_jsonl(args.eval_file)
    raw_data=load_dataset("iamtarun/code_instructions_120k_alpaca",split="train")
    raw_data=raw_data.shuffle(seed=42).select(range(300))
    # infer_data=build_inference_dataset(raw_data,system_prompt)
    
    infer_data=build_code_inference_dataset(raw_data,system_prompt_code)

    print(f"Loaded {len(infer_data)} evaluation examples.")
    print("Example inference structure:")
    print(json.dumps(infer_data[0],ensure_ascii=False,indent=2))

    tokenizer,model=load_model(
        base_name=args.base_model,
        adapter_path=args.adapter_path,
        dtype=args.dtype
    )

    records=batch_generate(
        model=model,
        tokenizer=tokenizer,
        infer_data=infer_data,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens
    )

    summary,records=compute_generation_metrics(records)

    if args.compute_loss:
        eval_loss,ppl=compute_reference_loss(
            model=model,
            tokenizer=tokenizer,
            infer_data=infer_data
        )
        summary["eval_loss"]=eval_loss
        summary["perplexity"]=ppl

    save_jsonl(records,args.output_file)
    save_json(summary,args.summary_file)

    print("Evaluation summary:")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print(f"Saved detailed outputs to {args.output_file}")
    print(f"Saved summary to {args.summary_file}")


if __name__=="__main__":
    main()