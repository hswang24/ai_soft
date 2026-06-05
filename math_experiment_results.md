# 数学 GSM8K LoRA 实验结果

## 实验设置

- 基础模型：`Qwen/Qwen2.5-0.5B-Instruct`
- 数据集：`openai/gsm8k`
- 数据集配置：`main`
- 实验领域：`math`
- LoRA 秩：`r=8`
- 训练样本数：`4000`
- 评估样本数：`500`
- 脚本使用的评估数据 split：`train`
- GPU 环境：`torch 2.12.0+cu130`
- 微调参数输出目录：`math_8r_4000_lora/`

## 生成文件

| 版本 | 详细输出文件 | 汇总指标文件 | 行数 |
| --- | --- | --- | ---: |
| Base 基础模型版 | `eval_math_base_4000_outputs.jsonl` | `eval_math_base_4000_summary.json` | 500 |
| LoRA 微调版 | `eval_math_8r_4000_outputs.jsonl` | `eval_math_8r_4000_summary.json` | 500 |

文件大小：

| 路径 | 大小 |
| --- | ---: |
| `eval_math_base_4000_outputs.jsonl` | 988K |
| `eval_math_8r_4000_outputs.jsonl` | 764K |
| `eval_math_base_4000_summary.json` | 4.0K |
| `eval_math_8r_4000_summary.json` | 4.0K |

## Base 基础模型版

Base 版不加载 LoRA 微调参数，使用基础模型直接在 `openai/gsm8k` 的 500 条样本上评估。

运行命令：

```bash
HF_HOME=/home/cat/ai_soft/.hf-cache HF_HUB_DISABLE_XET=1 .venv/bin/python qwen_test_batch.py --domain math --adapter_path none --eval_size 500 --batch_size 1 --max_new_tokens 128 --dtype float16 --output_file eval_math_base_4000_outputs.jsonl --summary_file eval_math_base_4000_summary.json
```

汇总结果：

```json
{
  "bleu": 0.06949735212615384,
  "rouge1": 0.3667299319159122,
  "rouge2": 0.13785343379322285,
  "rougeL": 0.2398106293877818,
  "chrf": 30.480314116756684,
  "exact_match": 0.0,
  "token_f1": 0.28541952488983624,
  "keyword_hit_rate": 0.3230502202980161,
  "avg_length_ratio": 2.2039475003453943
}
```

## LoRA 微调版

LoRA 版先在 `openai/gsm8k` 上抽样 4000 条训练 `math_8r_4000_lora`，再加载该 adapter 在同样规模的 500 条样本上评估。

训练命令：

```bash
HF_HOME=/home/cat/ai_soft/.hf-cache HF_HUB_DISABLE_XET=1 .venv/bin/python qwen_LoRA_train.py --domain math --train_size 4000 --batch_size 1 --gradient_accumulation_steps 8 --max_length 1024 --output_dir ./math_8r_4000_lora
```

评估命令：

```bash
HF_HOME=/home/cat/ai_soft/.hf-cache HF_HUB_DISABLE_XET=1 .venv/bin/python qwen_test_batch.py --domain math --adapter_path ./math_8r_4000_lora --eval_size 500 --batch_size 1 --max_new_tokens 128 --dtype float16 --output_file eval_math_8r_4000_outputs.jsonl --summary_file eval_math_8r_4000_summary.json
```

汇总结果：

```json
{
  "bleu": 0.3378984314844414,
  "rouge1": 0.5459618731179141,
  "rouge2": 0.30671184748798636,
  "rougeL": 0.4458240455456044,
  "chrf": 41.03816771864551,
  "exact_match": 0.0,
  "token_f1": 0.40589683839063356,
  "keyword_hit_rate": 0.39717724126503906,
  "avg_length_ratio": 0.9848106411524695
}
```

## 指标对比

| 指标 | Base 基础模型版 | LoRA 微调版 | 变化 |
| --- | ---: | ---: | ---: |
| BLEU | 0.069497 | 0.337898 | +0.268401 |
| ROUGE-1 | 0.366730 | 0.545962 | +0.179232 |
| ROUGE-2 | 0.137853 | 0.306712 | +0.168858 |
| ROUGE-L | 0.239811 | 0.445824 | +0.206013 |
| CHRF | 30.480314 | 41.038168 | +10.557854 |
| Exact match | 0.000000 | 0.000000 | +0.000000 |
| Token F1 | 0.285420 | 0.405897 | +0.120477 |
| Keyword hit rate | 0.323050 | 0.397177 | +0.074127 |
| Average length ratio | 2.203948 | 0.984811 | -1.219137 |

## 结论

- LoRA 微调版在 BLEU、ROUGE、CHRF、token F1 和 keyword hit rate 上都高于 Base 基础模型版。
- Base 版平均输出长度明显长于参考答案，`avg_length_ratio=2.2039`。
- LoRA 版平均输出长度更接近参考答案，`avg_length_ratio=0.9848`。
- 两个版本的 `exact_match` 都是 `0.0`，因为该指标要求生成文本和参考答案完整归一化后一字不差地匹配；对于包含推理过程的数学题回答，这个指标非常严格。
