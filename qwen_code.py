from datasets import load_dataset

ds=load_dataset("iamtarun/code_instructions_120k_alpaca",split="test[:3]")
print(ds[:3])