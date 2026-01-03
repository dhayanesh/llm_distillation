import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CKPT = "llama3_4b_like_recovered/checkpoint-3125"
OUT  = "llama3_4b_like_recovered_clean"

tokenizer = AutoTokenizer.from_pretrained(CKPT)
model = AutoModelForCausalLM.from_pretrained(
    CKPT,
    torch_dtype=torch.bfloat16,
)

tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

model.save_pretrained(OUT, safe_serialization=True)
tokenizer.save_pretrained(OUT)

print("Clean recovered model saved to:", OUT)
