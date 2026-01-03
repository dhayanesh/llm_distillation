# Knowledge distillation (teacher->student) for Llama-3 with 2× A5000 (24GB each),
# using a memory-light optimizer (Adafactor) to avoid Adam OOM.
#
# Teacher on GPU0, Student on GPU1.
# KD loss = (1-α)*CE + α*TopK-KL(teacher || student) with temperature T.
#
# Notes:
# - Uses Top-K KD to avoid full 128k vocab KL memory blowups.
# - Saves model-only (no optimizer checkpoints) to avoid disk bloat.
# - Uses bf16 if available, otherwise fp16.

import os
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
from transformers.optimization import Adafactor


# -----------------------
# USER CONFIG
# -----------------------
TEACHER_PATH = "llama3_8b"                      
STUDENT_PATH = "llama3_4b_like_recovered_clean"
OUT_PATH     = "llama3_4b_like_distilled"

DATASET_NAME  = "HuggingFaceH4/ultrachat_200k"
DATASET_SPLIT = "train_sft[:100_000]"           #adjust

MAX_LENGTH = 768                                 #768 is safer than 1024 on 24GB while doing KD
BATCH_SIZE = 1
GRAD_ACCUM = 16

EPOCHS = 1
LR = 5e-6
WARMUP_RATIO = 0.03

# KD
ALPHA_KD = 0.7
TEMPERATURE = 2.0
TOPK = 128                                       #128 is a good tradeoff for memory/quality

# Devices
TEACHER_DEVICE = "cuda:0"
STUDENT_DEVICE = "cuda:1"

# Precision
USE_BF16 = True
USE_FP16 = False

# Logging & saving
LOG_EVERY = 25
SAVE_EVERY_STEPS = 0                             #0 disables intermediate saves


@dataclass
class CausalCollator:
    tokenizer: Any

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch = self.tokenizer.pad(features, padding=True, return_tensors="pt")
        labels = batch["input_ids"].clone()
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch


def build_dataset(tokenizer, split: str, max_len: int):
    ds = load_dataset(DATASET_NAME, split=split)

    def preprocess(ex):
        text = tokenizer.apply_chat_template(ex["messages"], tokenize=False)
        return tokenizer(
            text,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        )

    ds = ds.map(preprocess, remove_columns=ds.column_names, num_proc=1)
    return ds


def shift_for_causal(logits: torch.Tensor, labels: torch.Tensor):
    # logits: [B,S,V], labels: [B,S]
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid_mask = (shift_labels != -100)
    return shift_logits, shift_labels, valid_mask


def kd_topk_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    topk: int,
    temperature: float,
):
    """
    Top-K KL distillation per token over teacher's top-k tokens:
      KL(teacher || student) computed on that subset.
    """
    #teacher topk indices: [B,S,K]
    topk_vals, topk_idx = torch.topk(teacher_logits, k=topk, dim=-1)

    #gather student logits at those indices: [B,S,K]
    student_topk = torch.gather(student_logits, dim=-1, index=topk_idx)

    t = temperature
    teacher_log_probs = F.log_softmax(topk_vals / t, dim=-1)     # [B,S,K]
    student_log_probs = F.log_softmax(student_topk / t, dim=-1)  # [B,S,K]
    teacher_probs = teacher_log_probs.exp()

    #KL(teacher || student) = sum p_t * (log p_t - log p_s)
    kl = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)  # [B,S]

    kl = kl.masked_fill(~valid_mask, 0.0)
    denom = valid_mask.sum().clamp_min(1)
    return (kl.sum() / denom) * (t * t)


def main():
    # os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    torch.backends.cuda.matmul.allow_tf32 = True

    #dtype / autocast control
    dtype = torch.bfloat16 if USE_BF16 else (torch.float16 if USE_FP16 else torch.float32)
    use_autocast = USE_BF16 or USE_FP16

    #tokenizer (student + teacher should share vocab)
    tokenizer = AutoTokenizer.from_pretrained(STUDENT_PATH)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    #load teacher on GPU0 (no grad)
    teacher = AutoModelForCausalLM.from_pretrained(
        TEACHER_PATH,
        torch_dtype=dtype,
    ).to(TEACHER_DEVICE)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    #load student on GPU1
    student = AutoModelForCausalLM.from_pretrained(
        STUDENT_PATH,
        torch_dtype=dtype,
    ).to(STUDENT_DEVICE)

    student.config.use_cache = False
    student.gradient_checkpointing_enable()
    student.config.pad_token_id = tokenizer.eos_token_id
    student.train()

    ds = build_dataset(tokenizer, DATASET_SPLIT, MAX_LENGTH)
    dl = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=CausalCollator(tokenizer),
        num_workers=0,
        pin_memory=True,
    )

    #Mem-light optimizer: Adafactor
    optim = Adafactor(
        student.parameters(),
        lr=LR,
        scale_parameter=False,
        relative_step=False,
        warmup_init=False,
    )

    total_steps = math.ceil(len(dl) / GRAD_ACCUM) * EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)
    sched = get_linear_schedule_with_warmup(
        optim,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    scaler = torch.amp.GradScaler("cuda", enabled=USE_FP16)

    def to_dev(batch, dev):
        return {k: v.to(dev, non_blocking=True) for k, v in batch.items()}

    global_step = 0
    optim.zero_grad(set_to_none=True)
    start = time.time()

    for epoch in range(EPOCHS):
        for step, batch in enumerate(dl, start=1):
            batch_t = to_dev(batch, TEACHER_DEVICE)
            batch_s = to_dev(batch, STUDENT_DEVICE)

            # Teacher forward (GPU0)
            with torch.no_grad():
                with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_autocast):
                    t_out = teacher(
                        input_ids=batch_t["input_ids"],
                        attention_mask=batch_t["attention_mask"],
                    )
                    teacher_logits = t_out.logits  # [B,S,V]

            # Student forward (GPU1)
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=use_autocast):
                s_out = student(
                    input_ids=batch_s["input_ids"],
                    attention_mask=batch_s["attention_mask"],
                    labels=batch_s["labels"],
                )
                ce_loss = s_out.loss
                student_logits = s_out.logits

            # Shift for causal
            s_shift, _, valid_mask = shift_for_causal(student_logits, batch_s["labels"])

            # Move teacher logits to student GPU for KD
            teacher_logits = teacher_logits.to(STUDENT_DEVICE, non_blocking=True)
            t_shift, _, _ = shift_for_causal(teacher_logits, batch_s["labels"])

            # KD (TopK KL)
            kd_loss = kd_topk_kl(
                student_logits=s_shift,
                teacher_logits=t_shift,
                valid_mask=valid_mask,
                topk=TOPK,
                temperature=TEMPERATURE,
            )

            loss = (1.0 - ALPHA_KD) * ce_loss + ALPHA_KD * kd_loss
            loss = loss / GRAD_ACCUM

            if USE_FP16:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            # Free big tensors before optimizer step
            del teacher_logits, t_shift, t_out
            torch.cuda.empty_cache()

            if step % GRAD_ACCUM == 0:
                # Step optimizer
                if USE_FP16:
                    scaler.unscale_(optim)
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    scaler.step(optim)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    optim.step()

                sched.step()
                optim.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % LOG_EVERY == 0:
                    lr_now = sched.get_last_lr()[0]
                    elapsed_min = (time.time() - start) / 60.0
                    print(
                        f"step={global_step}/{total_steps} "
                        f"loss={(loss.item()*GRAD_ACCUM):.4f} "
                        f"ce={ce_loss.item():.4f} kd={kd_loss.item():.4f} "
                        f"lr={lr_now:.2e} "
                        f"elapsed={elapsed_min:.1f}m"
                    )

                if SAVE_EVERY_STEPS and (global_step % SAVE_EVERY_STEPS == 0):
                    tmp = f"{OUT_PATH}_tmp_step{global_step}"
                    os.makedirs(tmp, exist_ok=True)
                    student.save_pretrained(tmp, safe_serialization=True)
                    tokenizer.save_pretrained(tmp)
                    print(f"Saved intermediate model-only checkpoint to: {tmp}")

    os.makedirs(OUT_PATH, exist_ok=True)
    student.save_pretrained(OUT_PATH, safe_serialization=True)
    tokenizer.save_pretrained(OUT_PATH)
    print(f"Done. Distilled student saved to: {OUT_PATH}")


if __name__ == "__main__":
    main()
