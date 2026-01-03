import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)

MODEL_PATH = "llama3_4b_like"
OUT_PATH   = "llama3_4b_like_recovered"

DATASET_NAME = "HuggingFaceH4/ultrachat_200k"
DATASET_SPLIT = "train_sft[:50_000]"

MAX_LENGTH = 1024
LR = 1e-5
EPOCHS = 1

PER_DEVICE_BS = 1
GRAD_ACCUM = 16

USE_BF16 = True
USE_FP16 = False 


def main():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = torch.bfloat16 if USE_BF16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=dtype,
    )

    model.config.pad_token_id = tokenizer.eos_token_id

    #memory savers
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    ds = load_dataset(DATASET_NAME, split=DATASET_SPLIT)

    def preprocess(ex):
        text = tokenizer.apply_chat_template(ex["messages"], tokenize=False)
        return tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
            add_special_tokens=False,
        )

    ds = ds.map(preprocess, remove_columns=ds.column_names, num_proc=1)

    #trainer args
    args = TrainingArguments(
        output_dir=OUT_PATH,
        num_train_epochs=EPOCHS,
        learning_rate=LR,

        per_device_train_batch_size=PER_DEVICE_BS,
        gradient_accumulation_steps=GRAD_ACCUM,

        bf16=USE_BF16,
        fp16=USE_FP16,

        logging_steps=50,
        save_steps=2000,
        save_total_limit=1,

        report_to="none",
        remove_unused_columns=False,

        #keeps Trainer from trying to do extra grad scaling oddities
        max_grad_norm=1.0,
    )

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=collator,
    )

    trainer.train()
    trainer.save_model(OUT_PATH)
    tokenizer.save_pretrained(OUT_PATH)
    print(f"Saved recovered model to: {OUT_PATH}")


if __name__ == "__main__":
    main()
