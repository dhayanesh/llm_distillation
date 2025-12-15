# prune_llama3.py
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from collections import defaultdict

# =========================
# CONFIG
# =========================
MODEL_NAME = "llama3_8b"
OUTPUT_DIR = "llama3-8b-pruned"

NUM_CALIBRATION_SAMPLES = 512
MAX_SEQUENCE_LENGTH = 2048

HEAD_PRUNE_RATIO = 0.4   # prune 40% attention heads
MLP_PRUNE_RATIO  = 0.3   # prune 30% MLP neurons

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# LOAD MODEL & TOKENIZER
# =========================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto"
)
model.eval()

# =========================
# LOAD CALIBRATION DATA
# =========================
ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
ds = ds.shuffle(seed=42).select(range(NUM_CALIBRATION_SAMPLES))

def preprocess(example):
    return {
        "text": tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False
        )
    }

ds = ds.map(preprocess)

def tokenize(sample):
    return tokenizer(
        sample["text"],
        padding=False,
        truncation=True,
        max_length=MAX_SEQUENCE_LENGTH,
        add_special_tokens=False,
    )

ds = ds.map(tokenize, remove_columns=ds.column_names)

# =========================
# IMPORTANCE STORAGE
# =========================
head_importance = defaultdict(list)
mlp_importance = defaultdict(list)

# =========================
# HOOKS
# =========================
def attn_hook(layer_idx):
    def hook(module, inputs, output):
        # HF LlamaAttention returns (attn_output, attn_weights)
        attn_output = output[0]  # shape: (batch, seq, hidden)

        b, s, h = attn_output.shape
        num_heads = module.num_attention_heads
        head_dim = module.head_dim

        out = attn_output.view(b, s, num_heads, head_dim)
        scores = torch.norm(out, dim=(0, 1, 3))  # per-head importance

        head_importance[layer_idx].append(scores.detach().cpu())
    return hook



def mlp_hook(layer_idx):
    def hook(module, inputs, output):
        # output: (batch, seq, intermediate)
        scores = output.abs().mean(dim=(0, 1))
        mlp_importance[layer_idx].append(scores.detach().cpu())
    return hook


hooks = []
for i, layer in enumerate(model.model.layers):
    hooks.append(layer.self_attn.register_forward_hook(attn_hook(i)))
    hooks.append(layer.mlp.up_proj.register_forward_hook(mlp_hook(i)))

# =========================
# CALIBRATION FORWARD PASSES
# =========================
for sample in ds:
    input_ids = torch.tensor(sample["input_ids"]).unsqueeze(0).to(model.device)
    with torch.no_grad():
        model(input_ids)

# Remove hooks
for h in hooks:
    h.remove()

# =========================
# AGGREGATE IMPORTANCE
# =========================
for k in head_importance:
    head_importance[k] = torch.stack(head_importance[k]).mean(0)

for k in mlp_importance:
    mlp_importance[k] = torch.stack(mlp_importance[k]).mean(0)

# =========================
# PRUNING FUNCTIONS
# =========================
def prune_attention_heads(layer, importance, prune_ratio):
    num_heads = layer.self_attn.num_heads
    head_dim = layer.self_attn.head_dim

    num_prune = int(num_heads * prune_ratio)
    keep_heads = torch.argsort(importance)[num_prune:]

    def prune_linear(lin):
        W = lin.weight.view(num_heads, head_dim, -1)[keep_heads]
        lin.weight = torch.nn.Parameter(W.reshape(-1, W.shape[-1]))

        if lin.bias is not None:
            b = lin.bias.view(num_heads, head_dim)[keep_heads]
            lin.bias = torch.nn.Parameter(b.reshape(-1))

    prune_linear(layer.self_attn.q_proj)
    prune_linear(layer.self_attn.k_proj)
    prune_linear(layer.self_attn.v_proj)

    layer.self_attn.o_proj.weight = torch.nn.Parameter(
        layer.self_attn.o_proj.weight[:, keep_heads.repeat_interleave(head_dim)]
    )

    layer.self_attn.num_heads = len(keep_heads)


def prune_mlp(layer, importance, prune_ratio):
    hidden = importance.shape[0]
    num_prune = int(hidden * prune_ratio)
    keep_idx = torch.argsort(importance)[num_prune:]

    layer.mlp.up_proj.weight = torch.nn.Parameter(
        layer.mlp.up_proj.weight[keep_idx]
    )
    layer.mlp.gate_proj.weight = torch.nn.Parameter(
        layer.mlp.gate_proj.weight[keep_idx]
    )
    layer.mlp.down_proj.weight = torch.nn.Parameter(
        layer.mlp.down_proj.weight[:, keep_idx]
    )

    layer.mlp.intermediate_size = len(keep_idx)

# =========================
# APPLY PRUNING
# =========================
for i, layer in enumerate(model.model.layers):
    prune_attention_heads(layer, head_importance[i], HEAD_PRUNE_RATIO)
    prune_mlp(layer, mlp_importance[i], MLP_PRUNE_RATIO)

# =========================
# FIX CONFIG & SAVE
# =========================
model.config.num_attention_heads = model.model.layers[0].self_attn.num_heads
model.config.intermediate_size = model.model.layers[0].mlp.intermediate_size

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"Pruned model saved to: {OUTPUT_DIR}")
