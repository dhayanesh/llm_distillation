import os
import argparse
from collections import defaultdict

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def build_calibration_ds(tokenizer, num_samples=512, max_len=2048, seed=42):
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    ds = ds.shuffle(seed=seed).select(range(num_samples))

    def preprocess(ex):
        return {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False)}

    ds = ds.map(preprocess)

    def tokenize_fn(ex):
        return tokenizer(
            ex["text"],
            padding=False,
            truncation=True,
            max_length=max_len,
            add_special_tokens=False,
        )

    ds = ds.map(tokenize_fn, remove_columns=ds.column_names)
    return ds


def collect_mlp_importance(model, ds):
    mlp_importance = defaultdict(list)
    hooks = []

    def mlp_hook(layer_idx):
        def hook(module, inputs, output):
            # output: (B,S,intermediate)
            scores = output.abs().mean(dim=(0, 1))
            mlp_importance[layer_idx].append(scores.detach().cpu())
        return hook

    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.mlp.up_proj.register_forward_hook(mlp_hook(i)))

    model.eval()
    with torch.no_grad():
        for sample in ds:
            input_ids = torch.tensor(sample["input_ids"]).unsqueeze(0).to(model.device)
            model(input_ids)

    for h in hooks:
        h.remove()

    for k in mlp_importance:
        mlp_importance[k] = torch.stack(mlp_importance[k]).mean(0)
    return mlp_importance


def collect_hidden_importance(model, ds):
    hidden_scores = []
    hooks = []

    def layer_out_hook(module, inputs, output):
        hs = output
        if isinstance(hs, tuple):
            hs = hs[0]
        score = hs.abs().mean(dim=(0, 1)).detach().cpu()  # (H,)
        hidden_scores.append(score)

    for layer in model.model.layers:
        hooks.append(layer.register_forward_hook(layer_out_hook))

    model.eval()
    with torch.no_grad():
        for sample in ds:
            input_ids = torch.tensor(sample["input_ids"]).unsqueeze(0).to(model.device)
            model(input_ids)

    for h in hooks:
        h.remove()

    return torch.stack(hidden_scores).mean(0)


# Depth prune (32 -> 16)
@torch.no_grad()
def prune_depth_keep_first_half(model):
    """
    4B-like depth prune: keep layers 0..15, drop 16..31.
    NVIDIA found middle layers best to remove; keeping the first half is a strong baseline.
    """
    old_layers = model.model.layers
    assert len(old_layers) == 32, f"Expected 32 layers, got {len(old_layers)}"
    kept = torch.nn.ModuleList([old_layers[i] for i in range(16)])
    model.model.layers = kept
    model.config.num_hidden_layers = 16


# Width prune
@torch.no_grad()
def prune_mlp_intermediate(model, mlp_importance, target_intermediate):
    for i, layer in enumerate(model.model.layers):
        imp = mlp_importance[i]
        keep = torch.topk(imp, k=target_intermediate, largest=True).indices
        keep, _ = torch.sort(keep)

        layer.mlp.gate_proj.weight = torch.nn.Parameter(layer.mlp.gate_proj.weight[keep, :])
        layer.mlp.up_proj.weight = torch.nn.Parameter(layer.mlp.up_proj.weight[keep, :])
        layer.mlp.down_proj.weight = torch.nn.Parameter(layer.mlp.down_proj.weight[:, keep])

        if hasattr(layer.mlp, "intermediate_size"):
            layer.mlp.intermediate_size = target_intermediate

    model.config.intermediate_size = target_intermediate


@torch.no_grad()
def prune_hidden_width_gqa(model, hidden_keep_idx, new_hidden, head_dim=128):
    cfg = model.config
    old_hidden = cfg.hidden_size
    assert len(hidden_keep_idx) == new_hidden
    assert new_hidden % head_dim == 0

    new_num_heads = new_hidden // head_dim
    assert new_num_heads % 4 == 0, "Llama3 GQA ratio requires heads divisible by 4"
    new_num_kv_heads = new_num_heads // 4
    new_kv = new_num_kv_heads * head_dim

    # embeddings & head
    model.model.embed_tokens.weight = torch.nn.Parameter(model.model.embed_tokens.weight[:, hidden_keep_idx])
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight[:, hidden_keep_idx])

    # final norm
    model.model.norm.weight = torch.nn.Parameter(model.model.norm.weight[hidden_keep_idx])

    # per-layer
    for layer in model.model.layers:
        layer.input_layernorm.weight = torch.nn.Parameter(layer.input_layernorm.weight[hidden_keep_idx])
        layer.post_attention_layernorm.weight = torch.nn.Parameter(layer.post_attention_layernorm.weight[hidden_keep_idx])

        attn = layer.self_attn
        mlp = layer.mlp

        # q_proj: (old_hidden, old_hidden) -> keep rows & cols
        attn.q_proj.weight = torch.nn.Parameter(attn.q_proj.weight[hidden_keep_idx, :][:, hidden_keep_idx])

        # k/v: (old_kv, old_hidden) -> output rows down to new_kv, input cols to hidden_keep_idx
        kv_out_keep = torch.arange(new_kv)
        attn.k_proj.weight = torch.nn.Parameter(attn.k_proj.weight[kv_out_keep, :][:, hidden_keep_idx])
        attn.v_proj.weight = torch.nn.Parameter(attn.v_proj.weight[kv_out_keep, :][:, hidden_keep_idx])

        # o_proj: (old_hidden, old_hidden) -> keep rows & cols
        attn.o_proj.weight = torch.nn.Parameter(attn.o_proj.weight[hidden_keep_idx, :][:, hidden_keep_idx])

        # MLP in/out
        mlp.gate_proj.weight = torch.nn.Parameter(mlp.gate_proj.weight[:, hidden_keep_idx])
        mlp.up_proj.weight = torch.nn.Parameter(mlp.up_proj.weight[:, hidden_keep_idx])
        mlp.down_proj.weight = torch.nn.Parameter(mlp.down_proj.weight[hidden_keep_idx, :])

    cfg.hidden_size = new_hidden
    cfg.num_attention_heads = new_num_heads
    cfg.num_key_value_heads = new_num_kv_heads
    cfg.head_dim = head_dim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="llama3_8b")
    ap.add_argument("--out", type=str, default="llama3_4b_like_pruned")

    ap.add_argument("--calib_samples", type=int, default=512)
    ap.add_argument("--max_len", type=int, default=2048)

    # 4B-like targets
    ap.add_argument("--target_hidden", type=int, default=3072)
    ap.add_argument("--target_intermediate", type=int, default=9216)
    ap.add_argument("--head_dim", type=int, default=128)

    ap.add_argument("--skip_depth_prune", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()

    print("Loaded model")
    print("Layers:", model.config.num_hidden_layers)
    print("Hidden:", model.config.hidden_size)
    print("Intermediate:", model.config.intermediate_size)
    print("Heads:", model.config.num_attention_heads, "KV:", model.config.num_key_value_heads)

    # Depth prune first (structural)
    if not args.skip_depth_prune:
        prune_depth_keep_first_half(model)
        print("After depth prune -> Layers:", model.config.num_hidden_layers)

    # Calibration
    ds = build_calibration_ds(tok, args.calib_samples, args.max_len)
    print("Calibration samples:", len(ds))

    # Collect importance (after depth prune so indices match)
    mlp_imp = collect_mlp_importance(model, ds)
    hidden_imp = collect_hidden_importance(model, ds)

    # MLP prune
    print("Pruning MLP intermediate ->", args.target_intermediate)
    prune_mlp_intermediate(model, mlp_imp, args.target_intermediate)
    print("Intermediate now:", model.config.intermediate_size)

    # Hidden prune
    old_hidden = model.config.hidden_size
    new_hidden = args.target_hidden
    assert new_hidden < old_hidden, f"target_hidden must be < {old_hidden}"

    keep = torch.topk(hidden_imp, k=new_hidden, largest=True).indices
    keep, _ = torch.sort(keep)

    print(f"Pruning hidden width {old_hidden} -> {new_hidden} (GQA-consistent)")
    prune_hidden_width_gqa(model, keep, new_hidden, head_dim=args.head_dim)
    print("Hidden now:", model.config.hidden_size)
    print("Heads now:", model.config.num_attention_heads, "KV now:", model.config.num_key_value_heads)

    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
