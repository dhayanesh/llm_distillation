# LLM Distillation Pipeline

A complete pipeline for compressing large language models (LLMs) through structured pruning and knowledge distillation. This project demonstrates how to reduce a Llama-3 8B model to a 4B-like model while maintaining performance through pruning and knowledge distillation techniques.

## Overview

This pipeline implements a two-stage compression approach:

1. **Structured Pruning**: Reduces model size by removing layers (depth pruning) and neurons (width pruning) based on importance scores
2. **Knowledge Distillation**: Transfers knowledge from a larger teacher model (8B) to the smaller pruned student model (4B-like)

## Project Structure

- `download_model.py` - Downloads the Llama-3 8B Instruct model from HuggingFace
- `prune_llama3_8b.py` - Prunes the 8B model to 4B-like dimensions (depth + width pruning)
- `recovery_sft.py` - Fine-tunes the pruned model to recover performance
- `clean_model.py` - Cleans up recovered model checkpoints
- `kd_distill_llama3.py` - Knowledge distillation from teacher to student model

## Requirements

- Python 3.8+
- PyTorch
- Transformers
- Datasets
- HuggingFace Hub

Install dependencies:
```bash
pip install torch transformers datasets huggingface-hub
```

## Usage

### Step 1: Download Base Model

Download the Llama-3 8B Instruct model:

```bash
python download_model.py
```

This will download the model to `llama3_8b/` directory.

### Step 2: Prune Model

Prune the 8B model to 4B-like dimensions:

```bash
python prune_llama3_8b.py --model llama3_8b --out llama3_4b_like_pruned
```

**Pruning Strategy:**
- **Depth Pruning**: Reduces layers from 32 to 16 (keeps first half)
- **Width Pruning**: 
  - Hidden size: 4096 → 3072
  - Intermediate size: 11008 → 9216
  - Attention heads adjusted for GQA (Grouped Query Attention)

**Options:**
- `--calib_samples`: Number of calibration samples (default: 512)
- `--max_len`: Maximum sequence length for calibration (default: 2048)
- `--target_hidden`: Target hidden size (default: 3072)
- `--target_intermediate`: Target intermediate size (default: 9216)
- `--skip_depth_prune`: Skip depth pruning if needed

### Step 3: Recovery Fine-tuning

Fine-tune the pruned model to recover performance:

```bash
python recovery_sft.py
```

This script:
- Uses UltraChat dataset for fine-tuning
- Trains for 1 epoch with learning rate 1e-5
- Uses gradient checkpointing and bfloat16 for memory efficiency
- Saves checkpoints to `llama3_4b_like_recovered/`

**Configuration** (edit in script):
- `MODEL_PATH`: Path to pruned model
- `DATASET_SPLIT`: Dataset split to use (default: 50k samples)
- `MAX_LENGTH`: Maximum sequence length (default: 1024)
- `LR`: Learning rate (default: 1e-5)

### Step 4: Clean Model Checkpoint

Clean up the recovered model checkpoint:

```bash
python clean_model.py
```

This removes optimizer states and saves a clean model to `llama3_4b_like_recovered_clean/`.

**Configuration** (edit in script):
- `CKPT`: Checkpoint path to clean
- `OUT`: Output directory

### Step 5: Knowledge Distillation

Perform knowledge distillation from the 8B teacher to the 4B-like student:

```bash
python kd_distill_llama3.py
```

**Key Features:**
- Teacher model on GPU 0, student on GPU 1
- Top-K KL divergence to reduce memory usage (K=128)
- Memory-efficient Adafactor optimizer
- Gradient accumulation for effective larger batch sizes

**Configuration** (edit in script):
- `TEACHER_PATH`: Path to teacher model (8B)
- `STUDENT_PATH`: Path to student model (4B-like recovered)
- `DATASET_SPLIT`: Training data split (default: 100k samples)
- `ALPHA_KD`: Weight for KD loss vs CE loss (default: 0.7)
- `TEMPERATURE`: Distillation temperature (default: 2.0)
- `TOPK`: Top-K tokens for KL computation (default: 128)
- `LR`: Learning rate (default: 5e-6)

**Loss Function:**
```
loss = (1 - α) * CE_loss + α * TopK_KL(teacher || student)
```

## Hardware Requirements

- **Minimum**: 2x GPUs with 24GB VRAM each (e.g., 2x A5000)
- **Memory Optimizations**:
  - Gradient checkpointing enabled
  - Top-K distillation (reduces memory from full vocab KL)
  - Adafactor optimizer (memory-efficient alternative to Adam)
  - bfloat16/fp16 precision

## Technical Details

### Pruning Method

1. **Importance Scoring**: Uses activation-based importance scores
   - MLP importance: Mean absolute activation values
   - Hidden importance: Mean absolute hidden state values

2. **Pruning Strategy**:
   - Depth: Keep first 16 layers (removes middle layers)
   - Width: Keep top-K most important neurons based on calibration data

3. **GQA Compatibility**: Maintains Grouped Query Attention structure (4:1 head ratio)

### Knowledge Distillation

- **Top-K KL Divergence**: Computes KL divergence only over teacher's top-K tokens
- **Temperature Scaling**: Softens teacher logits for better knowledge transfer
- **Multi-GPU Setup**: Teacher and student on separate GPUs for efficiency

## Output Models

The pipeline produces:
1. `llama3_4b_like_pruned/` - Pruned model (structural compression)
2. `llama3_4b_like_recovered/` - Fine-tuned pruned model
3. `llama3_4b_like_recovered_clean/` - Clean checkpoint
4. `llama3_4b_like_distilled/` - Final distilled model

## Notes

- The pruning script uses calibration data to compute importance scores
- Recovery fine-tuning helps restore performance after aggressive pruning
- Knowledge distillation further improves student model quality
- All scripts use memory-efficient techniques suitable for 24GB GPUs

## License

This project uses models and datasets that may have their own licensing terms. Please review:
- [Meta Llama 3 License](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct)
- [UltraChat Dataset License](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k)

