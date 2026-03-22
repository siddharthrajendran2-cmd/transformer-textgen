# GPT-Style Transformer — Shakespeare Text Generator

A character-level transformer (GPT architecture) built from scratch in PyTorch
that generates Shakespearean text. Achieves lower loss than an equivalent LSTM
by directly attending to all context without a hidden state bottleneck.

## Generated Output
```
ROMEO: Come, wherein I was not sad, sir, an entreating of the pilgrim.

CELIA.
Marry, I pray you?

TOUCHSTONE.
Why, should I do, sir; I leave thee to be a fool of them.

[_Exeunt._]

ACT II
SCENE I. The
```

The model learned character names, dialogue formatting, stage directions,
and act/scene structure purely from character patterns — no rules hardcoded.

## Architecture
```
Input [batch, seq_len]
    → Token Embedding(77, 192)      -- characters to dense vectors
    → Positional Embedding(128, 192) -- learned position vectors
    → 4x TransformerBlock:
        → MultiHeadAttention(6 heads) -- tokens attend to each other
        → LayerNorm + Residual
        → FeedForward(192 → 768 → 192)
        → LayerNorm + Residual
    → LayerNorm
    → Linear(192, 77)               -- project to vocabulary scores
```

## How it Differs from the LSTM

| | LSTM | Transformer |
|---|---|---|
| Processing | Sequential (one token at a time) | Parallel (all tokens at once) |
| Long-range context | Hidden state bottleneck | Direct attention between any two tokens |
| Final loss | 1.11 | 0.90 |
| Output quality | Good | Better structure and coherence |

## Key Concepts

**Self-Attention** -- every token computes Query, Key, Value vectors.
Attention scores (Q·K^T / sqrt(d)) determine how much each token
attends to every other token. The output is a weighted sum of Values.

**Causal Masking** -- future tokens are masked to negative infinity
before softmax, ensuring the model can only attend to past context
during training and generation.

**Residual Connections** -- input is added back to each sub-layer output.
Gradients flow directly backwards through addition, enabling stable
training of deep networks.

**Positional Embeddings** -- since transformers have no recurrence,
learned position vectors are added to token embeddings so the model
knows where each character sits in the sequence.

**Multi-Head Attention** -- runs attention 6 times in parallel with
different learned projections. Each head learns to attend to different
types of relationships simultaneously.

## Results

| Metric | Value |
|---|---|
| Final training loss | 0.90 |
| Epochs | 50 |
| Vocabulary | 77 characters |
| Parameters | ~1.3M |
| Framework | PyTorch |
| Trained on | Google Colab T4 GPU |

![Loss Curve](loss_curve.png)

## Project Structure
```
transformer-textgen/
├── model.py          # Full transformer implementation from scratch
├── dataset.py        # Text loading and sequence preparation
├── train.py          # Training loop with cosine LR scheduler
├── generate.py       # Text generation with temperature sampling
├── requirements.txt
├── loss_curve.png
└── README.md
```

## Setup & Usage
```bash
pip install -r requirements.txt

# Train from scratch (recommend Google Colab GPU)
python train.py

# Generate text
python generate.py
```

## What the Numbers Mean

The model started at loss ~3.29 (epoch 1) and converged to 0.90 (epoch 50).
Lower loss means the model assigns higher probability to the correct next
character -- at 0.90 it has learned substantial structure about how
Shakespearean English is written at the character level.
```

---

## Step 3 — Final Folder Check
```
transformer-textgen/
├── model.py
├── dataset.py
├── train.py
├── generate.py
├── requirements.txt
├── README.md
├── shakespeare.txt
├── loss_curve.png
└── transformer_textgen.pth
```

Add `.gitignore`:
```
.venv/
__pycache__/
*.pyc