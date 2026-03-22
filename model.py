import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import math


class MultiHeadAttention(nn.Module):
    """
    The core of the transformer.
    Runs several attention operations in parallel (heads),
    each learning different relationship patterns.
    """
    def __init__(self, embed_dim, num_heads):
        super(MultiHeadAttention, self).__init__()

        assert embed_dim % num_heads == 0, \
            "embed_dim must be divisible by num_heads"

        self.embed_dim  = embed_dim
        self.num_heads  = num_heads
        self.head_dim   = embed_dim // num_heads  # dimension per head

        # Single matrices that produce Q, K, V for all heads at once
        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)

        # Final projection after concatenating all heads
        self.W_o = nn.Linear(embed_dim, embed_dim)

    def forward(self, x, mask=None):
        batch, seq_len, embed_dim = x.shape

        # Project input to Q, K, V
        Q = self.W_q(x)   # [batch, seq_len, embed_dim]
        K = self.W_k(x)   # [batch, seq_len, embed_dim]
        V = self.W_v(x)   # [batch, seq_len, embed_dim]

        # Split into multiple heads
        # [batch, seq_len, embed_dim] -> [batch, num_heads, seq_len, head_dim]
        Q = Q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        # Scale by sqrt(head_dim) to prevent extremely large dot products
        # that would push softmax into regions with tiny gradients
        scale  = math.sqrt(self.head_dim)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / scale
        # scores shape: [batch, num_heads, seq_len, seq_len]

        # Apply causal mask -- prevent attending to future tokens
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        # Softmax over last dimension -- attention weights sum to 1
        weights = torch.softmax(scores, dim=-1)

        # Weighted sum of values
        attended = torch.matmul(weights, V)
        # [batch, num_heads, seq_len, head_dim]

        # Concatenate heads back together
        attended = attended.transpose(1, 2).contiguous()
        attended = attended.view(batch, seq_len, embed_dim)
        # [batch, seq_len, embed_dim]

        # Final linear projection
        output = self.W_o(attended)
        return output


class FeedForward(nn.Module):
    """
    Applied to each token independently after attention.
    Attention lets tokens communicate -- FeedForward lets
    each token think about what it learned.

    Expands to 4x hidden size then projects back -- this ratio
    comes from the original transformer paper and works well.
    """
    def __init__(self, embed_dim, dropout=0.1):
        super(FeedForward, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),      # smoother version of ReLU, standard in transformers
            nn.Dropout(dropout),
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    One complete transformer block:
    Multi-Head Attention + FeedForward, each wrapped in
    residual connection and LayerNorm.
    """
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super(TransformerBlock, self).__init__()

        self.attention  = MultiHeadAttention(embed_dim, num_heads)
        self.ff         = FeedForward(embed_dim, dropout)

        # LayerNorm normalises across the embedding dimension
        # Applied BEFORE each sub-layer (Pre-LN, more stable than Post-LN)
        self.norm1      = nn.LayerNorm(embed_dim)
        self.norm2      = nn.LayerNorm(embed_dim)
        self.dropout    = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # Attention with residual connection
        # Pre-LN: normalise input before attention
        attended = self.attention(self.norm1(x), mask)
        x        = x + self.dropout(attended)   # residual

        # FeedForward with residual connection
        x        = x + self.dropout(self.ff(self.norm2(x)))  # residual

        return x


class GPTModel(nn.Module):
    """
    Full GPT-style character-level language model.

    Embedding + Positional Encoding
        -> N Transformer Blocks
            -> LayerNorm
                -> Linear (vocab scores)
    """
    def __init__(self, vocab_size, embed_dim=128, num_heads=4,
                 num_layers=4, seq_length=128, dropout=0.1):
        super(GPTModel, self).__init__()

        self.seq_length = seq_length

        # Token embedding -- same as LSTM, integers to dense vectors
        self.token_embedding = nn.Embedding(vocab_size, embed_dim)

        # Positional embedding -- transformers have no recurrence so
        # they have no inherent sense of order. We add a learned
        # position vector to each token so the model knows where it is.
        self.pos_embedding = nn.Embedding(seq_length, embed_dim)

        self.dropout = nn.Dropout(dropout)

        # Stack of transformer blocks
        self.blocks = nn.Sequential(
            *[TransformerBlock(embed_dim, num_heads, dropout)
              for _ in range(num_layers)]
        )

        self.norm = nn.LayerNorm(embed_dim)

        # Final projection to vocabulary
        self.head = nn.Linear(embed_dim, vocab_size)

        # Causal mask -- upper triangle is 0 (masked), lower is 1
        # Registered as buffer so it moves to GPU automatically
        mask = torch.tril(torch.ones(seq_length, seq_length))
        self.register_buffer("mask", mask)

    def forward(self, x):
        batch, seq_len = x.shape

        # Token embeddings
        tok_emb = self.token_embedding(x)  # [batch, seq_len, embed_dim]

        # Positional embeddings
        positions = torch.arange(seq_len, device=x.device)
        pos_emb   = self.pos_embedding(positions)  # [seq_len, embed_dim]

        # Add token + position embeddings
        x = self.dropout(tok_emb + pos_emb)

        # Pass through transformer blocks with causal mask
        mask = self.mask[:seq_len, :seq_len]
        for block in self.blocks:
            x = block(x, mask)

        x = self.norm(x)

        # Project to vocabulary scores
        logits = self.head(x)   # [batch, seq_len, vocab_size]
        return logits


if __name__ == "__main__":
    vocab_size = 77
    seq_length = 128

    model = GPTModel(
        vocab_size  = vocab_size,
        embed_dim   = 128,
        num_heads   = 4,
        num_layers  = 4,
        seq_length  = seq_length
    )

    print("Transformer Architecture:")
    print(model)

    total_params = sum(p.numel() for p in model.parameters()
                       if p.requires_grad)
    print(f"\nTotal trainable parameters: {total_params:,}")

    # Trace a dummy batch
    dummy = torch.randint(0, vocab_size, (4, seq_length))
    logits = model(dummy)

    print(f"\nInput shape:  {dummy.shape}")
    print(f"Output shape: {logits.shape}")
    print(f"\nOutput shape means: [4 batch, {seq_length} timesteps, {vocab_size} vocab scores]")
    print(f"Predicted chars: {logits.argmax(dim=2)[0][:10].tolist()}")