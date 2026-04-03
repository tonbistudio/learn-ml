"""
Step 3: The Transformer Block + Full Model
Build the complete mini-GPT architecture piece by piece.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ── Causal Self-Attention (cleaned up from Step 2) ───────────

class CausalSelfAttention(nn.Module):
    """Multi-head attention with causal mask built in."""

    def __init__(self, d_model: int, num_heads: int, max_seq_len: int):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Q, K, V projections combined into one matrix for efficiency
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.output_proj = nn.Linear(d_model, d_model)

        # Pre-build the causal mask (lower triangular)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape  # batch, sequence length, d_model

        # Compute Q, K, V in one shot
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape for multi-head: [B, T, num_heads, head_dim] -> [B, num_heads, T, head_dim]
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention scores + causal mask
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)

        # Weighted sum of values
        out = weights @ v

        # Reshape back: [B, num_heads, T, head_dim] -> [B, T, d_model]
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.output_proj(out)


# ── Feed-Forward Network ─────────────────────────────────────

class FeedForward(nn.Module):
    """Expand -> activate -> contract. The 'thinking' step."""

    def __init__(self, d_model: int):
        super().__init__()
        self.expand = nn.Linear(d_model, 4 * d_model)  # 4x expansion
        self.activate = nn.GELU()                        # smooth ReLU variant
        self.contract = nn.Linear(4 * d_model, d_model)  # back to original size

    def forward(self, x):
        x = self.expand(x)     # d_model -> 4*d_model
        x = self.activate(x)   # keep useful signals
        x = self.contract(x)   # 4*d_model -> d_model
        return x


# ── Transformer Block ────────────────────────────────────────

class TransformerBlock(nn.Module):
    """One block: attention -> add+norm -> feed-forward -> add+norm."""

    def __init__(self, d_model: int, num_heads: int, max_seq_len: int):
        super().__init__()
        self.attention = CausalSelfAttention(d_model, num_heads, max_seq_len)
        self.ff = FeedForward(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        # Attention with residual connection
        x = x + self.attention(self.norm1(x))
        # Feed-forward with residual connection
        x = x + self.ff(self.norm2(x))
        return x


# ── Full Mini-GPT ────────────────────────────────────────────

class MiniGPT(nn.Module):
    """
    Complete transformer decoder for text generation.
    Tokenize -> Embed -> Position -> Blocks -> Predict next token
    """

    def __init__(self, vocab_size, d_model, num_heads, num_layers, max_seq_len):
        super().__init__()

        # Token embedding: each character -> vector of d_model numbers
        self.token_embed = nn.Embedding(vocab_size, d_model)

        # Position embedding: each position -> vector of d_model numbers
        self.pos_embed = nn.Embedding(max_seq_len, d_model)

        # Stack of transformer blocks
        self.blocks = nn.Sequential(*[
            TransformerBlock(d_model, num_heads, max_seq_len)
            for _ in range(num_layers)
        ])

        # Final normalization
        self.final_norm = nn.LayerNorm(d_model)

        # Output: project from d_model to vocab_size (predict next character)
        self.output_head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, T = idx.shape

        # Embed tokens + add position
        tok_emb = self.token_embed(idx)                          # [B, T, d_model]
        pos_emb = self.pos_embed(torch.arange(T, device=idx.device))  # [T, d_model]
        x = tok_emb + pos_emb                                    # [B, T, d_model]

        # Pass through all transformer blocks
        x = self.blocks(x)                                       # [B, T, d_model]

        # Final norm + predict
        x = self.final_norm(x)                                   # [B, T, d_model]
        logits = self.output_head(x)                             # [B, T, vocab_size]

        return logits


# ── Demo ─────────────────────────────────────────────────────

# Load vocab from step 1
vocab_data = torch.load("vocab.pt", weights_only=True)
vocab_size = vocab_data["vocab_size"]

# Model config
d_model = 128
num_heads = 4
num_layers = 4
max_seq_len = 256

print("=" * 60)
print("MINI-GPT ARCHITECTURE")
print("=" * 60)

model = MiniGPT(vocab_size, d_model, num_heads, num_layers, max_seq_len)
print(model)

# ── Parameter count ──────────────────────────────────────────

print(f"\n{'=' * 60}")
print("PARAMETER COUNT")
print(f"{'=' * 60}")

total = 0
for name, param in model.named_parameters():
    count = param.numel()
    total += count

# Group by component
embed_params = sum(p.numel() for n, p in model.named_parameters() if "embed" in n)
attn_params = sum(p.numel() for n, p in model.named_parameters() if "attention" in n)
ff_params = sum(p.numel() for n, p in model.named_parameters() if "ff." in n)
other_params = total - embed_params - attn_params - ff_params

print(f"\n  Embeddings:    {embed_params:>10,} params")
print(f"  Attention:     {attn_params:>10,} params")
print(f"  Feed-Forward:  {ff_params:>10,} params")
print(f"  Other:         {other_params:>10,} params")
print(f"  {'':->40}")
print(f"  Total:         {total:>10,} params")
print(f"\n  ({total/1e6:.1f}M parameters)")

# ── Forward pass test ────────────────────────────────────────

print(f"\n{'=' * 60}")
print("FORWARD PASS TEST")
print(f"{'=' * 60}")

# Fake input: batch of 2, each 32 tokens long
fake_input = torch.randint(0, vocab_size, (2, 32))
print(f"\nInput shape: {fake_input.shape}  (2 sequences, 32 tokens each)")

logits = model(fake_input)
print(f"Output shape: {logits.shape}  (2 sequences, 32 positions, {vocab_size} possible next chars)")
print(f"\nAt each position, the model outputs a score for every character in the vocabulary.")
print(f"The highest score is the predicted next character.")

# Show prediction at position 0
probs = F.softmax(logits[0, 0], dim=-1)
top5 = probs.topk(5)
idx_to_char = vocab_data["idx_to_char"]
print(f"\nTop 5 predictions for position 1 (untrained, so random):")
for prob, idx in zip(top5.values, top5.indices):
    ch = idx_to_char[idx.item()]
    print(f"  '{ch}' ({prob.item():.3f})")

# Save config for training
torch.save({
    "vocab_size": vocab_size,
    "d_model": d_model,
    "num_heads": num_heads,
    "num_layers": num_layers,
    "max_seq_len": max_seq_len,
}, "model_config.pt")
print(f"\nSaved model config to model_config.pt")
