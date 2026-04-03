"""
Step 2: Multi-Head Attention + Causal Mask
Upgrade to multiple heads and add the triangular mask.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ── Single-head attention as a module ────────────────────────

class SingleHeadAttention(nn.Module):
    """One attention head with optional causal masking."""

    def __init__(self, d_model: int, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        self.W_q = nn.Linear(d_model, head_dim, bias=False)
        self.W_k = nn.Linear(d_model, head_dim, bias=False)
        self.W_v = nn.Linear(d_model, head_dim, bias=False)

    def forward(self, x, mask=None):
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # Attention scores
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.head_dim)

        # Apply mask (block future tokens)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        output = weights @ V
        return output, weights


# ── Multi-head attention ─────────────────────────────────────

class MultiHeadAttention(nn.Module):
    """Multiple attention heads running in parallel."""

    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # Each head gets its own Q, K, V projections
        self.heads = nn.ModuleList([
            SingleHeadAttention(d_model, self.head_dim)
            for _ in range(num_heads)
        ])

        # Combine all heads back into d_model dimensions
        self.output_proj = nn.Linear(d_model, d_model)

    def forward(self, x, mask=None):
        # Run all heads in parallel
        head_outputs = []
        head_weights = []
        for head in self.heads:
            out, w = head(x, mask)
            head_outputs.append(out)
            head_weights.append(w)

        # Concatenate all head outputs and project
        concatenated = torch.cat(head_outputs, dim=-1)
        output = self.output_proj(concatenated)
        return output, head_weights


# ── Demo ─────────────────────────────────────────────────────

torch.manual_seed(42)

d_model = 32
num_heads = 4
seq_len = 10

# Fake input: 10 tokens, each 32 dimensions
x = torch.randn(1, seq_len, d_model)  # batch of 1

print("=" * 60)
print("MULTI-HEAD ATTENTION")
print("=" * 60)
print(f"\nConfig: d_model={d_model}, num_heads={num_heads}, head_dim={d_model // num_heads}")
print(f"Input shape: {x.shape}  (1 batch, {seq_len} tokens, {d_model} dims)")

# Without mask (encoder-style: every token sees everything)
print(f"\n--- Without mask (bidirectional) ---")
mha = MultiHeadAttention(d_model, num_heads)
output, weights = mha(x)
print(f"Output shape: {output.shape}")
print(f"Heads: {len(weights)}, each weight shape: {weights[0].shape}")

# ── Causal Mask ──────────────────────────────────────────────

print(f"\n{'=' * 60}")
print("CAUSAL MASK")
print(f"{'=' * 60}")

# Create the triangular mask
# 1 = can attend, 0 = blocked
causal_mask = torch.tril(torch.ones(seq_len, seq_len))

print(f"\nMask (lower triangle = 1, upper = 0):")
print(f"  1 means 'can see', 0 means 'blocked'\n")
for i in range(seq_len):
    row = "  "
    for j in range(seq_len):
        row += f" {'#' if causal_mask[i][j] == 1 else '.'}"
    print(row)

print(f"\n  # = can attend, . = masked out")
print(f"  Token 1 sees only itself")
print(f"  Token 5 sees tokens 1-5")
print(f"  Token 10 sees everything")

# With mask (decoder-style: each token only sees previous tokens)
print(f"\n--- With causal mask (decoder-style) ---")
output_masked, weights_masked = mha(x, mask=causal_mask)
print(f"Output shape: {output_masked.shape}")

# ── Compare attention patterns per head ──────────────────────

print(f"\n{'=' * 60}")
print("ATTENTION PATTERNS PER HEAD (with causal mask)")
print(f"{'=' * 60}")

for h, w in enumerate(weights_masked):
    w = w.squeeze(0)  # remove batch dim
    # Show where each head focuses (which position gets highest weight)
    print(f"\n  Head {h+1}:")
    for i in range(min(5, seq_len)):
        top_idx = w[i, :i+1].argmax().item()
        top_val = w[i, top_idx].item()
        bar = "#" * int(top_val * 30)
        print(f"    Token {i+1} attends most to token {top_idx+1} ({top_val:.3f}) {bar}")
    if seq_len > 5:
        print(f"    ...")

print(f"\n(Patterns are random -- after training, each head would")
print(f" specialize in different relationship types)")

# Save for step 3
torch.save({
    "d_model": d_model,
    "num_heads": num_heads,
}, "config.pt")
print(f"\nSaved config to config.pt")
