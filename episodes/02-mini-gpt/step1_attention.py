"""
Step 1: Attention from Scratch
Build single-head attention and see which words attend to which.
"""

import torch
import torch.nn.functional as F
import math

# ── Load text data ───────────────────────────────────────────
# Place your training text in a file called "input.txt" in this directory.
# Any plain text works -- books, articles, wiki pages, etc.
# We used One Piece episode synopses (~3MB of text).

with open("input.txt", "r", encoding="utf-8") as f:
    full_text = f.read()

print(f"Loaded {len(full_text):,} characters of text")

# ── Build a simple vocabulary (character-level) ──────────────

# Character-level means each character is a "token"
# Simple and small -- perfect for a demo
chars = sorted(set(full_text))
vocab_size = len(chars)
print(f"\nVocabulary: {vocab_size} unique characters")
print(f"Sample: {chars[:20]}")

# Mappings: character <-> integer
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

def encode(text):
    """Convert a string to a list of integers."""
    return [char_to_idx[ch] for ch in text]

def decode(indices):
    """Convert a list of integers back to a string."""
    return "".join(idx_to_char[i] for i in indices)

# Save vocab for later scripts
torch.save({
    "char_to_idx": char_to_idx,
    "idx_to_char": idx_to_char,
    "vocab_size": vocab_size,
}, "vocab.pt")

# ── THIS is the interesting part: Attention ──────────────────

print(f"\n{'=' * 60}")
print("SINGLE-HEAD ATTENTION")
print(f"{'=' * 60}")

# Take a short sentence to visualize
sentence = "Luffy punched the enemy"
tokens = list(sentence)  # character-level tokens
seq_len = len(tokens)
d_model = 16  # small embedding dimension for demo

print(f"\nSentence: '{sentence}'")
print(f"Tokens:   {tokens}")
print(f"Length:   {seq_len} characters")

# Create random embeddings for each character (normally these are learned)
torch.manual_seed(42)
embeddings = torch.randn(seq_len, d_model)
print(f"\nEmbeddings shape: {embeddings.shape}  ({seq_len} tokens, {d_model} dimensions each)")

# ── Q, K, V weight matrices ─────────────────────────────────

# These are the learned weights that produce queries, keys, values
# In a real model, these are trained. Here we initialize randomly.
W_q = torch.randn(d_model, d_model)
W_k = torch.randn(d_model, d_model)
W_v = torch.randn(d_model, d_model)

# Each token produces its own Q, K, V by multiplying its embedding
Q = embeddings @ W_q  # shape: [seq_len, d_model]
K = embeddings @ W_k
V = embeddings @ W_v

print(f"\nQ shape: {Q.shape}  (each token's query)")
print(f"K shape: {K.shape}  (each token's key)")
print(f"V shape: {V.shape}  (each token's value)")

# ── The four steps of attention ──────────────────────────────

# Step 1: Compare -- dot product of Q and K
print(f"\n--- Step 1: Compare (Q @ K^T) ---")
scores = Q @ K.T  # shape: [seq_len, seq_len]
print(f"  Scores shape: {scores.shape}")
print(f"  (Each token has a score against every other token)")

# Step 2: Scale -- divide by sqrt(d_model)
print(f"\n--- Step 2: Scale ---")
scores = scores / math.sqrt(d_model)
print(f"  Divided by sqrt({d_model}) = {math.sqrt(d_model):.1f}")

# Step 3: Softmax -- convert to probabilities
print(f"\n--- Step 3: Softmax ---")
attention_weights = F.softmax(scores, dim=-1)
print(f"  Weights shape: {attention_weights.shape}")
print(f"  Each row sums to: {attention_weights[0].sum().item():.4f}")

# Step 4: Weighted sum -- blend values
print(f"\n--- Step 4: Weighted Sum ---")
output = attention_weights @ V  # shape: [seq_len, d_model]
print(f"  Output shape: {output.shape}")
print(f"  (Each token now contains a blend of the most relevant tokens)")

# ── Visualize attention weights ──────────────────────────────

print(f"\n{'=' * 60}")
print("ATTENTION WEIGHTS")
print(f"{'=' * 60}")
print(f"\nHow much each token (row) attends to each other token (column):")
print(f"Higher = more attention\n")

# Print header
header = "        " + "".join(f"{ch:>6s}" for ch in tokens)
print(header)
print("        " + "-" * (6 * seq_len))

for i, ch in enumerate(tokens):
    weights = attention_weights[i]
    # Find the token this one attends to most
    max_idx = weights.argmax().item()
    row = f"  {ch:>4s} |"
    for j, w in enumerate(weights):
        val = f"{w.item():.3f}"
        row += f"{val:>6s}"
    row += f"   <- most: '{tokens[max_idx]}'"
    print(row)

print(f"\n(These weights are random since the model is untrained)")
print(f"(After training, they would show meaningful word relationships)")
