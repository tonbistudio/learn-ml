"""
Step 4: Train Mini-GPT
Train the transformer on One Piece episode synopses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import time

# ── Model definition (same as Step 3) ────────────────────────

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.output_proj = nn.Linear(d_model, d_model)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len))
        self.register_buffer("mask", mask)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.output_proj(out)

class FeedForward(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.expand = nn.Linear(d_model, 4 * d_model)
        self.activate = nn.GELU()
        self.contract = nn.Linear(4 * d_model, d_model)

    def forward(self, x):
        return self.contract(self.activate(self.expand(x)))

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len):
        super().__init__()
        self.attention = CausalSelfAttention(d_model, num_heads, max_seq_len)
        self.ff = FeedForward(d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, max_seq_len):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.Sequential(*[
            TransformerBlock(d_model, num_heads, max_seq_len)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.output_head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        tok_emb = self.token_embed(idx)
        pos_emb = self.pos_embed(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.final_norm(x)
        return self.output_head(x)

# ── Load data and config ─────────────────────────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Load vocab
vocab_data = torch.load("vocab.pt", weights_only=True)
char_to_idx = vocab_data["char_to_idx"]
idx_to_char = vocab_data["idx_to_char"]
vocab_size = vocab_data["vocab_size"]

# Load text and encode
with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

data = torch.tensor([char_to_idx[ch] for ch in text], dtype=torch.long)
print(f"\nDataset: {len(data):,} characters")

# Train/val split (90/10)
split = int(0.9 * len(data))
train_data = data[:split]
val_data = data[split:]
print(f"Train: {len(train_data):,} | Val: {len(val_data):,}")

# ── Model config ─────────────────────────────────────────────

config = torch.load("model_config.pt", weights_only=True)
d_model = config["d_model"]
num_heads = config["num_heads"]
num_layers = config["num_layers"]
max_seq_len = config["max_seq_len"]

model = MiniGPT(vocab_size, d_model, num_heads, num_layers, max_seq_len).to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"\nModel: {total_params:,} parameters")
print(f"Config: d_model={d_model}, heads={num_heads}, layers={num_layers}, ctx={max_seq_len}")

# ── Training setup ────────────────────────────────────────────

batch_size = 64
learning_rate = 3e-4
max_steps = 10000
eval_interval = 300
eval_steps = 50

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

def get_batch(split_data):
    """Grab a random batch of sequences from the data."""
    # Random starting positions
    starts = torch.randint(0, len(split_data) - max_seq_len - 1, (batch_size,))
    # Input: characters at positions [start ... start+seq_len-1]
    x = torch.stack([split_data[s : s + max_seq_len] for s in starts])
    # Target: characters at positions [start+1 ... start+seq_len]
    # (shifted by 1 -- we're predicting the NEXT character)
    y = torch.stack([split_data[s + 1 : s + max_seq_len + 1] for s in starts])
    return x.to(device), y.to(device)

@torch.no_grad()
def estimate_loss():
    """Average loss over eval_steps batches."""
    model.eval()
    losses = {}
    for name, split_data in [("train", train_data), ("val", val_data)]:
        total = 0.0
        for _ in range(eval_steps):
            x, y = get_batch(split_data)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
            total += loss.item()
        losses[name] = total / eval_steps
    model.train()
    return losses

# ── Training loop ─────────────────────────────────────────────

print(f"\n{'=' * 60}")
print("TRAINING")
print(f"{'=' * 60}")
print(f"Batch size: {batch_size} | Steps: {max_steps} | LR: {learning_rate}")
print(f"{'=' * 60}")
print(f"{'Step':>6s}  {'Train Loss':>12s}  {'Val Loss':>12s}  {'Time':>8s}")
print(f"{'=' * 60}")

train_losses = []
val_losses = []
start_time = time.time()

for step in range(max_steps):
    # Evaluate periodically
    if step % eval_interval == 0 or step == max_steps - 1:
        losses = estimate_loss()
        elapsed = time.time() - start_time
        print(f"  {step:>5d}    {losses['train']:>10.4f}    {losses['val']:>10.4f}    {elapsed:>6.0f}s")
        train_losses.append(losses["train"])
        val_losses.append(losses["val"])

    # Get batch
    x, y = get_batch(train_data)

    # Forward pass
    logits = model(x)

    # Loss: cross-entropy (next-token prediction)
    loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))

    # Backward + update
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

# Final evaluation
losses = estimate_loss()
elapsed = time.time() - start_time
print(f"  {max_steps:>5d}    {losses['train']:>10.4f}    {losses['val']:>10.4f}    {elapsed:>6.0f}s")
print(f"{'=' * 60}")

# ── Quick generation test ─────────────────────────────────────

print(f"\n{'=' * 60}")
print("QUICK GENERATION TEST")
print(f"{'=' * 60}")

model.eval()
prompt = "Luffy"
context = torch.tensor([char_to_idx[ch] for ch in prompt], dtype=torch.long).unsqueeze(0).to(device)

with torch.no_grad():
    for _ in range(200):
        # Only use the last max_seq_len tokens
        context_crop = context[:, -max_seq_len:]
        logits = model(context_crop)
        # Get prediction for last position
        next_logits = logits[:, -1, :]
        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, 1)
        context = torch.cat([context, next_token], dim=1)

generated = "".join(idx_to_char[i.item()] for i in context[0])
print(f"\nPrompt: '{prompt}'")
print(f"Generated:\n{generated}")

# ── Save ──────────────────────────────────────────────────────

torch.save({
    "model_state": model.state_dict(),
    "train_losses": train_losses,
    "val_losses": val_losses,
    "steps": max_steps,
}, "trained_minigpt.pt")
print(f"\nSaved trained model to trained_minigpt.pt")
