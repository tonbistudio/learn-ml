"""
Step 5: Generate Text
Load the trained model and generate One Piece synopses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Model definition (same as training) ──────────────────────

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
        self.max_seq_len = max_seq_len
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

# ── Generation function ──────────────────────────────────────

@torch.no_grad()
def generate(model, prompt, char_to_idx, idx_to_char, max_tokens=500, temperature=1.0, top_k=None):
    """
    Generate text token by token.

    temperature: controls randomness
        - 1.0 = normal sampling
        - < 1.0 = more confident/repetitive
        - > 1.0 = more random/creative

    top_k: only sample from the top k most likely tokens
        - None = consider all tokens
        - 10 = only pick from the 10 most likely characters
    """
    model.eval()
    device = next(model.parameters()).device

    # Encode prompt
    tokens = [char_to_idx[ch] for ch in prompt]
    context = torch.tensor(tokens, dtype=torch.long).unsqueeze(0).to(device)

    for _ in range(max_tokens):
        # Crop to max sequence length
        context_crop = context[:, -model.max_seq_len:]

        # Get predictions
        logits = model(context_crop)
        next_logits = logits[:, -1, :] / temperature

        # Optional: top-k filtering
        if top_k is not None:
            values, _ = next_logits.topk(top_k)
            min_val = values[:, -1].unsqueeze(-1)
            next_logits = next_logits.masked_fill(next_logits < min_val, float("-inf"))

        # Sample next token
        probs = F.softmax(next_logits, dim=-1)
        next_token = torch.multinomial(probs, 1)
        context = torch.cat([context, next_token], dim=1)

    # Decode full sequence
    return "".join(idx_to_char[i.item()] for i in context[0])


# ── Load everything ──────────────────────────────────────────

vocab_data = torch.load("vocab.pt", weights_only=True)
char_to_idx = vocab_data["char_to_idx"]
idx_to_char = vocab_data["idx_to_char"]
vocab_size = vocab_data["vocab_size"]

config = torch.load("model_config.pt", weights_only=True)
checkpoint = torch.load("trained_minigpt.pt", weights_only=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = MiniGPT(
    vocab_size,
    config["d_model"],
    config["num_heads"],
    config["num_layers"],
    config["max_seq_len"],
).to(device)
model.load_state_dict(checkpoint["model_state"])

print(f"Loaded trained model ({sum(p.numel() for p in model.parameters()):,} params)")
print(f"Trained for {checkpoint['steps']} steps")
print(f"Final train loss: {checkpoint['train_losses'][-1]:.4f}")
print(f"Final val loss: {checkpoint['val_losses'][-1]:.4f}")

# ── Generate with different prompts ──────────────────────────

prompts = [
    "Luffy",
    "The Straw Hat",
    "Episode 100",
    "Zoro drew his",
    "The ship sailed",
]

print(f"\n{'=' * 60}")
print("TEXT GENERATION")
print(f"{'=' * 60}")

for prompt in prompts:
    text = generate(model, prompt, char_to_idx, idx_to_char, max_tokens=300, temperature=0.8, top_k=20)
    # Trim to last complete sentence
    last_period = text.rfind(".")
    if last_period > len(prompt):
        text = text[:last_period + 1]
    print(f"\nPrompt: '{prompt}'")
    print(f"{'-' * 40}")
    print(text)
    print()

# ── Temperature comparison ────────────────────────────────────

print(f"{'=' * 60}")
print("TEMPERATURE COMPARISON")
print(f"{'=' * 60}")
print(f"Same prompt, different temperatures:\n")

prompt = "Luffy and his crew"
for temp in [0.3, 0.8, 1.5]:
    text = generate(model, prompt, char_to_idx, idx_to_char, max_tokens=200, temperature=temp)
    last_period = text.rfind(".")
    if last_period > len(prompt):
        text = text[:last_period + 1]
    label = "conservative" if temp < 0.5 else "balanced" if temp < 1.2 else "creative"
    print(f"  Temperature {temp} ({label}):")
    print(f"  {text}\n")

# ── Plot loss curves ──────────────────────────────────────────

fig, ax = plt.subplots(figsize=(10, 5))
steps = range(0, len(checkpoint["train_losses"]) * 300, 300)
ax.plot(steps, checkpoint["train_losses"], label="Train", color="#ff6b35", linewidth=2)
ax.plot(steps, checkpoint["val_losses"], label="Validation", color="#4ea8de", linewidth=2)
ax.set_xlabel("Step")
ax.set_ylabel("Loss (Cross-Entropy)")
ax.set_title("Mini-GPT Training Progress")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("training_loss.png", dpi=150, bbox_inches="tight")
print(f"Loss curve saved to training_loss.png")
