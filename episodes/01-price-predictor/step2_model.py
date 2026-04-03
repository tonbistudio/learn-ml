"""
Step 2: Building the Model (nn.Module)
Define a neural network and explore its structure.
"""

import torch
import torch.nn as nn

# ── Define the model ─────────────────────────────────────────

class PricePredictor(nn.Module):
    """
    Input (18 features)
      → Linear(18, 128) → ReLU
      → Linear(128, 64)  → ReLU
      → Linear(64, 32)   → ReLU
      → Linear(32, 1)    → predicted price
    """

    def __init__(self, input_dim: int):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, 128)
        self.layer2 = nn.Linear(128, 64)
        self.layer3 = nn.Linear(64, 32)
        self.layer4 = nn.Linear(32, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.relu(self.layer3(x))
        x = self.layer4(x)
        return x


# ── Create an instance ───────────────────────────────────────

model = PricePredictor(input_dim=18)

print("=" * 50)
print("MODEL ARCHITECTURE")
print("=" * 50)
print(model)

# ── Inspect parameters (the weights that get trained) ────────

print(f"\n{'=' * 50}")
print("PARAMETERS")
print(f"{'=' * 50}")

total_params = 0
for name, param in model.named_parameters():
    print(f"  {name:<20s} shape: {str(list(param.shape)):<15s} ({param.numel():,} numbers)")
    total_params += param.numel()

print(f"\n  Total trainable parameters: {total_params:,}")

# ── Load real data from Step 1 ────────────────────────────────

data = torch.load("card_tensors.pt", weights_only=True)
X = data["X"]
y = data["y"]

# ── Feed one real card through ───────────────────────────────

print(f"\n{'=' * 50}")
print("FORWARD PASS — one card")
print(f"{'=' * 50}")

one_card = X[0:1]  # shape: [1, 18] — first card, keep the batch dimension
print(f"\nInput shape:  {one_card.shape}  (1 card, 18 features)")

prediction = model(one_card)
print(f"Output shape: {prediction.shape}  (1 card, 1 predicted price)")
print(f"Output value: {prediction.item():.4f}  (meaningless — model is untrained)")

# ── Feed a batch of real cards through ────────────────────────

print(f"\n{'=' * 50}")
print("FORWARD PASS — batch of 32 cards")
print(f"{'=' * 50}")

batch = X[0:32]  # first 32 real cards
print(f"\nInput shape:  {batch.shape}  (32 cards, 18 features)")

predictions = model(batch)
print(f"Output shape: {predictions.shape}  (32 cards, 1 price each)")
print(f"First 5 predictions: {[f'{p:.4f}' for p in predictions[:5].detach().squeeze().tolist()]}")
print(f"(All random — the model hasn't learned anything yet)")
