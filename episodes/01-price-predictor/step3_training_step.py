"""
Step 3: One Training Step
Walk through forward → loss → backward → step on a single batch.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np

# ── Model (same as Step 2) ───────────────────────────────────

class PricePredictor(nn.Module):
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

# ── Dataset and DataLoader ───────────────────────────────────

class CardDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y.unsqueeze(1)  # [N] → [N, 1] so it matches model output shape

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# Load tensors from Step 1
data = torch.load("card_tensors.pt", weights_only=True)
X, y = data["X"], data["y"]

dataset = CardDataset(X, y)
loader = DataLoader(dataset, batch_size=64, shuffle=True)

print("=" * 50)
print("DATALOADER")
print("=" * 50)
print(f"Total cards:    {len(dataset)}")
print(f"Batch size:     64")
print(f"Batches total:  {len(loader)}")
print(f"  → {len(dataset)} cards / 64 per batch = {len(loader)} batches per epoch")

# Grab one batch
X_batch, y_batch = next(iter(loader))
print(f"\nOne batch:")
print(f"  Features shape: {X_batch.shape}  (64 cards, 18 features)")
print(f"  Prices shape:   {y_batch.shape}  (64 cards, 1 price)")

# ── Setup ─────────────────────────────────────────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PricePredictor(input_dim=18).to(device)
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ── THE FOUR STEPS ────────────────────────────────────────────

print(f"\n{'=' * 50}")
print("ONE TRAINING STEP")
print(f"{'=' * 50}")

# Snapshot weights before
weights_before = model.layer1.weight.data[0, :5].clone()
print(f"\nLayer 1 weights (first 5) BEFORE: {weights_before.tolist()}")

# Move batch to same device as model
X_batch = X_batch.to(device)
y_batch = y_batch.to(device)

# STEP 1: Forward pass
print(f"\n--- Step 1: Forward Pass ---")
predictions = model(X_batch)
print(f"  Predictions shape: {predictions.shape}")
print(f"  First 3 predictions: {predictions[:3].detach().squeeze().tolist()}")
print(f"  First 3 actual:      {y_batch[:3].squeeze().tolist()}")

# STEP 2: Calculate loss
print(f"\n--- Step 2: Loss ---")
loss = loss_fn(predictions, y_batch)
print(f"  MSE Loss: {loss.item():.4f}")
print(f"  (This is how wrong the model is — lower = better)")

# STEP 3: Backward pass
print(f"\n--- Step 3: Backward Pass ---")
print(f"  Gradients before .backward(): {model.layer1.weight.grad}")
loss.backward()
print(f"  Gradients after  .backward(): shape {model.layer1.weight.grad.shape}")
print(f"  First 5 gradient values:       {model.layer1.weight.grad[0, :5].tolist()}")
print(f"  (These tell each weight which direction to move)")

# STEP 4: Optimizer step
print(f"\n--- Step 4: Optimizer Step ---")
optimizer.step()
weights_after = model.layer1.weight.data[0, :5].clone()
print(f"  Weights BEFORE: {weights_before.tolist()}")
print(f"  Weights AFTER:  {weights_after.tolist()}")
print(f"  (Weights shifted slightly — the model just learned from this batch)")

# Clear gradients
optimizer.zero_grad()
print(f"\n  Gradients after .zero_grad(): {model.layer1.weight.grad[0, :5].tolist()}")
print(f"  (Reset to zero, ready for next batch)")
