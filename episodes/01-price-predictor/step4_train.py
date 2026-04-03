"""
Step 4: Full Training Loop
Train the model for 100 epochs and track the loss going down.
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import numpy as np

# ── Model and Dataset (same as before) ───────────────────────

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

class CardDataset(Dataset):
    def __init__(self, X, y):
        self.X = X
        self.y = y.unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ── Load and split data ──────────────────────────────────────

data = torch.load("card_tensors.pt", weights_only=True)
X, y = data["X"], data["y"]

# 70% train, 15% val, 15% test
X_train, X_temp, y_train, y_temp = train_test_split(X.numpy(), y.numpy(), test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

X_train, y_train = torch.tensor(X_train), torch.tensor(y_train)
X_val, y_val = torch.tensor(X_val), torch.tensor(y_val)
X_test, y_test = torch.tensor(X_test), torch.tensor(y_test)

train_loader = DataLoader(CardDataset(X_train, y_train), batch_size=64, shuffle=True)
val_loader = DataLoader(CardDataset(X_val, y_val), batch_size=64, shuffle=False)

print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# ── Setup ─────────────────────────────────────────────────────

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

model = PricePredictor(input_dim=18).to(device)
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ── Training Loop ─────────────────────────────────────────────

print(f"\n{'=' * 60}")
print(f"{'Epoch':>6s}  {'Train Loss':>12s}  {'Val Loss':>12s}")
print(f"{'=' * 60}")

epochs = 100
train_losses = []
val_losses = []

for epoch in range(epochs):

    # --- Train ---
    model.train()
    epoch_loss = 0.0
    num_batches = 0

    for X_batch, y_batch in train_loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        predictions = model(X_batch)       # Forward
        loss = loss_fn(predictions, y_batch)  # Loss
        loss.backward()                       # Backward
        optimizer.step()                      # Update weights
        optimizer.zero_grad()                 # Clear gradients

        epoch_loss += loss.item()
        num_batches += 1

    avg_train = epoch_loss / num_batches

    # --- Validate ---
    model.eval()
    val_loss = 0.0
    val_batches = 0

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            predictions = model(X_batch)
            loss = loss_fn(predictions, y_batch)
            val_loss += loss.item()
            val_batches += 1

    avg_val = val_loss / val_batches

    train_losses.append(avg_train)
    val_losses.append(avg_val)

    if (epoch + 1) % 10 == 0 or epoch == 0:
        print(f"  {epoch+1:>4d}    {avg_train:>10.4f}    {avg_val:>10.4f}")

print(f"{'=' * 60}")
print(f"\nStarting loss: {train_losses[0]:.4f}")
print(f"Final loss:    {train_losses[-1]:.4f}")
print(f"Improvement:   {train_losses[0] / train_losses[-1]:.1f}x better")

# ── Save everything for Step 5 ───────────────────────────────

torch.save({
    "model_state": model.state_dict(),
    "train_losses": train_losses,
    "val_losses": val_losses,
    "X_test": X_test,
    "y_test": y_test,
}, "trained_model.pt")

print(f"\nSaved trained model to trained_model.pt")
