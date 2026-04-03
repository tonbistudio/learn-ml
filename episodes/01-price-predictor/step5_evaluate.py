"""
Step 5: Evaluation
Load the trained model, predict on the test set, show results.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Model definition (same as before) ────────────────────────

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

# ── Load everything from Step 4 ──────────────────────────────

checkpoint = torch.load("trained_model.pt", weights_only=True)

model = PricePredictor(input_dim=18)
model.load_state_dict(checkpoint["model_state"])
model.eval()  # No training -just predicting

train_losses = checkpoint["train_losses"]
val_losses = checkpoint["val_losses"]
X_test = checkpoint["X_test"]
y_test = checkpoint["y_test"]

# ── Predict on test set ──────────────────────────────────────

print("=" * 60)
print("TEST SET PREDICTIONS")
print("=" * 60)

with torch.no_grad():
    predictions_log = model(X_test).squeeze()

# Convert from log-price back to dollars
preds_dollars = np.expm1(predictions_log.numpy())
actual_dollars = np.expm1(y_test.numpy())

# ── Metrics ───────────────────────────────────────────────────

mae = np.mean(np.abs(preds_dollars - actual_dollars))
median_ae = np.median(np.abs(preds_dollars - actual_dollars))
rmse = np.sqrt(np.mean((preds_dollars - actual_dollars) ** 2))

print(f"\n  Mean Absolute Error:   ${mae:.2f}")
print(f"  Median Absolute Error: ${median_ae:.2f}")
print(f"  RMSE:                  ${rmse:.2f}")
print(f"\n  (Median is more useful here -a few expensive cards skew the mean)")

# ── Sample predictions ────────────────────────────────────────

print(f"\n{'=' * 60}")
print(f"{'Predicted':>12s} {'Actual':>10s} {'Off by':>10s}")
print(f"{'=' * 60}")

indices = np.argsort(actual_dollars)
sample_idx = indices[np.linspace(0, len(indices) - 1, 15, dtype=int)]

for i in sample_idx:
    pred = preds_dollars[i]
    actual = actual_dollars[i]
    error = pred - actual
    sign = "+" if error >= 0 else ""
    print(f"    ${pred:>8.2f}    ${actual:>8.2f}    {sign}${abs(error):.2f}")

# ── Plot 1: Loss Curves ──────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.plot(train_losses, label="Train", color="#ff6b35", linewidth=2)
ax.plot(val_losses, label="Validation", color="#4ea8de", linewidth=2)
ax.set_xlabel("Epoch")
ax.set_ylabel("Loss (MSE)")
ax.set_title("Training Progress -Loss Over Time")
ax.legend()
ax.grid(True, alpha=0.3)

# ── Plot 2: Predicted vs Actual ──────────────────────────────

ax = axes[1]
ax.scatter(actual_dollars, preds_dollars, alpha=0.4, s=15, c="#66d9a0", edgecolors="none")
max_val = max(actual_dollars.max(), preds_dollars.max())
ax.plot([0, max_val], [0, max_val], "r--", linewidth=1, label="Perfect prediction")
ax.set_xlabel("Actual Price ($)")
ax.set_ylabel("Predicted Price ($)")
ax.set_title("Predicted vs Actual -Test Set")
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xscale("log")
ax.set_yscale("log")

plt.tight_layout()
plt.savefig("results.png", dpi=150, bbox_inches="tight")
print(f"\nPlot saved to results.png")
plt.close()
