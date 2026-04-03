"""
Step 1: Data → Tensors
Load our Pokemon card data and convert it into PyTorch tensors.
"""

import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder, StandardScaler

# ── Load and encode (plumbing — Claude handles this) ────────

df = pd.read_csv("pokemon_cards.csv", encoding="utf-8")

# Encode text columns as numbers
for col in ["supertype", "primary_type", "rarity", "set_id"]:
    df[col + "_enc"] = LabelEncoder().fit_transform(df[col].astype(str))

# Select feature columns
feature_cols = [
    "supertype_enc", "primary_type_enc", "rarity_enc", "set_id_enc",
    "hp", "is_ex", "is_v", "is_vmax", "is_vstar", "is_holographic",
    "num_attacks", "has_ability", "retreat_cost", "num_weaknesses",
    "num_resistances", "set_release_year", "is_secret_rare", "set_total",
]

X = df[feature_cols].values.astype(np.float32)
y = np.log1p(df["market_price"].values.astype(np.float32))  # log-transform prices

# Normalize features to similar scales
scaler = StandardScaler()
X = scaler.fit_transform(X)

# ── THIS is the interesting part — creating tensors ──────────

print("=" * 50)
print("CONVERTING TO TENSORS")
print("=" * 50)

# Convert numpy arrays into PyTorch tensors
X_tensor = torch.tensor(X, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32)

# Shape — the size along each dimension
print(f"\nFeatures shape: {X_tensor.shape}")
print(f"  → {X_tensor.shape[0]} cards, {X_tensor.shape[1]} features each")
print(f"\nPrices shape:   {y_tensor.shape}")
print(f"  → {y_tensor.shape[0]} prices (one per card)")

# Dtype — what kind of number is stored
print(f"\nFeatures dtype: {X_tensor.dtype}")
print(f"Prices dtype:   {y_tensor.dtype}")

# Device — where the tensor lives
print(f"\nFeatures device: {X_tensor.device}")
print(f"  → Currently on CPU")

# Look at one card's features
print(f"\nFirst card's features (all 18 values):")
print(f"  {X_tensor[0]}")

print(f"\nFirst card's price (log-transformed):")
print(f"  {y_tensor[0]:.4f}  →  ${np.expm1(y_tensor[0].item()):.2f} actual")

# ── Move to GPU ──────────────────────────────────────────────

if torch.cuda.is_available():
    print(f"\n{'=' * 50}")
    print(f"MOVING TO GPU")
    print(f"{'=' * 50}")

    print(f"\nGPU: {torch.cuda.get_device_name(0)}")

    X_gpu = X_tensor.to("cuda")
    y_gpu = y_tensor.to("cuda")

    print(f"\nBefore .to('cuda'): {X_tensor.device}")
    print(f"After  .to('cuda'): {X_gpu.device}")

    # Shape and dtype don't change — only the device
    print(f"\nShape still: {X_gpu.shape}")
    print(f"Dtype still: {X_gpu.dtype}")
    print(f"Device now:  {X_gpu.device}")
else:
    print("\nNo GPU available — staying on CPU")

# ── Save tensors for the next scripts ────────────────────────

torch.save({"X": X_tensor, "y": y_tensor}, "card_tensors.pt")
print(f"\nSaved tensors to card_tensors.pt")
