
import pandas as pd
from MCAR import introduce_mcar

# Load Car Evaluation dataset
columns = [
    "buying", "maint", "doors",
    "persons", "lug_boot", "safety", "class"
]

df = pd.read_csv(
    "car+evaluation/car.data",
    header=None,
    names=columns
)

# Separate features from target
X = df.drop(columns=["class"])

# Apply MCAR
X_missing, info, mask = introduce_mcar(
    X,
    missing_rate=0.20,
    random_state=42
)

# Display results
print("\n=== ORIGINAL DATASET ===")
print(X.head(10))

print("\n=== DATASET AFTER MCAR ===")
print(X_missing.head(10))

print("\n=== MCAR INFORMATION ===")
print(info)

print("\n=== ARTIFICIAL MISSING VALUES ===")
print(mask.sum())

