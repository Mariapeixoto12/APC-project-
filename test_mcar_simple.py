
import csv
from MCAR_simple import introduce_mcar

# Car Evaluation dataset
columns = [
    "buying", "maint", "doors",
    "persons", "lug_boot", "safety", "class"
]

# Read dataset
with open("car+evaluation/car.data", "r") as file:
    reader = csv.reader(file)
    data = list(reader)

# Separate features from target
X = [row[:-1] for row in data]
y = [row[-1] for row in data]

# Apply MCAR
X_missing, info, mask = introduce_mcar(
    X,
    missing_rate=0.20,
    random_state=42
)

print("\n=== ORIGINAL DATASET ===")
for row in X[:10]:
    print(row)

print("\n=== DATASET AFTER MCAR ===")
for row in X_missing[:10]:
    print(row)

print("\n=== MCAR INFORMATION ===")
for col, stats in info.items():
    print(columns[col], stats)

print("\n=== VALIDATION ===")

# Check newly removed values
new_missing = sum(
    sum(row) for row in mask
)

print("Artificial missing values:", new_missing)

# Ensure original dataset was not modified
assert all(
    original == modified
    for original, modified, masked in zip(X, X_missing, mask)
    for original, modified, was_masked in zip(
        original, modified, masked
    )
    if not was_masked
)

# Ensure target remains unchanged
assert len(y) == len(X_missing)

print("MCAR validation passed!")
