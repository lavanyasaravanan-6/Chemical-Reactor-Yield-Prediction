import pandas as pd
import numpy as np

# ==============================
# 1. Load datasets
# ==============================

train_path = "data/train_dataset.csv"
test_path = "data/test_dataset.csv"

train = pd.read_csv(train_path)
test = pd.read_csv(test_path)


# ==============================
# 2. Basic information
# ==============================

print("=" * 60)
print("TRAIN DATA")
print("=" * 60)

print("Shape:", train.shape)
print("\nColumns:")
print(train.columns.tolist())

print("\nFirst 5 rows:")
print(train.head())


print("\n" + "=" * 60)
print("TEST DATA")
print("=" * 60)

print("Shape:", test.shape)
print("\nColumns:")
print(test.columns.tolist())

print("\nFirst 5 rows:")
print(test.head())


# ==============================
# 3. Data types
# ==============================

print("\n" + "=" * 60)
print("DATA TYPES")
print("=" * 60)

print(train.dtypes)


# ==============================
# 4. Missing values
# ==============================

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)

print(train.isnull().sum())
print("\nTest:")
print(test.isnull().sum())


# ==============================
# 5. Duplicate rows
# ==============================

print("\n" + "=" * 60)
print("DUPLICATES")
print("=" * 60)

print("Train duplicates:", train.duplicated().sum())
print("Test duplicates:", test.duplicated().sum())


# ==============================
# 6. Statistical summary
# ==============================

print("\n" + "=" * 60)
print("TRAIN STATISTICS")
print("=" * 60)

print(train.describe())


# ==============================
# 7. Unique values
# ==============================

print("\n" + "=" * 60)
print("UNIQUE VALUES")
print("=" * 60)

for column in train.columns:
    print(f"{column}: {train[column].nunique()} unique values")


# ==============================
# 8. Target information
# ==============================

target = "overall_yield"

print("\n" + "=" * 60)
print("TARGET INFORMATION")
print("=" * 60)

print("Minimum:", train[target].min())
print("Maximum:", train[target].max())
print("Mean:", train[target].mean())
print("Median:", train[target].median())
print("Standard deviation:", train[target].std())


# ==============================
# 9. Train/Test ranges
# ==============================

features = [
    "flow_rate_L_min",
    "concentration_mol_L",
    "inlet_temperature_K",
    "length_m",
    "jacket_temperature_K"
]

print("\n" + "=" * 60)
print("TRAIN VS TEST RANGES")
print("=" * 60)

for column in features:

    train_min = train[column].min()
    train_max = train[column].max()

    test_min = test[column].min()
    test_max = test[column].max()

    print(f"\n{column}")
    print(f"Train: {train_min:.4f} → {train_max:.4f}")
    print(f"Test : {test_min:.4f} → {test_max:.4f}")


print("\nAnalysis completed successfully.")