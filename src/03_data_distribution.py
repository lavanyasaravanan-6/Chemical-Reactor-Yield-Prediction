import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "train_dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(TRAIN_PATH)

features = [
    "flow_rate_L_min",
    "concentration_mol_L",
    "inlet_temperature_K",
    "length_m",
    "jacket_temperature_K"
]

target = "overall_yield"

print("=" * 60)
print("DATA DISTRIBUTION ANALYSIS")
print("=" * 60)

# ============================================================
# 1. UNIQUE VALUES
# ============================================================

print("\n1. UNIQUE VALUES")
print("-" * 60)

for col in features:
    print(f"{col}: {df[col].nunique()} unique values")

# ============================================================
# 2. CHECK WHETHER DATA LOOKS LIKE A GRID / DOE
# ============================================================

print("\n2. POSSIBLE DOE / GRID CHECK")
print("-" * 60)

for col in features:
    values = np.sort(df[col].unique())

    if len(values) > 1:
        differences = np.diff(values)

        print(f"\n{col}")
        print(f"  Unique values : {len(values)}")
        print(f"  Minimum       : {values.min():.3f}")
        print(f"  Maximum       : {values.max():.3f}")
        print(f"  Median gap    : {np.median(differences):.4f}")
        print(f"  Mean gap      : {np.mean(differences):.4f}")

# ============================================================
# 3. DESCRIPTIVE STATISTICS
# ============================================================

print("\n3. DESCRIPTIVE STATISTICS")
print("-" * 60)

print(df[features + [target]].describe().round(3))

# ============================================================
# 4. HISTOGRAMS
# ============================================================

print("\n4. CREATING DISTRIBUTION PLOTS...")

for col in features + [target]:

    plt.figure(figsize=(8, 5))

    sns.histplot(
        df[col],
        bins=20,
        kde=True
    )

    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")
    plt.tight_layout()

    filename = OUTPUT_DIR / f"distribution_{col}.png"
    plt.savefig(filename, dpi=150)
    plt.close()

    print(f"Saved: {filename}")

# ============================================================
# 5. BOXPLOTS
# ============================================================

print("\n5. CREATING BOXPLOTS...")

for col in features + [target]:

    plt.figure(figsize=(8, 4))

    sns.boxplot(x=df[col])

    plt.title(f"Boxplot of {col}")
    plt.xlabel(col)
    plt.tight_layout()

    filename = OUTPUT_DIR / f"boxplot_{col}.png"
    plt.savefig(filename, dpi=150)
    plt.close()

    print(f"Saved: {filename}")

# ============================================================
# 6. PAIRWISE RELATIONSHIPS
# ============================================================

print("\n6. CREATING PAIRPLOT...")

sns.pairplot(
    df[features + [target]],
    corner=True
)

plt.savefig(
    OUTPUT_DIR / "pairplot_all_features.png",
    dpi=150
)

plt.close()

print("Saved: outputs/pairplot_all_features.png")

# ============================================================
# 7. TARGET DISTRIBUTION
# ============================================================

print("\n7. TARGET DISTRIBUTION")
print("-" * 60)

print(f"Minimum : {df[target].min():.3f}")
print(f"Maximum : {df[target].max():.3f}")
print(f"Mean    : {df[target].mean():.3f}")
print(f"Median  : {df[target].median():.3f}")
print(f"Std     : {df[target].std():.3f}")

# Count very low and very high yields

low_yield = (df[target] < 1).sum()
high_yield = (df[target] > 95).sum()

print(f"\nYield < 1       : {low_yield} samples")
print(f"Yield > 95      : {high_yield} samples")

# ============================================================
# 8. CHECK DUPLICATE INPUT CONDITIONS
# ============================================================

print("\n8. DUPLICATE INPUT CONDITIONS")
print("-" * 60)

duplicate_inputs = df.duplicated(
    subset=features
).sum()

print(
    f"Duplicate combinations of input features: "
    f"{duplicate_inputs}"
)

# ============================================================
# 9. CORRELATION WITH TARGET
# ============================================================

print("\n9. CORRELATION WITH TARGET")
print("-" * 60)

correlations = (
    df[features + [target]]
    .corr()[target]
    .sort_values(ascending=False)
)

print(correlations.round(4))

# ============================================================
# 10. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("DISTRIBUTION ANALYSIS COMPLETED")
print("=" * 60)

print("\nCheck the following files inside outputs/:")
print("  distribution_*.png")
print("  boxplot_*.png")
print("  pairplot_all_features.png")