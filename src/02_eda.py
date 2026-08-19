import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. Load training data
# ==========================================

train = pd.read_csv("data/train_dataset.csv")

# ==========================================
# 2. Create output folder
# ==========================================

import os
os.makedirs("outputs", exist_ok=True)


# ==========================================
# 3. Inlet Temperature vs Yield
# ==========================================

plt.figure(figsize=(8, 5))

plt.scatter(
    train["inlet_temperature_K"],
    train["overall_yield"]
)

plt.xlabel("Inlet Temperature (K)")
plt.ylabel("Overall Yield")
plt.title("Inlet Temperature vs Overall Yield")

plt.grid(True, alpha=0.3)

plt.savefig(
    "outputs/inlet_temperature_vs_yield.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 4. Jacket Temperature vs Yield
# ==========================================

plt.figure(figsize=(8, 5))

plt.scatter(
    train["jacket_temperature_K"],
    train["overall_yield"]
)

plt.xlabel("Jacket Temperature (K)")
plt.ylabel("Overall Yield")
plt.title("Jacket Temperature vs Overall Yield")

plt.grid(True, alpha=0.3)

plt.savefig(
    "outputs/jacket_temperature_vs_yield.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 5. Flow Rate vs Yield
# ==========================================

plt.figure(figsize=(8, 5))

plt.scatter(
    train["flow_rate_L_min"],
    train["overall_yield"]
)

plt.xlabel("Flow Rate (L/min)")
plt.ylabel("Overall Yield")
plt.title("Flow Rate vs Overall Yield")

plt.grid(True, alpha=0.3)

plt.savefig(
    "outputs/flow_rate_vs_yield.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 6. Length vs Yield
# ==========================================

plt.figure(figsize=(8, 5))

plt.scatter(
    train["length_m"],
    train["overall_yield"]
)

plt.xlabel("Reactor Length (m)")
plt.ylabel("Overall Yield")
plt.title("Reactor Length vs Overall Yield")

plt.grid(True, alpha=0.3)

plt.savefig(
    "outputs/length_vs_yield.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 7. Concentration vs Yield
# ==========================================

plt.figure(figsize=(8, 5))

plt.scatter(
    train["concentration_mol_L"],
    train["overall_yield"]
)

plt.xlabel("Concentration (mol/L)")
plt.ylabel("Overall Yield")
plt.title("Concentration vs Overall Yield")

plt.grid(True, alpha=0.3)

plt.savefig(
    "outputs/concentration_vs_yield.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================
# 8. Correlation Heatmap
# ==========================================

plt.figure(figsize=(9, 7))

correlation = train.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    "outputs/correlation_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


print("EDA completed successfully!")
print("Graphs saved inside outputs/ folder.")