import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from catboost import CatBoostRegressor


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "processed" / "train_engineered.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

df = pd.read_csv(TRAIN_PATH)

print("\nDataset shape:", df.shape)

# Target
TARGET = "overall_yield"

X = df.drop(columns=[TARGET])
y = df[TARGET]

print("Features:", X.shape)
print("Target:", y.shape)


# ============================================================
# TRAIN / VALIDATION SPLIT
# ============================================================

X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining samples   :", len(X_train))
print("Validation samples :", len(X_valid))


# ============================================================
# CATBOOST MODEL
# ============================================================

print("\nTraining CatBoost...")

model = CatBoostRegressor(
    iterations=350,
    depth=6,
    learning_rate=0.16,
    l2_leaf_reg=10,
    loss_function="RMSE",
    random_seed=42,
    verbose=False,
    allow_writing_files=False
)

model.fit(X_train, y_train)


# ============================================================
# PREDICTION
# ============================================================

y_pred = model.predict(X_valid)


# ============================================================
# METRICS
# ============================================================

rmse = np.sqrt(mean_squared_error(y_valid, y_pred))
mae = mean_absolute_error(y_valid, y_pred)
r2 = r2_score(y_valid, y_pred)

print("\n" + "=" * 60)
print("EVALUATION RESULTS")
print("=" * 60)

print(f"\nRMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")
print(f"R²   : {r2:.4f}")


# ============================================================
# SAVE METRICS
# ============================================================

metrics = pd.DataFrame({
    "Metric": [
        "RMSE",
        "MAE",
        "R2"
    ],
    "Value": [
        rmse,
        mae,
        r2
    ]
})

metrics_path = OUTPUT_DIR / "evaluation_metrics.csv"
metrics.to_csv(metrics_path, index=False)

print("\nMetrics saved:")
print(metrics_path)


# ============================================================
# ACTUAL VS PREDICTED
# ============================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_valid,
    y_pred,
    alpha=0.75
)

# Perfect prediction line
min_value = min(y_valid.min(), y_pred.min())
max_value = max(y_valid.max(), y_pred.max())

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--"
)

plt.xlabel("Actual Yield")
plt.ylabel("Predicted Yield")
plt.title("Actual vs Predicted Yield")

plt.grid(alpha=0.3)

actual_pred_path = OUTPUT_DIR / "actual_vs_predicted.png"

plt.tight_layout()
plt.savefig(actual_pred_path, dpi=300)
plt.close()

print("Saved:", actual_pred_path)


# ============================================================
# RESIDUAL CALCULATION
# ============================================================

residuals = y_valid - y_pred


# ============================================================
# RESIDUAL PLOT
# ============================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_pred,
    residuals,
    alpha=0.75
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.xlabel("Predicted Yield")
plt.ylabel("Residual")
plt.title("Residual Plot")

plt.grid(alpha=0.3)

residual_path = OUTPUT_DIR / "residual_plot.png"

plt.tight_layout()
plt.savefig(residual_path, dpi=300)
plt.close()

print("Saved:", residual_path)


# ============================================================
# ERROR DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 6))

plt.hist(
    residuals,
    bins=15,
    edgecolor="black"
)

plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.title("Error Distribution")

plt.grid(alpha=0.3)

error_distribution_path = OUTPUT_DIR / "error_distribution.png"

plt.tight_layout()
plt.savefig(error_distribution_path, dpi=300)
plt.close()

print("Saved:", error_distribution_path)


# ============================================================
# ACTUAL VS PREDICTED TABLE
# ============================================================

results = pd.DataFrame({
    "Actual": y_valid.values,
    "Predicted": y_pred,
    "Error": residuals.values,
    "Absolute_Error": np.abs(residuals.values)
})

results = results.reset_index(drop=True)

results_path = OUTPUT_DIR / "actual_vs_predicted.csv"

results.to_csv(
    results_path,
    index=False
)

print("Saved:", results_path)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("EVALUATION COMPLETED")
print("=" * 60)

print("\nGenerated files:")

print("1.", metrics_path)
print("2.", actual_pred_path)
print("3.", residual_path)
print("4.", error_distribution_path)
print("5.", results_path)

print("\nDone!")