import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# 07 - ERROR ANALYSIS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PREDICTION_PATH = (
    BASE_DIR
    / "outputs"
    / "evaluation"
    / "actual_vs_predicted.csv"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "error_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "=" * 60)
print("ERROR ANALYSIS")
print("=" * 60)

print("\nLoading:")
print(PREDICTION_PATH)

if not PREDICTION_PATH.exists():
    print("\nERROR: File not found!")
    print(PREDICTION_PATH)
    raise SystemExit

df = pd.read_csv(PREDICTION_PATH)

print("\nDataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# ------------------------------------------------------------
# CALCULATE ERRORS
# ------------------------------------------------------------

df["Error"] = df["Actual"] - df["Predicted"]
df["Absolute_Error"] = df["Error"].abs()
df["Squared_Error"] = df["Error"] ** 2

# ------------------------------------------------------------
# METRICS
# ------------------------------------------------------------

rmse = np.sqrt(df["Squared_Error"].mean())

mae = df["Absolute_Error"].mean()

ss_res = ((df["Actual"] - df["Predicted"]) ** 2).sum()
ss_tot = ((df["Actual"] - df["Actual"].mean()) ** 2).sum()

r2 = 1 - (ss_res / ss_tot)

residual_mean = df["Error"].mean()
residual_std = df["Error"].std()
residual_variance = df["Error"].var()

max_error = df["Absolute_Error"].max()

print("\n" + "-" * 60)
print("OVERALL ERROR STATISTICS")
print("-" * 60)

print(f"RMSE              : {rmse:.4f}")
print(f"MAE               : {mae:.4f}")
print(f"R²                : {r2:.4f}")
print(f"Residual Mean     : {residual_mean:.4f}")
print(f"Residual Std      : {residual_std:.4f}")
print(f"Residual Variance : {residual_variance:.4f}")
print(f"Maximum Error     : {max_error:.4f}")

# ------------------------------------------------------------
# ACCURACY
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("PREDICTION ACCURACY")
print("-" * 60)

for tolerance in [5, 10, 15, 20]:

    percentage = (
        df["Absolute_Error"].le(tolerance).mean() * 100
    )

    print(
        f"Within ±{tolerance} : "
        f"{percentage:.2f}%"
    )

# ------------------------------------------------------------
# YIELD RANGE ANALYSIS
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("ERROR BY ACTUAL YIELD RANGE")
print("-" * 60)

bins = [-0.001, 1, 20, 50, 80, 100.001]

labels = [
    "0-1",
    "1-20",
    "20-50",
    "50-80",
    "80-100"
]

df["Yield_Range"] = pd.cut(
    df["Actual"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

results = []

for label in labels:

    subset = df[df["Yield_Range"] == label]

    if len(subset) == 0:
        continue

    range_mae = subset["Absolute_Error"].mean()

    range_rmse = np.sqrt(
        (subset["Error"] ** 2).mean()
    )

    range_std = subset["Error"].std()

    range_mean_error = subset["Error"].mean()

    results.append({
        "Yield_Range": label,
        "Samples": len(subset),
        "MAE": range_mae,
        "RMSE": range_rmse,
        "Mean_Error": range_mean_error,
        "Error_Std": range_std
    })

range_df = pd.DataFrame(results)

print(range_df.to_string(index=False))

# ------------------------------------------------------------
# NEAR ZERO
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("NEAR-ZERO YIELD ANALYSIS")
print("-" * 60)

zero = df[df["Actual"] < 1]

print("Samples:", len(zero))

if len(zero) > 0:

    print(
        f"MAE            : "
        f"{zero['Absolute_Error'].mean():.4f}"
    )

    print(
        f"RMSE           : "
        f"{np.sqrt((zero['Error'] ** 2).mean()):.4f}"
    )

    print(
        f"Mean Prediction: "
        f"{zero['Predicted'].mean():.4f}"
    )

    print(
        f"Max Prediction : "
        f"{zero['Predicted'].max():.4f}"
    )

# ------------------------------------------------------------
# HIGH YIELD
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("HIGH-YIELD ANALYSIS")
print("-" * 60)

high = df[df["Actual"] >= 80]

print("Samples:", len(high))

if len(high) > 0:

    print(
        f"MAE        : "
        f"{high['Absolute_Error'].mean():.4f}"
    )

    print(
        f"RMSE       : "
        f"{np.sqrt((high['Error'] ** 2).mean()):.4f}"
    )

    print(
        f"Mean Error : "
        f"{high['Error'].mean():.4f}"
    )

# ------------------------------------------------------------
# WORST PREDICTIONS
# ------------------------------------------------------------

print("\n" + "-" * 60)
print("10 WORST PREDICTIONS")
print("-" * 60)

worst = df.sort_values(
    "Absolute_Error",
    ascending=False
).head(10)

print(
    worst[
        [
            "Actual",
            "Predicted",
            "Error",
            "Absolute_Error"
        ]
    ].to_string(index=False)
)

# ------------------------------------------------------------
# SAVE RESULTS
# ------------------------------------------------------------

summary = pd.DataFrame({
    "Metric": [
        "RMSE",
        "MAE",
        "R2",
        "Residual_Mean",
        "Residual_Std",
        "Residual_Variance",
        "Maximum_Absolute_Error"
    ],
    "Value": [
        rmse,
        mae,
        r2,
        residual_mean,
        residual_std,
        residual_variance,
        max_error
    ]
})

summary.to_csv(
    OUTPUT_DIR / "error_summary.csv",
    index=False
)

range_df.to_csv(
    OUTPUT_DIR / "error_by_yield_range.csv",
    index=False
)

df.to_csv(
    OUTPUT_DIR / "detailed_predictions.csv",
    index=False
)

print("\n" + "=" * 60)
print("ERROR ANALYSIS COMPLETED")
print("=" * 60)

print("\nSaved files:")

print(
    OUTPUT_DIR /
    "error_summary.csv"
)

print(
    OUTPUT_DIR /
    "error_by_yield_range.csv"
)

print(
    OUTPUT_DIR /
    "detailed_predictions.csv"
)