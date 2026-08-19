# ================================================================
# VALIDATE CLIPPING - CHEMICAL REACTOR YIELD PREDICTION
# ================================================================

import os
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score


# ================================================================
# CONFIGURATION
# ================================================================

TRAIN_PATH = "data/raw/train_dataset.csv"

N_SPLITS = 5
RANDOM_STATE = 42


# ================================================================
# HEADER
# ================================================================

print("=" * 70)
print("CHEMICAL REACTOR YIELD - CLIPPING VALIDATION")
print("=" * 70)


# ================================================================
# CHECK TRAINING DATA
# ================================================================

if not os.path.exists(TRAIN_PATH):
    print("\nERROR: Training dataset not found!")
    print(f"Expected location: {os.path.abspath(TRAIN_PATH)}")
    raise SystemExit(1)

print("\nTraining dataset found:")
print(os.path.abspath(TRAIN_PATH))


# ================================================================
# LOAD DATA
# ================================================================

print("\n" + "=" * 70)
print("LOADING TRAINING DATA")
print("=" * 70)

df = pd.read_csv(TRAIN_PATH)

print(f"\nDataset shape: {df.shape}")

print("\nColumns:")
for col in df.columns:
    print(f" - {col}")


# ================================================================
# SEPARATE X AND Y
# ================================================================

TARGET = "overall_yield"

if TARGET not in df.columns:
    print(f"\nERROR: Target column '{TARGET}' not found.")
    raise SystemExit(1)

X_raw = df.drop(columns=[TARGET]).copy()
y = df[TARGET].copy()

print("\nTarget statistics:")
print(f"Minimum : {y.min():.4f}")
print(f"Maximum : {y.max():.4f}")
print(f"Mean    : {y.mean():.4f}")
print(f"Median  : {y.median():.4f}")
print(f"Zeros   : {(y == 0).sum()}")
print(f"Negative: {(y < 0).sum()}")


# ================================================================
# FEATURE ENGINEERING
# ================================================================

def create_features(data):
    """
    Creates the same 18 features used by the prediction pipeline.
    """

    data = data.copy()

    # ------------------------------------------------------------
    # Basic columns
    # ------------------------------------------------------------

    flow = data["flow_rate_L_min"]
    concentration = data["concentration_mol_L"]
    inlet_temp = data["inlet_temperature_K"]
    length = data["length_m"]
    jacket_temp = data["jacket_temperature_K"]

    # Small epsilon to avoid division by zero
    eps = 1e-8

    # ------------------------------------------------------------
    # 6. Flow / concentration ratio
    # ------------------------------------------------------------

    data["flow_concentration_ratio"] = (
        flow / (concentration + eps)
    )

    # ------------------------------------------------------------
    # 7. Length / flow ratio
    # ------------------------------------------------------------

    data["length_flow_ratio"] = (
        length / (flow + eps)
    )

    # ------------------------------------------------------------
    # 8. Concentration / flow ratio
    # ------------------------------------------------------------

    data["concentration_flow_ratio"] = (
        concentration / (flow + eps)
    )

    # ------------------------------------------------------------
    # 9. Temperature difference
    # ------------------------------------------------------------

    data["temperature_difference_K"] = (
        inlet_temp - jacket_temp
    )

    # ------------------------------------------------------------
    # 10. Absolute temperature difference
    # ------------------------------------------------------------

    data["absolute_temperature_difference_K"] = (
        np.abs(inlet_temp - jacket_temp)
    )

    # ------------------------------------------------------------
    # 11. Flow × concentration
    # ------------------------------------------------------------

    data["flow_concentration_interaction"] = (
        flow * concentration
    )

    # ------------------------------------------------------------
    # 12. Temperature × concentration
    # ------------------------------------------------------------

    data["temperature_concentration_interaction"] = (
        inlet_temp * concentration
    )

    # ------------------------------------------------------------
    # 13. Temperature × flow
    # ------------------------------------------------------------

    data["temperature_flow_interaction"] = (
        inlet_temp * flow
    )

    # ------------------------------------------------------------
    # 14. Length × flow
    # ------------------------------------------------------------

    data["length_flow_interaction"] = (
        length * flow
    )

    # ------------------------------------------------------------
    # 15. Length × concentration
    # ------------------------------------------------------------

    data["length_concentration_interaction"] = (
        length * concentration
    )

    # ------------------------------------------------------------
    # 16. Temperature × length
    # ------------------------------------------------------------

    data["temperature_length_interaction"] = (
        inlet_temp * length
    )

    # ------------------------------------------------------------
    # 17. Temperature ratio
    # ------------------------------------------------------------

    data["temperature_ratio"] = (
        inlet_temp / (jacket_temp + eps)
    )

    # ------------------------------------------------------------
    # 18. Temperature sum
    # ------------------------------------------------------------

    data["temperature_sum"] = (
        inlet_temp + jacket_temp
    )

    return data


# ================================================================
# CREATE FEATURES
# ================================================================

print("\n" + "=" * 70)
print("CREATING ENGINEERED FEATURES")
print("=" * 70)

X = create_features(X_raw)

print(f"\nFinal feature count: {X.shape[1]}")

print("\nFeatures:")

for i, col in enumerate(X.columns, 1):
    print(f"{i:2d}. {col}")


# ================================================================
# DATA QUALITY CHECK
# ================================================================

print("\n" + "=" * 70)
print("DATA QUALITY CHECK")
print("=" * 70)

missing_count = X.isnull().sum().sum()
infinite_count = np.isinf(X.select_dtypes(include=np.number)).sum().sum()

print(f"\nMissing values : {missing_count}")
print(f"Infinite values: {infinite_count}")

if missing_count > 0:
    print("\nWARNING: Missing values detected.")

if infinite_count > 0:
    print("\nWARNING: Infinite values detected.")

print("\nData quality check completed.")


# ================================================================
# CATBOOST PARAMETERS
# ================================================================
#
# IMPORTANT:
# These parameters should match the final CatBoost model as closely
# as possible.
#
# If your final model was trained with different parameters, change
# them here to exactly match that model.
# ================================================================

CATBOOST_PARAMS = {
    "depth": 6,
    "iterations": 353,
    "learning_rate": 0.16002926696380068,
    "l2_leaf_reg": 13.885291515723626,
    "bagging_temperature": 4.11314217724706,
    "random_strength": 0.0053020230115909395,
    "loss_function": "RMSE",
    "verbose": False,
    "random_seed": RANDOM_STATE
}


# ================================================================
# DISPLAY PARAMETERS
# ================================================================

print("\n" + "=" * 70)
print("CATBOOST CONFIGURATION")
print("=" * 70)

for key, value in CATBOOST_PARAMS.items():
    print(f"{key:25s}: {value}")


# ================================================================
# K-FOLD SETUP
# ================================================================

kf = KFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ================================================================
# STORAGE
# ================================================================

raw_predictions = np.zeros(len(X))
clipped_predictions = np.zeros(len(X))

fold_raw_rmse = []
fold_clipped_rmse = []

fold_raw_r2 = []
fold_clipped_r2 = []


# ================================================================
# 5-FOLD CROSS VALIDATION
# ================================================================

print("\n" + "=" * 70)
print("RUNNING 5-FOLD CROSS VALIDATION")
print("=" * 70)

for fold, (train_idx, valid_idx) in enumerate(
    kf.split(X), start=1
):

    print(f"\n{'-' * 70}")
    print(f"FOLD {fold}/{N_SPLITS}")
    print(f"{'-' * 70}")

    X_train = X.iloc[train_idx]
    X_valid = X.iloc[valid_idx]

    y_train = y.iloc[train_idx]
    y_valid = y.iloc[valid_idx]

    print(f"Training samples  : {len(X_train)}")
    print(f"Validation samples: {len(X_valid)}")

    # ------------------------------------------------------------
    # Create model
    # ------------------------------------------------------------

    model = CatBoostRegressor(
        **CATBOOST_PARAMS
    )

    # ------------------------------------------------------------
    # Train
    # ------------------------------------------------------------

    model.fit(
        X_train,
        y_train
    )

    # ------------------------------------------------------------
    # Raw prediction
    # ------------------------------------------------------------

    pred_raw = model.predict(X_valid)

    # ------------------------------------------------------------
    # Clipped prediction
    # ------------------------------------------------------------

    pred_clipped = np.clip(
        pred_raw,
        0,
        100
    )

    # ------------------------------------------------------------
    # Store predictions
    # ------------------------------------------------------------

    raw_predictions[valid_idx] = pred_raw
    clipped_predictions[valid_idx] = pred_clipped

    # ------------------------------------------------------------
    # RMSE
    # ------------------------------------------------------------

    raw_rmse = np.sqrt(
        mean_squared_error(
            y_valid,
            pred_raw
        )
    )

    clipped_rmse = np.sqrt(
        mean_squared_error(
            y_valid,
            pred_clipped
        )
    )

    # ------------------------------------------------------------
    # R2
    # ------------------------------------------------------------

    raw_r2 = r2_score(
        y_valid,
        pred_raw
    )

    clipped_r2 = r2_score(
        y_valid,
        pred_clipped
    )

    # ------------------------------------------------------------
    # Store metrics
    # ------------------------------------------------------------

    fold_raw_rmse.append(raw_rmse)
    fold_clipped_rmse.append(clipped_rmse)

    fold_raw_r2.append(raw_r2)
    fold_clipped_r2.append(clipped_r2)

    # ------------------------------------------------------------
    # Display
    # ------------------------------------------------------------

    print(f"\nRaw prediction RMSE    : {raw_rmse:.6f}")
    print(f"Clipped prediction RMSE: {clipped_rmse:.6f}")

    print(f"\nRaw prediction R²      : {raw_r2:.6f}")
    print(f"Clipped prediction R²  : {clipped_r2:.6f}")

    negative_count = (pred_raw < 0).sum()
    above_100_count = (pred_raw > 100).sum()

    print(f"\nRaw predictions < 0    : {negative_count}")
    print(f"Raw predictions > 100  : {above_100_count}")


# ================================================================
# OVERALL CV RESULTS
# ================================================================

print("\n\n" + "=" * 70)
print("CROSS-VALIDATION RESULTS")
print("=" * 70)


# ================================================================
# OVERALL RMSE
# ================================================================

overall_raw_rmse = np.sqrt(
    mean_squared_error(
        y,
        raw_predictions
    )
)

overall_clipped_rmse = np.sqrt(
    mean_squared_error(
        y,
        clipped_predictions
    )
)


# ================================================================
# OVERALL R2
# ================================================================

overall_raw_r2 = r2_score(
    y,
    raw_predictions
)

overall_clipped_r2 = r2_score(
    y,
    clipped_predictions
)


# ================================================================
# MEAN / STD
# ================================================================

mean_raw_rmse = np.mean(fold_raw_rmse)
std_raw_rmse = np.std(fold_raw_rmse)

mean_clipped_rmse = np.mean(fold_clipped_rmse)
std_clipped_rmse = np.std(fold_clipped_rmse)


# ================================================================
# DISPLAY FOLD TABLE
# ================================================================

print("\nFold-by-fold RMSE:")

print(
    "\nFold | Raw RMSE | Clipped RMSE | Difference"
)

print("-" * 55)

for i in range(N_SPLITS):

    difference = (
        fold_clipped_rmse[i]
        - fold_raw_rmse[i]
    )

    print(
        f"{i + 1:4d} | "
        f"{fold_raw_rmse[i]:8.4f} | "
        f"{fold_clipped_rmse[i]:12.4f} | "
        f"{difference:+10.4f}"
    )


# ================================================================
# FINAL METRICS
# ================================================================

print("\n" + "=" * 70)
print("FINAL METRICS")
print("=" * 70)

print("\nRAW PREDICTIONS")
print("-" * 30)

print(
    f"Mean Fold RMSE : {mean_raw_rmse:.6f}"
)

print(
    f"Std Fold RMSE  : {std_raw_rmse:.6f}"
)

print(
    f"Overall RMSE   : {overall_raw_rmse:.6f}"
)

print(
    f"Overall R²     : {overall_raw_r2:.6f}"
)


print("\nCLIPPED PREDICTIONS (0-100)")
print("-" * 30)

print(
    f"Mean Fold RMSE : {mean_clipped_rmse:.6f}"
)

print(
    f"Std Fold RMSE  : {std_clipped_rmse:.6f}"
)

print(
    f"Overall RMSE   : {overall_clipped_rmse:.6f}"
)

print(
    f"Overall R²     : {overall_clipped_r2:.6f}"
)


# ================================================================
# IMPROVEMENT
# ================================================================

rmse_improvement = (
    overall_raw_rmse
    - overall_clipped_rmse
)

percentage_improvement = (
    rmse_improvement
    / overall_raw_rmse
) * 100


print("\n" + "=" * 70)
print("CLIPPING IMPACT")
print("=" * 70)

print(
    f"\nRaw RMSE     : {overall_raw_rmse:.6f}"
)

print(
    f"Clipped RMSE : {overall_clipped_rmse:.6f}"
)

print(
    f"Difference   : {rmse_improvement:+.6f}"
)

print(
    f"Improvement %: {percentage_improvement:+.4f}%"
)


# ================================================================
# FINAL RECOMMENDATION
# ================================================================

print("\n" + "=" * 70)
print("RECOMMENDATION")
print("=" * 70)

if overall_clipped_rmse < overall_raw_rmse:

    print("""
CLIPPING IMPROVED VALIDATION PERFORMANCE.

Recommendation:
KEEP the 0-100 clipping in predict.py.

The clipped predictions have lower CV RMSE than
the raw CatBoost predictions.
""")

elif overall_clipped_rmse > overall_raw_rmse:

    print("""
CLIPPING DID NOT IMPROVE VALIDATION PERFORMANCE.

Recommendation:
DO NOT rely on clipping as a performance improvement.

The raw CatBoost predictions have lower CV RMSE.
""")

else:

    print("""
CLIPPING PRODUCED THE SAME VALIDATION PERFORMANCE.

Recommendation:
Either version is effectively equivalent based
on this CV experiment.
""")


# ================================================================
# CHECK NEGATIVE PREDICTIONS
# ================================================================

negative_total = (
    raw_predictions < 0
).sum()

above_100_total = (
    raw_predictions > 100
).sum()

print("\n" + "=" * 70)
print("RAW PREDICTION RANGE CHECK")
print("=" * 70)

print(
    f"\nMinimum raw prediction: "
    f"{raw_predictions.min():.6f}"
)

print(
    f"Maximum raw prediction: "
    f"{raw_predictions.max():.6f}"
)

print(
    f"Negative predictions   : "
    f"{negative_total}"
)

print(
    f">100 predictions        : "
    f"{above_100_total}"
)


# ================================================================
# SAVE VALIDATION RESULTS
# ================================================================

OUTPUT_DIR = "outputs/validation"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)

results = pd.DataFrame({
    "actual_yield": y.values,
    "raw_prediction": raw_predictions,
    "clipped_prediction": clipped_predictions
})

results["raw_error"] = (
    results["actual_yield"]
    - results["raw_prediction"]
)

results["clipped_error"] = (
    results["actual_yield"]
    - results["clipped_prediction"]
)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "clipping_validation_predictions.csv"
)

results.to_csv(
    OUTPUT_FILE,
    index=False
)


# ================================================================
# SAVE SUMMARY
# ================================================================

summary = pd.DataFrame({
    "metric": [
        "Raw Mean Fold RMSE",
        "Raw Std Fold RMSE",
        "Raw Overall RMSE",
        "Raw Overall R2",
        "Clipped Mean Fold RMSE",
        "Clipped Std Fold RMSE",
        "Clipped Overall RMSE",
        "Clipped Overall R2",
        "RMSE Improvement",
        "Improvement Percentage"
    ],
    "value": [
        mean_raw_rmse,
        std_raw_rmse,
        overall_raw_rmse,
        overall_raw_r2,
        mean_clipped_rmse,
        std_clipped_rmse,
        overall_clipped_rmse,
        overall_clipped_r2,
        rmse_improvement,
        percentage_improvement
    ]
})

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "clipping_validation_summary.csv"
)

summary.to_csv(
    SUMMARY_FILE,
    index=False
)


# ================================================================
# DONE
# ================================================================

print("\n" + "=" * 70)
print("VALIDATION FILES SAVED")
print("=" * 70)

print(
    f"\nPrediction comparison:"
    f"\n{os.path.abspath(OUTPUT_FILE)}"
)

print(
    f"\nSummary:"
    f"\n{os.path.abspath(SUMMARY_FILE)}"
)

print("\n" + "=" * 70)
print("VALIDATION COMPLETED")
print("=" * 70)