import os
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "train_engineered.csv"
)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

TARGET = "overall_yield"

X = df.drop(columns=[TARGET])
y = df[TARGET]


print("=" * 60)
print("CATBOOST OVERFITTING CHECK")
print("=" * 60)

print(f"\nDataset shape : {df.shape}")
print(f"Features      : {X.shape}")
print(f"Target        : {y.shape}")


# ============================================================
# CROSS VALIDATION
# ============================================================

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


results = []


# ============================================================
# TEST DEPTH 3, 4 AND 5
# ============================================================

for depth in [3, 4, 5]:

    print("\n" + "-" * 60)
    print(f"CATBOOST DEPTH {depth}")
    print("-" * 60)

    train_rmse_scores = []
    validation_rmse_scores = []

    train_r2_scores = []
    validation_r2_scores = []

    for fold, (train_idx, val_idx) in enumerate(
        kf.split(X),
        start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        model = CatBoostRegressor(
            iterations=300,
            depth=depth,
            learning_rate=0.05,
            loss_function="RMSE",
            random_seed=42,
            verbose=False,
            l2_leaf_reg=5
        )

        model.fit(X_train, y_train)

        # Predictions
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)

        # Metrics
        train_rmse = np.sqrt(
            mean_squared_error(y_train, train_pred)
        )

        val_rmse = np.sqrt(
            mean_squared_error(y_val, val_pred)
        )

        train_r2 = r2_score(y_train, train_pred)
        val_r2 = r2_score(y_val, val_pred)

        train_rmse_scores.append(train_rmse)
        validation_rmse_scores.append(val_rmse)

        train_r2_scores.append(train_r2)
        validation_r2_scores.append(val_r2)

        print(
            f"Fold {fold}: "
            f"Train RMSE={train_rmse:.4f} | "
            f"Validation RMSE={val_rmse:.4f}"
        )

    # Average results
    mean_train_rmse = np.mean(train_rmse_scores)
    mean_val_rmse = np.mean(validation_rmse_scores)

    mean_train_r2 = np.mean(train_r2_scores)
    mean_val_r2 = np.mean(validation_r2_scores)

    rmse_gap = mean_val_rmse - mean_train_rmse
    r2_gap = mean_train_r2 - mean_val_r2

    std_val_rmse = np.std(validation_rmse_scores)

    print("\nRESULT:")
    print(f"Train RMSE       : {mean_train_rmse:.4f}")
    print(f"Validation RMSE  : {mean_val_rmse:.4f}")
    print(f"RMSE Gap         : {rmse_gap:.4f}")

    print(f"Train R²         : {mean_train_r2:.4f}")
    print(f"Validation R²    : {mean_val_r2:.4f}")
    print(f"R² Gap           : {r2_gap:.4f}")

    print(f"Validation STD   : {std_val_rmse:.4f}")

    results.append({
        "Depth": depth,
        "Train_RMSE": mean_train_rmse,
        "Validation_RMSE": mean_val_rmse,
        "RMSE_Gap": rmse_gap,
        "Train_R2": mean_train_r2,
        "Validation_R2": mean_val_r2,
        "R2_Gap": r2_gap,
        "Validation_STD": std_val_rmse
    })


# ============================================================
# RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(results)

print("\n")
print("=" * 60)
print("OVERFITTING COMPARISON")
print("=" * 60)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# SAVE
# ============================================================

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "overfitting"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "overfitting_comparison.csv"
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSaved:")
print(OUTPUT_PATH)


# ============================================================
# SIMPLE INTERPRETATION
# ============================================================

best_idx = results_df["Validation_RMSE"].idxmin()
best_depth = results_df.loc[best_idx, "Depth"]

print("\n")
print("=" * 60)
print("INTERPRETATION")
print("=" * 60)

print(f"\nBest validation RMSE depth: {best_depth}")

for _, row in results_df.iterrows():

    depth = int(row["Depth"])
    gap = row["RMSE_Gap"]

    if gap > 10:
        status = "HIGH OVERFITTING RISK"
    elif gap > 5:
        status = "MODERATE OVERFITTING RISK"
    else:
        status = "LOW OVERFITTING RISK"

    print(
        f"Depth {depth}: "
        f"{status} "
        f"(RMSE gap = {gap:.4f})"
    )

print("\nOverfitting check completed.")