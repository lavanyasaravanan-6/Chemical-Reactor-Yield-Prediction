import pandas as pd
import numpy as np

from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score


# ============================================================
# LOG-TARGET CATBOOST EXPERIMENT
# ============================================================

DATA_PATH = "data/processed/train_engineered.csv"

df = pd.read_csv(DATA_PATH)

TARGET = "overall_yield"

X = df.drop(columns=[TARGET])
y = df[TARGET].values


print("=" * 65)
print("LOG-TARGET CATBOOST EXPERIMENT")
print("=" * 65)

print(f"Dataset shape : {df.shape}")
print(f"Features      : {X.shape}")
print(f"Target        : {y.shape}")


# ============================================================
# LOG TRANSFORMATION
# ============================================================

y_log = np.log1p(y)

print("\nOriginal target:")
print(f"Min    : {y.min():.4f}")
print(f"Max    : {y.max():.4f}")
print(f"Mean   : {y.mean():.4f}")
print(f"Std    : {y.std():.4f}")

print("\nLog-transformed target:")
print(f"Min    : {y_log.min():.4f}")
print(f"Max    : {y_log.max():.4f}")
print(f"Mean   : {y_log.mean():.4f}")
print(f"Std    : {y_log.std():.4f}")


# ============================================================
# CROSS VALIDATION
# ============================================================

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


configs = {

    "Log_Depth4_L2_10": {
        "depth": 4,
        "iterations": 300,
        "learning_rate": 0.05,
        "l2_leaf_reg": 10
    },

    "Log_Depth4_L2_20": {
        "depth": 4,
        "iterations": 500,
        "learning_rate": 0.03,
        "l2_leaf_reg": 20
    },

    "Log_Depth5_L2_20": {
        "depth": 5,
        "iterations": 300,
        "learning_rate": 0.03,
        "l2_leaf_reg": 20
    }
}


results = []


# ============================================================
# EXPERIMENTS
# ============================================================

for name, params in configs.items():

    print("\n" + "-" * 65)
    print(name)
    print("-" * 65)

    train_scores = []
    val_scores = []

    train_r2_scores = []
    val_r2_scores = []

    for fold, (train_idx, val_idx) in enumerate(
        kf.split(X), start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y_log[train_idx]
        y_val_original = y[val_idx]

        # Train on log target
        model = CatBoostRegressor(
            depth=params["depth"],
            iterations=params["iterations"],
            learning_rate=params["learning_rate"],
            l2_leaf_reg=params["l2_leaf_reg"],
            loss_function="RMSE",
            random_seed=42,
            verbose=False
        )

        model.fit(X_train, y_train)

        # Predictions in log space
        train_pred_log = model.predict(X_train)
        val_pred_log = model.predict(X_val)

        # Convert back to original yield scale
        train_pred = np.expm1(train_pred_log)
        val_pred = np.expm1(val_pred_log)

        # Physical bounds
        train_pred = np.clip(train_pred, 0, 100)
        val_pred = np.clip(val_pred, 0, 100)

        y_train_original = y[train_idx]

        train_rmse = np.sqrt(
            mean_squared_error(
                y_train_original,
                train_pred
            )
        )

        val_rmse = np.sqrt(
            mean_squared_error(
                y_val_original,
                val_pred
            )
        )

        train_r2 = r2_score(
            y_train_original,
            train_pred
        )

        val_r2 = r2_score(
            y_val_original,
            val_pred
        )

        train_scores.append(train_rmse)
        val_scores.append(val_rmse)

        train_r2_scores.append(train_r2)
        val_r2_scores.append(val_r2)

        print(
            f"Fold {fold}: "
            f"Train RMSE={train_rmse:.4f} | "
            f"Val RMSE={val_rmse:.4f}"
        )

    train_rmse_mean = np.mean(train_scores)
    val_rmse_mean = np.mean(val_scores)

    train_r2_mean = np.mean(train_r2_scores)
    val_r2_mean = np.mean(val_r2_scores)

    rmse_gap = val_rmse_mean - train_rmse_mean
    r2_gap = train_r2_mean - val_r2_mean

    val_std = np.std(val_scores)

    print("\nRESULT")
    print(f"Train RMSE       : {train_rmse_mean:.4f}")
    print(f"Validation RMSE  : {val_rmse_mean:.4f}")
    print(f"RMSE Gap         : {rmse_gap:.4f}")
    print(f"Train R²         : {train_r2_mean:.4f}")
    print(f"Validation R²    : {val_r2_mean:.4f}")
    print(f"R² Gap           : {r2_gap:.4f}")
    print(f"Validation STD   : {val_std:.4f}")

    results.append({
        "Model": name,
        "Train_RMSE": train_rmse_mean,
        "Validation_RMSE": val_rmse_mean,
        "RMSE_Gap": rmse_gap,
        "Train_R2": train_r2_mean,
        "Validation_R2": val_r2_mean,
        "R2_Gap": r2_gap,
        "Validation_STD": val_std
    })


# ============================================================
# RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Validation_RMSE"
)

print("\n" + "=" * 65)
print("LOG-TARGET RESULTS")
print("=" * 65)

print(results_df.to_string(index=False))


# ============================================================
# SAVE
# ============================================================

output_path = (
    "outputs/log_target_catboost_results.csv"
)

results_df.to_csv(
    output_path,
    index=False
)

print("\nSaved:")
print(output_path)


best = results_df.iloc[0]

print("\n" + "=" * 65)
print("BEST LOG-TARGET MODEL")
print("=" * 65)

print(f"Model            : {best['Model']}")
print(f"Validation RMSE  : {best['Validation_RMSE']:.4f}")
print(f"Validation STD   : {best['Validation_STD']:.4f}")
print(f"Validation R²    : {best['Validation_R2']:.4f}")
print(f"RMSE Gap         : {best['RMSE_Gap']:.4f}")

print("\nLog-target experiment completed!")