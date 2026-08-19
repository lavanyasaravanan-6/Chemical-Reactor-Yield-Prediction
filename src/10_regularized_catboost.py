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

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "regularized_catboost"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv(DATA_PATH)

TARGET = "overall_yield"

X = df.drop(columns=[TARGET])
y = df[TARGET]

print("=" * 65)
print("REGULARIZED CATBOOST EXPERIMENT")
print("=" * 65)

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


# ============================================================
# MODELS TO TEST
# ============================================================

models = {

    "Depth4_L2_10": {
        "depth": 4,
        "iterations": 300,
        "learning_rate": 0.05,
        "l2_leaf_reg": 10,
        "random_strength": 1.0,
        "bagging_temperature": 1.0
    },

    "Depth4_L2_10_Slow": {
        "depth": 4,
        "iterations": 500,
        "learning_rate": 0.03,
        "l2_leaf_reg": 10,
        "random_strength": 1.0,
        "bagging_temperature": 1.0
    },

    "Depth4_L2_20": {
        "depth": 4,
        "iterations": 500,
        "learning_rate": 0.03,
        "l2_leaf_reg": 20,
        "random_strength": 1.0,
        "bagging_temperature": 1.0
    },

    "Depth5_L2_20": {
        "depth": 5,
        "iterations": 300,
        "learning_rate": 0.03,
        "l2_leaf_reg": 20,
        "random_strength": 1.0,
        "bagging_temperature": 1.0
    }
}


# ============================================================
# RESULTS
# ============================================================

all_results = []


# ============================================================
# TRAIN EACH MODEL
# ============================================================

for model_name, params in models.items():

    print("\n")
    print("-" * 65)
    print(model_name)
    print("-" * 65)

    train_rmse_scores = []
    val_rmse_scores = []

    train_r2_scores = []
    val_r2_scores = []

    for fold, (train_idx, val_idx) in enumerate(
        kf.split(X),
        start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        model = CatBoostRegressor(
            depth=params["depth"],
            iterations=params["iterations"],
            learning_rate=params["learning_rate"],
            l2_leaf_reg=params["l2_leaf_reg"],
            random_strength=params["random_strength"],
            bagging_temperature=params["bagging_temperature"],
            loss_function="RMSE",
            eval_metric="RMSE",
            random_seed=42,
            verbose=False,
            allow_writing_files=False
        )

        model.fit(
            X_train,
            y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50,
            verbose=False
        )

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
        val_rmse_scores.append(val_rmse)

        train_r2_scores.append(train_r2)
        val_r2_scores.append(val_r2)

        print(
            f"Fold {fold}: "
            f"Train RMSE={train_rmse:.4f} | "
            f"Val RMSE={val_rmse:.4f}"
        )

    # ========================================================
    # AVERAGES
    # ========================================================

    train_rmse_mean = np.mean(train_rmse_scores)
    val_rmse_mean = np.mean(val_rmse_scores)

    train_r2_mean = np.mean(train_r2_scores)
    val_r2_mean = np.mean(val_r2_scores)

    rmse_gap = val_rmse_mean - train_rmse_mean
    r2_gap = train_r2_mean - val_r2_mean

    val_std = np.std(val_rmse_scores)

    print("\nRESULT")
    print(f"Train RMSE      : {train_rmse_mean:.4f}")
    print(f"Validation RMSE : {val_rmse_mean:.4f}")
    print(f"RMSE Gap        : {rmse_gap:.4f}")
    print(f"Train R²        : {train_r2_mean:.4f}")
    print(f"Validation R²   : {val_r2_mean:.4f}")
    print(f"R² Gap          : {r2_gap:.4f}")
    print(f"Validation STD  : {val_std:.4f}")

    all_results.append({

        "Model": model_name,

        "Depth": params["depth"],

        "Iterations": params["iterations"],

        "Learning_Rate": params["learning_rate"],

        "L2_Leaf_Reg": params["l2_leaf_reg"],

        "Train_RMSE": train_rmse_mean,

        "Validation_RMSE": val_rmse_mean,

        "RMSE_Gap": rmse_gap,

        "Train_R2": train_r2_mean,

        "Validation_R2": val_r2_mean,

        "R2_Gap": r2_gap,

        "Validation_STD": val_std
    })


# ============================================================
# RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(all_results)

results_df = results_df.sort_values(
    by="Validation_RMSE"
)


print("\n")
print("=" * 65)
print("REGULARIZATION RESULTS")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "regularized_catboost_results.csv"
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSaved:")
print(OUTPUT_PATH)


# ============================================================
# BEST MODEL
# ============================================================

best = results_df.iloc[0]

print("\n")
print("=" * 65)
print("BEST REGULARIZED MODEL")
print("=" * 65)

print(f"Model            : {best['Model']}")
print(f"Validation RMSE  : {best['Validation_RMSE']:.4f}")
print(f"Validation STD   : {best['Validation_STD']:.4f}")
print(f"Validation R²    : {best['Validation_R2']:.4f}")
print(f"Train RMSE       : {best['Train_RMSE']:.4f}")
print(f"RMSE Gap         : {best['RMSE_Gap']:.4f}")

print("\nRegularized CatBoost experiment completed!")