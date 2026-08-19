# ================================================================
# 12_balanced_catboost.py
# Balanced CatBoost Hyperparameter Experiment
# ================================================================

import os
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score


# ================================================================
# PATHS
# ================================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "train_dataset.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "balanced_catboost"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================================================================
# LOAD DATA
# ================================================================

df = pd.read_csv(DATA_PATH)

print("=" * 70)
print("BALANCED CATBOOST EXPERIMENT")
print("=" * 70)

print(f"\nDataset shape : {df.shape}")


# ================================================================
# TARGET
# ================================================================

TARGET = "overall_yield"

if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' not found.\n"
        f"Available columns: {list(df.columns)}"
    )

X = df.drop(columns=[TARGET])
y = df[TARGET]

print(f"Features      : {X.shape}")
print(f"Target        : {y.shape}")


# ================================================================
# HANDLE NON-NUMERIC COLUMNS
# ================================================================

# CatBoost can handle categorical variables directly.
# Detect categorical columns automatically.

categorical_features = []

for i, col in enumerate(X.columns):
    if X[col].dtype == "object":
        categorical_features.append(i)

print(f"Categorical features: {len(categorical_features)}")


# ================================================================
# CROSS VALIDATION
# ================================================================

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ================================================================
# BALANCED MODEL CONFIGURATIONS
# ================================================================

models = {

    "Balanced_1": {
        "depth": 3,
        "iterations": 300,
        "learning_rate": 0.05,
        "l2_leaf_reg": 10,
        "bagging_temperature": 1,
        "random_strength": 1
    },

    "Balanced_2": {
        "depth": 3,
        "iterations": 500,
        "learning_rate": 0.03,
        "l2_leaf_reg": 10,
        "bagging_temperature": 1,
        "random_strength": 1
    },

    "Balanced_3": {
        "depth": 4,
        "iterations": 300,
        "learning_rate": 0.04,
        "l2_leaf_reg": 15,
        "bagging_temperature": 1,
        "random_strength": 1
    },

    "Balanced_4": {
        "depth": 4,
        "iterations": 500,
        "learning_rate": 0.03,
        "l2_leaf_reg": 15,
        "bagging_temperature": 2,
        "random_strength": 1
    },

    "Balanced_5": {
        "depth": 4,
        "iterations": 400,
        "learning_rate": 0.04,
        "l2_leaf_reg": 20,
        "bagging_temperature": 2,
        "random_strength": 1
    },

    "Balanced_6": {
        "depth": 5,
        "iterations": 300,
        "learning_rate": 0.03,
        "l2_leaf_reg": 20,
        "bagging_temperature": 2,
        "random_strength": 1
    },

    "Balanced_7": {
        "depth": 5,
        "iterations": 400,
        "learning_rate": 0.025,
        "l2_leaf_reg": 25,
        "bagging_temperature": 2,
        "random_strength": 1
    },

    "Balanced_8": {
        "depth": 4,
        "iterations": 600,
        "learning_rate": 0.02,
        "l2_leaf_reg": 20,
        "bagging_temperature": 3,
        "random_strength": 1
    }
}


# ================================================================
# EXPERIMENT
# ================================================================

results = []


for model_name, params in models.items():

    print("\n" + "-" * 65)
    print(model_name)
    print("-" * 65)

    print(
        f"Depth={params['depth']} | "
        f"Iterations={params['iterations']} | "
        f"LR={params['learning_rate']} | "
        f"L2={params['l2_leaf_reg']} | "
        f"Bagging={params['bagging_temperature']}"
    )

    train_rmse_scores = []
    val_rmse_scores = []

    train_r2_scores = []
    val_r2_scores = []

    for fold, (train_idx, val_idx) in enumerate(
        kf.split(X), start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        model = CatBoostRegressor(
            loss_function="RMSE",
            eval_metric="RMSE",

            depth=params["depth"],
            iterations=params["iterations"],
            learning_rate=params["learning_rate"],
            l2_leaf_reg=params["l2_leaf_reg"],

            bagging_temperature=params["bagging_temperature"],
            random_strength=params["random_strength"],

            random_seed=42,
            verbose=False,
            allow_writing_files=False
        )

        model.fit(
            X_train,
            y_train,
            cat_features=categorical_features
        )

        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)

        train_rmse = np.sqrt(
            mean_squared_error(y_train, train_pred)
        )

        val_rmse = np.sqrt(
            mean_squared_error(y_val, val_pred)
        )

        train_r2 = r2_score(
            y_train,
            train_pred
        )

        val_r2 = r2_score(
            y_val,
            val_pred
        )

        train_rmse_scores.append(train_rmse)
        val_rmse_scores.append(val_rmse)

        train_r2_scores.append(train_r2)
        val_r2_scores.append(val_r2)

        print(
            f"Fold {fold}: "
            f"Train RMSE={train_rmse:.4f} | "
            f"Val RMSE={val_rmse:.4f}"
        )

    # ============================================================
    # AVERAGES
    # ============================================================

    train_rmse_mean = np.mean(train_rmse_scores)
    val_rmse_mean = np.mean(val_rmse_scores)

    train_r2_mean = np.mean(train_r2_scores)
    val_r2_mean = np.mean(val_r2_scores)

    rmse_gap = train_rmse_mean - 0 + (
        val_rmse_mean - train_rmse_mean
    )

    rmse_gap = val_rmse_mean - train_rmse_mean

    r2_gap = train_r2_mean - val_r2_mean

    validation_std = np.std(val_rmse_scores)

    print("\nRESULT")
    print(f"Train RMSE       : {train_rmse_mean:.4f}")
    print(f"Validation RMSE  : {val_rmse_mean:.4f}")
    print(f"RMSE Gap         : {rmse_gap:.4f}")
    print(f"Train R²         : {train_r2_mean:.4f}")
    print(f"Validation R²    : {val_r2_mean:.4f}")
    print(f"R² Gap           : {r2_gap:.4f}")
    print(f"Validation STD   : {validation_std:.4f}")

    results.append({
        "Model": model_name,
        "Depth": params["depth"],
        "Iterations": params["iterations"],
        "Learning_Rate": params["learning_rate"],
        "L2_Leaf_Reg": params["l2_leaf_reg"],
        "Bagging_Temperature": params["bagging_temperature"],
        "Random_Strength": params["random_strength"],
        "Train_RMSE": train_rmse_mean,
        "Validation_RMSE": val_rmse_mean,
        "RMSE_Gap": rmse_gap,
        "Train_R2": train_r2_mean,
        "Validation_R2": val_r2_mean,
        "R2_Gap": r2_gap,
        "Validation_STD": validation_std
    })


# ================================================================
# RESULTS TABLE
# ================================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Validation_RMSE"
)


print("\n" + "=" * 70)
print("BALANCED CATBOOST RESULTS")
print("=" * 70)

print(
    results_df[
        [
            "Model",
            "Depth",
            "Iterations",
            "Learning_Rate",
            "L2_Leaf_Reg",
            "Train_RMSE",
            "Validation_RMSE",
            "RMSE_Gap",
            "Train_R2",
            "Validation_R2",
            "R2_Gap",
            "Validation_STD"
        ]
    ].to_string(index=False)
)


# ================================================================
# SAVE RESULTS
# ================================================================

output_file = os.path.join(
    OUTPUT_DIR,
    "balanced_catboost_results.csv"
)

results_df.to_csv(
    output_file,
    index=False
)

print("\nSaved:")
print(output_file)


# ================================================================
# BEST BY VALIDATION RMSE
# ================================================================

best_rmse = results_df.iloc[0]

print("\n" + "=" * 70)
print("BEST MODEL BY VALIDATION RMSE")
print("=" * 70)

print(f"Model            : {best_rmse['Model']}")
print(f"Validation RMSE  : {best_rmse['Validation_RMSE']:.4f}")
print(f"Validation R²    : {best_rmse['Validation_R2']:.4f}")
print(f"RMSE Gap         : {best_rmse['RMSE_Gap']:.4f}")
print(f"Validation STD   : {best_rmse['Validation_STD']:.4f}")


# ================================================================
# BEST BALANCED MODEL
# ================================================================

# A model is considered reasonably balanced when:
# RMSE gap is lower than the original depth-5 model
# and validation performance remains competitive.

balanced_candidates = results_df[
    results_df["RMSE_Gap"] < 10
]

if len(balanced_candidates) > 0:

    balanced_candidates = balanced_candidates.sort_values(
        by="Validation_RMSE"
    )

    best_balanced = balanced_candidates.iloc[0]

    print("\n" + "=" * 70)
    print("BEST BALANCED MODEL")
    print("=" * 70)

    print(f"Model            : {best_balanced['Model']}")
    print(f"Validation RMSE  : {best_balanced['Validation_RMSE']:.4f}")
    print(f"Validation R²    : {best_balanced['Validation_R2']:.4f}")
    print(f"RMSE Gap         : {best_balanced['RMSE_Gap']:.4f}")
    print(f"Validation STD   : {best_balanced['Validation_STD']:.4f}")

else:

    print("\nNo model achieved RMSE gap < 10.")

print("\nBalanced CatBoost experiment completed!")