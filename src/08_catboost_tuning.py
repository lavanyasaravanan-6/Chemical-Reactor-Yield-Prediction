# src/08_catboost_tuning.py

import os
import warnings
import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.model_selection import KFold, cross_val_score

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

TRAIN_PATH = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "train_engineered.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "model_tuning"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("CATBOOST HYPERPARAMETER TUNING")
print("=" * 60)

df = pd.read_csv(TRAIN_PATH)

TARGET = "overall_yield"

X = df.drop(columns=[TARGET])
y = df[TARGET]

print("\nDataset shape:", df.shape)
print("Features:", X.shape)
print("Target:", y.shape)


# ============================================================
# CROSS VALIDATION
# ============================================================

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# ============================================================
# PARAMETER CONFIGURATIONS
# ============================================================

configs = [

    {
        "name": "Depth4_LR005",
        "depth": 4,
        "learning_rate": 0.05,
        "iterations": 500,
        "l2_leaf_reg": 5,
        "random_strength": 1
    },

    {
        "name": "Depth4_LR01",
        "depth": 4,
        "learning_rate": 0.10,
        "iterations": 500,
        "l2_leaf_reg": 5,
        "random_strength": 1
    },

    {
        "name": "Depth5_LR005",
        "depth": 5,
        "learning_rate": 0.05,
        "iterations": 500,
        "l2_leaf_reg": 5,
        "random_strength": 1
    },

    {
        "name": "Depth5_LR01",
        "depth": 5,
        "learning_rate": 0.10,
        "iterations": 500,
        "l2_leaf_reg": 5,
        "random_strength": 1
    },

    {
        "name": "Depth5_LR015",
        "depth": 5,
        "learning_rate": 0.15,
        "iterations": 400,
        "l2_leaf_reg": 5,
        "random_strength": 1
    },

    {
        "name": "Depth6_LR005",
        "depth": 6,
        "learning_rate": 0.05,
        "iterations": 500,
        "l2_leaf_reg": 5,
        "random_strength": 1
    },

    {
        "name": "Depth6_LR01",
        "depth": 6,
        "learning_rate": 0.10,
        "iterations": 500,
        "l2_leaf_reg": 5,
        "random_strength": 1
    },

    {
        "name": "Depth6_StrongReg",
        "depth": 6,
        "learning_rate": 0.05,
        "iterations": 500,
        "l2_leaf_reg": 15,
        "random_strength": 1
    },

    {
        "name": "Depth5_StrongReg",
        "depth": 5,
        "learning_rate": 0.05,
        "iterations": 500,
        "l2_leaf_reg": 15,
        "random_strength": 1
    },

    {
        "name": "Depth5_RandomStrength",
        "depth": 5,
        "learning_rate": 0.05,
        "iterations": 500,
        "l2_leaf_reg": 5,
        "random_strength": 2
    },

    {
        "name": "Depth6_RandomStrength",
        "depth": 6,
        "learning_rate": 0.05,
        "iterations": 500,
        "l2_leaf_reg": 5,
        "random_strength": 2
    }
]


# ============================================================
# TRAINING
# ============================================================

results = []

for config in configs:

    print("\n" + "-" * 60)
    print(config["name"])
    print("-" * 60)

    model = CatBoostRegressor(
        depth=config["depth"],
        learning_rate=config["learning_rate"],
        iterations=config["iterations"],
        l2_leaf_reg=config["l2_leaf_reg"],
        random_strength=config["random_strength"],

        loss_function="RMSE",

        verbose=False,
        random_seed=42,

        # Prevent CatBoost working-directory issues
        train_dir=os.path.join(
            OUTPUT_DIR,
            "catboost_info"
        )
    )

    scores = cross_val_score(
        model,
        X,
        y,
        cv=kf,
        scoring="neg_root_mean_squared_error",
        n_jobs=1
    )

    rmse_scores = -scores

    mean_rmse = rmse_scores.mean()
    std_rmse = rmse_scores.std()

    print(f"RMSE : {mean_rmse:.4f}")
    print(f"STD  : {std_rmse:.4f}")

    results.append({
        "Model": config["name"],
        "Depth": config["depth"],
        "Learning_Rate": config["learning_rate"],
        "Iterations": config["iterations"],
        "L2_Leaf_Reg": config["l2_leaf_reg"],
        "Random_Strength": config["random_strength"],
        "Mean_RMSE": mean_rmse,
        "Std_RMSE": std_rmse
    })


# ============================================================
# RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Mean_RMSE",
    ascending=True
).reset_index(drop=True)


print("\n")
print("=" * 60)
print("TUNING RESULTS")
print("=" * 60)

print(
    results_df[
        [
            "Model",
            "Depth",
            "Learning_Rate",
            "Iterations",
            "L2_Leaf_Reg",
            "Mean_RMSE",
            "Std_RMSE"
        ]
    ].to_string(index=False)
)


# ============================================================
# SAVE
# ============================================================

output_path = os.path.join(
    OUTPUT_DIR,
    "catboost_tuning.csv"
)

results_df.to_csv(
    output_path,
    index=False
)

print("\nSaved:")
print(output_path)


# ============================================================
# BEST MODEL
# ============================================================

best = results_df.iloc[0]

print("\n")
print("=" * 60)
print("BEST CONFIGURATION")
print("=" * 60)

print("Model          :", best["Model"])
print("Depth          :", best["Depth"])
print("Learning Rate  :", best["Learning_Rate"])
print("Iterations     :", best["Iterations"])
print("L2 Leaf Reg    :", best["L2_Leaf_Reg"])
print("Random Strength:", best["Random_Strength"])
print("Mean RMSE      :", round(best["Mean_RMSE"], 4))
print("Std RMSE       :", round(best["Std_RMSE"], 4))

print("\n" + "=" * 60)
print("TUNING COMPLETED")
print("=" * 60)