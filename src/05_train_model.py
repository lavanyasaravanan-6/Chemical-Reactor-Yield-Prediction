import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import ElasticNet
from sklearn.svm import SVR
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel
from catboost import CatBoostRegressor


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "train_dataset.csv"
ENGINEERED_PATH = BASE_DIR / "data" / "processed" / "train_engineered.csv"

RANDOM_STATE = 42


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

raw_df = pd.read_csv(TRAIN_PATH)
eng_df = pd.read_csv(ENGINEERED_PATH)

TARGET = "overall_yield"

print("\nRaw data shape       :", raw_df.shape)
print("Engineered data shape:", eng_df.shape)


# ============================================================
# FEATURE DEFINITIONS
# ============================================================

RAW_FEATURES = [
    "flow_rate_L_min",
    "concentration_mol_L",
    "inlet_temperature_K",
    "length_m",
    "jacket_temperature_K"
]

ENGINEERED_FEATURES = [
    "flow_rate_L_min",
    "concentration_mol_L",
    "inlet_temperature_K",
    "length_m",
    "jacket_temperature_K",
    "delta_T",
    "length_flow_ratio",
    "temp_interaction",
    "residence_temp",
    "residence_jacket",
    "inv_inlet_temp",
    "inv_jacket_temp"
]


X_raw = raw_df[RAW_FEATURES]
y = raw_df[TARGET]

X_eng = eng_df[ENGINEERED_FEATURES]


# ============================================================
# CROSS VALIDATION
# ============================================================

cv = KFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)


# ============================================================
# MODELS
# ============================================================

models = {

    # --------------------------------------------------------
    # 1. ElasticNet
    # --------------------------------------------------------
    "ElasticNet": Pipeline([
        ("scaler", StandardScaler()),
        ("model", ElasticNet(
            alpha=0.1,
            l1_ratio=0.5,
            max_iter=10000,
            random_state=RANDOM_STATE
        ))
    ]),

    # --------------------------------------------------------
    # 2. SVR - RBF
    # --------------------------------------------------------
    "SVR": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVR(
            kernel="rbf",
            C=10,
            gamma="scale",
            epsilon=0.1
        ))
    ]),

    # --------------------------------------------------------
    # 3. Gaussian Process Regression - Matérn
    # --------------------------------------------------------

    "GPR": Pipeline([
        ("scaler", StandardScaler()),

        ("model", GaussianProcessRegressor(
            kernel=(
                ConstantKernel(
                    1.0,
                    (1e-2, 1e2)
                )
                *
                Matern(
                    length_scale=1.0,
                    length_scale_bounds=(1e-2, 1e2),
                    nu=2.5
                )
                +
                WhiteKernel(
                    noise_level=1.0,
                    noise_level_bounds=(1e-5, 1e1)
                )
            ),
            normalize_y=True,
            n_restarts_optimizer=3,
            random_state=RANDOM_STATE
        ))
    ]),

    # --------------------------------------------------------
    # 4. CatBoost
    # --------------------------------------------------------

    "CatBoost": CatBoostRegressor(
    iterations=300,
    depth=3,
    learning_rate=0.03,
    loss_function="RMSE",
    l2_leaf_reg=10,
    random_seed=RANDOM_STATE,
    verbose=False,
    allow_writing_files=False
)
}


# ============================================================
# FUNCTION TO EVALUATE MODEL
# ============================================================

def evaluate_model(model, X, y):

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )

    rmse_scores = -scores

    return (
        rmse_scores.mean(),
        rmse_scores.std(),
        rmse_scores
    )


# ============================================================
# RUN COMPARISON
# ============================================================

results = []


for model_name, model in models.items():

    print("\n" + "-" * 60)
    print(model_name)
    print("-" * 60)

    # --------------------------------------------------------
    # RAW FEATURES
    # --------------------------------------------------------

    print("Testing RAW features...")

    mean_rmse_raw, std_rmse_raw, scores_raw = evaluate_model(
        model,
        X_raw,
        y
    )

    print(
        f"Raw RMSE: {mean_rmse_raw:.4f} "
        f"+/- {std_rmse_raw:.4f}"
    )

    results.append({
        "Model": model_name,
        "Features": "Raw",
        "Mean_RMSE": mean_rmse_raw,
        "Std_RMSE": std_rmse_raw
    })


    # --------------------------------------------------------
    # ENGINEERED FEATURES
    # --------------------------------------------------------

    print("Testing ENGINEERED features...")

    mean_rmse_eng, std_rmse_eng, scores_eng = evaluate_model(
        model,
        X_eng,
        y
    )

    print(
        f"Engineered RMSE: {mean_rmse_eng:.4f} "
        f"+/- {std_rmse_eng:.4f}"
    )

    results.append({
        "Model": model_name,
        "Features": "Engineered",
        "Mean_RMSE": mean_rmse_eng,
        "Std_RMSE": std_rmse_eng
    })


# ============================================================
# RESULTS TABLE
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Mean_RMSE",
    ascending=True
)


print("\n")
print("=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)


# ============================================================
# SAVE RESULTS
# ============================================================

OUTPUT_DIR = BASE_DIR / "outputs" / "model_comparison"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_PATH = OUTPUT_DIR / "model_comparison.csv"

results_df.to_csv(
    RESULT_PATH,
    index=False
)


# ============================================================
# BEST MODEL
# ============================================================

best_row = results_df.iloc[0]

print("\n" + "=" * 60)
print("BEST CONFIGURATION")
print("=" * 60)

print("Model   :", best_row["Model"])
print("Features:", best_row["Features"])
print("RMSE    :", round(best_row["Mean_RMSE"], 4))
print("Std     :", round(best_row["Std_RMSE"], 4))

print("\nResults saved to:")
print(RESULT_PATH)

print("\nTraining comparison completed successfully!")