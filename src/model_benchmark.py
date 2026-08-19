import os
import numpy as np
import pandas as pd

from sklearn.model_selection import KFold, RepeatedKFold
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import (
    ExtraTreesRegressor,
    RandomForestRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor
)
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from catboost import CatBoostRegressor


# ============================================================
# PATH
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

TRAIN_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "train_dataset.csv"
)


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_features(df):

    df = df.copy()

    eps = 1e-8

    # --------------------------------------------------------
    # Original features
    # --------------------------------------------------------

    # --------------------------------------------------------
    # Ratios
    # --------------------------------------------------------

    df["flow_concentration_ratio"] = (
        df["flow_rate_L_min"] /
        (df["concentration_mol_L"] + eps)
    )

    df["length_flow_ratio"] = (
        df["length_m"] /
        (df["flow_rate_L_min"] + eps)
    )

    df["concentration_flow_ratio"] = (
        df["concentration_mol_L"] /
        (df["flow_rate_L_min"] + eps)
    )

    # --------------------------------------------------------
    # Temperature
    # --------------------------------------------------------

    df["temperature_difference_K"] = (
        df["inlet_temperature_K"] -
        df["jacket_temperature_K"]
    )

    df["absolute_temperature_difference_K"] = np.abs(
        df["inlet_temperature_K"] -
        df["jacket_temperature_K"]
    )

    # --------------------------------------------------------
    # Interactions
    # --------------------------------------------------------

    df["flow_concentration_interaction"] = (
        df["flow_rate_L_min"] *
        df["concentration_mol_L"]
    )

    df["temperature_concentration_interaction"] = (
        df["inlet_temperature_K"] *
        df["concentration_mol_L"]
    )

    df["temperature_flow_interaction"] = (
        df["inlet_temperature_K"] *
        df["flow_rate_L_min"]
    )

    df["length_flow_interaction"] = (
        df["length_m"] *
        df["flow_rate_L_min"]
    )

    df["length_concentration_interaction"] = (
        df["length_m"] *
        df["concentration_mol_L"]
    )

    df["temperature_length_interaction"] = (
        df["inlet_temperature_K"] *
        df["length_m"]
    )

    # --------------------------------------------------------
    # Additional temperature features
    # --------------------------------------------------------

    df["temperature_ratio"] = (
        df["inlet_temperature_K"] /
        (df["jacket_temperature_K"] + eps)
    )

    df["temperature_sum"] = (
        df["inlet_temperature_K"] +
        df["jacket_temperature_K"]
    )

    return df


# ============================================================
# RMSE
# ============================================================

def rmse(y_true, y_pred):

    return np.sqrt(
        mean_squared_error(y_true, y_pred)
    )


# ============================================================
# MODELS
# ============================================================

def get_models():

    models = {}

    # --------------------------------------------------------
    # CatBoost
    # --------------------------------------------------------

    models["CatBoost"] = CatBoostRegressor(
        iterations=400,
        depth=5,
        learning_rate=0.03,
        loss_function="RMSE",
        l2_leaf_reg=10,
        random_strength=1.0,
        bagging_temperature=1.0,
        verbose=False,
        random_seed=42
    )

    # --------------------------------------------------------
    # Extra Trees
    # --------------------------------------------------------

    models["ExtraTrees"] = ExtraTreesRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=1.0,
        random_state=42,
        n_jobs=-1
    )

    # --------------------------------------------------------
    # Random Forest
    # --------------------------------------------------------

    models["RandomForest"] = RandomForestRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=1.0,
        random_state=42,
        n_jobs=-1
    )

    # --------------------------------------------------------
    # Gradient Boosting
    # --------------------------------------------------------

    models["GradientBoosting"] = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=2,
        min_samples_split=4,
        min_samples_leaf=2,
        loss="huber",
        random_state=42
    )

    # --------------------------------------------------------
    # HistGradientBoosting
    # --------------------------------------------------------

    models["HistGradientBoosting"] = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.04,
        max_leaf_nodes=10,
        min_samples_leaf=8,
        l2_regularization=2.0,
        random_state=42
    )

    # --------------------------------------------------------
    # Ridge
    # --------------------------------------------------------

    models["Ridge"] = make_pipeline(
        StandardScaler(),
        Ridge(alpha=10.0)
    )

    # --------------------------------------------------------
    # ElasticNet
    # --------------------------------------------------------

    models["ElasticNet"] = make_pipeline(
        StandardScaler(),
        ElasticNet(
            alpha=0.01,
            l1_ratio=0.2,
            max_iter=10000,
            random_state=42
        )
    )

    return models


# ============================================================
# MAIN BENCHMARK
# ============================================================

def main():

    print("=" * 75)
    print("CHEMICAL REACTOR MODEL BENCHMARK")
    print("=" * 75)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print("\n[1/5] Loading training data...")

    df = pd.read_csv(TRAIN_PATH)

    print("Dataset shape:", df.shape)

    target = "overall_yield"

    X_raw = df.drop(columns=[target])
    y = df[target]

    # --------------------------------------------------------
    # Feature engineering
    # --------------------------------------------------------

    print("\n[2/5] Creating engineered features...")

    X = create_features(X_raw)

    print("Feature count:", X.shape[1])

    # --------------------------------------------------------
    # CV
    # --------------------------------------------------------

    print("\n[3/5] Preparing cross-validation...")

    # Repeated KFold is useful because only 150 samples exist.
    cv = RepeatedKFold(
        n_splits=5,
        n_repeats=5,
        random_state=42
    )

    print("5-fold × 5 repeats")
    print("Total validation folds: 25")

    # --------------------------------------------------------
    # Models
    # --------------------------------------------------------

    models = get_models()

    results = []

    print("\n[4/5] Evaluating models...")
    print("=" * 75)

    for model_name, model in models.items():

        print(f"\nTesting: {model_name}")

        fold_scores = []

        for fold, (train_idx, val_idx) in enumerate(
            cv.split(X),
            start=1
        ):

            X_train = X.iloc[train_idx]
            X_val = X.iloc[val_idx]

            y_train = y.iloc[train_idx]
            y_val = y.iloc[val_idx]

            model.fit(
                X_train,
                y_train
            )

            pred = model.predict(X_val)

            score = rmse(
                y_val,
                pred
            )

            fold_scores.append(score)

        fold_scores = np.array(fold_scores)

        mean_score = fold_scores.mean()
        std_score = fold_scores.std()

        results.append({
            "Model": model_name,
            "CV_RMSE": mean_score,
            "CV_STD": std_score,
            "Best_Fold": fold_scores.min(),
            "Worst_Fold": fold_scores.max()
        })

        print(
            f"RMSE: {mean_score:.4f} "
            f"+/- {std_score:.4f}"
        )

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print("\n[5/5] FINAL MODEL COMPARISON")
    print("=" * 75)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "CV_RMSE"
    ).reset_index(drop=True)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\n" + "=" * 75)

    best = results_df.iloc[0]

    print("BEST MODEL")
    print("=" * 75)

    print("Model     :", best["Model"])
    print("CV RMSE   :", round(best["CV_RMSE"], 4))
    print("CV STD    :", round(best["CV_STD"], 4))
    print("Best Fold :", round(best["Best_Fold"], 4))
    print("Worst Fold:", round(best["Worst_Fold"], 4))

    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    output_dir = os.path.join(
        BASE_DIR,
        "outputs",
        "model_benchmark"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    output_path = os.path.join(
        output_dir,
        "benchmark_results.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\nBenchmark saved to:")
    print(output_path)

    print("\n" + "=" * 75)
    print("BENCHMARK COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()