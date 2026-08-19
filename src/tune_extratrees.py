import os
import numpy as np
import pandas as pd

from sklearn.model_selection import RepeatedKFold
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error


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

    df["temperature_difference_K"] = (
        df["inlet_temperature_K"] -
        df["jacket_temperature_K"]
    )

    df["absolute_temperature_difference_K"] = np.abs(
        df["inlet_temperature_K"] -
        df["jacket_temperature_K"]
    )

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
        mean_squared_error(
            y_true,
            y_pred
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("EXTRATREES HYPERPARAMETER TUNING")
    print("=" * 75)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    df = pd.read_csv(TRAIN_PATH)

    X = create_features(
        df.drop(columns=["overall_yield"])
    )

    y = df["overall_yield"]

    print("\nDataset:", X.shape)
    print("Target:", y.shape)

    # --------------------------------------------------------
    # CV
    # --------------------------------------------------------

    cv = RepeatedKFold(
        n_splits=5,
        n_repeats=5,
        random_state=42
    )

    # --------------------------------------------------------
    # Parameter combinations
    # --------------------------------------------------------

    configurations = [

        # Baseline
        {
            "n_estimators": 500,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": 1.0
        },

        # Depth control
        {
            "n_estimators": 700,
            "max_depth": 5,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": 1.0
        },

        {
            "n_estimators": 700,
            "max_depth": 8,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": 1.0
        },

        {
            "n_estimators": 700,
            "max_depth": 12,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": 1.0
        },

        {
            "n_estimators": 700,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 2,
            "max_features": 1.0
        },

        {
            "n_estimators": 700,
            "max_depth": None,
            "min_samples_split": 3,
            "min_samples_leaf": 1,
            "max_features": 1.0
        },

        {
            "n_estimators": 700,
            "max_depth": None,
            "min_samples_split": 4,
            "min_samples_leaf": 1,
            "max_features": 1.0
        },

        {
            "n_estimators": 700,
            "max_depth": None,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "max_features": 1.0
        },

        # Feature subsampling
        {
            "n_estimators": 700,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": 0.8
        },

        {
            "n_estimators": 700,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "max_features": 0.7
        },

        {
            "n_estimators": 700,
            "max_depth": 8,
            "min_samples_split": 3,
            "min_samples_leaf": 1,
            "max_features": 0.8
        },

        {
            "n_estimators": 700,
            "max_depth": 12,
            "min_samples_split": 3,
            "min_samples_leaf": 1,
            "max_features": 0.8
        },

        # More regularization
        {
            "n_estimators": 1000,
            "max_depth": 10,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
            "max_features": 0.8
        },

        {
            "n_estimators": 1000,
            "max_depth": 15,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
            "max_features": 1.0
        },

        {
            "n_estimators": 1000,
            "max_depth": None,
            "min_samples_split": 3,
            "min_samples_leaf": 2,
            "max_features": 0.8
        }
    ]

    results = []

    print("\nTesting", len(configurations), "configurations")
    print("Each configuration: 25 CV folds")
    print("=" * 75)

    # --------------------------------------------------------
    # Tuning
    # --------------------------------------------------------

    for i, params in enumerate(
        configurations,
        start=1
    ):

        print(
            f"\n[{i}/{len(configurations)}] Testing:"
        )

        print(params)

        scores = []

        for train_idx, val_idx in cv.split(X):

            X_train = X.iloc[train_idx]
            X_val = X.iloc[val_idx]

            y_train = y.iloc[train_idx]
            y_val = y.iloc[val_idx]

            model = ExtraTreesRegressor(
                random_state=42,
                n_jobs=-1,
                **params
            )

            model.fit(
                X_train,
                y_train
            )

            pred = model.predict(X_val)

            score = rmse(
                y_val,
                pred
            )

            scores.append(score)

        scores = np.array(scores)

        mean_rmse = scores.mean()
        std_rmse = scores.std()

        results.append({
            **params,
            "CV_RMSE": mean_rmse,
            "CV_STD": std_rmse,
            "BEST_FOLD": scores.min(),
            "WORST_FOLD": scores.max()
        })

        print(
            f"CV RMSE = {mean_rmse:.4f} "
            f"+/- {std_rmse:.4f}"
        )

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "CV_RMSE"
    ).reset_index(drop=True)

    print("\n")
    print("=" * 75)
    print("FINAL EXTRATREES TUNING RESULTS")
    print("=" * 75)

    print(
        results_df[
            [
                "n_estimators",
                "max_depth",
                "min_samples_split",
                "min_samples_leaf",
                "max_features",
                "CV_RMSE",
                "CV_STD"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # --------------------------------------------------------
    # Best
    # --------------------------------------------------------

    best = results_df.iloc[0]

    print("\n")
    print("=" * 75)
    print("BEST EXTRATREES CONFIGURATION")
    print("=" * 75)

    print(
        "n_estimators      :",
        int(best["n_estimators"])
    )

    print(
        "max_depth         :",
        best["max_depth"]
    )

    print(
        "min_samples_split :",
        int(best["min_samples_split"])
    )

    print(
        "min_samples_leaf  :",
        int(best["min_samples_leaf"])
    )

    print(
        "max_features      :",
        best["max_features"]
    )

    print(
        "CV RMSE           :",
        round(best["CV_RMSE"], 4)
    )

    print(
        "CV STD            :",
        round(best["CV_STD"], 4)
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    output_dir = os.path.join(
        BASE_DIR,
        "outputs",
        "extratrees_tuning"
    )

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    output_path = os.path.join(
        output_dir,
        "extratrees_tuning_results.csv"
    )

    results_df.to_csv(
        output_path,
        index=False
    )

    print("\nResults saved to:")
    print(output_path)

    print("\n")
    print("=" * 75)
    print("TUNING COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()