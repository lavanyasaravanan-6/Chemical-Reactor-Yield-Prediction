"""
15_final_model_selection.py

FINAL MODEL SELECTION
---------------------

Automatically:
1. Loads the training dataset
2. Creates candidate feature sets
3. Creates candidate CatBoost models
4. Evaluates every feature-set/model combination using 5-fold CV
5. Calculates:
       - Train RMSE
       - Validation RMSE
       - RMSE Gap
       - Train R²
       - Validation R²
       - R² Gap
       - Validation STD
6. Ranks models using a multi-criteria selection strategy
7. Selects the final feature set + model
8. Retrains the selected model on the FULL dataset
9. Saves:
       final_catboost_model.cbm
       final_features.json
       final_model_config.json
       final_model_comparison.csv
       final_training_dataset.csv
       final_selection_report.txt
"""

import os
import json
import warnings

import numpy as np
import pandas as pd

from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRAIN_PATH = os.path.join(
    PROJECT_ROOT,
    "data",
    "raw",
    "train_dataset.csv"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "final_model_selection"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# SETTINGS
# ============================================================

TARGET = "overall_yield"

RANDOM_STATE = 42
N_SPLITS = 5


# ============================================================
# ORIGINAL FEATURES
# ============================================================

ORIGINAL_FEATURES = [
    "flow_rate_L_min",
    "concentration_mol_L",
    "inlet_temperature_K",
    "length_m",
    "jacket_temperature_K"
]


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_engineered_features(df):
    """
    Create all engineered features used in previous experiments.
    """

    data = df.copy()

    # --------------------------------------------------------
    # Ratio features
    # --------------------------------------------------------

    data["flow_concentration_ratio"] = (
        data["flow_rate_L_min"] /
        (data["concentration_mol_L"] + 1e-8)
    )

    data["length_flow_ratio"] = (
        data["length_m"] /
        (data["flow_rate_L_min"] + 1e-8)
    )

    data["concentration_flow_ratio"] = (
        data["concentration_mol_L"] /
        (data["flow_rate_L_min"] + 1e-8)
    )

    # --------------------------------------------------------
    # Temperature features
    # --------------------------------------------------------

    data["temperature_difference_K"] = (
        data["inlet_temperature_K"] -
        data["jacket_temperature_K"]
    )

    data["absolute_temperature_difference_K"] = np.abs(
        data["inlet_temperature_K"] -
        data["jacket_temperature_K"]
    )

    # --------------------------------------------------------
    # Process interactions
    # --------------------------------------------------------

    data["flow_concentration_interaction"] = (
        data["flow_rate_L_min"] *
        data["concentration_mol_L"]
    )

    data["temperature_concentration_interaction"] = (
        data["inlet_temperature_K"] *
        data["concentration_mol_L"]
    )

    data["temperature_flow_interaction"] = (
        data["inlet_temperature_K"] *
        data["flow_rate_L_min"]
    )

    data["length_flow_interaction"] = (
        data["length_m"] *
        data["flow_rate_L_min"]
    )

    data["length_concentration_interaction"] = (
        data["length_m"] *
        data["concentration_mol_L"]
    )

    data["temperature_length_interaction"] = (
        data["inlet_temperature_K"] *
        data["length_m"]
    )

    # --------------------------------------------------------
    # Additional temperature relationship
    # --------------------------------------------------------

    data["temperature_ratio"] = (
        data["inlet_temperature_K"] /
        (data["jacket_temperature_K"] + 1e-8)
    )

    data["temperature_sum"] = (
        data["inlet_temperature_K"] +
        data["jacket_temperature_K"]
    )

    return data


# ============================================================
# FEATURE SETS
# ============================================================

def build_feature_sets(df):
    """
    Return all feature sets tested by the experiments.
    """

    data = create_engineered_features(df)

    feature_sets = {}

    # --------------------------------------------------------
    # Original 5
    # --------------------------------------------------------

    feature_sets["Original_5"] = ORIGINAL_FEATURES.copy()

    # --------------------------------------------------------
    # Ratio group
    # --------------------------------------------------------

    feature_sets["Ratio_Group"] = ORIGINAL_FEATURES + [
        "flow_concentration_ratio",
        "length_flow_ratio",
        "concentration_flow_ratio"
    ]

    # --------------------------------------------------------
    # Concentration + Length
    # --------------------------------------------------------

    feature_sets["Concentration_Length"] = ORIGINAL_FEATURES + [
        "length_concentration_interaction"
    ]

    # --------------------------------------------------------
    # Flow + Length
    # --------------------------------------------------------

    feature_sets["Flow_Length"] = ORIGINAL_FEATURES + [
        "length_flow_interaction"
    ]

    # --------------------------------------------------------
    # Flow + Concentration
    # --------------------------------------------------------

    feature_sets["Flow_Concentration"] = ORIGINAL_FEATURES + [
        "flow_concentration_interaction"
    ]

    # --------------------------------------------------------
    # Temperature Difference
    # --------------------------------------------------------

    feature_sets["Temperature_Difference"] = ORIGINAL_FEATURES + [
        "temperature_difference_K"
    ]

    # --------------------------------------------------------
    # Absolute Temperature Difference
    # --------------------------------------------------------

    feature_sets["Absolute_Temperature_Difference"] = ORIGINAL_FEATURES + [
        "absolute_temperature_difference_K"
    ]

    # --------------------------------------------------------
    # Temperature Interactions
    # --------------------------------------------------------

    feature_sets["Temperature_Interactions"] = ORIGINAL_FEATURES + [
        "temperature_difference_K",
        "flow_concentration_interaction",
        "temperature_concentration_interaction"
    ]

    # --------------------------------------------------------
    # Process Interactions
    # --------------------------------------------------------

    feature_sets["Process_Interactions"] = ORIGINAL_FEATURES + [
        "flow_concentration_interaction",
        "length_flow_interaction",
        "length_concentration_interaction"
    ]

    # --------------------------------------------------------
    # Conservative Engineering
    # --------------------------------------------------------

    feature_sets["Conservative_Engineering"] = ORIGINAL_FEATURES + [
        "temperature_difference_K",
        "flow_concentration_interaction"
    ]

    # --------------------------------------------------------
    # Temperature + Process
    # --------------------------------------------------------

    feature_sets["Temperature_Difference_Plus_Process"] = (
        ORIGINAL_FEATURES
        + [
            "temperature_difference_K",
            "flow_concentration_interaction",
            "length_flow_interaction",
            "length_concentration_interaction"
        ]
    )

    # --------------------------------------------------------
    # Temperature Group
    # --------------------------------------------------------

    feature_sets["Temperature_Group"] = ORIGINAL_FEATURES + [
        "temperature_difference_K",
        "absolute_temperature_difference_K",
        "temperature_ratio"
    ]

    # --------------------------------------------------------
    # All engineered features
    # --------------------------------------------------------

    engineered_columns = [
        col
        for col in data.columns
        if col not in ORIGINAL_FEATURES + [TARGET]
    ]

    feature_sets["All_Engineered"] = (
        ORIGINAL_FEATURES + engineered_columns
    )

    return data, feature_sets


# ============================================================
# MODEL CONFIGURATIONS
# ============================================================

MODEL_CONFIGS = {

    "Depth4_L2_10": {
        "depth": 4,
        "iterations": 300,
        "learning_rate": 0.05,
        "l2_leaf_reg": 10,
        "bagging_temperature": 1,
        "random_strength": 1
    },

    "Depth4_L2_10_Slow": {
        "depth": 4,
        "iterations": 500,
        "learning_rate": 0.03,
        "l2_leaf_reg": 10,
        "bagging_temperature": 1,
        "random_strength": 1
    },

    "Depth4_L2_20": {
        "depth": 4,
        "iterations": 500,
        "learning_rate": 0.03,
        "l2_leaf_reg": 20,
        "bagging_temperature": 1,
        "random_strength": 1
    },

    "Depth5_L2_20": {
        "depth": 5,
        "iterations": 300,
        "learning_rate": 0.03,
        "l2_leaf_reg": 20,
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
        "bagging_temperature": 1,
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

    "Balanced_7": {
        "depth": 5,
        "iterations": 400,
        "learning_rate": 0.025,
        "l2_leaf_reg": 25,
        "bagging_temperature": 2,
        "random_strength": 1
    },

    "Conservative": {
        "depth": 3,
        "iterations": 400,
        "learning_rate": 0.03,
        "l2_leaf_reg": 20,
        "bagging_temperature": 2,
        "random_strength": 1
    }
}


# ============================================================
# MODEL CREATOR
# ============================================================

def create_model(params):
    """
    Create CatBoost model.
    """

    return CatBoostRegressor(
        depth=params["depth"],
        iterations=params["iterations"],
        learning_rate=params["learning_rate"],
        l2_leaf_reg=params["l2_leaf_reg"],
        bagging_temperature=params["bagging_temperature"],
        random_strength=params["random_strength"],
        loss_function="RMSE",
        random_seed=RANDOM_STATE,
        verbose=False,
        allow_writing_files=False
    )


# ============================================================
# CROSS VALIDATION
# ============================================================

def evaluate_model(X, y, model_params, feature_set_name, model_name):

    kfold = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    train_rmses = []
    val_rmses = []

    train_r2s = []
    val_r2s = []

    print("-" * 70)
    print(f"MODEL: {model_name}")

    print(
        f"Depth={model_params['depth']} | "
        f"Iterations={model_params['iterations']} | "
        f"LR={model_params['learning_rate']} | "
        f"L2={model_params['l2_leaf_reg']} | "
        f"Bagging={model_params['bagging_temperature']}"
    )

    for fold, (train_idx, val_idx) in enumerate(
        kfold.split(X),
        start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        model = create_model(model_params)

        model.fit(
            X_train,
            y_train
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

        train_rmses.append(train_rmse)
        val_rmses.append(val_rmse)

        train_r2s.append(train_r2)
        val_r2s.append(val_r2)

        print(
            f"Fold {fold}: "
            f"Train RMSE={train_rmse:.4f} | "
            f"Val RMSE={val_rmse:.4f}"
        )

    avg_train_rmse = np.mean(train_rmses)
    avg_val_rmse = np.mean(val_rmses)

    avg_train_r2 = np.mean(train_r2s)
    avg_val_r2 = np.mean(val_r2s)

    rmse_gap = avg_val_rmse - avg_train_rmse
    r2_gap = avg_train_r2 - avg_val_r2

    validation_std = np.std(
        val_rmses,
        ddof=1
    )

    result = {
        "Feature_Set": feature_set_name,
        "Model": model_name,
        "Features": X.shape[1],
        "Train_RMSE": avg_train_rmse,
        "Validation_RMSE": avg_val_rmse,
        "RMSE_Gap": rmse_gap,
        "Train_R2": avg_train_r2,
        "Validation_R2": avg_val_r2,
        "R2_Gap": r2_gap,
        "Validation_STD": validation_std
    }

    print()
    print("RESULT")
    print(f"Train RMSE       : {avg_train_rmse:.4f}")
    print(f"Validation RMSE  : {avg_val_rmse:.4f}")
    print(f"RMSE Gap         : {rmse_gap:.4f}")
    print(f"Train R²         : {avg_train_r2:.4f}")
    print(f"Validation R²    : {avg_val_r2:.4f}")
    print(f"R² Gap           : {r2_gap:.4f}")
    print(f"Validation STD   : {validation_std:.4f}")

    return result


# ============================================================
# MULTI-CRITERIA MODEL SELECTION
# ============================================================

def select_final_model(results_df):

    df = results_df.copy()

    # --------------------------------------------------------
    # Step 1:
    # Start with models close to the best validation RMSE.
    #
    # This prevents a model with a much worse RMSE from winning
    # only because its train/validation gap is smaller.
    # --------------------------------------------------------

    best_rmse = df["Validation_RMSE"].min()

    rmse_tolerance = max(
        0.50,
        best_rmse * 0.02
    )

    rmse_candidates = df[
        df["Validation_RMSE"] <=
        best_rmse + rmse_tolerance
    ].copy()

    # --------------------------------------------------------
    # If only one model is within tolerance, use it.
    # --------------------------------------------------------

    if len(rmse_candidates) == 0:

        rmse_candidates = df.nsmallest(
            5,
            "Validation_RMSE"
        ).copy()

    # --------------------------------------------------------
    # Normalize metrics.
    #
    # Lower is better:
    #   Validation RMSE
    #   RMSE Gap
    #
    # Higher is better:
    #   Validation R²
    # --------------------------------------------------------

    def minmax(series):

        minimum = series.min()
        maximum = series.max()

        if maximum == minimum:
            return pd.Series(
                np.ones(len(series)),
                index=series.index
            )

        return (
            (series - minimum) /
            (maximum - minimum)
        )

    rmse_score = 1 - minmax(
        rmse_candidates["Validation_RMSE"]
    )

    r2_score_normalized = minmax(
        rmse_candidates["Validation_R2"]
    )

    gap_score = 1 - minmax(
        rmse_candidates["RMSE_Gap"]
    )

    std_score = 1 - minmax(
        rmse_candidates["Validation_STD"]
    )

    # --------------------------------------------------------
    # Weighted score
    #
    # Validation RMSE gets highest importance.
    # Validation R² is second.
    # RMSE gap protects against overfitting.
    # Validation STD provides stability.
    # --------------------------------------------------------

    rmse_candidates["Selection_Score"] = (
        0.50 * rmse_score
        + 0.25 * r2_score_normalized
        + 0.15 * gap_score
        + 0.10 * std_score
    )

    # --------------------------------------------------------
    # Sort by selection score
    # --------------------------------------------------------

    rmse_candidates = rmse_candidates.sort_values(
        by=[
            "Selection_Score",
            "Validation_RMSE",
            "Validation_R2",
            "RMSE_Gap"
        ],
        ascending=[
            False,
            True,
            False,
            True
        ]
    )

    selected = rmse_candidates.iloc[0]

    # --------------------------------------------------------
    # Print candidate models
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("FINAL MODEL SELECTION CANDIDATES")
    print("=" * 70)

    display_columns = [
        "Feature_Set",
        "Model",
        "Features",
        "Validation_RMSE",
        "Validation_R2",
        "RMSE_Gap",
        "Validation_STD",
        "Selection_Score"
    ]

    print(
        rmse_candidates[
            display_columns
        ].to_string(index=False)
    )

    return selected, rmse_candidates


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FINAL MODEL SELECTION")
    print("=" * 70)

    # --------------------------------------------------------
    # Load dataset
    # --------------------------------------------------------

    print()
    print("Loading dataset...")

    if not os.path.exists(TRAIN_PATH):

        raise FileNotFoundError(
            f"Training dataset not found:\n{TRAIN_PATH}"
        )

    df = pd.read_csv(TRAIN_PATH)

    print()
    print(f"Dataset shape : {df.shape}")
    print()
    print("Columns:")
    print(list(df.columns))

    # --------------------------------------------------------
    # Validate columns
    # --------------------------------------------------------

    required_columns = ORIGINAL_FEATURES + [TARGET]

    missing_columns = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "Missing required columns:\n"
            + "\n".join(missing_columns)
        )

    # --------------------------------------------------------
    # Feature engineering
    # --------------------------------------------------------

    engineered_df, feature_sets = build_feature_sets(df)

    print()
    print("Original features:")

    for feature in ORIGINAL_FEATURES:
        print(f"  - {feature}")

    print()
    print(f"Target: {TARGET}")

    # --------------------------------------------------------
    # Evaluate every combination
    # --------------------------------------------------------

    all_results = []

    y = engineered_df[TARGET]

    for feature_set_name, features in feature_sets.items():

        print()
        print("=" * 70)
        print(f"FEATURE SET: {feature_set_name}")
        print("=" * 70)

        print(
            f"Number of features: {len(features)}"
        )

        X = engineered_df[features].copy()

        for model_name, params in MODEL_CONFIGS.items():

            result = evaluate_model(
                X=X,
                y=y,
                model_params=params,
                feature_set_name=feature_set_name,
                model_name=model_name
            )

            all_results.append(result)

    # --------------------------------------------------------
    # Results dataframe
    # --------------------------------------------------------

    results_df = pd.DataFrame(all_results)

    # --------------------------------------------------------
    # Sort by validation RMSE
    # --------------------------------------------------------

    results_df = results_df.sort_values(
        by="Validation_RMSE",
        ascending=True
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Print complete comparison
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Save complete comparison
    # --------------------------------------------------------

    comparison_path = os.path.join(
        OUTPUT_DIR,
        "final_model_comparison.csv"
    )

    results_df.to_csv(
        comparison_path,
        index=False
    )

    # --------------------------------------------------------
    # Select final model
    # --------------------------------------------------------

    selected, candidate_df = select_final_model(
        results_df
    )

    selected_feature_set = selected["Feature_Set"]
    selected_model_name = selected["Model"]

    selected_features = feature_sets[
        selected_feature_set
    ]

    selected_params = MODEL_CONFIGS[
        selected_model_name
    ]

    # --------------------------------------------------------
    # Display final selection
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("SELECTED FINAL MODEL")
    print("=" * 70)

    print()
    print(
        f"Feature Set       : {selected_feature_set}"
    )

    print(
        f"Model             : {selected_model_name}"
    )

    print(
        f"Number of Features: {len(selected_features)}"
    )

    print(
        f"Validation RMSE   : "
        f"{selected['Validation_RMSE']:.4f}"
    )

    print(
        f"Validation R²     : "
        f"{selected['Validation_R2']:.4f}"
    )

    print(
        f"RMSE Gap          : "
        f"{selected['RMSE_Gap']:.4f}"
    )

    print(
        f"Validation STD    : "
        f"{selected['Validation_STD']:.4f}"
    )

    print(
        f"Selection Score   : "
        f"{selected['Selection_Score']:.4f}"
        if "Selection_Score" in selected
        else ""
    )

    print()
    print("Features:")

    for feature in selected_features:
        print(f"  - {feature}")

    print()
    print("Parameters:")

    for key, value in selected_params.items():
        print(f"  {key}: {value}")

    # --------------------------------------------------------
    # Train final model on FULL dataset
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("TRAINING FINAL MODEL ON FULL DATASET")
    print("=" * 70)

    X_full = engineered_df[
        selected_features
    ].copy()

    y_full = engineered_df[
        TARGET
    ].copy()

    final_model = create_model(
        selected_params
    )

    final_model.fit(
        X_full,
        y_full
    )

    # --------------------------------------------------------
    # Save CatBoost model
    # --------------------------------------------------------

    model_path = os.path.join(
        OUTPUT_DIR,
        "final_catboost_model.cbm"
    )

    final_model.save_model(
        model_path
    )

    # --------------------------------------------------------
    # Save feature list
    # --------------------------------------------------------

    features_path = os.path.join(
        OUTPUT_DIR,
        "final_features.json"
    )

    with open(
        features_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            selected_features,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # Save configuration
    # --------------------------------------------------------

    config_path = os.path.join(
        OUTPUT_DIR,
        "final_model_config.json"
    )

    final_config = {

        "feature_set": selected_feature_set,

        "model": selected_model_name,

        "features": selected_features,

        "target": TARGET,

        "parameters": selected_params,

        "validation_metrics": {

            "train_rmse":
                float(selected["Train_RMSE"]),

            "validation_rmse":
                float(selected["Validation_RMSE"]),

            "rmse_gap":
                float(selected["RMSE_Gap"]),

            "train_r2":
                float(selected["Train_R2"]),

            "validation_r2":
                float(selected["Validation_R2"]),

            "r2_gap":
                float(selected["R2_Gap"]),

            "validation_std":
                float(selected["Validation_STD"])
        },

        "selection_method": {
            "validation_rmse_weight": 0.50,
            "validation_r2_weight": 0.25,
            "rmse_gap_weight": 0.15,
            "validation_std_weight": 0.10,
            "rmse_tolerance_percent": 2.0,
            "minimum_rmse_tolerance": 0.50
        }
    }

    with open(
        config_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            final_config,
            f,
            indent=4
        )

    # --------------------------------------------------------
    # Save final training dataset
    # --------------------------------------------------------

    final_dataset_path = os.path.join(
        OUTPUT_DIR,
        "final_training_dataset.csv"
    )

    final_training_dataset = engineered_df[
        selected_features + [TARGET]
    ].copy()

    final_training_dataset.to_csv(
        final_dataset_path,
        index=False
    )

    # --------------------------------------------------------
    # Save selection report
    # --------------------------------------------------------

    report_path = os.path.join(
        OUTPUT_DIR,
        "final_selection_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "FINAL MODEL SELECTION REPORT\n"
        )

        f.write(
            "=" * 70 + "\n\n"
        )

        f.write(
            f"Feature Set: "
            f"{selected_feature_set}\n"
        )

        f.write(
            f"Model: "
            f"{selected_model_name}\n"
        )

        f.write(
            f"Number of Features: "
            f"{len(selected_features)}\n\n"
        )

        f.write(
            "FEATURES\n"
        )

        f.write(
            "-" * 70 + "\n"
        )

        for feature in selected_features:
            f.write(
                f"- {feature}\n"
            )

        f.write("\n")

        f.write(
            "VALIDATION METRICS\n"
        )

        f.write(
            "-" * 70 + "\n"
        )

        f.write(
            f"Train RMSE: "
            f"{selected['Train_RMSE']:.6f}\n"
        )

        f.write(
            f"Validation RMSE: "
            f"{selected['Validation_RMSE']:.6f}\n"
        )

        f.write(
            f"RMSE Gap: "
            f"{selected['RMSE_Gap']:.6f}\n"
        )

        f.write(
            f"Train R2: "
            f"{selected['Train_R2']:.6f}\n"
        )

        f.write(
            f"Validation R2: "
            f"{selected['Validation_R2']:.6f}\n"
        )

        f.write(
            f"R2 Gap: "
            f"{selected['R2_Gap']:.6f}\n"
        )

        f.write(
            f"Validation STD: "
            f"{selected['Validation_STD']:.6f}\n"
        )

        f.write("\n")

        f.write(
            "MODEL PARAMETERS\n"
        )

        f.write(
            "-" * 70 + "\n"
        )

        for key, value in selected_params.items():

            f.write(
                f"{key}: {value}\n"
            )

        f.write("\n")

        f.write(
            "SELECTION METHOD\n"
        )

        f.write(
            "-" * 70 + "\n"
        )

        f.write(
            "Validation RMSE weight: 0.50\n"
        )

        f.write(
            "Validation R2 weight: 0.25\n"
        )

        f.write(
            "RMSE Gap weight: 0.15\n"
        )

        f.write(
            "Validation STD weight: 0.10\n"
        )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("FINAL MODEL SELECTED")
    print("=" * 70)

    print(
        f"Feature Set        : "
        f"{selected_feature_set}"
    )

    print(
        f"Model              : "
        f"{selected_model_name}"
    )

    print(
        f"Features           : "
        f"{len(selected_features)}"
    )

    print(
        f"Validation RMSE    : "
        f"{selected['Validation_RMSE']:.4f}"
    )

    print(
        f"Validation R²      : "
        f"{selected['Validation_R2']:.4f}"
    )

    print(
        f"RMSE Gap           : "
        f"{selected['RMSE_Gap']:.4f}"
    )

    print(
        f"Validation STD     : "
        f"{selected['Validation_STD']:.4f}"
    )

    print()
    print("=" * 70)
    print("SAVED FILES")
    print("=" * 70)

    print()
    print(
        f"Comparison results:\n"
        f"{comparison_path}"
    )

    print()
    print(
        f"Final CatBoost model:\n"
        f"{model_path}"
    )

    print()
    print(
        f"Final feature list:\n"
        f"{features_path}"
    )

    print()
    print(
        f"Final configuration:\n"
        f"{config_path}"
    )

    print()
    print(
        f"Final training dataset:\n"
        f"{final_dataset_path}"
    )

    print()
    print(
        f"Selection report:\n"
        f"{report_path}"
    )

    print()
    print("=" * 70)
    print("RECOMMENDATION")
    print("=" * 70)

    print()
    print(
        f"Use the {selected_feature_set} "
        f"feature set with the {selected_model_name} "
        f"CatBoost configuration."
    )

    print()
    print(
        "The final model was selected using "
        "cross-validation performance rather than "
        "training performance alone."
    )

    print()
    print("=" * 70)
    print("FINAL MODEL SELECTION COMPLETED!")
    print("=" * 70)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()