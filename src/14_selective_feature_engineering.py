# ================================================================
# 14_selective_feature_engineering.py
# SELECTIVE FEATURE ENGINEERING + CATBOOST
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
    "selective_feature_engineering"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================================================================
# SETTINGS
# ================================================================

TARGET = "overall_yield"

RANDOM_STATE = 42
N_SPLITS = 5


# ================================================================
# LOAD DATA
# ================================================================

print("=" * 70)
print("SELECTIVE FEATURE ENGINEERING EXPERIMENT")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

print("\nDataset shape :", df.shape)
print("\nColumns:")
print(df.columns.tolist())


# ================================================================
# ORIGINAL FEATURES
# ================================================================

original_features = [
    "flow_rate_L_min",
    "concentration_mol_L",
    "inlet_temperature_K",
    "length_m",
    "jacket_temperature_K"
]

print("\nOriginal features:")
print(original_features)

print("\nTarget:", TARGET)


# ================================================================
# CHECK REQUIRED COLUMNS
# ================================================================

required_columns = original_features + [TARGET]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in dataset: {missing_columns}"
    )


# ================================================================
# REMOVE MISSING / INVALID VALUES
# ================================================================

df = df[required_columns].copy()

df = df.replace([np.inf, -np.inf], np.nan)

before = len(df)

df = df.dropna()

after = len(df)

if before != after:
    print(
        f"\nRemoved {before - after} rows containing missing/invalid values."
    )


# ================================================================
# FEATURE ENGINEERING FUNCTIONS
# ================================================================

def create_engineered_features(data):
    """
    Create all candidate engineered features.

    IMPORTANT:
    These are generated once, but individual experiments
    select only specific subsets.
    """

    result = data[original_features].copy()

    # ------------------------------------------------------------
    # Temperature difference
    # ------------------------------------------------------------

    result["temperature_difference_K"] = (
        data["inlet_temperature_K"]
        - data["jacket_temperature_K"]
    )

    # ------------------------------------------------------------
    # Absolute temperature difference
    # ------------------------------------------------------------

    result["absolute_temperature_difference_K"] = (
        abs(
            data["inlet_temperature_K"]
            - data["jacket_temperature_K"]
        )
    )

    # ------------------------------------------------------------
    # Temperature ratio
    # ------------------------------------------------------------

    result["temperature_ratio"] = (
        data["inlet_temperature_K"]
        / data["jacket_temperature_K"].replace(0, np.nan)
    )

    # ------------------------------------------------------------
    # Flow × concentration
    # ------------------------------------------------------------

    result["flow_concentration_interaction"] = (
        data["flow_rate_L_min"]
        * data["concentration_mol_L"]
    )

    # ------------------------------------------------------------
    # Flow × length
    # ------------------------------------------------------------

    result["flow_length_interaction"] = (
        data["flow_rate_L_min"]
        * data["length_m"]
    )

    # ------------------------------------------------------------
    # Concentration × length
    # ------------------------------------------------------------

    result["concentration_length_interaction"] = (
        data["concentration_mol_L"]
        * data["length_m"]
    )

    # ------------------------------------------------------------
    # Temperature × concentration
    # ------------------------------------------------------------

    result["temperature_concentration_interaction"] = (
        data["inlet_temperature_K"]
        * data["concentration_mol_L"]
    )

    # ------------------------------------------------------------
    # Temperature × flow
    # ------------------------------------------------------------

    result["temperature_flow_interaction"] = (
        data["inlet_temperature_K"]
        * data["flow_rate_L_min"]
    )

    # ------------------------------------------------------------
    # Temperature × length
    # ------------------------------------------------------------

    result["temperature_length_interaction"] = (
        data["inlet_temperature_K"]
        * data["length_m"]
    )

    # ------------------------------------------------------------
    # Flow / concentration
    # ------------------------------------------------------------

    result["flow_concentration_ratio"] = (
        data["flow_rate_L_min"]
        / data["concentration_mol_L"].replace(0, np.nan)
    )

    # ------------------------------------------------------------
    # Length / flow
    # ------------------------------------------------------------

    result["length_flow_ratio"] = (
        data["length_m"]
        / data["flow_rate_L_min"].replace(0, np.nan)
    )

    # ------------------------------------------------------------
    # Concentration / flow
    # ------------------------------------------------------------

    result["concentration_flow_ratio"] = (
        data["concentration_mol_L"]
        / data["flow_rate_L_min"].replace(0, np.nan)
    )

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return result


# ================================================================
# CREATE ALL CANDIDATE FEATURES
# ================================================================

X_all = create_engineered_features(df)

y = df[TARGET].values

all_engineered_features = [
    col for col in X_all.columns
    if col not in original_features
]

print("\n" + "-" * 70)
print("CANDIDATE ENGINEERED FEATURES")
print("-" * 70)

for feature in all_engineered_features:
    print(" +", feature)


# ================================================================
# FEATURE GROUPS
# ================================================================

feature_groups = {

    # ------------------------------------------------------------
    # Baseline
    # ------------------------------------------------------------

    "Baseline_Original": [],

    # ------------------------------------------------------------
    # Temperature-based features
    # ------------------------------------------------------------

    "Temperature_Group": [
        "temperature_difference_K",
        "absolute_temperature_difference_K",
        "temperature_ratio"
    ],

    # ------------------------------------------------------------
    # Process interaction features
    # ------------------------------------------------------------

    "Process_Interactions": [
        "flow_concentration_interaction",
        "flow_length_interaction",
        "concentration_length_interaction"
    ],

    # ------------------------------------------------------------
    # Temperature interactions
    # ------------------------------------------------------------

    "Temperature_Interactions": [
        "temperature_concentration_interaction",
        "temperature_flow_interaction",
        "temperature_length_interaction"
    ],

    # ------------------------------------------------------------
    # Ratio features
    # ------------------------------------------------------------

    "Ratio_Group": [
        "flow_concentration_ratio",
        "length_flow_ratio",
        "concentration_flow_ratio"
    ],

    # ------------------------------------------------------------
    # Temperature difference only
    # ------------------------------------------------------------

    "Temperature_Difference_Only": [
        "temperature_difference_K"
    ],

    # ------------------------------------------------------------
    # Absolute temperature difference only
    # ------------------------------------------------------------

    "Absolute_Temperature_Difference_Only": [
        "absolute_temperature_difference_K"
    ],

    # ------------------------------------------------------------
    # Flow × concentration only
    # ------------------------------------------------------------

    "Flow_Concentration_Only": [
        "flow_concentration_interaction"
    ],

    # ------------------------------------------------------------
    # Flow × length only
    # ------------------------------------------------------------

    "Flow_Length_Only": [
        "flow_length_interaction"
    ],

    # ------------------------------------------------------------
    # Concentration × length only
    # ------------------------------------------------------------

    "Concentration_Length_Only": [
        "concentration_length_interaction"
    ],

    # ------------------------------------------------------------
    # Best physically meaningful combination
    # ------------------------------------------------------------

    "Temperature_Difference_Plus_Process": [
        "temperature_difference_K",
        "flow_concentration_interaction",
        "flow_length_interaction",
        "concentration_length_interaction"
    ],

    # ------------------------------------------------------------
    # Conservative combination
    # ------------------------------------------------------------

    "Conservative_Engineering": [
        "temperature_difference_K",
        "flow_concentration_interaction"
    ],

    # ------------------------------------------------------------
    # Temperature + strongest interactions
    # ------------------------------------------------------------

    "Temperature_Plus_Interactions": [
        "temperature_difference_K",
        "flow_concentration_interaction",
        "temperature_concentration_interaction"
    ]
}


# ================================================================
# CATBOOST PARAMETERS
# ================================================================

# Based on your previous experiments:
#
# Depth 4 / L2 10 gave:
# Validation RMSE = 18.0020
#
# We keep the model reasonably regularized because
# the dataset contains only 150 rows.

MODEL_PARAMS = {
    "depth": 4,
    "iterations": 300,
    "learning_rate": 0.05,
    "l2_leaf_reg": 10,
    "loss_function": "RMSE",
    "verbose": False,
    "random_seed": RANDOM_STATE,
    "allow_writing_files": False
}


# ================================================================
# CROSS VALIDATION FUNCTION
# ================================================================

def evaluate_feature_set(feature_set_name, engineered_features):

    selected_features = (
        original_features
        + engineered_features
    )

    X = X_all[selected_features].copy()

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Median filling keeps all folds usable.
    # Since the dataset is tiny, this is safer than dropping rows.
    for column in X.columns:

        if X[column].isna().any():

            median_value = X[column].median()

            X[column] = X[column].fillna(
                median_value
            )

    print("\n" + "-" * 70)
    print(feature_set_name)
    print("-" * 70)

    print(
        f"Features = {len(selected_features)}"
    )

    print(
        "Added features:",
        engineered_features
        if engineered_features
        else "None"
    )

    kfold = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    train_rmse_scores = []
    val_rmse_scores = []

    train_r2_scores = []
    val_r2_scores = []

    fold_predictions = np.zeros(len(y))

    for fold, (train_idx, val_idx) in enumerate(
        kfold.split(X),
        start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y[train_idx]
        y_val = y[val_idx]

        model = CatBoostRegressor(
            **MODEL_PARAMS
        )

        model.fit(
            X_train,
            y_train
        )

        train_pred = model.predict(
            X_train
        )

        val_pred = model.predict(
            X_val
        )

        fold_predictions[val_idx] = val_pred

        train_rmse = np.sqrt(
            mean_squared_error(
                y_train,
                train_pred
            )
        )

        val_rmse = np.sqrt(
            mean_squared_error(
                y_val,
                val_pred
            )
        )

        train_r2 = r2_score(
            y_train,
            train_pred
        )

        val_r2 = r2_score(
            y_val,
            val_pred
        )

        train_rmse_scores.append(
            train_rmse
        )

        val_rmse_scores.append(
            val_rmse
        )

        train_r2_scores.append(
            train_r2
        )

        val_r2_scores.append(
            val_r2
        )

        print(
            f"Fold {fold}: "
            f"Train RMSE={train_rmse:.4f} | "
            f"Val RMSE={val_rmse:.4f}"
        )

    # ============================================================
    # AVERAGE CV RESULTS
    # ============================================================

    mean_train_rmse = np.mean(
        train_rmse_scores
    )

    mean_val_rmse = np.mean(
        val_rmse_scores
    )

    mean_train_r2 = np.mean(
        train_r2_scores
    )

    mean_val_r2 = np.mean(
        val_r2_scores
    )

    rmse_gap = (
        mean_val_rmse
        - mean_train_rmse
    )

    r2_gap = (
        mean_train_r2
        - mean_val_r2
    )

    validation_std = np.std(
        val_rmse_scores
    )

    print("\nRESULT")

    print(
        f"Train RMSE       : {mean_train_rmse:.4f}"
    )

    print(
        f"Validation RMSE  : {mean_val_rmse:.4f}"
    )

    print(
        f"RMSE Gap         : {rmse_gap:.4f}"
    )

    print(
        f"Train R²         : {mean_train_r2:.4f}"
    )

    print(
        f"Validation R²    : {mean_val_r2:.4f}"
    )

    print(
        f"R² Gap           : {r2_gap:.4f}"
    )

    print(
        f"Validation STD   : {validation_std:.4f}"
    )

    return {
        "Model": feature_set_name,
        "Features": len(selected_features),
        "Added_Features": ", ".join(
            engineered_features
        )
        if engineered_features
        else "None",
        "Train_RMSE": mean_train_rmse,
        "Validation_RMSE": mean_val_rmse,
        "RMSE_Gap": rmse_gap,
        "Train_R2": mean_train_r2,
        "Validation_R2": mean_val_r2,
        "R2_Gap": r2_gap,
        "Validation_STD": validation_std
    }


# ================================================================
# RUN EXPERIMENTS
# ================================================================

results = []

for name, features in feature_groups.items():

    result = evaluate_feature_set(
        name,
        features
    )

    results.append(result)


# ================================================================
# RESULTS DATAFRAME
# ================================================================

results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    by="Validation_RMSE",
    ascending=True
).reset_index(drop=True)


# ================================================================
# PRINT RESULTS
# ================================================================

print("\n")
print("=" * 70)
print("SELECTIVE FEATURE ENGINEERING RESULTS")
print("=" * 70)

print(
    results_df[
        [
            "Model",
            "Features",
            "Train_RMSE",
            "Validation_RMSE",
            "RMSE_Gap",
            "Train_R2",
            "Validation_R2",
            "R2_Gap",
            "Validation_STD"
        ]
    ].to_string(
        index=False
    )
)


# ================================================================
# SAVE RESULTS
# ================================================================

results_path = os.path.join(
    OUTPUT_DIR,
    "selective_feature_engineering_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


# ================================================================
# SAVE ENGINEERED DATASET
# ================================================================

engineered_dataset = X_all.copy()

engineered_dataset[TARGET] = y

engineered_dataset_path = os.path.join(
    OUTPUT_DIR,
    "all_engineered_features.csv"
)

engineered_dataset.to_csv(
    engineered_dataset_path,
    index=False
)


print("\nSaved:")
print(results_path)

print(engineered_dataset_path)


# ================================================================
# BEST MODEL
# ================================================================

best_model = results_df.iloc[0]

print("\n")
print("=" * 70)
print("BEST SELECTIVE FEATURE SET")
print("=" * 70)

print(
    f"Model           : {best_model['Model']}"
)

print(
    f"Features        : {int(best_model['Features'])}"
)

print(
    f"Added Features  : {best_model['Added_Features']}"
)

print(
    f"Validation RMSE : {best_model['Validation_RMSE']:.4f}"
)

print(
    f"Validation R²   : {best_model['Validation_R2']:.4f}"
)

print(
    f"RMSE Gap        : {best_model['RMSE_Gap']:.4f}"
)

print(
    f"Validation STD  : {best_model['Validation_STD']:.4f}"
)


# ================================================================
# COMPARE AGAINST BASELINE
# ================================================================

baseline = results_df[
    results_df["Model"] == "Baseline_Original"
].iloc[0]

best_rmse = best_model["Validation_RMSE"]

baseline_rmse = baseline["Validation_RMSE"]

difference = best_rmse - baseline_rmse


print("\n")
print("=" * 70)
print("BASELINE COMPARISON")
print("=" * 70)

print(
    f"Baseline Validation RMSE : "
    f"{baseline_rmse:.4f}"
)

print(
    f"Best Validation RMSE     : "
    f"{best_rmse:.4f}"
)

if difference < 0:

    print(
        f"Improvement              : "
        f"{abs(difference):.4f}"
    )

    print(
        "Selective feature engineering IMPROVED the model."
    )

elif difference > 0:

    print(
        f"Performance change       : "
        f"+{difference:.4f}"
    )

    print(
        "Original features still generalize better."
    )

else:

    print(
        "No change in validation RMSE."
    )


# ================================================================
# FEATURE RECOMMENDATION
# ================================================================

print("\n")
print("=" * 70)
print("RECOMMENDATION")
print("=" * 70)

if best_model["Model"] == "Baseline_Original":

    print(
        "Use the original 5 features."
    )

    print(
        "The engineered features did not improve "
        "cross-validation performance."
    )

else:

    print(
        f"Use the feature set: "
        f"{best_model['Model']}"
    )

    print(
        "Only the selected engineered features "
        "should be retained."
    )

print(
    "\nDo NOT automatically use all 17 features."
)

print(
    "The final decision should be based on "
    "Validation RMSE + Validation R² + RMSE gap."
)


# ================================================================
# COMPLETE
# ================================================================

print("\n")
print("=" * 70)
print("SELECTIVE FEATURE ENGINEERING EXPERIMENT COMPLETED!")
print("=" * 70)