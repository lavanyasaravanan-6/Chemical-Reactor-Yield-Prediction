# ================================================================
# 13_FEATURE_ENGINEERING.PY
# Chemical Reactor Yield Prediction
# ================================================================

import os
import pandas as pd
import numpy as np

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
    "feature_engineering"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================================================================
# LOAD DATA
# ================================================================

print("=" * 70)
print("FEATURE ENGINEERING EXPERIMENT")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

print("\nDataset shape :", df.shape)
print("\nColumns:")
print(df.columns.tolist())


# ================================================================
# IDENTIFY TARGET
# ================================================================

TARGET = "overall_yield"

if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' not found in dataset."
    )

X_original = df.drop(columns=[TARGET])
y = df[TARGET]

print("\nOriginal features:")
print(X_original.columns.tolist())

print("\nTarget:", TARGET)


# ================================================================
# REMOVE NON-NUMERIC COLUMNS IF ANY
# ================================================================

numeric_features = X_original.select_dtypes(
    include=[np.number]
).columns.tolist()

X_original = X_original[numeric_features]

print("\nNumeric features:")
print(numeric_features)


# ================================================================
# FEATURE ENGINEERING FUNCTION
# ================================================================

def create_engineered_features(X):

    X = X.copy()

    # ------------------------------------------------------------
    # Original feature names
    # ------------------------------------------------------------

    inlet_temp = "inlet_temperature_K"
    jacket_temp = "jacket_temperature_K"
    flow = "flow_rate_L_min"
    concentration = "concentration_mol_L"
    length = "length_m"


    # ------------------------------------------------------------
    # 1. Temperature difference
    # ------------------------------------------------------------

    if inlet_temp in X.columns and jacket_temp in X.columns:

        X["temperature_difference_K"] = (
            X[jacket_temp] - X[inlet_temp]
        )


        # --------------------------------------------------------
        # 2. Absolute temperature difference
        # --------------------------------------------------------

        X["absolute_temperature_difference_K"] = (
            abs(X[jacket_temp] - X[inlet_temp])
        )


        # --------------------------------------------------------
        # 3. Temperature ratio
        # --------------------------------------------------------

        X["temperature_ratio"] = (
            X[jacket_temp] /
            X[inlet_temp].replace(0, np.nan)
        )


    # ------------------------------------------------------------
    # 4. Flow × concentration
    # ------------------------------------------------------------

    if flow in X.columns and concentration in X.columns:

        X["flow_concentration_interaction"] = (
            X[flow] * X[concentration]
        )


    # ------------------------------------------------------------
    # 5. Flow × length
    # ------------------------------------------------------------

    if flow in X.columns and length in X.columns:

        X["flow_length_interaction"] = (
            X[flow] * X[length]
        )


    # ------------------------------------------------------------
    # 6. Concentration × length
    # ------------------------------------------------------------

    if concentration in X.columns and length in X.columns:

        X["concentration_length_interaction"] = (
            X[concentration] * X[length]
        )


    # ------------------------------------------------------------
    # 7. Temperature × concentration
    # ------------------------------------------------------------

    if inlet_temp in X.columns and concentration in X.columns:

        X["temperature_concentration_interaction"] = (
            X[inlet_temp] * X[concentration]
        )


    # ------------------------------------------------------------
    # 8. Temperature × flow
    # ------------------------------------------------------------

    if inlet_temp in X.columns and flow in X.columns:

        X["temperature_flow_interaction"] = (
            X[inlet_temp] * X[flow]
        )


    # ------------------------------------------------------------
    # 9. Temperature × length
    # ------------------------------------------------------------

    if inlet_temp in X.columns and length in X.columns:

        X["temperature_length_interaction"] = (
            X[inlet_temp] * X[length]
        )


    # ------------------------------------------------------------
    # 10. Flow / concentration
    # ------------------------------------------------------------

    if flow in X.columns and concentration in X.columns:

        X["flow_concentration_ratio"] = (
            X[flow] /
            X[concentration].replace(0, np.nan)
        )


    # ------------------------------------------------------------
    # 11. Length / flow
    # ------------------------------------------------------------

    if length in X.columns and flow in X.columns:

        X["length_flow_ratio"] = (
            X[length] /
            X[flow].replace(0, np.nan)
        )


    # ------------------------------------------------------------
    # 12. Concentration / flow
    # ------------------------------------------------------------

    if concentration in X.columns and flow in X.columns:

        X["concentration_flow_ratio"] = (
            X[concentration] /
            X[flow].replace(0, np.nan)
        )


    # ------------------------------------------------------------
    # Replace invalid values
    # ------------------------------------------------------------

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X = X.fillna(X.median(numeric_only=True))

    return X


# ================================================================
# CREATE ENGINEERED DATASET
# ================================================================

X_engineered = create_engineered_features(X_original)

print("\n" + "-" * 70)
print("FEATURE COUNTS")
print("-" * 70)

print(
    "Original feature count   :",
    X_original.shape[1]
)

print(
    "Engineered feature count :",
    X_engineered.shape[1]
)

print(
    "New features added       :",
    X_engineered.shape[1] - X_original.shape[1]
)

print("\nEngineered features:")

new_features = [
    col for col in X_engineered.columns
    if col not in X_original.columns
]

for feature in new_features:
    print("  +", feature)


# ================================================================
# SAVE ENGINEERED DATASET
# ================================================================

engineered_dataset = X_engineered.copy()

engineered_dataset[TARGET] = y.values

engineered_path = os.path.join(
    OUTPUT_DIR,
    "engineered_dataset.csv"
)

engineered_dataset.to_csv(
    engineered_path,
    index=False
)

print("\nSaved engineered dataset:")
print(engineered_path)


# ================================================================
# CROSS VALIDATION FUNCTION
# ================================================================

def evaluate_model(X, y, model_name):

    print("\n" + "-" * 70)
    print(model_name)
    print("-" * 70)

    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    train_rmse_scores = []
    val_rmse_scores = []

    train_r2_scores = []
    val_r2_scores = []

    for fold, (train_idx, val_idx) in enumerate(
        kfold.split(X),
        start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]


        # --------------------------------------------------------
        # CatBoost model
        # --------------------------------------------------------

        model = CatBoostRegressor(
            depth=5,
            iterations=300,
            learning_rate=0.05,
            l2_leaf_reg=10,
            loss_function="RMSE",
            verbose=False,
            random_seed=42
        )


        model.fit(
            X_train,
            y_train
        )


        # --------------------------------------------------------
        # Predictions
        # --------------------------------------------------------

        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)


        # --------------------------------------------------------
        # Metrics
        # --------------------------------------------------------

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
    # FINAL RESULTS
    # ============================================================

    train_rmse_mean = np.mean(train_rmse_scores)
    val_rmse_mean = np.mean(val_rmse_scores)

    train_r2_mean = np.mean(train_r2_scores)
    val_r2_mean = np.mean(val_r2_scores)

    rmse_gap = (
        val_rmse_mean -
        train_rmse_mean
    )

    r2_gap = (
        train_r2_mean -
        val_r2_mean
    )

    val_std = np.std(
        val_rmse_scores
    )


    print("\nRESULT")

    print(
        f"Train RMSE       : "
        f"{train_rmse_mean:.4f}"
    )

    print(
        f"Validation RMSE  : "
        f"{val_rmse_mean:.4f}"
    )

    print(
        f"RMSE Gap         : "
        f"{rmse_gap:.4f}"
    )

    print(
        f"Train R²         : "
        f"{train_r2_mean:.4f}"
    )

    print(
        f"Validation R²    : "
        f"{val_r2_mean:.4f}"
    )

    print(
        f"R² Gap           : "
        f"{r2_gap:.4f}"
    )

    print(
        f"Validation STD   : "
        f"{val_std:.4f}"
    )


    return {
        "Model": model_name,
        "Features": X.shape[1],
        "Train_RMSE": train_rmse_mean,
        "Validation_RMSE": val_rmse_mean,
        "RMSE_Gap": rmse_gap,
        "Train_R2": train_r2_mean,
        "Validation_R2": val_r2_mean,
        "R2_Gap": r2_gap,
        "Validation_STD": val_std
    }


# ================================================================
# MODEL 1 — ORIGINAL FEATURES
# ================================================================

baseline_result = evaluate_model(
    X_original.reset_index(drop=True),
    y.reset_index(drop=True),
    "Baseline_Original_Features"
)


# ================================================================
# MODEL 2 — ENGINEERED FEATURES
# ================================================================

engineered_result = evaluate_model(
    X_engineered.reset_index(drop=True),
    y.reset_index(drop=True),
    "Feature_Engineered"
)


# ================================================================
# COMPARISON
# ================================================================

results = pd.DataFrame(
    [
        baseline_result,
        engineered_result
    ]
)

print("\n" + "=" * 70)
print("FEATURE ENGINEERING COMPARISON")
print("=" * 70)

print(
    results.to_string(
        index=False
    )
)


# ================================================================
# SAVE RESULTS
# ================================================================

results_path = os.path.join(
    OUTPUT_DIR,
    "feature_engineering_results.csv"
)

results.to_csv(
    results_path,
    index=False
)

print("\nSaved:")
print(results_path)


# ================================================================
# BEST MODEL
# ================================================================

best_idx = results[
    "Validation_RMSE"
].idxmin()

best_model = results.loc[
    best_idx
]

print("\n" + "=" * 70)
print("BEST FEATURE SET")
print("=" * 70)

print(
    "Model           :",
    best_model["Model"]
)

print(
    "Features        :",
    int(best_model["Features"])
)

print(
    "Validation RMSE :",
    f"{best_model['Validation_RMSE']:.4f}"
)

print(
    "Validation R²   :",
    f"{best_model['Validation_R2']:.4f}"
)

print(
    "RMSE Gap        :",
    f"{best_model['RMSE_Gap']:.4f}"
)

print(
    "Validation STD  :",
    f"{best_model['Validation_STD']:.4f}"
)


# ================================================================
# INTERPRETATION
# ================================================================

baseline_rmse = baseline_result[
    "Validation_RMSE"
]

engineered_rmse = engineered_result[
    "Validation_RMSE"
]

improvement = (
    baseline_rmse -
    engineered_rmse
)

print("\n" + "=" * 70)
print("INTERPRETATION")
print("=" * 70)

if improvement > 0:

    print(
        f"Feature engineering IMPROVED "
        f"validation RMSE by {improvement:.4f}"
    )

    print(
        "Engineered features are promising."
    )

elif improvement < 0:

    print(
        f"Feature engineering WORSENED "
        f"validation RMSE by {abs(improvement):.4f}"
    )

    print(
        "The original features may generalize better."
    )

else:

    print(
        "Feature engineering produced "
        "the same validation RMSE."
    )


print("\nFeature engineering experiment completed!")
print("=" * 70)