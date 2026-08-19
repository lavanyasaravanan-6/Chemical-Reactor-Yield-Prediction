import os
import json
import pandas as pd
import numpy as np
from catboost import CatBoostRegressor


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "final_model_selection",
    "final_catboost_model.cbm"
)

FEATURE_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "final_model_selection",
    "final_features.json"
)

TEST_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "test_dataset.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "predictions"
)

OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "test_predictions.csv"
)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# CHECK FILES
# ============================================================

print("=" * 70)
print("CHEMICAL REACTOR YIELD PREDICTION")
print("=" * 70)

print("\nChecking required files...")

if not os.path.exists(MODEL_PATH):
    print("\nERROR: Model file not found!")
    print(MODEL_PATH)
    raise FileNotFoundError(MODEL_PATH)

if not os.path.exists(TEST_PATH):
    print("\nERROR: Test dataset not found!")
    print(TEST_PATH)
    raise FileNotFoundError(TEST_PATH)

print("Model found     :", MODEL_PATH)
print("Test dataset    :", TEST_PATH)


# ============================================================
# LOAD MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING CATBOOST MODEL")
print("=" * 70)

model = CatBoostRegressor()

model.load_model(MODEL_PATH)

print("CatBoost model loaded successfully.")


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING TEST DATA")
print("=" * 70)

df = pd.read_csv(TEST_PATH)

print("Test shape:", df.shape)

print("\nColumns:")
for col in df.columns:
    print(" -", col)


# ============================================================
# SAVE ORIGINAL TEST DATA
# ============================================================

original_df = df.copy()


# ============================================================
# FEATURE ENGINEERING
# ============================================================

print("\n" + "=" * 70)
print("CREATING ENGINEERED FEATURES")
print("=" * 70)


# ------------------------------------------------------------
# Basic columns
# ------------------------------------------------------------

required_columns = [
    "flow_rate_L_min",
    "concentration_mol_L",
    "inlet_temperature_K",
    "length_m",
    "jacket_temperature_K"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    print("\nERROR: Missing required columns:")
    for col in missing_columns:
        print(" -", col)

    raise ValueError(
        "Required columns are missing from test dataset."
    )


# ------------------------------------------------------------
# Avoid division by zero
# ------------------------------------------------------------

EPSILON = 1e-8


# ============================================================
# RATIO FEATURES
# ============================================================

df["flow_concentration_ratio"] = (
    df["flow_rate_L_min"]
    / (df["concentration_mol_L"] + EPSILON)
)

df["length_flow_ratio"] = (
    df["length_m"]
    / (df["flow_rate_L_min"] + EPSILON)
)

df["concentration_flow_ratio"] = (
    df["concentration_mol_L"]
    / (df["flow_rate_L_min"] + EPSILON)
)


# ============================================================
# TEMPERATURE FEATURES
# ============================================================

df["temperature_difference_K"] = (
    df["inlet_temperature_K"]
    - df["jacket_temperature_K"]
)

df["absolute_temperature_difference_K"] = (
    np.abs(
        df["inlet_temperature_K"]
        - df["jacket_temperature_K"]
    )
)


# ============================================================
# INTERACTION FEATURES
# ============================================================

df["flow_concentration_interaction"] = (
    df["flow_rate_L_min"]
    * df["concentration_mol_L"]
)

df["temperature_concentration_interaction"] = (
    df["inlet_temperature_K"]
    * df["concentration_mol_L"]
)

df["temperature_flow_interaction"] = (
    df["inlet_temperature_K"]
    * df["flow_rate_L_min"]
)

df["length_flow_interaction"] = (
    df["length_m"]
    * df["flow_rate_L_min"]
)

df["length_concentration_interaction"] = (
    df["length_m"]
    * df["concentration_mol_L"]
)

df["temperature_length_interaction"] = (
    df["inlet_temperature_K"]
    * df["length_m"]
)


# ============================================================
# ADDITIONAL TEMPERATURE FEATURES
# ============================================================

df["temperature_ratio"] = (
    df["inlet_temperature_K"]
    / (df["jacket_temperature_K"] + EPSILON)
)

df["temperature_sum"] = (
    df["inlet_temperature_K"]
    + df["jacket_temperature_K"]
)


# ============================================================
# FINAL 18 FEATURES
# ============================================================

FEATURES = [
    "flow_rate_L_min",
    "concentration_mol_L",
    "inlet_temperature_K",
    "length_m",
    "jacket_temperature_K",

    "flow_concentration_ratio",
    "length_flow_ratio",
    "concentration_flow_ratio",

    "temperature_difference_K",
    "absolute_temperature_difference_K",

    "flow_concentration_interaction",
    "temperature_concentration_interaction",
    "temperature_flow_interaction",
    "length_flow_interaction",
    "length_concentration_interaction",
    "temperature_length_interaction",

    "temperature_ratio",
    "temperature_sum"
]


# ============================================================
# VERIFY FEATURES
# ============================================================

print("\nFinal features:")

for i, feature in enumerate(FEATURES, 1):
    print(f"{i:2d}. {feature}")


missing_features = [
    feature
    for feature in FEATURES
    if feature not in df.columns
]

if missing_features:

    print("\nERROR: Missing engineered features:")

    for feature in missing_features:
        print(" -", feature)

    raise ValueError("Feature engineering failed.")


X_test = df[FEATURES].copy()


# ============================================================
# CHECK NaN / INF
# ============================================================

print("\nChecking data quality...")

if X_test.isnull().sum().sum() > 0:

    print("WARNING: NaN values detected.")

    print(
        X_test.isnull()
        .sum()
        [X_test.isnull().sum() > 0]
    )

    X_test = X_test.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X_test = X_test.fillna(
        X_test.median()
    )


if np.isinf(X_test.values).any():

    print("WARNING: Infinite values detected.")

    X_test = X_test.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X_test = X_test.fillna(
        X_test.median()
    )


print("Data quality check completed.")


# ============================================================
# PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("GENERATING PREDICTIONS")
print("=" * 70)

# Raw predictions
predictions = model.predict(X_test)

# Yield is physically bounded between 0 and 100
predictions = predictions.clip(0, 100)

predictions = np.asarray(predictions).reshape(-1)


print("Number of predictions:", len(predictions))

print("\nFirst 10 predictions:")

for i, prediction in enumerate(predictions[:10], 1):
    print(f"{i:2d}. {prediction:.4f}")


# ============================================================
# CREATE OUTPUT DATAFRAME
# ============================================================

result = original_df.copy()


# ------------------------------------------------------------
# Find target column if it exists
# ------------------------------------------------------------

possible_target_columns = [
    "yield",
    "yield_percent",
    "overall_yield",
    "Yield",
    "Overall_Yield"
]

target_column = None

for col in possible_target_columns:

    if col in result.columns:
        target_column = col
        break


# Remove target column from test output if present

if target_column is not None:

    print(
        "\nTarget column found in test data:",
        target_column
    )

    result = result.drop(
        columns=[target_column]
    )


# ============================================================
# ADD PREDICTION
# ============================================================

result["predicted_yield"] = predictions


# ============================================================
# SAVE PREDICTIONS
# ============================================================

result.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)
print("PREDICTION COMPLETED")
print("=" * 70)

print("\nPrediction statistics:")

print(
    "Minimum prediction :",
    f"{predictions.min():.4f}"
)

print(
    "Maximum prediction :",
    f"{predictions.max():.4f}"
)

print(
    "Mean prediction    :",
    f"{predictions.mean():.4f}"
)

print(
    "Median prediction  :",
    f"{np.median(predictions):.4f}"
)

print(
    "STD prediction     :",
    f"{predictions.std():.4f}"
)


# ============================================================
# SHOW FIRST 10 ROWS
# ============================================================

print("\nFirst 10 prediction rows:")

print(
    result.head(10).to_string(index=False)
)


# ============================================================
# FINAL OUTPUT PATH
# ============================================================

print("\n" + "=" * 70)
print("FILE SAVED SUCCESSFULLY")
print("=" * 70)

print("\nPrediction file:")

print(OUTPUT_PATH)

print("\nYou can now open:")
print("outputs\\predictions\\test_predictions.csv")

print("\nDONE!")
print("=" * 70)