import os
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor


# ============================================================
# CHEMICAL REACTOR YIELD PREDICTION
# ============================================================

print("=" * 70)
print("CHEMICAL REACTOR YIELD PREDICTION")
print("=" * 70)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

# Project root:
# Chemical-Reactor-Yield-Prediction/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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
    "outputs"
)

PREDICTION_PATH = os.path.join(
    OUTPUT_DIR,
    "final_predictions.csv"
)


# ============================================================
# 2. CHECK REQUIRED FILES
# ============================================================

print("\nChecking required files...\n")

print("Model:")
print(MODEL_PATH)

if not os.path.exists(MODEL_PATH):
    print("ERROR: Model file not found!")
    raise FileNotFoundError(MODEL_PATH)

print("   OK")


print("\nFeatures:")
print(FEATURE_PATH)

if not os.path.exists(FEATURE_PATH):
    print("ERROR: Feature file not found!")
    raise FileNotFoundError(FEATURE_PATH)

print("   OK")


print("\nTest dataset:")
print(TEST_PATH)

if not os.path.exists(TEST_PATH):
    print("ERROR: Test dataset not found!")
    raise FileNotFoundError(TEST_PATH)

print("   OK")


# ============================================================
# 3. LOAD CATBOOST MODEL
# ============================================================

print("\nLoading CatBoost model...")

model = CatBoostRegressor()

model.load_model(MODEL_PATH)

print("Model loaded successfully.")


# ============================================================
# 4. LOAD SELECTED FEATURES
# ============================================================

print("\nLoading selected features...")

with open(FEATURE_PATH, "r") as f:
    feature_data = json.load(f)


# Support different possible JSON formats
if isinstance(feature_data, list):
    selected_features = feature_data

elif isinstance(feature_data, dict):

    if "selected_features" in feature_data:
        selected_features = feature_data["selected_features"]

    elif "features" in feature_data:
        selected_features = feature_data["features"]

    else:
        # Search for the first list inside the dictionary
        selected_features = None

        for value in feature_data.values():
            if isinstance(value, list):
                selected_features = value
                break

        if selected_features is None:
            raise ValueError(
                "Could not find selected features inside final_features.json"
            )

else:
    raise ValueError(
        "Unsupported format in final_features.json"
    )


print("Number of selected features:", len(selected_features))

print("\nSelected features:")

for feature in selected_features:
    print(" -", feature)


# ============================================================
# 5. LOAD TEST DATASET
# ============================================================

print("\nLoading test dataset...")

test_df = pd.read_csv(TEST_PATH)

print("Test dataset loaded successfully.")
print("Test shape:", test_df.shape)

print("\nOriginal test columns:")

for column in test_df.columns:
    print(" -", column)


# ============================================================
# 6. FEATURE ENGINEERING
# ============================================================

print("\n" + "=" * 70)
print("CREATING ENGINEERED FEATURES")
print("=" * 70)


# ------------------------------------------------------------
# Original features
# ------------------------------------------------------------

required_original_features = [
    "flow_rate_L_min",
    "concentration_mol_L",
    "inlet_temperature_K",
    "length_m",
    "jacket_temperature_K"
]


# Check original columns
missing_original = [
    col
    for col in required_original_features
    if col not in test_df.columns
]


if missing_original:

    print("\nERROR: Original features are missing:")

    for col in missing_original:
        print(" -", col)

    raise ValueError(
        "Original test dataset does not contain all required columns."
    )


# ------------------------------------------------------------
# Store variables
# ------------------------------------------------------------

flow = test_df["flow_rate_L_min"]
concentration = test_df["concentration_mol_L"]
inlet_temp = test_df["inlet_temperature_K"]
length = test_df["length_m"]
jacket_temp = test_df["jacket_temperature_K"]


# ============================================================
# 7. CREATE ENGINEERED FEATURES
# ============================================================

# Ratio: flow / concentration
test_df["flow_concentration_ratio"] = (
    flow / concentration.replace(0, np.nan)
)


# Ratio: length / flow
test_df["length_flow_ratio"] = (
    length / flow.replace(0, np.nan)
)


# Ratio: concentration / flow
test_df["concentration_flow_ratio"] = (
    concentration / flow.replace(0, np.nan)
)


# Temperature difference
test_df["temperature_difference_K"] = (
    inlet_temp - jacket_temp
)


# Absolute temperature difference
test_df["absolute_temperature_difference_K"] = (
    np.abs(inlet_temp - jacket_temp)
)


# Flow × concentration
test_df["flow_concentration_interaction"] = (
    flow * concentration
)


# Temperature × concentration
test_df["temperature_concentration_interaction"] = (
    inlet_temp * concentration
)


# Temperature × flow
test_df["temperature_flow_interaction"] = (
    inlet_temp * flow
)


# Length × flow
test_df["length_flow_interaction"] = (
    length * flow
)


# Length × concentration
test_df["length_concentration_interaction"] = (
    length * concentration
)


# Temperature × length
test_df["temperature_length_interaction"] = (
    inlet_temp * length
)


# Temperature ratio
test_df["temperature_ratio"] = (
    inlet_temp / jacket_temp.replace(0, np.nan)
)


# Temperature sum
test_df["temperature_sum"] = (
    inlet_temp + jacket_temp
)


# ============================================================
# 8. HANDLE INVALID VALUES
# ============================================================

print("\nChecking engineered features...")

# Replace infinity with NaN
test_df.replace(
    [np.inf, -np.inf],
    np.nan,
    inplace=True
)


# Fill missing values using median
for column in test_df.columns:

    if test_df[column].isna().any():

        if pd.api.types.is_numeric_dtype(test_df[column]):

            median_value = test_df[column].median()

            if pd.isna(median_value):
                median_value = 0

            test_df[column] = test_df[column].fillna(median_value)


print("Engineered features created successfully.")


# ============================================================
# 9. CHECK ALL MODEL FEATURES
# ============================================================

print("\nChecking model features...")

missing_features = [
    feature
    for feature in selected_features
    if feature not in test_df.columns
]


if missing_features:

    print("\nERROR: Still missing features:")

    for feature in missing_features:
        print(" -", feature)

    print("\nAvailable columns:")

    for column in test_df.columns:
        print(" -", column)

    raise ValueError(
        "Some required features are missing after feature engineering."
    )


print("All required model features are available.")


# ============================================================
# 10. CREATE MODEL INPUT
# ============================================================

X_test = test_df[selected_features].copy()


print("\nModel input shape:")
print(X_test.shape)

print("\nModel input columns:")

for column in X_test.columns:
    print(" -", column)


# ============================================================
# 11. PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("GENERATING PREDICTIONS")
print("=" * 70)

predictions = model.predict(X_test)


# ============================================================
# 12. CREATE OUTPUT DATAFRAME
# ============================================================

result = test_df[
    required_original_features
].copy()


result["predicted_overall_yield"] = predictions


# ============================================================
# 13. SAVE PREDICTIONS
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)

result.to_csv(
    PREDICTION_PATH,
    index=False
)


# ============================================================
# 14. DISPLAY RESULTS
# ============================================================

print("\nPredictions generated successfully!")

print("\nFirst 10 predictions:")

print(
    result.head(10).to_string(index=False)
)


# ============================================================
# 15. SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("PREDICTION COMPLETE")
print("=" * 70)

print("\nNumber of test samples:", len(result))

print(
    "Minimum predicted yield:",
    round(predictions.min(), 4)
)

print(
    "Maximum predicted yield:",
    round(predictions.max(), 4)
)

print(
    "Mean predicted yield:",
    round(predictions.mean(), 4)
)

print("\nPrediction file saved at:")

print(PREDICTION_PATH)

print("\n" + "=" * 70)