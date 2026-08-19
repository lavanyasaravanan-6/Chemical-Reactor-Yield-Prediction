import os
import json
import numpy as np
import pandas as pd
import joblib


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

TEST_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "test_dataset.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "models",
    "final_extratrees_model.pkl"
)

FEATURE_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "models",
    "final_features.json"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "predictions"
)

OUTPUT_PATH = os.path.join(
    OUTPUT_DIR,
    "TEAM INFINITY.csv"
)


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_features(df):

    data = df.copy()

    flow = data["flow_rate_L_min"]
    concentration = data["concentration_mol_L"]
    inlet_temp = data["inlet_temperature_K"]
    length = data["length_m"]
    jacket_temp = data["jacket_temperature_K"]

    data["flow_concentration_ratio"] = (
        flow / (concentration + 1e-8)
    )

    data["length_flow_ratio"] = (
        length / (flow + 1e-8)
    )

    data["concentration_flow_ratio"] = (
        concentration / (flow + 1e-8)
    )

    data["temperature_difference_K"] = (
        inlet_temp - jacket_temp
    )

    data["absolute_temperature_difference_K"] = (
        np.abs(inlet_temp - jacket_temp)
    )

    data["flow_concentration_interaction"] = (
        flow * concentration
    )

    data["temperature_concentration_interaction"] = (
        inlet_temp * concentration
    )

    data["temperature_flow_interaction"] = (
        inlet_temp * flow
    )

    data["length_flow_interaction"] = (
        length * flow
    )

    data["length_concentration_interaction"] = (
        length * concentration
    )

    data["temperature_length_interaction"] = (
        inlet_temp * length
    )

    data["temperature_ratio"] = (
        inlet_temp / (jacket_temp + 1e-8)
    )

    data["temperature_sum"] = (
        inlet_temp + jacket_temp
    )

    feature_columns = [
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

    return data[feature_columns]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FINAL EXTRATREES MODEL PREDICTION")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Check files
    # --------------------------------------------------------

    print("\n[1/8] Checking required files...")

    required_files = [
        TEST_PATH,
        MODEL_PATH,
        FEATURE_PATH
    ]

    for path in required_files:

        if not os.path.exists(path):
            print("\nERROR: Required file not found:")
            print(path)
            return

    print("All required files found.")

    # --------------------------------------------------------
    # 2. Load test dataset
    # --------------------------------------------------------

    print("\n[2/8] Loading test dataset...")

    test_df = pd.read_csv(TEST_PATH)

    print(f"Test Shape: {test_df.shape}")

    expected_columns = [
        "flow_rate_L_min",
        "concentration_mol_L",
        "inlet_temperature_K",
        "length_m",
        "jacket_temperature_K"
    ]

    missing_columns = [
        col for col in expected_columns
        if col not in test_df.columns
    ]

    if missing_columns:

        print("\nERROR: Missing columns:")
        print(missing_columns)

        return

    if test_df[expected_columns].isnull().sum().sum() > 0:

        print("\nERROR: Missing values detected.")

        print(
            test_df[expected_columns]
            .isnull()
            .sum()
        )

        return

    print("Test dataset validation: PASSED")

    # --------------------------------------------------------
    # 3. Load feature list
    # --------------------------------------------------------

    print("\n[3/8] Loading final feature list...")

    with open(FEATURE_PATH, "r") as f:

        feature_names = json.load(f)

    print(
        f"Number of features: {len(feature_names)}"
    )

    print("\nFinal features:")

    for i, feature in enumerate(
        feature_names,
        start=1
    ):

        print(
            f"{i:2d}. {feature}"
        )

    # --------------------------------------------------------
    # 4. Feature engineering
    # --------------------------------------------------------

    print("\n[4/8] Creating engineered features...")

    X_test = create_features(test_df)

    # Ensure exact feature order
    X_test = X_test[feature_names]

    print(
        f"Engineered dataset shape: {X_test.shape}"
    )

    if list(X_test.columns) != feature_names:

        print(
            "\nERROR: Feature order mismatch."
        )

        return

    print(
        "Feature engineering validation: PASSED"
    )

    # --------------------------------------------------------
    # 5. Load ExtraTrees model
    # --------------------------------------------------------

    print("\n[5/8] Loading final ExtraTrees model...")

    model = joblib.load(MODEL_PATH)

    print("ExtraTrees model loaded successfully.")

    # --------------------------------------------------------
    # 6. Generate predictions
    # --------------------------------------------------------

    print("\n[6/8] Generating predictions...")

    predictions = model.predict(X_test)

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    print(
        f"Predictions generated: {len(predictions)}"
    )

    print("\nRaw prediction statistics:")
    print("----------------------------------------")

    print(
        f"Minimum : {predictions.min():.6f}"
    )

    print(
        f"Maximum : {predictions.max():.6f}"
    )

    print(
        f"Mean    : {predictions.mean():.6f}"
    )

    print(
        f"Median  : {np.median(predictions):.6f}"
    )

    print(
        f"STD     : {predictions.std():.6f}"
    )

    # --------------------------------------------------------
    # 7. Validate and clip
    # --------------------------------------------------------

    print("\n[7/8] Validating predictions...")

    negative_count = np.sum(
        predictions < 0
    )

    above_100_count = np.sum(
        predictions > 100
    )

    print(
        f"Predictions below 0   : {negative_count}"
    )

    print(
        f"Predictions above 100 : {above_100_count}"
    )

    # Correct NumPy clipping syntax
    predictions = np.clip(
        predictions,
        0,
        100
    )

    # Round to 3 decimal places
    predictions = np.round(
        predictions,
        3
    )

    print("\nAfter [0,100] clipping:")
    print("----------------------------------------")

    print(
        f"Minimum : {predictions.min():.3f}"
    )

    print(
        f"Maximum : {predictions.max():.3f}"
    )

    # --------------------------------------------------------
    # Show predictions
    # --------------------------------------------------------

    prediction_df = pd.DataFrame({
        "overall_yield": predictions
    })

    print("\nFirst 10 predictions:")

    print(
        prediction_df.head(10)
        .to_string(index=False)
    )

    print("\nLast 10 predictions:")

    print(
        prediction_df.tail(10)
        .to_string(index=False)
    )

    # --------------------------------------------------------
    # 8. Save submission
    # --------------------------------------------------------

    print("\n[8/8] Preparing final submission...")

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    prediction_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    saved_df = pd.read_csv(
        OUTPUT_PATH
    )

    print("\nFinal submission validation:")
    print("----------------------------------------")

    assert len(saved_df) == len(test_df)

    assert list(saved_df.columns) == [
        "overall_yield"
    ]

    assert saved_df["overall_yield"].notna().all()

    assert (
        saved_df["overall_yield"]
        .between(0, 100)
        .all()
    )

    print("Validation PASSED!")

    print("\nFinal prediction statistics:")
    print("----------------------------------------")

    print(
        f"Rows   : {len(saved_df)}"
    )

    print(
        f"Columns: {list(saved_df.columns)}"
    )

    print(
        f"Minimum: {saved_df['overall_yield'].min():.3f}"
    )

    print(
        f"Maximum: {saved_df['overall_yield'].max():.3f}"
    )

    print(
        f"Mean   : {saved_df['overall_yield'].mean():.3f}"
    )

    print("\n" + "=" * 70)
    print("EXTRATREES SUBMISSION CREATED SUCCESSFULLY")
    print("=" * 70)

    print("\nFile:")
    print(OUTPUT_PATH)

    print("\nModel used:")
    print("ExtraTreesRegressor")

    print("\nConfiguration:")
    print("700 trees")
    print("max_depth = 12")
    print("min_samples_split = 2")
    print("min_samples_leaf = 1")
    print("max_features = 1.0")

    print("\nCV RMSE:")
    print("18.8171 +/- 2.6537")

    print("=" * 70)


if __name__ == "__main__":
    main()