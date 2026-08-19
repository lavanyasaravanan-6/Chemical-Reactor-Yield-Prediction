import os
import sys
import json
import numpy as np
import pandas as pd

from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score
import joblib


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRAIN_PATH = os.path.join(
    BASE_DIR, "data", "raw", "train_dataset.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR, "outputs", "models"
)

MODEL_PATH = os.path.join(
    MODEL_DIR, "final_extratrees_model.pkl"
)

FEATURE_PATH = os.path.join(
    MODEL_DIR, "final_features.json"
)


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_features(df):
    """
    Create the exact 18 engineered features used during
    ExtraTrees benchmarking and tuning.
    """

    data = df.copy()

    # --------------------------------------------------------
    # Basic columns
    # --------------------------------------------------------

    flow = data["flow_rate_L_min"]
    concentration = data["concentration_mol_L"]
    inlet_temp = data["inlet_temperature_K"]
    length = data["length_m"]
    jacket_temp = data["jacket_temperature_K"]

    # --------------------------------------------------------
    # 1. Flow / concentration ratio
    # --------------------------------------------------------

    data["flow_concentration_ratio"] = (
        flow / (concentration + 1e-8)
    )

    # --------------------------------------------------------
    # 2. Length / flow ratio
    # --------------------------------------------------------

    data["length_flow_ratio"] = (
        length / (flow + 1e-8)
    )

    # --------------------------------------------------------
    # 3. Concentration / flow ratio
    # --------------------------------------------------------

    data["concentration_flow_ratio"] = (
        concentration / (flow + 1e-8)
    )

    # --------------------------------------------------------
    # 4. Temperature difference
    # --------------------------------------------------------

    data["temperature_difference_K"] = (
        inlet_temp - jacket_temp
    )

    # --------------------------------------------------------
    # 5. Absolute temperature difference
    # --------------------------------------------------------

    data["absolute_temperature_difference_K"] = (
        np.abs(inlet_temp - jacket_temp)
    )

    # --------------------------------------------------------
    # 6. Flow × concentration
    # --------------------------------------------------------

    data["flow_concentration_interaction"] = (
        flow * concentration
    )

    # --------------------------------------------------------
    # 7. Temperature × concentration
    # --------------------------------------------------------

    data["temperature_concentration_interaction"] = (
        inlet_temp * concentration
    )

    # --------------------------------------------------------
    # 8. Temperature × flow
    # --------------------------------------------------------

    data["temperature_flow_interaction"] = (
        inlet_temp * flow
    )

    # --------------------------------------------------------
    # 9. Length × flow
    # --------------------------------------------------------

    data["length_flow_interaction"] = (
        length * flow
    )

    # --------------------------------------------------------
    # 10. Length × concentration
    # --------------------------------------------------------

    data["length_concentration_interaction"] = (
        length * concentration
    )

    # --------------------------------------------------------
    # 11. Temperature × length
    # --------------------------------------------------------

    data["temperature_length_interaction"] = (
        inlet_temp * length
    )

    # --------------------------------------------------------
    # 12. Temperature ratio
    # --------------------------------------------------------

    data["temperature_ratio"] = (
        inlet_temp / (jacket_temp + 1e-8)
    )

    # --------------------------------------------------------
    # 13. Temperature sum
    # --------------------------------------------------------

    data["temperature_sum"] = (
        inlet_temp + jacket_temp
    )

    # --------------------------------------------------------
    # Final feature list
    # --------------------------------------------------------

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

    return data[feature_columns], feature_columns


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("FINAL EXTRATREES MODEL TRAINING")
    print("=" * 70)

    # --------------------------------------------------------
    # Create output directory
    # --------------------------------------------------------

    os.makedirs(MODEL_DIR, exist_ok=True)

    # --------------------------------------------------------
    # 1. Load training data
    # --------------------------------------------------------

    print("\n[1/7] Loading training dataset...")

    if not os.path.exists(TRAIN_PATH):
        print("ERROR: Training dataset not found:")
        print(TRAIN_PATH)
        sys.exit(1)

    df = pd.read_csv(TRAIN_PATH)

    print(f"Training Shape: {df.shape}")

    # --------------------------------------------------------
    # Validate target
    # --------------------------------------------------------

    target_column = "overall_yield"

    if target_column not in df.columns:
        print(f"ERROR: Target column '{target_column}' not found.")
        print("Available columns:")
        print(df.columns.tolist())
        sys.exit(1)

    # --------------------------------------------------------
    # Check missing values
    # --------------------------------------------------------

    missing = df.isnull().sum()

    if missing.sum() > 0:
        print("\nERROR: Missing values detected:")
        print(missing[missing > 0])
        sys.exit(1)

    print("Dataset validation: PASSED")

    # --------------------------------------------------------
    # 2. Feature engineering
    # --------------------------------------------------------

    print("\n[2/7] Creating engineered features...")

    X, feature_names = create_features(df)

    y = df[target_column]

    print(f"Feature count: {len(feature_names)}")
    print(f"Feature shape: {X.shape}")

    print("\nFinal features:")

    for i, feature in enumerate(feature_names, start=1):
        print(f"{i:2d}. {feature}")

    # --------------------------------------------------------
    # 3. Create model
    # --------------------------------------------------------

    print("\n[3/7] Creating tuned ExtraTrees model...")

    model = ExtraTreesRegressor(
        n_estimators=700,
        max_depth=12,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=1.0,
        random_state=42,
        n_jobs=-1
    )

    print("\nSelected hyperparameters:")
    print("n_estimators      : 700")
    print("max_depth         : 12")
    print("min_samples_split : 2")
    print("min_samples_leaf  : 1")
    print("max_features      : 1.0")
    print("random_state      : 42")

    # --------------------------------------------------------
    # 4. Cross-validation confirmation
    # --------------------------------------------------------

    print("\n[4/7] Running 5-fold cross-validation...")

    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    cv_scores = cross_val_score(
        model,
        X,
        y,
        scoring="neg_root_mean_squared_error",
        cv=kfold,
        n_jobs=-1
    )

    cv_rmse = -cv_scores

    print("\nCross-validation results:")
    print("----------------------------------------")

    for i, score in enumerate(cv_rmse, start=1):
        print(f"Fold {i}: RMSE = {score:.4f}")

    print("----------------------------------------")
    print(f"Mean RMSE : {cv_rmse.mean():.4f}")
    print(f"STD       : {cv_rmse.std():.4f}")

    # --------------------------------------------------------
    # 5. Train final model
    # --------------------------------------------------------

    print("\n[5/7] Training final ExtraTrees model...")

    model.fit(X, y)

    print("Model training completed.")

    # --------------------------------------------------------
    # 6. Training-set diagnostics
    # --------------------------------------------------------

    print("\n[6/7] Evaluating training fit...")

    train_predictions = model.predict(X)

    train_predictions = np.clip(
        train_predictions,
        0,
        100
    )

    train_rmse = np.sqrt(
        mean_squared_error(
            y,
            train_predictions
        )
    )

    train_mae = mean_absolute_error(
        y,
        train_predictions
    )

    train_r2 = r2_score(
        y,
        train_predictions
    )

    print("\nTraining metrics:")
    print("----------------------------------------")
    print(f"RMSE : {train_rmse:.4f}")
    print(f"MAE  : {train_mae:.4f}")
    print(f"R²   : {train_r2:.4f}")

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    })

    importance = importance.sort_values(
        "importance",
        ascending=False
    )

    print("\nFeature importance:")
    print("----------------------------------------")

    for _, row in importance.iterrows():
        print(
            f"{row['feature']:40s} "
            f"{row['importance']:.6f}"
        )

    # --------------------------------------------------------
    # 7. Save model
    # --------------------------------------------------------

    print("\n[7/7] Saving final model...")

    joblib.dump(
        model,
        MODEL_PATH
    )

    with open(FEATURE_PATH, "w") as f:
        json.dump(
            feature_names,
            f,
            indent=4
        )

    # Save feature importance
    importance_path = os.path.join(
        MODEL_DIR,
        "extratrees_feature_importance.csv"
    )

    importance.to_csv(
        importance_path,
        index=False
    )

    print("\n" + "=" * 70)
    print("EXTRATREES TRAINING COMPLETED")
    print("=" * 70)

    print("\nModel:")
    print(MODEL_PATH)

    print("\nFeatures:")
    print(FEATURE_PATH)

    print("\nFeature importance:")
    print(importance_path)

    print("\nFinal CV RMSE:")
    print(f"{cv_rmse.mean():.4f} +/- {cv_rmse.std():.4f}")

    print("\nBest tuned configuration:")
    print("700 trees, depth 12")

    print("=" * 70)


if __name__ == "__main__":
    main()