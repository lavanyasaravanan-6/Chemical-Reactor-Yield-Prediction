import pandas as pd
from pathlib import Path

# ==================================================
# PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = BASE_DIR / "data" / "train_dataset.csv"
TEST_PATH = BASE_DIR / "data" / "test_dataset.csv"

OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# LOAD DATA
# ==================================================

train = pd.read_csv(TRAIN_PATH)
test = pd.read_csv(TEST_PATH)

print("="*60)
print("FEATURE ENGINEERING")
print("="*60)

# ==================================================
# FUNCTION
# ==================================================

def create_features(df):

    df = df.copy()

    # 1. Temperature difference
    df["delta_T"] = (
        df["jacket_temperature_K"]
        - df["inlet_temperature_K"]
    )

    # 2. Residence-time proxy
    df["length_flow_ratio"] = (
        df["length_m"]
        / df["flow_rate_L_min"]
    )

    # 3. Temperature interaction
    df["temp_interaction"] = (
        df["inlet_temperature_K"]
        * df["jacket_temperature_K"]
    )

    # 4. Residence × inlet temperature
    df["residence_temp"] = (
        df["length_flow_ratio"]
        * df["inlet_temperature_K"]
    )

    # 5. Residence × jacket temperature
    df["residence_jacket"] = (
        df["length_flow_ratio"]
        * df["jacket_temperature_K"]
    )

    # 6. Arrhenius-style inverse temperature
    df["inv_inlet_temp"] = (
        1 / df["inlet_temperature_K"]
    )

    df["inv_jacket_temp"] = (
        1 / df["jacket_temperature_K"]
    )

    return df

# ==================================================
# CREATE FEATURES
# ==================================================

train = create_features(train)
test = create_features(test)

print("\nTrain shape :", train.shape)
print("Test shape  :", test.shape)

print("\nColumns:")
print(train.columns.tolist())

# ==================================================
# SAVE
# ==================================================

train.to_csv(
    OUTPUT_DIR / "train_engineered.csv",
    index=False
)

test.to_csv(
    OUTPUT_DIR / "test_engineered.csv",
    index=False
)

print("\nFiles saved successfully!")

print(OUTPUT_DIR / "train_engineered.csv")
print(OUTPUT_DIR / "test_engineered.csv")