import pandas as pd
import numpy as np

from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. LOAD DATA
# ============================================================

print("=" * 60)
print("5-FOLD CROSS VALIDATION")
print("=" * 60)

df = pd.read_csv("data/raw/train_dataset.csv")

print("Dataset shape:", df.shape)

y = df["overall_yield"].copy()

X = df.drop(columns=["overall_yield"]).copy()


# ============================================================
# 2. CREATE THE SAME ENGINEERED FEATURES
# ============================================================

print("\nCreating engineered features...")

X["flow_concentration_ratio"] = (
    X["flow_rate_L_min"] /
    (X["concentration_mol_L"] + 1e-6)
)

X["length_flow_ratio"] = (
    X["length_m"] /
    (X["flow_rate_L_min"] + 1e-6)
)

X["concentration_flow_ratio"] = (
    X["concentration_mol_L"] /
    (X["flow_rate_L_min"] + 1e-6)
)

X["temperature_difference_K"] = (
    X["inlet_temperature_K"] -
    X["jacket_temperature_K"]
)

X["absolute_temperature_difference_K"] = abs(
    X["inlet_temperature_K"] -
    X["jacket_temperature_K"]
)

X["flow_concentration_interaction"] = (
    X["flow_rate_L_min"] *
    X["concentration_mol_L"]
)

X["temperature_concentration_interaction"] = (
    X["inlet_temperature_K"] *
    X["concentration_mol_L"]
)

X["temperature_flow_interaction"] = (
    X["inlet_temperature_K"] *
    X["flow_rate_L_min"]
)

X["length_flow_interaction"] = (
    X["length_m"] *
    X["flow_rate_L_min"]
)

X["length_concentration_interaction"] = (
    X["length_m"] *
    X["concentration_mol_L"]
)

X["temperature_length_interaction"] = (
    X["inlet_temperature_K"] *
    X["length_m"]
)

X["temperature_ratio"] = (
    X["inlet_temperature_K"] /
    (X["jacket_temperature_K"] + 1e-6)
)

X["temperature_sum"] = (
    X["inlet_temperature_K"] +
    X["jacket_temperature_K"]
)


# ============================================================
# 3. SELECT MODEL FEATURES
# ============================================================

features = [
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

X = X[features]


print("Features:", X.shape[1])
print("Samples:", X.shape[0])


# ============================================================
# 4. 5-FOLD CROSS VALIDATION
# ============================================================

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

mae_scores = []
rmse_scores = []
r2_scores = []


for fold, (train_index, val_index) in enumerate(
    kf.split(X),
    start=1
):

    print("\n" + "-" * 60)
    print(f"FOLD {fold}")
    print("-" * 60)

    X_train = X.iloc[train_index]
    X_val = X.iloc[val_index]

    y_train = y.iloc[train_index]
    y_val = y.iloc[val_index]

    # Same CatBoost settings used for your final model
    model = CatBoostRegressor(
        iterations=353,
        depth=6,
        learning_rate=0.16002926696380068,
        l2_leaf_reg=13.885291515723626,
        bagging_temperature=4.11314217724706,
        random_strength=0.005302023515,
        loss_function="RMSE",
        random_seed=42,
        verbose=False
    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(X_val)

    # Yield cannot physically be below 0 or above 100
    predictions = np.clip(
        predictions,
        0,
        100
    )

    mae = mean_absolute_error(
        y_val,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_val,
            predictions
        )
    )

    r2 = r2_score(
        y_val,
        predictions
    )

    mae_scores.append(mae)
    rmse_scores.append(rmse)
    r2_scores.append(r2)

    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")


# ============================================================
# 5. FINAL RESULTS
# ============================================================

print("\n")
print("=" * 60)
print("FINAL CROSS-VALIDATION RESULTS")
print("=" * 60)

print("\nIndividual Fold Results:")

for i in range(5):
    print(
        f"Fold {i+1}: "
        f"MAE={mae_scores[i]:.4f}, "
        f"RMSE={rmse_scores[i]:.4f}, "
        f"R2={r2_scores[i]:.4f}"
    )


print("\nAverage Results:")

print(
    f"Average MAE  : {np.mean(mae_scores):.4f}"
)

print(
    f"Average RMSE : {np.mean(rmse_scores):.4f}"
)

print(
    f"Average R2   : {np.mean(r2_scores):.4f}"
)

print(
    f"R2 Std Dev   : {np.std(r2_scores):.4f}"
)


# ============================================================
# 6. INTERPRETATION
# ============================================================

average_r2 = np.mean(r2_scores)

print("\n")
print("=" * 60)
print("MODEL ASSESSMENT")
print("=" * 60)

if average_r2 >= 0.85:
    print("RESULT: VERY GOOD")
    print("The model generalizes well.")
elif average_r2 >= 0.75:
    print("RESULT: GOOD")
    print("The model is reasonable but could potentially be improved.")
elif average_r2 >= 0.65:
    print("RESULT: MODERATE")
    print("Further tuning is recommended.")
else:
    print("RESULT: WEAK")
    print("The model needs significant improvement.")

print("=" * 60)