import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

df = pd.read_csv("data/raw/train_dataset.csv")

X = df.drop(columns=["overall_yield"])
y = df["overall_yield"]

# Same feature engineering used by your current model
X["flow_concentration_ratio"] = X["flow_rate_L_min"] / (X["concentration_mol_L"] + 1e-6)
X["length_flow_ratio"] = X["length_m"] / (X["flow_rate_L_min"] + 1e-6)
X["concentration_flow_ratio"] = X["concentration_mol_L"] / (X["flow_rate_L_min"] + 1e-6)

X["temperature_difference_K"] = (
    X["inlet_temperature_K"] - X["jacket_temperature_K"]
)

X["absolute_temperature_difference_K"] = (
    X["temperature_difference_K"].abs()
)

X["flow_concentration_interaction"] = (
    X["flow_rate_L_min"] * X["concentration_mol_L"]
)

X["temperature_concentration_interaction"] = (
    X["inlet_temperature_K"] * X["concentration_mol_L"]
)

X["temperature_flow_interaction"] = (
    X["inlet_temperature_K"] * X["flow_rate_L_min"]
)

X["length_flow_interaction"] = (
    X["length_m"] * X["flow_rate_L_min"]
)

X["length_concentration_interaction"] = (
    X["length_m"] * X["concentration_mol_L"]
)

X["temperature_length_interaction"] = (
    X["inlet_temperature_K"] * X["length_m"]
)

X["temperature_ratio"] = (
    X["inlet_temperature_K"] /
    (X["jacket_temperature_K"] + 1e-6)
)

X["temperature_sum"] = (
    X["inlet_temperature_K"] + X["jacket_temperature_K"]
)

seeds = [42, 123, 2024, 7, 99]

all_scores = []

for seed in seeds:

    kf = KFold(
        n_splits=5,
        shuffle=True,
        random_state=seed
    )

    scores = []

    for train_idx, val_idx in kf.split(X):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        model = CatBoostRegressor(
            iterations=400,
            depth=6,
            learning_rate=0.1,
            loss_function="RMSE",
            verbose=False,
            random_seed=seed
        )

        model.fit(X_train, y_train)

        pred = model.predict(X_val)

        rmse = np.sqrt(
            mean_squared_error(y_val, pred)
        )

        scores.append(rmse)

    mean_rmse = np.mean(scores)

    all_scores.append(mean_rmse)

    print(
        f"Seed {seed}: "
        f"RMSE = {mean_rmse:.4f}"
    )

print("\n==============================")
print("STABILITY RESULT")
print("==============================")

print(
    f"Average RMSE: {np.mean(all_scores):.4f}"
)

print(
    f"Best RMSE: {np.min(all_scores):.4f}"
)

print(
    f"Worst RMSE: {np.max(all_scores):.4f}"
)

print(
    f"Std Dev: {np.std(all_scores):.4f}"
)