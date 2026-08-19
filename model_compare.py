import pandas as pd
import numpy as np

from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    HistGradientBoostingRegressor
)

from catboost import CatBoostRegressor


# ============================================================
# LOAD DATA
# ============================================================

df = pd.read_csv("data/raw/train_dataset.csv")

y = df["overall_yield"]

X = df.drop(columns=["overall_yield"]).copy()


# ============================================================
# FEATURE ENGINEERING
# ============================================================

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


# ============================================================
# MODELS
# ============================================================

models = {

    "CatBoost": CatBoostRegressor(
        iterations=353,
        depth=6,
        learning_rate=0.16002926696380068,
        l2_leaf_reg=13.885291515723626,
        bagging_temperature=4.11314217724706,
        random_strength=0.005302023515,
        loss_function="RMSE",
        random_seed=42,
        verbose=False
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=3,
        loss="huber",
        random_state=42
    ),

    "Hist Gradient Boosting": HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42
    )
}


# ============================================================
# CROSS VALIDATION
# ============================================================

kf = KFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []


print("=" * 70)
print("MODEL COMPARISON - 5 FOLD CROSS VALIDATION")
print("=" * 70)

for name, model in models.items():

    print("\n" + "-" * 70)
    print(name)
    print("-" * 70)

    maes = []
    rmses = []
    r2s = []

    for fold, (train_idx, val_idx) in enumerate(
        kf.split(X),
        start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        model.fit(
            X_train,
            y_train
        )

        pred = model.predict(X_val)

        # Physical yield range
        pred = np.clip(
            pred,
            0,
            100
        )

        mae = mean_absolute_error(
            y_val,
            pred
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_val,
                pred
            )
        )

        r2 = r2_score(
            y_val,
            pred
        )

        maes.append(mae)
        rmses.append(rmse)
        r2s.append(r2)

        print(
            f"Fold {fold}: "
            f"MAE={mae:.3f} | "
            f"RMSE={rmse:.3f} | "
            f"R2={r2:.3f}"
        )

    avg_mae = np.mean(maes)
    avg_rmse = np.mean(rmses)
    avg_r2 = np.mean(r2s)

    print(
        f"\nAverage: "
        f"MAE={avg_mae:.3f} | "
        f"RMSE={avg_rmse:.3f} | "
        f"R2={avg_r2:.3f}"
    )

    results.append({
        "Model": name,
        "MAE": avg_mae,
        "RMSE": avg_rmse,
        "R2": avg_r2
    })


# ============================================================
# FINAL COMPARISON
# ============================================================

result_df = pd.DataFrame(results)

result_df = result_df.sort_values(
    "R2",
    ascending=False
)

print("\n")
print("=" * 70)
print("FINAL MODEL RANKING")
print("=" * 70)

print(
    result_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

best = result_df.iloc[0]

print("\n")
print("=" * 70)
print("BEST MODEL")
print("=" * 70)

print("Model :", best["Model"])
print("MAE   :", round(best["MAE"], 4))
print("RMSE  :", round(best["RMSE"], 4))
print("R2    :", round(best["R2"], 4))

print("=" * 70)