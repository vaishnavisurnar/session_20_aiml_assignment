"""Optional Task. ML model using the Assignment 19 dataset."""

import pandas as pd

from q20_helpers import ROOT, build_optional_heart_model, save_pickle_object


pipeline = build_optional_heart_model()
model_file = ROOT / "optional_heart_model.pkl"
scaler_file = ROOT / "optional_heart_scaler.pkl"
columns_file = ROOT / "optional_heart_columns.pkl"

save_pickle_object(pipeline["model"], model_file)
save_pickle_object(pipeline["scaler"], scaler_file)
save_pickle_object(list(pipeline["x_train"].columns), columns_file)

comparison = pd.DataFrame(
    {
        "Actual": pipeline["y_test"].reset_index(drop=True).head(10),
        "Predicted": pd.Series(pipeline["predictions"]).head(10),
    }
)

print("Dataset used: heart.csv")
print("Target column:", pipeline["target"])
print("Dataset shape:", pipeline["data"].shape)
print("Model used:", pipeline["model_name"])
print("Scaler used:", pipeline["scaling_method"])
print("X_train shape:", pipeline["x_train"].shape)
print("X_test shape:", pipeline["x_test"].shape)
print("Accuracy:", round(pipeline["accuracy"], 4))
print("\nFirst 10 actual vs predicted values:")
print(comparison.to_string(index=False))
print("\nSaved files:")
print(model_file.name)
print(scaler_file.name)
print(columns_file.name)
