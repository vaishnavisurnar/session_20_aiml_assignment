"""Q8. Saving the Model."""

from pathlib import Path

from q20_helpers import ROOT, build_ford_regression_pipeline, save_pickle_object


pipeline = build_ford_regression_pipeline()
model_file = ROOT / "LR_ford_car.pkl"
scaler_file = ROOT / "scaler.pkl"
columns_file = ROOT / "columns.pkl"

save_pickle_object(pipeline["model"], model_file)
save_pickle_object(pipeline["scaler"], scaler_file)
save_pickle_object(list(pipeline["x_train"].columns), columns_file)

print("Saved files:")
for path in [model_file, scaler_file, columns_file]:
    print(f"{path.name}: {Path(path).exists()}")
print("\nModel saved:", pipeline["model_name"])
print("Scaler saved:", pipeline["scaling_method"])
print("Number of saved columns:", len(pipeline["x_train"].columns))
