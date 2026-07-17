"""Q5. Building Linear Regression Model."""

from q20_helpers import build_ford_regression_pipeline


pipeline = build_ford_regression_pipeline()
model = pipeline["model"]
columns = pipeline["x_train"].columns

print("Model used:", pipeline["model_name"])
print("Training rows:", len(pipeline["x_train"]))
print("Intercept:", round(float(model.intercept_), 4))
print("\nFirst 10 coefficients:")
for column, coefficient in list(zip(columns, model.coef_))[:10]:
    print(f"{column}: {coefficient:.4f}")
