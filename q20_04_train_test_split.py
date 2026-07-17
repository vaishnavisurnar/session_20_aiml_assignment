"""Q4. Train-Test Split."""

from q20_helpers import build_ford_regression_pipeline


pipeline = build_ford_regression_pipeline()

print("test_size = 0.33")
print("random_state = 42")
print("X_train shape:", pipeline["x_train"].shape)
print("X_test shape:", pipeline["x_test"].shape)
print("y_train shape:", pipeline["y_train"].shape)
print("y_test shape:", pipeline["y_test"].shape)
