"""Q6. Making Predictions."""

import pandas as pd

from q20_helpers import build_ford_regression_pipeline


pipeline = build_ford_regression_pipeline()
y_pred = pipeline["y_pred"]
y_test = pipeline["y_test"].reset_index(drop=True)

comparison = pd.DataFrame(
    {
        "Actual Price": y_test.head(10).round(2),
        "Predicted Price": pd.Series(y_pred).head(10).round(2),
    }
)

print("First 10 predicted values compared with actual values:")
print(comparison.to_string(index=False))
