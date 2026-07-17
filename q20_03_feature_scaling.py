"""Q3. Feature Scaling."""

from q20_helpers import NUMERIC_COLUMNS, encode_features, scale_numeric_columns, split_features_target


X, _ = split_features_target()
encoded_X = encode_features(X)
scaled_X, _, method = scale_numeric_columns(encoded_X)

print("Scaling method:", method)
print("Scaled numerical columns:", NUMERIC_COLUMNS)
print("\nFirst 5 rows of scaled features:")
print(scaled_X[NUMERIC_COLUMNS].head().round(4).to_string())
