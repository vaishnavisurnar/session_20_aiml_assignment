"""Q2. One-Hot Encoding."""

from q20_helpers import encode_features, split_features_target


X, _ = split_features_target()
categorical_columns = X.select_dtypes(exclude=["number"]).columns.tolist()
encoded_X = encode_features(X)

print("Categorical columns in X:", categorical_columns)
print("Shape before encoding:", X.shape)
print("Shape after encoding:", encoded_X.shape)
print("\nFirst 5 rows after encoding:")
print(encoded_X.head().to_string())
