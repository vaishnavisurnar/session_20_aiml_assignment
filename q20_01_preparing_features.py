"""Q1. Preparing Features."""

from q20_helpers import split_features_target, load_clean_ford_data


df = load_clean_ford_data()
X, Y = split_features_target(df)

print("Cleaned Ford dataset shape:", df.shape)
print("Independent Features X shape:", X.shape)
print("Dependent Feature Y shape:", Y.shape)
print("\nColumns in X:")
print(list(X.columns))
print("\nFirst 5 target values:")
print(Y.head().to_string(index=False))
