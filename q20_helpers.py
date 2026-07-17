"""Shared helpers for Session 20 AIML model-building assignment."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
FORD_DATA_FILE = ROOT / "ford_car_dataset.csv"
HEART_DATA_FILE = ROOT / "heart.csv"
TARGET_COLUMN = "price"
NUMERIC_COLUMNS = ["year", "mileage", "tax", "mpg", "engineSize"]


@dataclass
class ManualStandardScaler:
    """Small StandardScaler-compatible fallback used when sklearn is unavailable."""

    mean_: pd.Series | None = None
    scale_: pd.Series | None = None

    def fit(self, data: pd.DataFrame) -> "ManualStandardScaler":
        self.mean_ = data.mean()
        scale = data.std(ddof=0)
        self.scale_ = scale.replace(0, 1)
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("Scaler must be fitted before transform.")
        return (data - self.mean_) / self.scale_

    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        self.fit(data)
        return self.transform(data)


class ManualLinearRegression:
    """LinearRegression-compatible model solved with least squares."""

    def __init__(self) -> None:
        self.intercept_: float = 0.0
        self.coef_: np.ndarray | None = None

    def fit(self, x_train: pd.DataFrame, y_train: pd.Series) -> "ManualLinearRegression":
        matrix = np.c_[np.ones(len(x_train)), x_train.to_numpy(dtype=float)]
        values = y_train.to_numpy(dtype=float)
        weights = np.linalg.lstsq(matrix, values, rcond=None)[0]
        self.intercept_ = float(weights[0])
        self.coef_ = weights[1:]
        return self

    def predict(self, x_test: pd.DataFrame) -> np.ndarray:
        if self.coef_ is None:
            raise ValueError("Model must be fitted before prediction.")
        return x_test.to_numpy(dtype=float).dot(self.coef_) + self.intercept_


class ManualLogisticRegression:
    """Simple binary logistic regression fallback for the optional task."""

    def __init__(self, learning_rate: float = 0.1, iterations: int = 2500) -> None:
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.intercept_: float = 0.0
        self.coef_: np.ndarray | None = None

    @staticmethod
    def _sigmoid(values: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(values, -500, 500)))

    def fit(self, x_train: pd.DataFrame, y_train: pd.Series) -> "ManualLogisticRegression":
        x_values = x_train.to_numpy(dtype=float)
        y_values = y_train.to_numpy(dtype=float)
        weights = np.zeros(x_values.shape[1])
        bias = 0.0

        for _ in range(self.iterations):
            predictions = self._sigmoid(x_values.dot(weights) + bias)
            error = predictions - y_values
            weights -= self.learning_rate * x_values.T.dot(error) / len(x_values)
            bias -= self.learning_rate * error.mean()

        self.coef_ = weights
        self.intercept_ = float(bias)
        return self

    def predict_proba(self, x_test: pd.DataFrame) -> np.ndarray:
        if self.coef_ is None:
            raise ValueError("Model must be fitted before prediction.")
        probabilities = self._sigmoid(x_test.to_numpy(dtype=float).dot(self.coef_) + self.intercept_)
        return np.c_[1 - probabilities, probabilities]

    def predict(self, x_test: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(x_test)[:, 1] >= 0.5).astype(int)


def load_clean_ford_data() -> pd.DataFrame:
    """Load the cleaned Ford dataset used in Session 18."""
    return pd.read_csv(FORD_DATA_FILE).drop_duplicates().reset_index(drop=True)


def split_features_target(df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Separate independent features X and dependent target y."""
    data = load_clean_ford_data() if df is None else df.copy()
    return data.drop(columns=[TARGET_COLUMN]), data[TARGET_COLUMN]


def encode_features(x_data: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical columns and convert encoded values to integers."""
    return pd.get_dummies(x_data).astype(int)


def scale_numeric_columns(x_data: pd.DataFrame) -> tuple[pd.DataFrame, object, str]:
    """Scale numeric Ford columns using sklearn when available, else a manual scaler."""
    scaled = x_data.copy()
    try:
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        scaled[NUMERIC_COLUMNS] = scaler.fit_transform(scaled[NUMERIC_COLUMNS])
        method = "sklearn StandardScaler"
    except ModuleNotFoundError:
        scaler = ManualStandardScaler()
        scaled[NUMERIC_COLUMNS] = scaler.fit_transform(scaled[NUMERIC_COLUMNS])
        method = "manual StandardScaler fallback"
    return scaled, scaler, method


def train_test_split_data(
    x_data: pd.DataFrame,
    y_data: pd.Series,
    test_size: float = 0.33,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Use sklearn train_test_split when available, else deterministic shuffled split."""
    try:
        from sklearn.model_selection import train_test_split

        return train_test_split(x_data, y_data, test_size=test_size, random_state=random_state)
    except ModuleNotFoundError:
        rng = np.random.default_rng(random_state)
        indices = np.arange(len(x_data))
        rng.shuffle(indices)
        test_count = int(np.ceil(len(indices) * test_size))
        test_indices = indices[:test_count]
        train_indices = indices[test_count:]
        return (
            x_data.iloc[train_indices].reset_index(drop=True),
            x_data.iloc[test_indices].reset_index(drop=True),
            y_data.iloc[train_indices].reset_index(drop=True),
            y_data.iloc[test_indices].reset_index(drop=True),
        )


def build_ford_regression_pipeline() -> dict[str, object]:
    """Prepare data, train the linear regression model, and return all artifacts."""
    data = load_clean_ford_data()
    x_raw, y = split_features_target(data)
    x_encoded = encode_features(x_raw)
    x_scaled, scaler, scaling_method = scale_numeric_columns(x_encoded)
    x_train, x_test, y_train, y_test = train_test_split_data(x_scaled, y)

    try:
        from sklearn.linear_model import LinearRegression

        model = LinearRegression()
        model_name = "sklearn LinearRegression"
    except ModuleNotFoundError:
        model = ManualLinearRegression()
        model_name = "manual least-squares LinearRegression fallback"

    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    return {
        "data": data,
        "x_raw": x_raw,
        "y": y,
        "x_encoded": x_encoded,
        "x_scaled": x_scaled,
        "scaler": scaler,
        "scaling_method": scaling_method,
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "model": model,
        "model_name": model_name,
        "y_pred": y_pred,
    }


def r2_score_manual(y_true: pd.Series, y_pred: np.ndarray) -> float:
    """Calculate R-squared score."""
    true_values = y_true.to_numpy(dtype=float)
    ss_res = np.sum((true_values - y_pred) ** 2)
    ss_tot = np.sum((true_values - true_values.mean()) ** 2)
    return float(1 - ss_res / ss_tot)


def save_pickle_object(obj: object, path: Path) -> None:
    """Save model artifacts with joblib when present, else pickle."""
    try:
        import joblib

        joblib.dump(obj, path)
    except ModuleNotFoundError:
        with path.open("wb") as file:
            pickle.dump(obj, file)


def load_heart_data() -> pd.DataFrame:
    """Load the Assignment 19 heart dataset."""
    return pd.read_csv(HEART_DATA_FILE)


def build_optional_heart_model() -> dict[str, object]:
    """Build an optional classification model using the Assignment 19 dataset."""
    data = load_heart_data().drop_duplicates().reset_index(drop=True)
    target = "target" if "target" in data.columns else data.columns[-1]
    x_data = data.drop(columns=[target])
    y_data = data[target]
    x_encoded = pd.get_dummies(x_data).astype(float)

    x_scaled, scaler, scaling_method = scale_optional_features(x_encoded)
    x_train, x_test, y_train, y_test = train_test_split_data(x_scaled, y_data, test_size=0.25)

    try:
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(max_iter=1000)
        model_name = "sklearn LogisticRegression"
    except ModuleNotFoundError:
        model = ManualLogisticRegression()
        model_name = "manual LogisticRegression fallback"

    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    accuracy = float((predictions == y_test.to_numpy()).mean())
    return {
        "data": data,
        "target": target,
        "x_encoded": x_encoded,
        "x_scaled": x_scaled,
        "scaler": scaler,
        "scaling_method": scaling_method,
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "model": model,
        "model_name": model_name,
        "predictions": predictions,
        "accuracy": accuracy,
    }


def scale_optional_features(x_data: pd.DataFrame) -> tuple[pd.DataFrame, object, str]:
    """Scale optional dataset features."""
    try:
        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()
        values = scaler.fit_transform(x_data)
        method = "sklearn StandardScaler"
    except ModuleNotFoundError:
        scaler = ManualStandardScaler()
        values = scaler.fit_transform(x_data)
        method = "manual StandardScaler fallback"
    return pd.DataFrame(values, columns=x_data.columns), scaler, method
