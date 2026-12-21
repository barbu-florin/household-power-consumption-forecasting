import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def preprocess_data(
    df: pd.DataFrame,
    target_column: str = "global_active_power",
    max_forward_fill_hours: int = 6,
) -> pd.DataFrame:
    """Aggregate hourly and causally fill short gaps in features, not the target."""

    data_hourly = df.resample("h").mean()
    feature_columns = [
        column for column in data_hourly.columns if column != target_column
    ]
    if max_forward_fill_hours:
        data_hourly[feature_columns] = data_hourly[feature_columns].ffill(
            limit=max_forward_fill_hours
        )

    return data_hourly


def split_chronologically(
    df: pd.DataFrame,
    train_fraction: float = 0.7,
    validation_fraction: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a time-indexed DataFrame into ordered train, validation, and test sets."""

    train_end = int(len(df) * train_fraction)
    validation_end = int(len(df) * (train_fraction + validation_fraction))
    train = df.iloc[:train_end].copy()
    validation = df.iloc[train_end:validation_end].copy()
    test = df.iloc[validation_end:].copy()
    return train, validation, test


def scale_data(train, validation, test):
    """Scale datasets using statistics from training data only."""

    scaler = MinMaxScaler()

    train_scaled = scaler.fit_transform(train)
    validation_scaled = scaler.transform(validation)
    test_scaled = scaler.transform(test)

    return train_scaled, validation_scaled, test_scaled, scaler


def create_sequences(
    values: np.ndarray,
    lookback: int = 24,
    horizon: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate sliding-window forecasting sequences."""

    X, y = [], []

    for i in range(lookback, len(values) - horizon + 1):
        window = values[i - lookback:i]
        target = values[i:i + horizon]

        if not np.isfinite(window).all() or not np.isfinite(target).all():
            continue

        X.append(window)
        y.append(target)

    return np.asarray(X), np.asarray(y)
