from collections.abc import Mapping, Sequence
from typing import Protocol

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes


class _ForecastData(Protocol):
    targets: np.ndarray
    predictions: np.ndarray


def plot_actual_vs_predictions(
    evaluation: object,
    test_split: pd.DataFrame,
    lookback: int,
    model_name: str,
    window_hours: int = 168,
) -> Axes:
    """Plot the most recent test-window actual and predicted values."""
    targets = np.asarray(evaluation.targets).reshape(-1)
    predictions = np.asarray(evaluation.predictions).reshape(-1)
    if len(targets) != len(predictions):
        raise ValueError("actual and predicted values must have the same length")

    timestamps = test_split.index[lookback : lookback + len(targets)]
    if len(timestamps) != len(targets):
        raise ValueError("Test timestamps do not align with evaluation targets")

    show_count = min(window_hours, len(timestamps))
    _, axis = plt.subplots(figsize=(12, 5))
    axis.plot(
        timestamps[-show_count:],
        targets[-show_count:],
        label="Actual",
        linewidth=1.5,
    )
    axis.plot(
        timestamps[-show_count:],
        predictions[-show_count:],
        label="Predicted",
        linewidth=1.2,
    )
    axis.set_title(f"{model_name}: Actual vs Predicted ({lookback}-Hour Lookback)")
    axis.set_xlabel("Time")
    axis.set_ylabel("Global active power (kW)")
    axis.legend()
    axis.grid(True, alpha=0.3)
    axis.figure.autofmt_xdate()
    axis.figure.tight_layout()
    return axis


def plot_multi_step_forecast(
    evaluation: _ForecastData,
    test_split: pd.DataFrame,
    lookback: int,
    model_name: str,
    sample_index: int = -1,
    forecast_origin_start: int | None = None,
) -> Axes:
    """Plot one complete multi-step forecast against its actual timestamps."""
    targets = np.asarray(evaluation.targets)
    predictions = np.asarray(evaluation.predictions)
    if targets.ndim != 2 or targets.shape != predictions.shape:
        raise ValueError(
            "multi-step actual and predicted values must have matching "
            "(samples, horizon) shapes"
        )
    if lookback < 0:
        raise ValueError("lookback must not be negative")
    if forecast_origin_start is not None and forecast_origin_start < 0:
        raise ValueError("forecast_origin_start must not be negative")
    if not len(targets):
        raise ValueError("at least one multi-step forecast is required")

    selected_index = sample_index
    if selected_index < 0:
        selected_index += len(targets)
    if selected_index < 0 or selected_index >= len(targets):
        raise IndexError("sample_index is outside the available forecasts")

    first_target = (
        lookback if forecast_origin_start is None else forecast_origin_start
    ) + selected_index
    last_target = first_target + targets.shape[1]
    if last_target > len(test_split.index):
        raise ValueError("forecast timestamps do not fit within the test split")
    timestamps = test_split.index[first_target:last_target]

    _, axis = plt.subplots(figsize=(12, 5))
    axis.plot(
        timestamps,
        targets[selected_index],
        label="Actual",
        linewidth=1.5,
    )
    axis.plot(
        timestamps,
        predictions[selected_index],
        label="Predicted",
        linewidth=1.2,
    )
    axis.set_title(f"{model_name}: Actual vs Predicted (Next {targets.shape[1]} Hours)")
    axis.set_xlabel("Time")
    axis.set_ylabel("Global active power (kW)")
    axis.legend()
    axis.grid(True, alpha=0.3)
    axis.figure.autofmt_xdate()
    axis.figure.tight_layout()
    return axis


def plot_forecast_comparison(
    forecasts: Mapping[str, tuple[_ForecastData, int]],
    test_split: pd.DataFrame,
    window_hours: int = 168,
) -> Axes:
    """Plot actual values and forecasts aligned to their common test timestamps."""
    if not forecasts:
        raise ValueError("at least one forecast is required")
    if window_hours <= 0:
        raise ValueError("window_hours must be positive")
    if not test_split.index.is_unique:
        raise ValueError("test timestamps must be unique")

    actual_series = []
    prediction_series = []
    for model_name, (evaluation, lookback) in forecasts.items():
        if lookback < 0:
            raise ValueError("lookback must not be negative")

        targets = np.asarray(evaluation.targets).reshape(-1)
        predictions = np.asarray(evaluation.predictions).reshape(-1)
        if len(targets) != len(predictions):
            raise ValueError(
                f"{model_name}: actual and predicted values must have equal lengths"
            )
        if not np.isfinite(targets).all() or not np.isfinite(predictions).all():
            raise ValueError(f"{model_name}: forecasts must contain finite values")

        timestamps = test_split.index[lookback : lookback + len(targets)]
        if len(timestamps) != len(targets):
            raise ValueError(f"{model_name}: test timestamps do not align with results")

        actual_series.append(pd.Series(targets, index=timestamps, name=model_name))
        prediction_series.append(
            pd.Series(predictions, index=timestamps, name=model_name)
        )

    aligned_actuals = pd.concat(actual_series, axis=1, join="inner").sort_index()
    aligned_predictions = pd.concat(
        prediction_series, axis=1, join="inner"
    ).sort_index()
    if aligned_actuals.empty:
        raise ValueError("forecasts have no shared test timestamps")

    actual_values = aligned_actuals.iloc[:, 0].to_numpy()
    if not np.allclose(aligned_actuals.to_numpy(), actual_values[:, np.newaxis]):
        raise ValueError("forecasts do not share the same actual target values")

    show_count = min(window_hours, len(aligned_actuals))
    timestamps = aligned_actuals.index[-show_count:]
    _, axis = plt.subplots(figsize=(14, 6))
    axis.plot(
        timestamps,
        actual_values[-show_count:],
        label="Actual",
        color="black",
        linewidth=2,
        zorder=5,
    )

    color_map = plt.get_cmap("tab10")
    for index, model_name in enumerate(aligned_predictions.columns):
        axis.plot(
            timestamps,
            aligned_predictions[model_name].to_numpy()[-show_count:],
            label=model_name,
            color=color_map(index % color_map.N),
            linewidth=1.2,
            alpha=0.9,
        )

    axis.set_title("Model Forecasts on Shared Test Hours")
    axis.set_xlabel("Time")
    axis.set_ylabel("Global active power (kW)")
    axis.legend()
    axis.grid(True, alpha=0.3)
    axis.figure.autofmt_xdate()
    axis.figure.tight_layout()
    return axis


def plot_training_history(
    history: Mapping[str, Sequence[float]],
    model_name: str,
) -> Axes:
    """Plot training and validation loss from a model history."""
    train_loss = np.asarray(history["train_loss"], dtype=float)
    validation_loss = np.asarray(history["validation_loss"], dtype=float)
    epochs = np.arange(1, max(len(train_loss), len(validation_loss)) + 1)

    _, axis = plt.subplots(figsize=(10, 4))
    axis.plot(epochs[: len(train_loss)], train_loss, label="Training loss")
    axis.plot(
        epochs[: len(validation_loss)],
        validation_loss,
        label="Validation loss",
    )
    axis.set_title(f"{model_name}: Training and Validation Loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.legend()
    axis.grid(True, alpha=0.3)
    axis.figure.tight_layout()
    return axis


def plot_metric_comparison(
    comparison: pd.DataFrame,
    metric: str,
    model_column: str = "Model",
) -> Axes:
    """Plot one metric from a model-comparison table."""
    if model_column not in comparison or metric not in comparison:
        raise ValueError("comparison table is missing the model or metric column")

    _, axis = plt.subplots(figsize=(10, 4))
    axis.bar(comparison[model_column], comparison[metric])
    axis.set_title(f"{metric} Comparison")
    axis.set_xlabel("Model")
    axis.set_ylabel(metric)
    axis.tick_params(axis="x", rotation=30)
    axis.grid(True, axis="y", alpha=0.3)
    axis.figure.tight_layout()
    return axis
