from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch import nn


@dataclass(frozen=True)
class ForecastEvaluation:
    targets: np.ndarray
    predictions: np.ndarray
    mae: float
    rmse: float


def evaluate_forecaster(
    model: nn.Module,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler: MinMaxScaler,
    feature_columns: Sequence[str],
    target_column: str = "global_active_power",
    batch_size: int = 512,
) -> ForecastEvaluation:
    """Generate test forecasts, inverse-scale them, and calculate MAE and RMSE."""
    features = np.asarray(X_test)
    scaled_targets = np.asarray(y_test)

    target_index = feature_columns.index(target_column)
    device = next(model.parameters()).device
    prediction_batches = []

    model.eval()
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.as_tensor(
                features[start : start + batch_size],
                dtype=torch.float32,
                device=device,
            )
            batch_predictions = model(batch)
            expected_shape = (
                len(batch),
                scaled_targets.shape[1],
                scaled_targets.shape[2],
            )
            if tuple(batch_predictions.shape) != expected_shape:
                raise ValueError(
                    "model predictions must match the target shape; "
                    f"expected {expected_shape}, got {tuple(batch_predictions.shape)}"
                )
            if not torch.isfinite(batch_predictions).all():
                raise FloatingPointError("evaluation produced non-finite predictions")
            prediction_batches.append(batch_predictions.cpu().numpy())

    scaled_predictions = np.concatenate(prediction_batches).reshape(-1)
    scaled_targets = scaled_targets.reshape(-1)
    values_by_feature = np.zeros((len(scaled_targets), len(feature_columns)))
    predictions_by_feature = np.zeros((len(scaled_predictions), len(feature_columns)))
    values_by_feature[:, target_index] = scaled_targets
    predictions_by_feature[:, target_index] = scaled_predictions

    targets = scaler.inverse_transform(values_by_feature)[:, target_index]
    predictions = scaler.inverse_transform(predictions_by_feature)[:, target_index]
    mae = float(np.mean(np.abs(predictions - targets)))
    rmse = float(np.sqrt(np.mean((predictions - targets) ** 2)))

    return ForecastEvaluation(
        targets=targets,
        predictions=predictions,
        mae=mae,
        rmse=rmse,
    )
