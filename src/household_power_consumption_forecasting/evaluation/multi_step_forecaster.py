from collections.abc import Sequence

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from torch import nn

from household_power_consumption_forecasting.evaluation.forecaster import (
    ForecastEvaluation,
    evaluate_forecaster,
)


def evaluate_multi_step_forecaster(
    model: nn.Module,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler: MinMaxScaler,
    feature_columns: Sequence[str],
    target_column: str = "global_active_power",
    batch_size: int = 512,
) -> ForecastEvaluation:
    """Evaluate direct multi-step forecasts and retain sample-by-horizon shape."""
    targets = np.asarray(y_test)
    if targets.ndim != 3 or targets.shape[1] <= 1 or targets.shape[2] != 1:
        raise ValueError(
            "multi-step targets must have shape (samples, horizon, 1) "
            "with horizon greater than one"
        )

    evaluation = evaluate_forecaster(
        model=model,
        X_test=X_test,
        y_test=targets,
        scaler=scaler,
        feature_columns=feature_columns,
        target_column=target_column,
        batch_size=batch_size,
    )
    expected_shape = targets.shape[:2]
    return ForecastEvaluation(
        targets=evaluation.targets.reshape(expected_shape),
        predictions=evaluation.predictions.reshape(expected_shape),
        mae=evaluation.mae,
        rmse=evaluation.rmse,
    )
