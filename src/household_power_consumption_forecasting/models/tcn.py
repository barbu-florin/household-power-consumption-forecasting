from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class _CausalConv1d(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        kernel_size: int,
        dilation: int,
    ) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            input_channels,
            output_channels,
            kernel_size=kernel_size,
            padding=self.padding,
            dilation=dilation,
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        output = self.conv(values)
        if self.padding:
            output = output[..., : -self.padding]
        return output


class _TemporalBlock(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.conv1 = _CausalConv1d(
            input_channels,
            output_channels,
            kernel_size,
            dilation,
        )
        self.conv2 = _CausalConv1d(
            output_channels,
            output_channels,
            kernel_size,
            dilation,
        )
        self.dropout = nn.Dropout(dropout)
        self.residual = (
            nn.Identity()
            if input_channels == output_channels
            else nn.Conv1d(input_channels, output_channels, kernel_size=1)
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        output = self.dropout(torch.relu(self.conv1(values)))
        output = self.dropout(torch.relu(self.conv2(output)))
        return torch.relu(output + self.residual(values))


class TCNForecaster(nn.Module):
    """Forecast a target horizon from multivariate input sequences."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        horizon: int = 1,
        num_levels: int = 6,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if (
            input_size <= 0
            or hidden_size <= 0
            or horizon <= 0
            or num_levels <= 0
            or kernel_size <= 0
        ):
            raise ValueError(
                "input_size, hidden_size, horizon, num_levels, and kernel_size "
                "must be positive"
            )
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in the range [0, 1)")

        blocks = []
        in_channels = input_size
        for level in range(num_levels):
            blocks.append(
                _TemporalBlock(
                    input_channels=in_channels,
                    output_channels=hidden_size,
                    kernel_size=kernel_size,
                    dilation=2**level,
                    dropout=dropout,
                )
            )
            in_channels = hidden_size

        self.network = nn.Sequential(*blocks)
        self.output_layer = nn.Linear(hidden_size, horizon)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        features = self.network(values.transpose(1, 2))
        return self.output_layer(features[:, :, -1]).unsqueeze(-1)


def train_tcn_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    *,
    hidden_size: int = 64,
    num_levels: int = 6,
    kernel_size: int = 3,
    dropout: float = 0.0,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    epochs: int = 50,
    patience: int = 8,
    device: str | torch.device | None = None,
) -> tuple[TCNForecaster, dict[str, list[float]]]:
    """Train a TCN using training data and validation-based early stopping."""
    splits = (
        ("training", np.asarray(X_train), np.asarray(y_train)),
        ("validation", np.asarray(X_validation), np.asarray(y_validation)),
    )
    expected_features: int | None = None
    expected_horizon: int | None = None

    for name, features, targets in splits:
        if features.ndim != 3 or targets.ndim != 3:
            raise ValueError(
                f"{name} features and targets must have shapes "
                "(samples, time steps, features) and (samples, horizon, 1)"
            )
        if features.shape[0] == 0 or targets.shape[0] == 0:
            raise ValueError(f"{name} dataset must contain at least one sequence")
        if features.shape[0] != targets.shape[0] or targets.shape[2] != 1:
            raise ValueError(f"{name} targets must contain one value per sequence")
        if not np.isfinite(features).all() or not np.isfinite(targets).all():
            raise ValueError(f"{name} features and targets must be finite")

        if expected_features is None:
            expected_features = features.shape[2]
            expected_horizon = targets.shape[1]
        elif (
            features.shape[2] != expected_features
            or targets.shape[1] != expected_horizon
        ):
            raise ValueError("training and validation sequence shapes must match")

    assert expected_features is not None
    assert expected_horizon is not None

    if batch_size <= 0 or epochs <= 0 or patience <= 0:
        raise ValueError("batch_size, epochs, and patience must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    train_dataset = TensorDataset(
        torch.as_tensor(X_train, dtype=torch.float32),
        torch.as_tensor(y_train, dtype=torch.float32),
    )
    validation_dataset = TensorDataset(
        torch.as_tensor(X_validation, dtype=torch.float32),
        torch.as_tensor(y_validation, dtype=torch.float32),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    model = TCNForecaster(
        input_size=expected_features,
        hidden_size=hidden_size,
        horizon=expected_horizon,
        num_levels=num_levels,
        kernel_size=kernel_size,
        dropout=dropout,
    )
    selected_device = torch.device(
        device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.to(selected_device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = {"train_loss": [], "validation_loss": []}
    best_validation_loss = float("inf")
    best_state = deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_total = 0.0
        for batch_features, batch_targets in train_loader:
            batch_features = batch_features.to(selected_device)
            batch_targets = batch_targets.to(selected_device)

            optimizer.zero_grad(set_to_none=True)
            predictions = model(batch_features)
            loss = criterion(predictions, batch_targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("training produced a non-finite loss")
            loss.backward()
            optimizer.step()
            train_loss_total += loss.item() * len(batch_features)

        model.eval()
        validation_loss_total = 0.0
        with torch.no_grad():
            for batch_features, batch_targets in validation_loader:
                batch_features = batch_features.to(selected_device)
                batch_targets = batch_targets.to(selected_device)
                loss = criterion(model(batch_features), batch_targets)
                if not torch.isfinite(loss):
                    raise FloatingPointError("validation produced a non-finite loss")
                validation_loss_total += loss.item() * len(batch_features)

        train_loss = train_loss_total / len(train_dataset)
        validation_loss = validation_loss_total / len(validation_dataset)
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
            status = "best"
        else:
            epochs_without_improvement += 1
            status = f"no improvement ({epochs_without_improvement}/{patience})"

        print(
            f"TCN epoch {epoch}/{epochs} - "
            f"train loss: {train_loss:.6f}, "
            f"validation loss: {validation_loss:.6f} [{status}]"
        )
        if epochs_without_improvement >= patience:
            print(f"TCN early stopping at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    model.eval()
    return model, history
