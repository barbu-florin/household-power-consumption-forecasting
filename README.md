# Household Power Consumption Forecasting

This repository contains a reproducible notebook experiment that forecasts
household electricity consumption from the UCI Individual Household Electric
Power Consumption dataset.

## Experiment overview

The notebook preserves the one-hour-ahead baseline and adds direct forecasts
for the next 24 hours of `global_active_power` (kW). Both GRU and LSTM models
are tested with 24- and 168-hour input histories:

| Model | Input history | Forecast horizon |
|---|---:|---:|
| GRU | 24 hours | 1 hour and 24 hours |
| GRU | 168 hours (7 days) | 1 hour and 24 hours |
| LSTM | 24 hours | 1 hour and 24 hours |
| LSTM | 168 hours (7 days) | 1 hour and 24 hours |

The lookback is the past data supplied to a model; it is not the forecast
horizon. The notebook reports test MAE and RMSE, plots training and validation
loss, plots each forecast against actual values, and overlays all four
one-hour forecasts on their shared test timestamps. Multi-step results report
aggregate and per-lead errors and plot a complete 24-hour forecast for each
architecture and lookback. Aggregate metrics include overlapping rolling
forecast windows, and different lookbacks have different numbers of test
forecast origins; the final forecast plots show the same final 24 test hours.

## Repository contents

```text
configs/base.yaml                         Experiment settings
data/raw/household_power_consumption.txt  UCI source data
notebooks/main.ipynb                      End-to-end experiment
src/household_power_consumption_forecasting/
  data/                                   Loading and preprocessing
  models/                                 GRU and LSTM models and trainers
  evaluation/                             Test predictions and metrics
  utils/                                  Reproducibility and plotting helpers
```

## Requirements

- Python 3.12 or newer
- [Poetry](https://python-poetry.org/docs/#installation)
- The dataset file at `data/raw/household_power_consumption.txt` (included in
  this repository)

Training automatically uses CUDA when available through the installed PyTorch
build; CPU execution is also supported.

## Reproduce the experiment

### 1. Clone the repository

```bash
git clone https://github.com/barbu-florin/household-power-consumption-forecasting.git
cd household-power-consumption-forecasting
```

### 2. Install the project environment

```bash
poetry install
```

Register the environment as a Jupyter kernel:

```bash
poetry run python -m ipykernel install --user \
  --name household-power-consumption-forecasting \
  --display-name "Python (Household Power Forecasting)"
```

### 3. Check the dataset

The notebook expects this file:

```text
data/raw/household_power_consumption.txt
```

It is included in the repository. If it is missing from your checkout, download
the dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption),
extract `household_power_consumption.txt`, and place it in `data/raw/`.

### 4. Open and run the notebook

From the repository root, launch Jupyter:

```bash
poetry run jupyter notebook notebooks/main.ipynb
```

In the notebook, select the **Python (Household Power Forecasting)** kernel,
then choose **Restart Kernel and Run All Cells**. Run cells from top to bottom:
the later training, evaluation, and plotting cells depend on variables created
earlier in the notebook.

The training cells print per-epoch training and validation MSE, report when
validation loss improves and the best model weights are updated, and indicate
when early stopping occurs. After training, the notebook calculates test
MAE/RMSE and generates comparison plots.

## Configuration

Edit [`configs/base.yaml`](configs/base.yaml) to change the experiment. Current
settings are:

| Setting | Value |
|---|---:|
| Random seed | 42 |
| Raw data path | `data/raw/household_power_consumption.txt` |
| Target | `global_active_power` |
| Train / validation / test split | 70% / 15% / 15% |
| Lookback windows | 24 and 168 hours |
| Hidden size | 128 |
| Recurrent layers | 1 |
| Dropout | 0.0 |
| One-step forecast horizon | 1 hour |
| Multi-step forecast horizon | 24 hours |
| Training batch size | 256 |
| Learning rate | 0.001 |
| Maximum epochs | 50 |
| Early-stopping patience | 7 epochs |
| Evaluation batch size | 512 |
| Plot window | 168 hours |

The scaler is fitted on training data only. The chronological test split is
used for evaluation, not for gradient updates or early stopping.

## Recorded one-hour baseline results

The notebook currently contains the following recorded one-hour-ahead baseline
test metrics. They are provided as a reference, not a guarantee of identical
values on every software/hardware setup; run the new multi-step cells to
generate their metrics for your environment.

| Model | Test MAE (kW) | Test RMSE (kW) |
|---|---:|---:|
| GRU, 24-hour history | 0.3449 | 0.4759 |
| GRU, 168-hour history | 0.3181 | 0.4663 |
| LSTM, 24-hour history | 0.3343 | 0.4740 |
| LSTM, 168-hour history | 0.3346 | 0.4701 |

MAE is the average absolute error. RMSE is the square root of the average
squared error and penalizes larger errors more heavily. Lower values indicate
better performance.

## Dataset citation

> Hebrail, G. and Berard, A. (2006). *Individual Household Electric Power
> Consumption*. UCI Machine Learning Repository.
> [https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
