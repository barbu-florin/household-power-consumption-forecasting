# Household Power Consumption Forecasting

This repository contains a reproducible notebook experiment that forecasts
household electricity consumption from the UCI Individual Household Electric
Power Consumption dataset.

## Experiment overview

The primary notebook experiment predicts the next 24 hourly values of
`global_active_power` (kW) directly, comparing GRU, LSTM, TCN, and CNN-LSTM
models with 24- and 168-hour input histories. Persistence and repeat-yesterday
profile forecasts serve as non-neural baselines:

| Model | Input history | Forecast horizon |
|---|---:|---:|
| GRU, LSTM, TCN, CNN-LSTM | 24 hours | 24 hours |
| GRU, LSTM, TCN, CNN-LSTM | 168 hours (7 days) | 24 hours |
| Persistence (last observed value) | N/A | 24 hours |
| Repeat yesterday's profile | Previous 24 hours | 24 hours |

The lookback is the past data supplied to a model; it is not the forecast
horizon. All multi-step models and baselines are evaluated on the same test
forecast origins: the 24-hour-history runs omit the first 144 test windows so
their forecast origins match the 168-hour-history runs. Both histories are
scored at 4,998 common origins. The notebook reports aggregate MAE/RMSE and
MAE by forecast lead, plots training and validation loss, and plots complete
24-hour forecasts against actual values.

## Recorded direct 24-hour test results

The following values are from the completed notebook run. Lower is better;
MAE and RMSE are in kW. The baselines repeat the most recently observed value
or the previous day's 24-hour profile, respectively.

| Model | Input history | MAE (kW) | RMSE (kW) |
|---|---:|---:|---:|
| GRU | 24 hours | 0.4461 | 0.5962 |
| GRU | 168 hours (7 days) | 0.4395 | 0.5832 |
| LSTM | 24 hours | 0.4510 | 0.5961 |
| LSTM | 168 hours (7 days) | 0.4416 | 0.5797 |
| TCN | 24 hours | 0.4612 | 0.6039 |
| TCN | 168 hours (7 days) | 0.4313 | 0.5832 |
| CNN-LSTM | 24 hours | 0.4481 | 0.5976 |
| CNN-LSTM | 168 hours (7 days) | 0.4417 | 0.5940 |
| Persistence (last value) | N/A | 0.6591 | 0.9198 |
| Repeat yesterday's profile | Previous 24 hours | 0.4898 | 0.7418 |

In this run, the 168-hour TCN has the lowest MAE and the 168-hour LSTM has the
lowest RMSE. All eight neural configurations outperform both naïve baselines
on aggregate MAE and RMSE. These results come from one chronological holdout
and one seed; they do not establish statistical significance or performance
on other households.

## Repository contents

```text
configs/base.yaml                         Experiment settings
data/raw/household_power_consumption.txt  UCI source data
notebooks/main.ipynb                      End-to-end experiment
docs/technical_report.docx                 Project methods and results
docs/household_power_forecasting_presentation.pptx  Project presentation
src/household_power_consumption_forecasting/
  data/                                   Loading and preprocessing
  models/                                 GRU, LSTM, TCN, and CNN-LSTM models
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
| TCN levels / kernel size | 6 / 3 |
| CNN-LSTM kernel size | 3 |
| Dropout | 0.0 |
| Multi-step forecast horizon | 24 hours |
| Training batch size | 256 |
| Learning rate | 0.001 |
| Maximum epochs | 50 |
| Early-stopping patience | 7 epochs |
| Evaluation batch size | 512 |
| Plot window | 168 hours |

The scaler is fitted on training data only. The chronological test split is
used for evaluation, not for gradient updates or early stopping.

## Dataset citation

> Hebrail, G. and Berard, A. (2006). *Individual Household Electric Power
> Consumption*. UCI Machine Learning Repository.
> [https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
