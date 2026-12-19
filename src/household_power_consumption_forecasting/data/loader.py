from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data/raw/household_power_consumption.txt"


def load_raw_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load the UCI Individual Household Electric Power Consumption dataset."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(
        path,
        sep=";",
        na_values=["?"],
        low_memory=False,
    )

    # Parse date and time.
    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )

    # Remove original date and time columns.
    df = df.drop(columns=["Date", "Time"])

    # Remove rows with invalid timestamps.
    df = df.dropna(subset=["datetime"])

    # Set datetime as index and ensure chronological order.
    df = df.set_index("datetime").sort_index()

    return df
