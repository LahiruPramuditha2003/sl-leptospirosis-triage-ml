"""Data ingestion, Day-1 scope filtering, sentinel cleaning, and splitting."""

from __future__ import annotations

from pathlib import Path
import pandas as pd


def load_raw_data(path: str | Path) -> pd.DataFrame:
    """Load raw clinical CSV preserving 'None' strings where meaningful."""
    return pd.read_csv(path, low_memory=False)
