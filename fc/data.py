"""Load the Walmart store-department weekly sales into a dense (series x week) matrix."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
N_WEEKS = 143


@dataclass
class Panel:
    y: np.ndarray                 # (n_series, n_weeks) weekly sales, negatives clipped to 0
    dates: pd.DatetimeIndex       # (n_weeks,)
    keys: pd.DataFrame            # (n_series,) Store, Dept, Type, Size
    holiday: np.ndarray           # (n_weeks,) bool - known in advance (calendar)


def load() -> Panel:
    s = pd.read_csv(RAW / "sales data-set.csv")
    s["Date"] = pd.to_datetime(s["Date"], dayfirst=True)
    stores = pd.read_csv(RAW / "stores data-set.csv")
    # keep series with a full 143-week history (2,660 series, 99.1% of sales)
    n = s.groupby(["Store", "Dept"])["Date"].transform("size")
    s = s[n == N_WEEKS]
    wide = s.pivot_table(index=["Store", "Dept"], columns="Date", values="Weekly_Sales")
    dates = pd.DatetimeIndex(wide.columns)
    holiday = s.groupby("Date")["IsHoliday"].first().reindex(dates).to_numpy()
    keys = wide.index.to_frame(index=False).merge(stores, on="Store", how="left")
    y = np.clip(wide.to_numpy(dtype=float), 0, None)   # returns > sales are not demand
    return Panel(y=y, dates=dates, keys=keys, holiday=holiday)
