"""Forecasting models. Every model is called as  forecast(panel_y, origin, H)  and may only read
columns 0..origin of panel_y (the last OBSERVED week is `origin`). It returns (n_series, H).

Leakage is guarded twice: the backtest passes a truncated copy y[:, :origin+1], and tests check it.
"""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

SEASON = 52


# --- baselines -----------------------------------------------------------------------
def naive(y: np.ndarray, origin: int, H: int) -> np.ndarray:
    return np.repeat(y[:, origin:origin + 1], H, axis=1)


def seasonal_naive(y: np.ndarray, origin: int, H: int) -> np.ndarray:
    """Same week last year."""
    idx = [origin + h - SEASON for h in range(1, H + 1)]
    return y[:, idx]


def seasonal_naive_adjusted(y: np.ndarray, origin: int, H: int, window: int = 8) -> np.ndarray:
    """Same week last year x (recent level / level a year earlier). A strong classical baseline."""
    recent = y[:, origin - window + 1:origin + 1].mean(axis=1)
    last_year = y[:, origin - window + 1 - SEASON:origin + 1 - SEASON].mean(axis=1)
    ratio = np.clip(np.where(last_year > 0, recent / np.maximum(last_year, 1e-9), 1.0), 0.5, 2.0)
    return seasonal_naive(y, origin, H) * ratio[:, None]


def ets(y: np.ndarray, origin: int, H: int, rows: np.ndarray | None = None) -> np.ndarray:
    """Holt-Winters (additive trend, damped; additive yearly seasonality) fitted per series."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    rows = np.arange(y.shape[0]) if rows is None else rows
    out = np.full((y.shape[0], H), np.nan)
    for i in rows:
        hist = y[i, :origin + 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m = ExponentialSmoothing(hist, trend="add", damped_trend=True, seasonal="add",
                                         seasonal_periods=SEASON, initialization_method="estimated").fit()
                out[i] = np.clip(m.forecast(H), 0, None)
            except Exception:
                out[i] = seasonal_naive(y[i:i + 1], origin, H)[0]
    return out


# --- global gradient boosting (direct multi-horizon) -----------------------------------------
FEATURES = ["h", "lag0", "lag1", "lag2", "lag3", "ma4", "ma8", "ma13", "ma26", "ma52",
            "ly_same", "ly_prev", "ly_next", "ly_ma3", "yoy", "trend8", "cv8",
            "target_week", "target_holiday", "store", "dept", "type", "size"]
CATEGORICAL = ["store", "dept", "type"]


def make_rows(y: np.ndarray, origins, H: int, keys: pd.DataFrame, dates: pd.DatetimeIndex,
              holiday: np.ndarray, with_target: bool = True) -> pd.DataFrame:
    """One row per (series, origin, horizon). Features use ONLY weeks <= origin, except calendar
    facts about the target week (week of year, holiday flag), which are known in advance.
    Target is expressed relative to the series' recent level, so one model fits all scales."""
    frames = []
    n = y.shape[0]
    for o in origins:
        level = y[:, o - 7:o + 1].mean(axis=1) + 1.0
        base = {
            "lag0": y[:, o], "lag1": y[:, o - 1], "lag2": y[:, o - 2], "lag3": y[:, o - 3],
            "ma4": y[:, o - 3:o + 1].mean(1), "ma8": y[:, o - 7:o + 1].mean(1),
            "ma13": y[:, o - 12:o + 1].mean(1), "ma26": y[:, o - 25:o + 1].mean(1),
            "ma52": y[:, o - 51:o + 1].mean(1),
            "trend8": (y[:, o - 3:o + 1].mean(1) - y[:, o - 7:o - 3].mean(1)),
            "cv8": y[:, o - 7:o + 1].std(1) / level,
            "yoy": y[:, o - 7:o + 1].sum(1) / (y[:, o - 7 - SEASON:o + 1 - SEASON].sum(1) + 1.0),
        }
        for h in range(1, H + 1):
            t = o + h
            if with_target and t >= y.shape[1]:
                continue
            ly = t - SEASON                    # same week last year (<= origin because h <= 52)
            d = {k: v / level if k not in ("yoy", "cv8") else v for k, v in base.items()}
            d.update({
                "h": np.full(n, h),
                "ly_same": y[:, ly] / level, "ly_prev": y[:, ly - 1] / level,
                "ly_next": y[:, ly + 1] / level if ly + 1 <= o else y[:, ly] / level,
                "ly_ma3": y[:, ly - 1:ly + 2].mean(1) / level if ly + 1 <= o else y[:, ly - 1:ly + 1].mean(1) / level,
                "target_week": np.full(n, dates[t].isocalendar().week if t < len(dates)
                                       else (dates[-1] + pd.Timedelta(weeks=t - len(dates) + 1)).isocalendar().week),
                "target_holiday": np.full(n, int(holiday[t]) if t < len(holiday) else 0),
                "store": keys["Store"].to_numpy(), "dept": keys["Dept"].to_numpy(),
                "type": keys["Type"].map({"A": 0, "B": 1, "C": 2}).to_numpy(), "size": keys["Size"].to_numpy(),
                "series": np.arange(n), "origin": np.full(n, o), "level": level,
            })
            if with_target:
                d["target"] = y[:, t] / level
                d["actual"] = y[:, t]
            frames.append(pd.DataFrame(d))
    df = pd.concat(frames, ignore_index=True)
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


class GlobalGBM:
    """One LightGBM model for all series and horizons. Objective L1 on the level-scaled target,
    weighted by level - this directly minimises WAPE, the business metric."""

    def __init__(self, alpha: float | None = None, seed: int = 0, **params):
        self.alpha = alpha
        base = dict(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=100,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                    random_state=seed, verbose=-1, n_jobs=4)
        base.update(params)
        if alpha is None:
            base["objective"] = "l1"
        else:
            base["objective"], base["alpha"] = "quantile", alpha
        self.model = lgb.LGBMRegressor(**base)

    def fit(self, rows: pd.DataFrame):
        self.model.fit(rows[FEATURES], rows["target"], sample_weight=rows["level"],
                       categorical_feature=CATEGORICAL)
        return self

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return np.clip(self.model.predict(rows[FEATURES]), 0, None) * rows["level"].to_numpy()
