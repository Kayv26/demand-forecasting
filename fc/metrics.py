"""Forecast accuracy metrics used for decisions (all volume-weighted)."""
import numpy as np


def wape(actual, pred) -> float:
    """Weighted absolute percentage error = sum|e| / sum(actual). Big series count more,
    which matches how errors cost money."""
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    return float(np.abs(pred - actual).sum() / actual.sum())


def bias(actual, pred) -> float:
    """Sum(pred - actual) / sum(actual). > 0 = over-forecasting (excess stock), < 0 = stock-outs."""
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    return float((pred - actual).sum() / actual.sum())


def coverage(actual, lo, hi) -> float:
    actual = np.asarray(actual, float)
    return float(((actual >= lo) & (actual <= hi)).mean())


def pinball(actual, q_pred, alpha) -> float:
    e = np.asarray(actual, float) - np.asarray(q_pred, float)
    return float(np.mean(np.maximum(alpha * e, (alpha - 1) * e)))
