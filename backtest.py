"""Rolling-origin backtest of weekly demand forecasts, 1-8 weeks ahead.

    python backtest.py            (~10-15 min; ETS runs on a 200-series sample)

At each of 8 forecast origins in 2012 every model sees ONLY y[:, :origin+1] (truncated copy),
forecasts weeks origin+1 .. origin+8, and is scored against what actually happened.
Outputs: outputs/backtest_forecasts.csv.gz, outputs/results.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fc import metrics as M
from fc import models as F
from fc.data import load

OUT = Path(__file__).parent / "outputs"
H = 8
ORIGINS = list(range(104, 133, 4))        # 8 origins: Feb .. Aug 2012
TRAIN_START = 60                          # first origin with 52 weeks of history behind it
ETS_SAMPLE = 200
SEED = 42


def main() -> dict:
    p = load()
    n = p.y.shape[0]
    rng = np.random.default_rng(SEED)
    ets_rows = np.sort(rng.choice(n, ETS_SAMPLE, replace=False))
    records = []
    t0 = time.time()
    for k, o in enumerate(ORIGINS):
        y_seen = p.y[:, :o + 1].copy()                     # the model's entire world
        actual = p.y[:, o + 1:o + 1 + H]
        preds = {
            "Naive (last week)": F.naive(y_seen, o, H),
            "Seasonal naive (last year)": F.seasonal_naive(y_seen, o, H),
            "Seasonal naive, level-adjusted": F.seasonal_naive_adjusted(y_seen, o, H),
            "Holt-Winters ETS": F.ets(y_seen, o, H, rows=ets_rows),
        }
        train = F.make_rows(y_seen, range(TRAIN_START, o), H, p.keys, p.dates, p.holiday, with_target=True)
        test = F.make_rows(y_seen, [o], H, p.keys, p.dates, p.holiday, with_target=False)
        test = test.sort_values(["series", "h"])
        shape = lambda v: v.reshape(n, H)
        preds["LightGBM (global)"] = shape(F.GlobalGBM(seed=SEED).fit(train).predict(test))
        p10 = shape(F.GlobalGBM(alpha=0.1, seed=SEED, n_estimators=300).fit(train).predict(test))
        p90 = shape(F.GlobalGBM(alpha=0.9, seed=SEED, n_estimators=300).fit(train).predict(test))
        for name, pr in preds.items():
            for h in range(H):
                rows = ets_rows if name == "Holt-Winters ETS" else np.arange(n)
                for i in rows:
                    records.append((name, o, h + 1, i, actual[i, h], pr[i, h],
                                    p10[i, h] if name.startswith("LightGBM") else np.nan,
                                    p90[i, h] if name.startswith("LightGBM") else np.nan))
        print(f"  origin {k + 1}/{len(ORIGINS)} ({p.dates[o].date()}) done  {time.time() - t0:5.0f}s  "
              f"train rows {len(train):,}")

    df = pd.DataFrame(records, columns=["model", "origin", "h", "series", "actual", "pred", "p10", "p90"])
    df["in_ets_sample"] = df["series"].isin(ets_rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "backtest_forecasts.csv.gz", index=False, compression="gzip")
    res = summarise(df, p)
    (OUT / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def safety_stock(df: pd.DataFrame, z: float = 1.65, lead_weeks: int = 2, cogs: float = 0.75) -> float:
    """Indicative safety stock ($) = sum over series of z * sigma_error * sqrt(lead time) * COGS share.
    sigma_error = RMSE of 1-2 week-ahead forecasts per series (the replenishment window)."""
    d = df[df["h"] <= lead_weeks]
    rmse = d.assign(e2=(d["pred"] - d["actual"]) ** 2).groupby("series")["e2"].mean() ** 0.5
    return float((z * rmse * np.sqrt(lead_weeks) * cogs).sum())


def summarise(df: pd.DataFrame, p) -> dict:
    res = {"origins": [str(p.dates[o].date()) for o in ORIGINS], "horizon_weeks": H,
           "n_series": int(p.y.shape[0]), "ets_sample": ETS_SAMPLE}
    full = df[df["model"] != "Holt-Winters ETS"]
    res["overall"] = {m: {"wape": M.wape(g.actual, g.pred), "bias": M.bias(g.actual, g.pred)}
                      for m, g in full.groupby("model")}
    samp = df[df["in_ets_sample"]]
    res["on_ets_sample"] = {m: {"wape": M.wape(g.actual, g.pred), "bias": M.bias(g.actual, g.pred)}
                            for m, g in samp.groupby("model")}
    res["by_horizon"] = {m: {int(h): M.wape(gg.actual, gg.pred) for h, gg in g.groupby("h")}
                         for m, g in full.groupby("model")}
    res["by_origin"] = {m: {str(p.dates[o].date()): M.wape(gg.actual, gg.pred) for o, gg in g.groupby("origin")}
                        for m, g in full.groupby("model")}
    # error by volume tier (series split into quartiles by average sales)
    level = pd.Series(p.y[:, :104].mean(axis=1), name="level")
    tiers = pd.qcut(level, 4, labels=["Q1 smallest", "Q2", "Q3", "Q4 largest"])
    full = full.assign(tier=full["series"].map(tiers))
    res["by_tier"] = {m: {str(t): M.wape(gg.actual, gg.pred) for t, gg in g.groupby("tier", observed=True)}
                      for m, g in full.groupby("model")}
    lg = df[df["model"] == "LightGBM (global)"]
    res["interval_p10_p90"] = {"coverage": M.coverage(lg.actual, lg.p10, lg.p90),
                               "below_p10": float((lg.actual < lg.p10).mean()),
                               "above_p90": float((lg.actual > lg.p90).mean())}
    # significance of the improvement: paired bootstrap over series
    base = full[full["model"] == "Seasonal naive, level-adjusted"].sort_values(["series", "origin", "h"])
    gbm = full[full["model"] == "LightGBM (global)"].sort_values(["series", "origin", "h"])
    abs_b = np.abs(base.pred.to_numpy() - base.actual.to_numpy())
    abs_g = np.abs(gbm.pred.to_numpy() - gbm.actual.to_numpy())
    act = base.actual.to_numpy()
    sid = base.series.to_numpy()
    per = pd.DataFrame({"s": sid, "eb": abs_b, "eg": abs_g, "a": act}).groupby("s").sum()
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(2000):
        smp = per.iloc[rng.integers(0, len(per), len(per))]
        diffs.append(smp.eg.sum() / smp.a.sum() - smp.eb.sum() / smp.a.sum())
    res["gbm_minus_best_baseline_wape"] = {"diff": float(per.eg.sum() / per.a.sum() - per.eb.sum() / per.a.sum()),
                                           "ci95": [float(np.quantile(diffs, .025)), float(np.quantile(diffs, .975))]}
    res["safety_stock_usd"] = {m: safety_stock(g) for m, g in full.groupby("model")}
    res["weekly_sales_usd"] = float(p.y[:, ORIGINS[0]:].sum(axis=0).mean())
    return res


if __name__ == "__main__":
    r = main()
    print("\nWAPE / bias (all 2,660 series, 8 origins x 8 weeks):")
    for m, v in sorted(r["overall"].items(), key=lambda kv: kv[1]["wape"]):
        print(f"  {m:<32} WAPE {v['wape']:.2%}  bias {v['bias']:+.2%}")
    print("On ETS sample:", {m: f"{v['wape']:.2%}" for m, v in r["on_ets_sample"].items()})
    print("GBM - best baseline:", r["gbm_minus_best_baseline_wape"])
    print("P10-P90:", r["interval_p10_p90"])
    print("Safety stock:", {m: f"${v/1e6:.2f}M" for m, v in r["safety_stock_usd"].items()})
    print("By tier:", json.dumps(r["by_tier"], indent=1))
