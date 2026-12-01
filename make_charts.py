"""Charts for the README.  python make_charts.py  (after backtest.py)"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from fc.data import load

ROOT = Path(__file__).parent
OUT, FIG = ROOT / "outputs", ROOT / "reports" / "figures"
SURFACE, INK, INK_2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
COLORS = {"LightGBM (global)": AQUA, "Seasonal naive, level-adjusted": BLUE, "Seasonal naive (last year)": VIOLET,
          "Naive (last week)": MUTED, "Holt-Winters ETS": YELLOW}
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": INK_2,
    "axes.edgecolor": AXIS, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 30, "axes.spines.top": False, "axes.spines.right": False, "xtick.color": MUTED,
    "ytick.color": MUTED, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
})
R = json.loads((OUT / "results.json").read_text())


def sub(ax, t):
    ax.text(0, 1.025, t, transform=ax.transAxes, color=INK_2, fontsize=9.5, va="bottom")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=160)
    plt.close(fig)


def model_comparison():
    o = R["overall"]
    order = sorted(o, key=lambda m: o[m]["wape"], reverse=True)
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    y = np.arange(len(order))
    ax.barh(y, [o[m]["wape"] * 100 for m in order], color=[COLORS[m] for m in order], height=0.6,
            edgecolor=SURFACE, linewidth=2)
    for yi, m in zip(y, order):
        ax.text(o[m]["wape"] * 100 + 0.3, yi, f"{o[m]['wape']:.1%}   bias {o[m]['bias']:+.1%}", va="center",
                fontsize=9, color=INK)
    ax.set_yticks(y, order)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.set_xlim(0, max(v["wape"] for v in o.values()) * 100 * 1.35)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    best = min(o, key=lambda m: o[m]["wape"])
    base = o["Seasonal naive, level-adjusted"]["wape"]
    ax.set_title(f"{best} cuts forecast error {1 - o[best]['wape'] / base:.0%} vs the best classical baseline")
    sub(ax, "WAPE (volume-weighted error), 2,660 store-departments × 8 forecast dates × 1-8 weeks ahead · lower is better")
    save(fig, "01_model_comparison.png")


def by_horizon():
    bh = R["by_horizon"]
    fig, ax = plt.subplots(figsize=(9.5, 4))
    for m, v in bh.items():
        hs = sorted(int(k) for k in v)
        ax.plot(hs, [v[str(h)] * 100 for h in hs], marker="o", ms=5, lw=2.4 if "LightGBM" in m else 1.6,
                color=COLORS[m], label=m)
    ax.set_xlabel("Weeks ahead")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.yaxis.grid(True)
    ax.set_ylim(0)
    ax.legend(loc="upper left", fontsize=8.5, ncols=2)
    ax.set_title("The advantage holds at every horizon")
    sub(ax, "WAPE by forecast horizon")
    save(fig, "02_wape_by_horizon.png")


def by_tier():
    bt = R["by_tier"]
    tiers = ["Q1 smallest", "Q2", "Q3", "Q4 largest"]
    ms = ["Seasonal naive, level-adjusted", "LightGBM (global)"]
    fig, ax = plt.subplots(figsize=(9.5, 3.8))
    x = np.arange(len(tiers))
    w = 0.36
    for k, m in enumerate(ms):
        vals = [bt[m][t] * 100 for t in tiers]
        ax.bar(x + (k - 0.5) * w, vals, w, color=COLORS[m], label=m, edgecolor=SURFACE, linewidth=2)
        for xi, v in zip(x, vals):
            ax.text(xi + (k - 0.5) * w, v + 0.6, f"{v:.0f}%", ha="center", fontsize=8.5)
    ax.set_xticks(x, ["Smallest 25%", "Q2", "Q3", "Largest 25%"])
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    ax.set_title("Small departments are hardest to forecast, and gain the most")
    sub(ax, "WAPE by series volume quartile (average weekly sales before 2012)")
    save(fig, "03_wape_by_volume_tier.png")


def example():
    p = load()
    df = pd.read_csv(OUT / "backtest_forecasts.csv.gz")
    last = df["origin"].max()
    lg = df[(df.model == "LightGBM (global)") & (df.origin == last)]
    big = int(lg.groupby("series").actual.sum().nlargest(40).index[17])
    s = lg[lg.series == big].sort_values("h")
    sn = df[(df.model == "Seasonal naive, level-adjusted") & (df.origin == last) & (df.series == big)].sort_values("h")
    k = p.keys.iloc[big]
    fig, ax = plt.subplots(figsize=(10, 4))
    hist = slice(last - 51, last + 9)
    ax.plot(p.dates[hist], p.y[big, hist] / 1000, color=INK_2, lw=1.6, label="actual")
    fd = p.dates[last + 1:last + 9]
    ax.fill_between(fd, s.p10 / 1000, s.p90 / 1000, color=AQUA, alpha=0.18, lw=0, label="LightGBM P10-P90")
    ax.plot(fd, s.pred / 1000, color=AQUA, lw=2.4, marker="o", ms=4, label="LightGBM forecast")
    ax.plot(fd, sn.pred / 1000, color=BLUE, lw=1.6, ls="--", label="seasonal naive, adjusted")
    ax.axvline(p.dates[last], color=AXIS, lw=1)
    ax.text(p.dates[last], ax.get_ylim()[1], " forecast date", color=MUTED, fontsize=8.5, va="top")
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v:.0f}K"))
    ax.yaxis.grid(True)
    ax.legend(loc="upper left", fontsize=8.5, ncols=2)
    ax.set_title(f"Store {k.Store}, department {k.Dept}: an 8-week forecast with an uncertainty band")
    sub(ax, f"Weekly sales, last 52 weeks + forecasts made on {p.dates[last].date()} · band = 80% interval")
    save(fig, "04_example_forecast.png")


def safety():
    ss = R["safety_stock_usd"]
    order = sorted(ss, key=ss.get, reverse=True)
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    y = np.arange(len(order))
    ax.barh(y, [ss[m] / 1e6 for m in order], color=[COLORS[m] for m in order], height=0.6)
    for yi, m in zip(y, order):
        ax.text(ss[m] / 1e6 + 0.1, yi, f"${ss[m] / 1e6:.1f}M", va="center", fontsize=9)
    ax.set_yticks(y, order)
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v:.0f}M"))
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    saved = ss["Seasonal naive, level-adjusted"] - ss["LightGBM (global)"]
    ax.set_title(f"Better forecasts free ≈${saved / 1e6:.1f}M of safety stock across 2,660 store-departments")
    sub(ax, "Indicative safety stock = 1.65 × forecast RMSE × √(2-week lead time) × 75% cost of goods")
    save(fig, "05_safety_stock.png")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (model_comparison, by_horizon, by_tier, example, safety):
        f()
    print("drew 5 charts")


if __name__ == "__main__":
    main()
