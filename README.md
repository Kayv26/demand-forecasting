# Weekly Demand Forecasting: Does Machine Learning Beat a Strong Seasonal Baseline?

**Python · LightGBM · statsmodels · rolling-origin backtesting** | 2,660 store-departments × 143 weeks of retail sales (45 stores, Feb 2010 – Oct 2012)

> **Result:** one global LightGBM model forecasts weekly sales 1–8 weeks ahead with **8.6% WAPE**, vs **9.9%** for the
> best classical baseline (last year's sales, adjusted to the current level). That's **13.6% less forecast error**
> (−1.35 pp, 95% CI −1.48 to −1.24 pp). The advantage holds at every horizon, on every forecast date and in every volume
> tier. As a rough guide, the smaller errors would cut safety stock by **≈ $1.5M** across these store-departments.
>
> One honest caveat: the model's 80% prediction intervals only cover **73%** of actual outcomes. They're too narrow,
> especially on upside spikes. Section 5 covers this.

![Model comparison](reports/figures/01_model_comparison.png)

---

## 1. The question
A retailer plans inventory and staffing from weekly forecasts for each store-department. The usual practice is "same
week last year", sometimes adjusted for recent growth. **Is a machine-learning model worth the extra complexity, and
by how much?** The answer has to come from an honest test: forecasts made only from data available at the time and
scored against what actually happened.

## 2. How the test works: rolling-origin backtest
![Example forecast](reports/figures/04_example_forecast.png)

- **8 forecast dates** (Feb–Aug 2012, every 4 weeks). On each date every model sees only the history up to that week
  and forecasts the next **1–8 weeks**.
- That gives **170,240 scored forecasts per model** (2,660 series × 8 dates × 8 horizons).
- **Metric: WAPE** (sum of absolute errors ÷ sum of actual sales). It's volume-weighted, so a big department's miss counts
  for more, just as it does on the P&L. Bias (over- vs under-forecasting) is reported alongside.
- **Uncertainty:** the 95% CI on the improvement comes from a paired bootstrap over store-departments (2,000 resamples).

**Leakage guards.** These are the most common way forecasting projects fool themselves, so they're enforced in code and
by tests ([`tests/test_forecasting.py`](tests/test_forecasting.py)):
- every model receives a *truncated copy* of the data, ending at the forecast date
- the feature rows are identical whether or not future data exists in memory
- training targets never extend past the forecast date
- the only facts about the target week a model may use are calendar facts known in advance (week of year, holiday flag)

## 3. Models compared
| Model | What it does |
|---|---|
| Naive | next weeks = last week |
| Seasonal naive | next weeks = same weeks last year |
| **Seasonal naive, level-adjusted** | last year × (last 8 weeks ÷ same 8 weeks last year). A strong, explainable baseline |
| Holt-Winters ETS | damped trend + yearly seasonality, fitted per series (on a 200-series random sample, because fitting it is slow) |
| **LightGBM (global)** | **one** model for all 2,660 series and all 8 horizons (direct multi-horizon) |

**LightGBM design**
- **Target scaled by each series' recent level**, so one model can learn from a $500/week and a $200K/week department alike.
- **L1 objective, weighted by level.** Minimising weighted absolute error on the scaled target is the same as minimising
  WAPE, the business metric.
- **Features:**
  - recent lags and moving averages (4–52 weeks), trend and volatility
  - same-week-last-year and its neighbouring weeks, year-on-year growth
  - horizon, target week of year and holiday flag
  - store, department, store type and size
- **Uncertainty:** separate quantile models (P10, P90) give an 80% interval.
- **No hyperparameter search on the backtest.** Tuning on the test dates would inflate the result.

## 4. Results

| Model | WAPE | Bias |
|---|---|---|
| **LightGBM (global)** | **8.6%** | −1.1% |
| Seasonal naive, level-adjusted | 9.9% | +0.6% |
| Seasonal naive | 11.2% | −2.6% |
| Naive (last week) | 13.2% | −1.5% |
| *On the 200-series ETS sample:* LightGBM vs Holt-Winters | *8.6% vs 9.2%* | |

### The advantage holds at every horizon
![By horizon](reports/figures/02_wape_by_horizon.png)
- LightGBM stays between 8.0% and 9.1% from 1 to 8 weeks ahead.
- Naive decays from 10.2% to 15.9%: last week is a poor guide to 8 weeks from now.
- Seasonal naive is flat at about 11%, because it doesn't depend on the horizon.

### Small departments are hardest, and gain the most
![By tier](reports/figures/03_wape_by_volume_tier.png)

| Volume quartile | Best baseline | LightGBM | Relative gain |
|---|---|---|---|
| Smallest 25% | 24.0% | 19.0% | −21% |
| Largest 25% | 7.9% | 7.0% | −11% |

A global model borrows patterns from similar departments, which helps most where a series' own history is noisy.

### Stable over time
LightGBM beat the best baseline on **all 8 forecast dates**. The March 2012 dates were hardest for every model
(LightGBM 10.3–10.6%, baseline 11.6–12.1%), probably because Easter moved from April 2011 to April 2012 while the
holiday flag only marks four major holidays.

### What it's worth: safety stock
![Safety stock](reports/figures/05_safety_stock.png)

Indicative safety stock = 1.65 × forecast RMSE × √(2-week lead time) × 75% cost of goods, summed over store-departments:
**$9.3M with LightGBM vs $10.9M with the best baseline (≈ $1.5M less)**. This is a rough sizing that assumes normal errors
and a fixed lead time, not a replenishment simulation. It shows the order of magnitude, not a promise.

## 5. Limitations (and what I'd do next)
- **The intervals are too narrow.**
  - P10–P90 covers 72.7% of outcomes, not 80%.
  - The misses lean upward: 15.3% of outcomes land above P90 and 12.0% below P10. The model underestimates spikes.
  - **Fix:** conformal calibration of the quantiles on a held-out window. That's cheap and gives guaranteed coverage.
- **Markdowns, CPI, fuel and temperature were deliberately not used.**
  - Their future values aren't known on the forecast date.
  - Markdown data is missing before Nov 2011.
  - Using them "as actuals" would leak future information.
- **Easter, back-to-school and other moving events** aren't flagged. A richer event calendar is the cheapest next gain.
- **Coverage:** only store-departments with a full 143-week history are included (2,660 series, 99.1% of sales). New
  or intermittent departments would need a separate cold-start approach.
- **ETS** was run on a 200-series sample for speed. On that sample LightGBM still wins (8.6% vs 9.2%).

## 6. Reproduce
1. Download the **Retail Data Analytics** dataset from Kaggle (`manjeetsingh/retaildataset`). Put
   `sales data-set.csv` and `stores data-set.csv` in `data/raw/`.
2. Run:
```bash
pip install -r requirements.txt
python backtest.py        # ~25 min: 8 forecast dates x 3 LightGBM fits + ETS sample -> outputs/results.json
python make_charts.py     # -> reports/figures/
python -m pytest -q       # leakage, metric and data tests (10)
```

```
fc/data.py       load sales into a (series x week) matrix; returns clipped to 0
fc/models.py     baselines, Holt-Winters, feature rows, global LightGBM
fc/metrics.py    WAPE, bias, pinball loss, interval coverage
backtest.py      rolling-origin backtest + bootstrap CI + safety stock
make_charts.py   README figures
```
