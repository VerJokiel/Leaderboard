# Leaderboard

Leaderboard for chosen models: 10 specifications, the best of each model family, picked from 30
candidates in this repo. All are evaluated on one panel with five error measures and shown in an
interactive HTML page: error matrix (pick 3 of 10), forecasts against outturns, and fan charts for
the 2026–27 forecasts of every major macro variable.

## The 10 models (12.2026)

Score = out-of-sample Theil U2 (origins 2015–2024, all countries, median over variables), averaged
over the 1- and 2-year horizons; below 1 beats the no-change forecast. The best specification of
each of the 7 families is kept, plus the next-best ones up to 10, at most two per family
(`select_models.py`, full table in `results/model_selection.csv`).

| Family | Kept specification | Score | Why kept |
|---|---|---|---|
| Random forest | Random forest L3, depth 5 | 1.006 | best in family |
| Ridge | Ridge L1 a10, financial block | 1.014 | best in family |
| Ridge | Ridge L3, real block | 1.015 | next best overall |
| LASSO | LASSO L1 a0.1, all inputs | 1.021 | best in family |
| Panel AR | Panel AR(2), 20y window | 1.026 | best in family |
| Random forest | Random forest L1, depth 5 | 1.033 | next best overall |
| Panel AR | Panel AR(3) + country FE | 1.037 | next best overall |
| Panel PCA | Panel PCA K=1, 20y window | 1.067 | best in family |
| DFM | DFM K=1, core block | 1.100 | best in family |
| Country PCA | Country PCA screened + region | 1.148 | best in family |

Dropped (20): the other Panel AR lag/window variants, Ridge real L1 / real 20y / full block, the
other four LASSO input sets, Random forest all-inputs depth 10 and 20y window, four Panel PCA
variants, DFM K=2 and DFM + global aggregate, Country PCA K=1 direct and K=2 iterated.

Caveat: the selection uses the same 2015–2024 window the page reports, so the kept models' scores
are slightly flattering. A cleaner split would select on the in-sample window and report the
hold-out; see the pipeline ideas.

## Data and daily refresh

`support/fetch_data.py` downloads every series from official sources (World Bank WDI, IMF WEO,
FRED for OECD / BIS / BLS series, ECB). Where the main source has a gap, `SUPPLEMENTS` fills it
from another official release: `fill` takes the same concept as is, `splice` borrows only the
growth rate of a series with a different definition. Every filled value is listed in
`data_cache/provenance.csv` and on the page.

| Gap filled (Dec 2026) | Series |
|---|---|
| Mexico 10-year yield 2007–2025 | OECD MEI monthly (FRED IRLTLT01MXM156N) |
| Brazil short rate 1997–2025 | OECD call-money rate (FRED IRSTCI01BRM156N) |
| India short rate 1968–2025 | OECD call-money rate (FRED IRSTCI01INM156N) |
| India 10-year yield 2012–2025 | OECD MEI (FRED INDIRLTLT01STM) |
| Canada broad money 2009–2022 | OECD MEI, spliced (FRED MABMM301CAM189S) |
| Switzerland broad money 2017–2018 | OECD MEI, spliced (FRED MABMM301CHM189S) |
| US CPI and inflation 2025 | BLS CPI-U, spliced (FRED CPIAUCNS) |
| Euro-area broad money (DEU, FRA, ITA, ESP, NLD) | ECB national contributions to M3: set up, fills on the first run that reaches the ECB API |

Still without an official source: Brazil 10-year yield, India broad money after 2021,
Switzerland after 2018, Canada after 2022.

Daily refresh: `python refresh.py` downloads everything, runs quality gates (rows per source,
no vanished series, no duplicates, few large revisions), writes the changes to
`data_cache/changes/`, and re-estimates the models only if the data changed. The page shows when
the data were last checked. To run it every day:

- **GitHub Actions** (`.github/workflows/daily-refresh.yml`): copy the file to `main` (scheduled
  workflows run only from the default branch); it refreshes `claude/evaluation-matrix` and pushes.
- **A Claude agent**: `CLAUDE.md` is its runbook (daily refresh, review, rules, weekly
  improvement loop as pull requests). Ideas for the self-improving part: `AUTO_FORECAST_IDEAS.md`.

## Fan charts

Ranges around the 2026 and 2027 forecasts are the 30%, 60% and 90% quantiles of the model's own
absolute forecast errors for that country, variable and horizon (forecasts made 2005–2024).
With fewer than 8 errors for a country the errors of all countries are pooled. Level variables:
point × exp(±q/100); rates: point ± q. This is the central-bank way of sizing ranges from past
forecast errors (ECB staff projection ranges, Riksbank and Norges Bank fan charts).

## Run

```bash
pip install -r requirements.txt
python evaluate_models.py           # full run of the 10 models (~6 min on 2 cores); downloads data on first run
python evaluate_models.py --quick   # 3 origins per sample, smoke test
python evaluate_models.py --rescore # no estimation: rescore results/forecasts.csv, rebuild the page
python evaluate_models.py --all     # all 30 candidates, then: python select_models.py
python refresh.py                   # daily: refresh data, check, re-run if changed
python support/fetch_data.py        # download the data only
```

Open `[results/leaderboard.html](https://verjokiel.github.io/Leaderboard/)` in a browser.

## Notes (11.11.2026)

### Ad code cleaning

Each model file was restructured into the same steps: description, feature matrix, target
variable, estimator, forecasting, and hyperparameters.

Every model had a similar data-leakage issue. `cutoff_year` was not properly embedded in the
`fit()` function, so the panel data was never sliced correctly. Without that cut, the model was
trained on the whole data sample it was given, including the years it was supposed to forecast.
After the adjustment, each model trains only on data up to the cut-off, plus an optional
rolling training window:

```python
# 1. Prevent data leakage by enforcing cutoff_year
panel = panel[panel["year"] <= cutoff_year]
if panel.empty:
    return None

# 2. Implement train_window_years filtering
if self.train_window_years is not None:
    min_allowed_year = cutoff_year - self.train_window_years + 1
    panel = panel[panel["year"] >= min_allowed_year]
```
