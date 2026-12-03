# Forecast Factory Leaderboard: agent runbook

This repository forecasts 11 macro variables for 20 countries with 10 models, scores them on one
panel and publishes the leaderboard page (`docs/index.html`, served by GitHub Pages from the
`claude/evaluation-matrix` branch: https://verjokiel.github.io/Leaderboard/).

Key files
- `support/fetch_data.py`  downloads the panel from official sources; `SUPPLEMENTS` fills gaps
- `refresh.py`             daily refresh: download, quality gates, diff, re-run if changed
- `evaluate_models.py`     estimates the 10 models (`SELECTED`) at every origin, scores, builds the page
- `select_models.py`       picks the 10 from the 30 candidates (`--all` run needed first)
- `build_html.py`          the page
- `model_docs.py`          the "Model specifications" tab (equations, parameters); keep it in step with the model files
- `data_cache/`            `panel_2026.csv`, `provenance.csv`, `refresh_log.json`, `refresh_history.csv`, `changes/`
- `results/`               forecasts, errors, scores, `refresh_summary.md`

## Daily refresh (the scheduled job)

1. `git checkout claude/evaluation-matrix && git pull --ff-only`
2. `pip install -r requirements.txt`
3. `python refresh.py`
   - exit 0: data checked; re-estimated if anything changed (status `updated` or `no change`)
   - exit 2: a quality gate failed or a base source did not answer; nothing was published
   - exit 1: an error; read the traceback
4. Read `results/refresh_summary.md`.
5. Exit 0: `git add data_cache results docs`, commit with the summary as the message, push to
   `claude/evaluation-matrix`. The site updates a minute later.
6. Exit 2: commit only `data_cache/refresh_history.csv` and `data_cache/changes/`, do not push new
   data or results. Find out which source failed and why (outage, changed series id, revision).
   Report it; do not loosen a gate to make the run pass.
7. Report in 3-5 lines: status, new / revised / removed observations, change in the top 3 of the
   leaderboard, gap fills that failed (see "Still missing" on the page).

If GitHub Actions (`.github/workflows/daily-refresh.yml`) already runs the refresh, the agent's
daily job is steps 4-7 on the latest run: review, investigate failures, report.

## Rules

- Data only from official sources: World Bank, IMF, OECD / BIS / BLS (via FRED), ECB, national
  central banks and statistics offices. No scraped, estimated or hand-typed values.
- A new source goes into `SUPPLEMENTS` in `support/fetch_data.py` with a label, the method
  (`fill` for the same concept, `splice` for growth rates only) and the date it was verified.
- Never change in a daily run: `CUTOFF`, `START` (estimation from 1975), `IN_SAMPLE` / `OUT_SAMPLE`, the gate thresholds in
  `refresh.py`, model files, `SELECTED`.
- Never force-push or rewrite history. One commit per refresh.
- `LAST_YEAR` (refresh.py) and `CUTOFF` (evaluate_models.py) move on once a year, when most
  countries have data for the new year. That is a human decision.

## Improvement loop (weekly, pull requests only)

The ideas are in `AUTO_FORECAST_IDEAS.md`. Per week, at most one experiment:
1. Branch `agent/<yyyy-mm-dd>-<topic>` from `claude/evaluation-matrix`.
2. Add the candidate (new spec in `ALL_SPECS`, new transformation, new model file with
   `fit(panel, cutoff_year)` / `predict(panel, cutoff_year, horizons)`), plus a test that it uses
   no data after `cutoff_year`.
3. `python evaluate_models.py --all` then `python select_models.py`.
4. If the candidate joins the leaderboard, describe it in `model_docs.py` (model, estimation, forecast, parameters).
5. Open a pull request with the score table before and after. A human decides whether it merges.
