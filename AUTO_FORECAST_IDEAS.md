# Auto Forecast: ideas for an AI-driven, self-improving pipeline

Status (Dec 2026): item 9 is started (daily refresh: `refresh.py`, `.github/workflows/daily-refresh.yml`,
`CLAUDE.md`); the rest are ideas, not implemented.

## 1. Make the search space explicit
One config (YAML) lists every axis a run may change, so new candidates are data, not code:
- Model family and hyperparameters: lags, penalty, K factors, depth, trees, learning rate
- Transformation per variable: FRED-MD tcode 1 / 2 / 5, plus alternatives (e.g. inflation
  as level vs first difference; debt ratio diff vs level)
- Training window and decay: all data, 30 / 20 / 10 years, or exponential down-weighting
  (half-life 5 / 10 / 20 years) as an alternative to hard windows
- Inputs: own lags, curated block, all, + global / US / regional factors
- Scope: one spec for all, or per variable, or per country group (advanced / emerging)

## 2. Fix the selection protocol first
Today the 10 models are chosen on the same 2015-2024 window the page reports, which flatters
them. Split the origins three ways and never let the search see the last block:
- Tuning: origins 1990-2009 (recursive pseudo out-of-sample)
- Validation / selection: origins 2010-2014
- Hold-out: origins 2015-2024, reported only, touched once per release
Variant: nested rolling-origin evaluation for a less noisy selection.

## 3. Search strategy within a compute budget
- Bayesian optimisation (Optuna TPE) over the config space, objective = validation Theil U2
  (median over variables, h = 1 and 2), with a penalty for failed origins and low coverage
- Successive halving: score many candidates on the `--quick` origins, promote the best third
  to the full run
- Separate winners per variable where the gain is significant (inflation and FX behave very
  differently)

## 4. Decide with tests, not point scores
- Diebold-Mariano / Giacomini-White tests vs the no-change and Panel AR benchmarks
- Model Confidence Set (Hansen, Lunde & Nason 2011): keep the set of models that cannot be
  told apart from the best; drop the rest. Stops the leaderboard from chasing noise.

## 5. Combine and calibrate
- Forecast combinations: equal weights, inverse-MSE weights, stacking on validation errors.
- Density forecasts: check the fan charts' coverage (do 90% bands hold ~90% of outturns?),
  score with CRPS / pinball loss, recalibrate band widths when coverage drifts.

## 6. An LLM agent in the loop (with guardrails)
- Reads the diagnostics: where every model fails and which variables/countries lack coverage
- Proposes new specs, features (oil / energy prices, global inflation factor, output gap,
  policy-rate expectations) or new model files that follow the `fit(panel, cutoff_year)` /
  `predict(panel, cutoff_year, horizons)` interface
- Runs unit tests (incl. a leakage test), a quick evaluation, then the full one; opens a pull
  request with the score change
- Guardrails: the hold-out is never visible to the agent; compute budget; human review

## 7. Candidate models
Already on `main` but not yet evaluated: AR(1) per series, auto-ARIMA, BVAR (Minnesota prior),
hierarchical panel AR, LightGBM quantile panel, bridge equations, MSW latent factor.
To add: damped trend, country LASSO, VAR family, local projections, TVP / stochastic-volatility
models, Phillips-curve and Taylor-rule equations, mixed-frequency nowcasts.

## 8. Transformations chosen by the data
- Unit-root tests (ADF + KPSS) per country and variable to suggest the tcode
- Outlier handling for hyperinflation and crisis years, tested as a config option

## 9. Keep it running
- Daily refresh with quality gates; re-estimate only when the data change (done)
- Track every run (spec hash, data vintage, scores) so the leaderboard has a history
- Rolling-error monitoring (CUSUM): demote a model automatically when its recent errors drift
