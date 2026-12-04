"""Text of the "Model specifications" tab: notation, the 10 models with their equations, the
evaluation measures. Formulas are TeX, typeset in the browser by MathJax (\\( \\) inline, \\[ \\] display).

Written from the model code (not only the docstrings). Keep it in step when a model file changes.
"""
from __future__ import annotations

import html
import json

CURATED = {   # copy of support/input_registry.CURATED, for the table in the tab
    "infl": ("rGDP", "unemp", "strate", "M2", "USDfx"),
    "CPI": ("rGDP", "unemp", "strate", "M2", "USDfx"),
    "rGDP": ("infl", "strate", "ltrate", "unemp", "CA_GDP"),
    "unemp": ("rGDP", "infl", "strate"),
    "strate": ("infl", "rGDP", "unemp"),
    "ltrate": ("strate", "infl", "gen_govdebt_GDP"),
    "USDfx": ("infl", "strate", "CA_GDP"),
    "REER": ("infl", "CA_GDP", "rGDP"),
    "M2": ("rGDP", "infl", "strate"),
    "CA_GDP": ("rGDP", "REER", "USDfx"),
    "gen_govdebt_GDP": ("rGDP", "strate", "infl"),
}

INTRO = r"""
<h2>Notation and common steps</h2>
<p>\(y_{i,v,t}\) is the published value of variable \(v\) for country \(i\) in year \(t\). Every model works on the
stationary transform \(x_{i,v,t} = T_v(y_{i,v,t})\), with the FRED-MD transformation code of the variable
(McCracken &amp; Ng 2016):</p>
<div class="mgrid3">
 <div class="eq">\[ \text{tcode 1:}\quad x_t = y_t \]<p>inflation, current account (% GDP)</p></div>
 <div class="eq">\[ \text{tcode 2:}\quad x_t = y_t - y_{t-1} \]<p>3-month rate, 10-year yield, unemployment, debt (% GDP)</p></div>
 <div class="eq">\[ \text{tcode 5:}\quad x_t = \ln y_t - \ln y_{t-1} \]<p>CPI, real GDP, broad money, USD exchange rate, REER</p></div>
</div>
<p>The data start where the official records do: most series in the 1950s, US prices in 1913, US real GDP
in 1929, government debt (IMF historical databases) in the 19th century. Older releases are linked to the
current ones by their year-to-year changes, so a series never jumps where two sources meet.</p>
<p>A model estimated at the forecast origin \(T\) uses only data with \(t \le T\) (and, with a training window of
\(W\) years, only \(t > T-W\)). It forecasts \(\hat x_{i,v,T+h}\) for \(h = 1, 2\), which is mapped back to the
original units:</p>
\[ \hat y_{T+h} = \begin{cases} \hat x_{T+h} & \text{tcode 1}\\[2pt] y_T + \sum_{s=1}^{h} \hat x_{T+s} & \text{tcode 2}\\[2pt]
   y_T \exp\!\big(\sum_{s=1}^{h} \hat x_{T+s}\big) & \text{tcode 5} \end{cases} \]
<p>When a country's last observation \(T_i\) is before the origin (ragged edge, at most 3 years), the recursion runs
from \(T_i\) and horizon \(h\) still means the calendar year \(T+h\). The benchmark is the no-change forecast
\(\hat y_{T+h} = y_T\).</p>
"""

EVAL = r"""
<h2>How the forecasts are scored</h2>
<p>Forecast error, in percent for level variables (tcode 5) and in percentage points for rates:</p>
\[ e_{i,v,T,h} = \begin{cases} 100 \,\ln\!\big(\hat y_{i,v,T+h} / y_{i,v,T+h}\big) & \text{levels}\\[2pt]
   \hat y_{i,v,T+h} - y_{i,v,T+h} & \text{rates} \end{cases} \]
<div class="mgrid3">
 <div class="eq">\[ \mathrm{RMSE} = \sqrt{\tfrac{1}{n}\textstyle\sum e^2} \]</div>
 <div class="eq">\[ \mathrm{MAE} = \tfrac{1}{n}\textstyle\sum |e| \]</div>
 <div class="eq">\[ \mathrm{MAPE} = \operatorname{median}\, 100\,\frac{|\hat y - y|}{|y|} \]</div>
 <div class="eq">\[ U_2 = \frac{\mathrm{RMSE}_{\text{model}}}{\mathrm{RMSE}_{\text{no-change}}} \]</div>
 <div class="eq">\[ \mathrm{DA} = \tfrac{1}{n}\textstyle\sum \mathbf 1\{\operatorname{sgn}(\hat y_{T+h}-y_T) = \operatorname{sgn}(y_{T+h}-y_T)\} \]</div>
 <div class="eq">\[ \text{fan: } \hat y_{T+h} \pm q_p\big(|e|\big),\; p \in \{0.3, 0.6, 0.9\} \]</div>
</div>
<p>In-sample: origins \(T = 1990,\dots,2014\); out-of-sample: \(T = 2015,\dots,2024\), outturns up to 2025. Every
model is re-estimated at every origin. "All variables" scores are the median of the per-variable scores. Fan
bands use \(q_p\), the quantile of the model's absolute errors for that country, variable and horizon (origins
2005–2024; all countries pooled below 8 errors); level variables use \(\hat y \, e^{\pm q_p/100}\).</p>
"""

# One entry per model family; "specs" lists the leaderboard labels it covers.
FAMILIES = [
    dict(
        title="Panel AR with country fixed effects", file="panel_ar_country_fe.py", cls="PanelAR",
        specs=["Panel AR(2), 20y window", "Panel AR(3) + country FE"],
        idea="One autoregression per variable, pooled over all countries: the dynamics "
             "\\(\\beta_k\\) are common, each country keeps its own mean through \\(\\alpha_i\\). "
             "No other variables enter.",
        eq=r"""\[ x_{i,t} = \alpha_i + \sum_{k=1}^{p} \beta_k\, x_{i,t-k} + \varepsilon_{i,t} \]""",
        est=r"""Within (fixed-effects) estimator on the stacked panel, one regression per variable
(<code>linearmodels.PanelOLS</code>, <code>entity_effects=True</code>); \(\hat\alpha_i\) recovered from the estimated effects.""",
        fc=r"""\[ \hat x_{i,T+h} = \hat\alpha_i + \sum_{k=1}^{p} \hat\beta_k\, \hat x_{i,T+h-k},
\qquad \hat x_{i,s} = x_{i,s} \text{ for } s \le T \]""",
        params=[("p", "p", "autoregressive lag order"),
                ("train_window_years", "W", "training window in years (none = all data since 1960)")],
        refs="Anderson &amp; Hsiao (1982); Wooldridge (2010), ch. 10.",
    ),
    dict(
        title="Panel ridge regression with cross-variable lags", file="panel_ridge_multivar.py",
        cls="PanelRidgeMultivar", specs=["Ridge L1 a10, financial block", "Ridge L3, real block"],
        idea="Own lags plus lags of a block of other macro variables \\(\\mathcal A\\), "
             "with an \\(L_2\\) penalty that shrinks all coefficients towards zero.",
        eq=r"""\[ x_{i,t} = \alpha_i + \sum_{l=1}^{L} \beta_l\, x_{i,t-l}
 + \sum_{a \in \mathcal A}\sum_{l=1}^{L} \delta_{a,l}\, z^{a}_{i,t-l} + \varepsilon_{i,t},
 \qquad z^{a} = T_a(y^{a}) \]""",
        est=r"""\[ \hat\theta = \arg\min_{\theta}\; \lVert x - D\theta \rVert_2^2 + \lambda \lVert \theta \rVert_2^2,
\qquad \theta = (\alpha_1..\alpha_N, \beta, \delta) \]
Country effects enter as dummy columns with no separate intercept, so the penalty also applies to them; the
features are not standardised. Missing auxiliary values are carried forward (<code>sklearn.Ridge</code>).""",
        fc=r"""Recursive in the own lags; the auxiliary lags stay at their last observed values (a conditional forecast):
\[ \hat x_{i,T+h} = \hat\alpha_i + \sum_l \hat\beta_l\, \hat x_{i,T+h-l} + \sum_{a,l} \hat\delta_{a,l}\, z^{a}_{i,T+1-l} \]""",
        params=[("L", "L", "lags of each variable"), ("alpha", "\\lambda", "ridge penalty"),
                ("aux_block", "\\mathcal A", "auxiliary variables (the target itself is left out)"),
                ("train_window_years", "W", "training window (none = all data)")],
        refs="Hoerl &amp; Kennard (1970), <i>Technometrics</i>.",
    ),
    dict(
        title="Panel LASSO", file="panel_lasso_targeted.py", cls="PanelLassoTargeted",
        specs=["LASSO L1 a0.1, all inputs"],
        idea="Like the ridge model, but with an \\(L_1\\) penalty that sets weak predictors exactly to zero, so it "
             "selects which of the other ten variables matter. Each series is standardised within its country first.",
        eq=r"""\[ \tilde x_{i,t} = \frac{x_{i,t} - \mu_i}{\sigma_i},\qquad
\tilde x_{i,t} = \alpha_i + \sum_{l=1}^{L} \beta_l\, \tilde x_{i,t-l}
 + \sum_{a \in \mathcal A}\sum_{l=1}^{L} \delta_{a,l}\, \tilde z^{a}_{i,t-l} + \varepsilon_{i,t} \]""",
        est=r"""\[ \hat\theta = \arg\min_{\theta}\; \frac{1}{2n}\lVert \tilde x - D\theta \rVert_2^2 + \lambda \lVert \theta \rVert_1 \]
\(\mu_i, \sigma_i\): mean and standard deviation of the series for country \(i\) in the estimation sample; country
dummies without intercept (<code>sklearn.Lasso</code>, up to 5,000 iterations). The code can add 3 principal
components of global or US aggregates (FAVAR style); the leaderboard specification uses none.""",
        fc=r"""Recursive in the own lags, auxiliaries held at their last values, then \(\hat x_{i,T+h} = \mu_i + \sigma_i\, \hat{\tilde x}_{i,T+h}\).""",
        params=[("L", "L", "lags"), ("alpha", "\\lambda", "LASSO penalty"),
                ("input_mode", "\\mathcal A", "all = the other 10 macro variables; curated = table below"),
                ("factor_mode", "", "global / US factor block (none)")],
        refs="Tibshirani (1996), <i>JRSS-B</i>; Bai &amp; Ng (2008), <i>J. Econometrics</i>.",
    ),
    dict(
        title="Panel random forest", file="panel_random_forest.py", cls="PanelRandomForest",
        specs=["Random forest L3, depth 5", "Random forest L1, depth 5"],
        idea="A nonlinear function of the same inputs, so effects can change with the regime (high inflation, "
             "crises). The forecast averages many regression trees, each grown on a bootstrap sample.",
        eq=r"""\[ x_{i,t} = f\big(d_i,\; x_{i,t-1..t-L},\; z^{a}_{i,t-1..t-L}\ (a \in \mathcal C_v),\; t\big) + \varepsilon_{i,t},
\qquad \hat f = \frac{1}{B}\sum_{b=1}^{B} \text{tree}_b \]""",
        est=r"""\(d_i\): country dummies; \(\mathcal C_v\): the curated inputs of the target (table below); \(t\): the
calendar year (used by the code). Each tree is grown on a bootstrap sample, considers \(\sqrt{m}\) of the \(m\)
features at every split, stops at depth \(D\) and keeps at least 5 observations per leaf
(<code>sklearn.RandomForestRegressor</code>, seed 0).""",
        fc=r"""Recursive: \(\hat x_{i,T+h} = \hat f(d_i, \hat x_{i,T+h-1..}, z^{a}_{i,T..}, T_i+h)\) with auxiliaries
held at their last values. Trees cannot extrapolate, so forecasts stay within the range seen in training.""",
        params=[("L", "L", "lags"), ("max_depth", "D", "maximum tree depth"),
                ("input_mode", "\\mathcal C_v", "curated inputs (table below)"),
                ("n_estimators", "B", "number of trees (200)")],
        fixed=[("min_samples_leaf", "5"), ("max_features", "\\sqrt{m}")],
        refs="Breiman (2001), <i>Machine Learning</i>; Goulet Coulombe (2024), <i>J. Applied Econometrics</i>.",
    ),
    dict(
        title="Panel PCA factor model (diffusion index)", file="pca_panel_v2.py", cls="PanelPCAv2",
        specs=["Panel PCA K=1, 20y window"],
        idea="One world business-cycle factor extracted from all countries and nine variables at once; each series "
             "loads on it and keeps its own persistent idiosyncratic part.",
        eq=r"""\[ \frac{x_{j,t} - \mu_j}{\sigma_j} = \lambda_j' F_t + u_{j,t},\qquad j = (i, v),\;
v \in \{\text{rGDP, CPI, infl, strate, ltrate, USDfx, unemp, M2, REER}\} \]
\[ F_t = c + \phi F_{t-1} + \eta_t,\qquad e_{j,t} = a_j + \rho_j\, e_{j,t-1} + \epsilon_{j,t},\qquad
e_{j,t} = x_{j,t} - \mu_j - \sigma_j \lambda_j' F_t \]""",
        est=r"""Wide matrix years × (country, variable) from the last \(W\) years; keep years where at least half the
columns are observed and columns observed in at least half the years (and \(\ge 15\) observations). Standardise,
then EM-PCA: missing cells are filled from the rank-\(K\) fit until it converges. AR(1) by OLS for the factor and
for every idiosyncratic series.""",
        fc=r"""\[ \hat x_{j,T+h} = \mu_j + \sigma_j \lambda_j' \hat F_{T+h} + \hat e_{j,T+h},\qquad
\hat F_{T+h} = \hat c + \hat\phi \hat F_{T+h-1},\quad \hat e_{j,T+h} = \hat a_j + \hat\rho_j \hat e_{j,T+h-1} \]""",
        params=[("K", "K", "number of factors"), ("input_mode", "", "curated = the nine variables above"),
                ("train_window_years", "W", "training window"), ("factor_aug", "", "regional / global add-on (none)")],
        refs="Stock &amp; Watson (2002), <i>JASA</i>; Bai &amp; Ng (2002), <i>Econometrica</i>.",
    ),
    dict(
        title="Dynamic factor model (DFM), core block", file="multivar_dfm_v2.py", cls="MultivarDFMv2",
        specs=["DFM K=1, core block"],
        idea="The same factor structure on a small core of five variables over the full history. It forecasts only "
             "those five variables, which is why it has fewer scored forecasts.",
        eq=r"""\[ x_{i,v,t} = \mu_{i,v} + \sigma_{i,v}\lambda_{i,v}' F_t + e_{i,v,t},\qquad
v \in \{\text{rGDP, CPI, strate, USDfx, unemp}\} \]
\[ F_t = c + \phi F_{t-1} + \eta_t,\qquad e_{i,v,t} = a_{i,v} + \rho_{i,v} e_{i,v,t-1} + \epsilon_{i,v,t},
\qquad |\phi|, |\rho| \le 0.98 \]""",
        est=r"""All years \(t \le T\) with at least 20 observed cells; columns observed in at least half the years
(\(\ge 10\) observations). Standardise, set missing cells to 0 (the column mean), principal components by SVD
(<code>sklearn.PCA</code>). AR(1) by OLS with the autoregressive coefficients capped at 0.98.""",
        fc=r"""\[ \hat x_{i,v,T+h} = \mu_{i,v} + \sigma_{i,v} \lambda_{i,v}' \hat F_{T+h} + \hat e_{i,v,T+h} \]
with \(\hat F\) and \(\hat e\) iterated from their AR(1) equations.""",
        params=[("K", "K", "number of factors"), ("input_mode", "", "curated = the five core variables"),
                ("factor_aug", "", "regional / global add-on (none)")],
        fixed=[("min cells per year", "20"), ("max AR root", "0.98")],
        refs="Stock &amp; Watson (2002), <i>JASA</i>.",
    ),
    dict(
        title="Country PCA factor model, screened, with regional aggregate", file="pca_country_v2.py",
        cls="PCACountryV3", specs=["Country PCA screened + region"],
        idea="A small model for every country and target: a factor from that country's own related indicators, "
             "kept only if they add predictive power, plus the GDP-weighted regional average of the same variable.",
        eq=r"""Screening, for each candidate predictor \(w \in \mathcal C_v\) of the same country:
\[ x_{t+1} = a + \rho\, x_t + b\, w_t + u_{t+1},\qquad \text{keep } w \text{ if } |t_b| > 2 \]
Factor \(F_t\): first principal component (EM-PCA, standardised) of the kept predictors.
Regional aggregate \(g_t = \sum_{j \in R(i)} \omega_{j,t}\, x_{j,v,t}\), \(\omega\) = nominal GDP in USD shares.
\[ x_{i,t+l} = c_l + \rho_l\, x_{i,t} + \beta_l F_t + \gamma_l\, g_t + u_{t+l},\qquad l = 1, 2 \]""",
        est=r"""One OLS regression per lead \(l\) (direct forecasting), per country and target. Regions \(R(i)\):
Americas (USA, CAN, MEX, BRA), Europe (DEU, FRA, ITA, ESP, NLD, GBR, SWE, NOR, CHE, DNK, POL), Asia-Pacific (JPN,
KOR, AUS, NZL, IND, ZAF). With no predictor left after screening the model keeps own lag and aggregate.""",
        fc=r"""\[ \hat x_{i,T+l} = \hat c_l + \hat\rho_l\, x_{i,T} + \hat\beta_l F_T + \hat\gamma_l\, g_T \]
from the last year in which target, factor and aggregate are all observed.""",
        params=[("K", "K", "number of factors"), ("tstat_screen", "", "screen predictors at |t| > 2"),
                ("factor_aug", "g_t", "region_gdp = GDP-weighted regional average"),
                ("method", "", "direct = one regression per lead"), ("input_mode", "\\mathcal C_v", "curated inputs (table below)")],
        refs="Stock &amp; Watson (2002), <i>JASA</i>; Bai &amp; Ng (2008) on targeted predictors.",
    ),
]

LABEL = {"infl": "inflation", "CPI": "CPI", "rGDP": "real GDP", "unemp": "unemployment", "strate": "3-month rate",
         "ltrate": "10-year yield", "USDfx": "USD exchange rate", "REER": "REER", "M2": "broad money",
         "CA_GDP": "current account", "gen_govdebt_GDP": "govt debt"}


def _val(v) -> str:
    if v is None:
        return "all data"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (list, tuple)):
        return ", ".join(LABEL.get(x, x) for x in v)
    return html.escape(str(v))


def render(meta, ranks: dict, repo_blob: str, est_start: int | None = None) -> str:
    """meta: model_run_log records; ranks: model -> (rank, U2 h=1 out-of-sample)."""
    params = {r["model"]: json.loads(r["params"]) for r in meta}
    intro = INTRO
    if est_start:
        intro = intro.replace("so a series never jumps where two sources meet.</p>",
                              "so a series never jumps where two sources meet. <b>Estimation sample:</b> the models use "
                              f"only data from {est_start} onwards; at an origin \\(T\\) that is \\({est_start} \\le t \\le T\\) "
                              f"(or \\(\\max({est_start}, T-W+1) \\le t \\le T\\) with a training window of \\(W\\) years).</p>")
    out = ['<div class="mdoc">', intro]
    out.append('<h2>The 10 models</h2><nav class="mtoc">' + "".join(
        f'<a href="#m-{k}">{html.escape(f["title"])}</a>' for k, f in enumerate(FAMILIES)) + "</nav>")
    for k, f in enumerate(FAMILIES):
        out.append(f'<section class="card mcard" id="m-{k}"><h3>{html.escape(f["title"])}</h3>'
                   f'<p class="meta"><a href="{repo_blob}{f["file"]}" target="_blank" rel="noopener">{f["file"]} ↗</a>'
                   f' · class <code>{f["cls"]}</code></p>'
                   f'<p>{f["idea"]}</p><h4>Model</h4><div>{f["eq"]}</div><h4>Estimation</h4><div>{f["est"]}</div>'
                   f'<h4>Forecast</h4><div>{f["fc"]}</div>')
        # parameter table: one column per leaderboard specification
        specs = [s for s in f["specs"] if s in params]
        head = "".join(f"<th>{html.escape(s)}"
                       + (f'<span class="rk">rank {ranks[s][0]} · U2 {ranks[s][1]:.3f}</span>' if s in ranks else "")
                       + "</th>" for s in specs)
        rows = ""
        for key, sym, meaning in f["params"]:
            cells = "".join(f"<td>{_val(params[s].get(key)) if key in params[s] else _default(key)}</td>" for s in specs)
            symc = f"\\({sym}\\)" if sym else ""
            rows += f"<tr><td><code>{key}</code></td><td>{symc}</td><td>{meaning}</td>{cells}</tr>"
        for key, v in f.get("fixed", []):
            rows += f'<tr><td><code>{key}</code></td><td></td><td>fixed</td>' + "".join(
                f"<td>\\({v}\\)</td>" for _ in specs) + "</tr>"
        out.append(f'<h4>Parameters on the leaderboard</h4><div class="scroll"><table class="ptab"><thead><tr>'
                   f'<th>Argument</th><th>Symbol</th><th>Meaning</th>{head}</tr></thead><tbody>{rows}</tbody></table></div>'
                   f'<p class="refs">References: {f["refs"]}</p></section>')
    cur = "".join(f"<tr><td>{LABEL[v]}</td><td>{', '.join(LABEL[a] for a in ins)}</td></tr>" for v, ins in CURATED.items())
    out.append('<section class="card mcard"><h3>Curated inputs \\(\\mathcal C_v\\)</h3><p>Economically motivated '
               'predictors per target (<code>support/input_registry.py</code>): Phillips curve and money for prices, IS '
               'curve and term spread for output, Okun\'s law for unemployment, Taylor rule for the short rate, UIP / PPP '
               'for the exchange rate.</p><div class="scroll"><table class="ptab"><thead><tr><th>Target</th>'
               f'<th>Inputs</th></tr></thead><tbody>{cur}</tbody></table></div></section>')
    out.append(EVAL)
    out.append("</div>")
    return "\n".join(out)


def _default(key: str) -> str:
    return {"train_window_years": "all data", "factor_mode": "none", "factor_aug": "none", "n_estimators": "200",
            "input_mode": "curated", "method": "direct", "tstat_screen": "no"}.get(key, "default")
