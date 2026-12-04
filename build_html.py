"""Render results/leaderboard.html.

Pick a country, a variable and 3 of the 10 leaderboard models. The page shows
  - the error matrix: 5 measures x (in-sample | out-of-sample) x 3 models + no-change benchmark,
    every cell with a short reading of the number (e.g. "8% better than no-change")
  - forecasts against outturns for that country and variable, with a fan chart around
    the 2026-27 forecast of model A, B or C
  - fan charts for every major macro variable of one country
  - the ranking of the 10 models for that country and variable

Fan charts: the bands are the 30%, 60% and 90% quantiles of the model's own absolute
forecast errors for that country, variable and horizon, from forecasts made at origins
FAN_FROM-2024 (in-sample and out-of-sample). With fewer than FAN_MIN_N errors for a
country, the errors of all countries are pooled. Level variables: band = point x
exp(+-q/100), since their errors are 100*log(forecast/outturn); rates: point +- q.
This follows central-bank practice of sizing forecast ranges by past forecast errors
(e.g. ECB staff projection ranges, Riksbank and Norges Bank fan charts).
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

import model_docs

ALL_C, ALL_V = "All countries", "All variables (median)"
LEVELS = {"CPI", "rGDP", "M2", "USDfx", "REER"}
FAN_FROM, FAN_MIN_N, FAN_P = 2005, 8, (0.3, 0.6, 0.9)
# where the page links the model code (the branch GitHub Pages serves)
REPO, BRANCH = "https://github.com/VerJokiel/Leaderboard", "claude/evaluation-matrix"
VAR_LABEL = {
    ALL_V: "All variables (median)",
    "infl": "Inflation, CPI % y/y", "CPI": "Consumer price index", "rGDP": "Real GDP",
    "unemp": "Unemployment rate", "strate": "3-month interest rate", "ltrate": "10-year bond yield",
    "USDfx": "Exchange rate, LCU per USD", "REER": "Real effective exchange rate",
    "M2": "Broad money", "CA_GDP": "Current account, % GDP", "gen_govdebt_GDP": "Govt debt, % GDP",
}
UNIT = {"infl": "% y/y", "unemp": "% of labour force", "strate": "% p.a.", "ltrate": "% p.a.",
        "CA_GDP": "% of GDP", "gen_govdebt_GDP": "% of GDP", "CPI": "index",
        "rGDP": "constant local currency", "M2": "local currency",
        "USDfx": "local currency per USD", "REER": "index"}
COUNTRY = {
    "USA": "United States", "CAN": "Canada", "MEX": "Mexico", "BRA": "Brazil", "DEU": "Germany",
    "FRA": "France", "ITA": "Italy", "ESP": "Spain", "NLD": "Netherlands", "GBR": "United Kingdom",
    "SWE": "Sweden", "NOR": "Norway", "CHE": "Switzerland", "DNK": "Denmark", "JPN": "Japan",
    "KOR": "South Korea", "AUS": "Australia", "NZL": "New Zealand", "IND": "India",
    "ZAF": "South Africa", "POL": "Poland",
}


def _sig(x, k=5):
    if x is None or not np.isfinite(x):
        return None
    return float(f"{x:.{k}g}")


def _fan_widths(errors: pd.DataFrame, mi: dict, rw: str) -> dict:
    """key 'iso|var|h' (iso '*' = all countries pooled) -> {model_index: [q30, q60, q90, n]}"""
    e = errors[(errors.origin >= FAN_FROM) & (errors.model != rw)].assign(ae=lambda d: d.error.abs())
    Q: dict = {}

    def put(key, m, g):
        q = np.quantile(g.ae.to_numpy(), FAN_P)
        Q.setdefault(key, {})[mi[m]] = [_sig(x, 4) for x in q] + [int(len(g))]

    for (m, v, h), g in e.groupby(["model", "variable", "horizon"]):
        put(f"*|{v}|{h}", m, g)
    for (m, iso, v, h), g in e.groupby(["model", "ISO3", "variable", "horizon"]):
        if len(g) >= FAN_MIN_N:
            put(f"{iso}|{v}|{h}", m, g)
    return Q


def build_html(scores: pd.DataFrame, meta: pd.DataFrame, panel: pd.DataFrame, final: pd.DataFrame,
               errors: pd.DataFrame, path: str, ins, oos, sources: dict, tcodes: dict,
               refresh: dict | None = None, provenance: pd.DataFrame | None = None,
               est_start: int | None = None, full_panel: pd.DataFrame | None = None) -> None:
    rw = "No-change (random walk)"
    o = scores[(scores["sample"] == "Out-of-sample") & (scores.variable == ALL_V)
               & (scores.ISO3 == ALL_C) & (scores.horizon == 1) & (scores.model != rw)]
    models = list(o.sort_values("TheilU").model)            # leaderboard order: best first
    models += sorted(m for m in scores.model.unique() if m not in models and m != rw)
    mi = {m: i for i, m in enumerate(models + [rw])}

    # scores: key "iso|var|h" -> {sample: {model_index: [RMSE, MAE, MAPE, TheilU, DA, n]}}
    S: dict = {}
    for r in scores.itertuples(index=False):
        k = f"{r.ISO3}|{r.variable}|{r.horizon}"
        S.setdefault(k, {}).setdefault(r.sample, {})[mi[r.model]] = [
            _sig(r.RMSE, 4), _sig(r.MAE, 4), _sig(r.MAPE, 4), _sig(r.TheilU, 4), _sig(r.DA, 3), int(r.n)]

    # outturns, and the h-step forecasts made in the evaluation (by target year)
    y0 = min(ins) - 5
    act = {}
    for (iso, v), g in panel[panel.year >= y0].groupby(["ISO3", "variable"]):
        if v in tcodes:
            act[f"{iso}|{v}"] = {int(y): _sig(x) for y, x in zip(g.year, g.value)}
    F: dict = {}
    for r in errors[["model", "ISO3", "variable", "horizon", "year", "point"]].itertuples(index=False):
        F.setdefault(f"{r.ISO3}|{r.variable}|{r.horizon}", {}).setdefault(mi[r.model], {})[int(r.year)] = _sig(r.point)
    # final forecasts from the cut-off: key "iso|var" -> {model_index: [[year, point, h], ...]}
    P: dict = {}
    for r in final.sort_values("horizon").itertuples(index=False):
        if r.model in mi and r.variable in tcodes and np.isfinite(r.point):
            P.setdefault(f"{r.ISO3}|{r.variable}", {}).setdefault(mi[r.model], []).append(
                [int(r.year), _sig(r.point), int(r.horizon)])

    default = models[:3]
    info = {r["model"]: {"file": r["file"], "params": r["params"], "cat": r.get("category", ""),
                         "cls": r.get("class", ""), "at": str(r.get("estimated_at") or "")[:10]}
            for r in meta.to_dict("records")}
    refresh = refresh or {}
    src = [{"name": k, "downloaded": str(v.get("downloaded_at", ""))[:10], "rows": v.get("rows"),
            "updated": (max(v["last_updated"].values()) if isinstance(v.get("last_updated"), dict)
                        and v["last_updated"] else "")}
           for k, v in refresh.get("sources", {}).items()]
    fills = [] if provenance is None or provenance.empty else [
        [r.ISO3, r.variable, int(r.first_year), int(r.last_year), r.source, r.method, r.note]
        for r in provenance[provenance.method != "base"].itertuples()]
    pending = [[x["ISO3"], x["variable"], x.get("series", ""), x.get("status", "")]
               for x in refresh.get("supplements", []) if x.get("status") != "ok"]
    est = sorted(x["at"] for x in info.values() if x["at"])
    # series still missing or ending more than a year before the cut-off
    cut = int(max(oos)) + 1
    lastyr = panel[panel.year <= cut].groupby(["ISO3", "variable"]).year.max()
    gaps = [[iso, v, int(lastyr[(iso, v)]) if (iso, v) in lastyr.index else None]
            for v in VAR_LABEL if v in tcodes for iso in COUNTRY
            if (iso, v) not in lastyr.index or lastyr[(iso, v)] < cut - 1]
    pend = {(x[0], x[1]): x[2] for x in pending}
    variables = [ALL_V] + [v for v in VAR_LABEL if v in tcodes]
    countries = [ALL_C] + sorted({c for c in scores.ISO3 if c != ALL_C}, key=lambda c: COUNTRY.get(c, c))
    stored = full_panel if full_panel is not None else panel          # what is saved, not what is used
    cover = (stored.groupby("variable").agg(first=("year", "min"), last=("year", "max"),
                                           countries=("ISO3", "nunique")).reset_index())
    # publishers used to fill gaps or extend a variable back in time (from data_cache/provenance.csv)
    ext: dict = {}
    if provenance is not None and not provenance.empty:
        for r in provenance[provenance.method != "base"].itertuples():
            pub = str(r.note).split(",")[0].split(" (")[0].strip()
            pub = pub if r.method != "derived" else "CPI growth"
            ext.setdefault(r.variable, [])
            if pub not in ext[r.variable]:
                ext[r.variable].append(pub)
    data_rows = [{"label": VAR_LABEL[v], "source": sources.get(v, ""), "ext": ext.get(v, []), "tcode": tcodes.get(v),
                  "first": int(r["first"]), "est": int(max(r["first"], est_start or r["first"])),
                  "last": int(r["last"]), "countries": int(r["countries"])}
                 for v in variables[1:] for r in cover[cover.variable == v].to_dict("records")]
    payload = {"S": S, "A": act, "F": F, "P": P, "Q": _fan_widths(errors, mi, rw),
               "models": models + [rw], "nModels": len(models), "default": default, "info": info,
               "variables": variables, "vlabel": VAR_LABEL, "unit": UNIT, "levels": sorted(LEVELS),
               "countries": countries, "cname": {**COUNTRY, ALL_C: ALL_C}, "data": data_rows,
               "repo": {"blob": f"{REPO}/blob/{BRANCH}/", "raw": f"https://raw.githubusercontent.com/VerJokiel/Leaderboard/{BRANCH}/",
                        "zip": f"{REPO}/archive/refs/heads/{BRANCH}.zip", "tree": f"{REPO}/tree/{BRANCH}"},
               "refresh": {"checked": str(refresh.get("checked_at") or refresh.get("downloaded_at") or "")[:10],
                           "note": refresh.get("note", ""), "sources": src},
               "est_start": est_start, "fills": fills, "pending": pending, "gaps": [g + [pend.get((g[0], g[1]), "")] for g in gaps], "estimated": est[-1] if est else "",
               "fan": {"from": FAN_FROM, "minN": FAN_MIN_N, "p": list(FAN_P)},
               "ins": [int(min(ins)), int(max(ins))], "oos": [int(min(oos)), int(max(oos))],
               "cutoff": int(max(oos)) + 1}
    ranks = {m: (k + 1, float(u)) for k, (m, u) in enumerate(o.sort_values("TheilU")[["model", "TheilU"]].values)}
    docs = model_docs.render(meta.to_dict("records"), ranks, f"{REPO}/blob/{BRANCH}/", est_start)
    html = (TEMPLATE.replace("<!--__MODELS__-->", docs)
                    .replace("/*__DATA__*/null", json.dumps(payload, separators=(",", ":"))))
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


TEMPLATE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Forecast Factory Leaderboard</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@600&display=swap">
<style>
/* Layout: one working column. Selectors -> error matrix -> forecast chart -> fan charts -> ranking -> notes */
:root{
  --bg:#f5f7f8; --panel:#ffffff; --fg:#17212b; --muted:#5b6876; --line:#d9e0e6; --grid:#e8edf1;
  --accent:#0d6b73; --best:#dff1ec; --bestfg:#0b5c45; --oos:#eef3f6; --fc:#e9edf1;
  --m1:#00909c; --m2:#b4532a; --m3:#5a4fb3; --rw:#8a96a3; --act:#17212b;
  --sans:"IBM Plex Sans",system-ui,sans-serif; --cond:"IBM Plex Sans Condensed","IBM Plex Sans",system-ui,sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,monospace;
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  --bg:#11171c; --panel:#182128; --fg:#e4eaef; --muted:#93a1ae; --line:#2b3741; --grid:#222d36;
  --accent:#4fb8bf; --best:#173b33; --bestfg:#7fdcbc; --oos:#1c2730; --fc:#202b34;
  --m1:#2aa8b3; --m2:#d9764a; --m3:#8f84e6; --rw:#7d8a96; --act:#e4eaef; color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#11171c; --panel:#182128; --fg:#e4eaef; --muted:#93a1ae; --line:#2b3741; --grid:#222d36;
  --accent:#4fb8bf; --best:#173b33; --bestfg:#7fdcbc; --oos:#1c2730; --fc:#202b34;
  --m1:#2aa8b3; --m2:#d9764a; --m3:#8f84e6; --rw:#7d8a96; --act:#e4eaef; color-scheme:dark}
body{background:var(--bg);color:var(--fg);font-family:var(--sans);font-size:14px;line-height:1.5;margin:0}
.wrap{max-width:1180px;margin:0 auto;padding-block:28px 56px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));display:grid;gap:28px}
.wrap>*,#view-lb>*,#view-models>*{min-width:0}
@media (max-width:600px){td.mdesc{min-width:150px} .chartwrap{padding:8px 6px 2px} h1{font-size:24px}}
h1{font-family:var(--cond);font-size:28px;margin:0;letter-spacing:.01em;text-wrap:balance}
h2{font-family:var(--cond);font-size:18px;margin:0 0 4px;text-wrap:balance}
h3{font-family:var(--cond);font-size:14px;margin:0}
.lede{color:var(--muted);margin:6px 0 0}
.eyebrow{font-family:var(--mono);font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--accent)}
.controls{display:grid;gap:14px;background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:16px}
.row{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(min(220px,100%),1fr))}
.pick{display:grid;gap:4px;min-width:0;align-content:start}
.pick label{font-size:12px;font-weight:600;display:flex;align-items:center;gap:6px}
.dot{width:10px;height:10px;border-radius:50%;flex:none}
select{font:inherit;padding:8px 10px;border:1px solid var(--line);border-radius:6px;background:var(--bg);color:var(--fg);width:100%;min-width:0}
select:focus-visible,button:focus-visible,svg:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.meta{font-family:var(--mono);font-size:11px;color:var(--muted);overflow-wrap:anywhere}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:6px;overflow:hidden;vertical-align:middle}
.seg button{font:inherit;font-size:13px;border:0;background:var(--panel);color:var(--fg);padding:6px 12px;cursor:pointer}
.seg button+button{border-left:1px solid var(--line)}
.seg button[aria-pressed="true"]{background:var(--accent);color:var(--bg);font-weight:600}
.seglabel{font-size:12px;color:var(--muted);margin-right:6px}
.toggles{display:flex;flex-wrap:wrap;gap:10px 22px;align-items:center;margin-bottom:10px}
.toggles select{width:auto;padding:5px 8px;font-size:13px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:7px 10px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left;white-space:normal}
thead th{font-size:12px;font-weight:600;color:var(--muted);vertical-align:bottom}
thead tr.grp th{font-family:var(--cond);font-size:13px;color:var(--fg);text-align:center;border-bottom:2px solid var(--line)}
td.num{font-family:var(--mono);font-size:13px}
td.best{background:var(--best);color:var(--bestfg);font-weight:500}
td.rw{color:var(--muted)}
td .cap{display:block;font-family:var(--sans);font-size:11px;font-weight:400;color:var(--muted);white-space:normal;line-height:1.3;max-width:15ch;margin-left:auto}
td.best .cap{color:var(--bestfg)}
td.mdesc{min-width:230px;max-width:300px;vertical-align:top}
td.mdesc b{display:block;font-weight:600}
td.mdesc span{display:block;font-size:12px;color:var(--muted);line-height:1.35}
#matrix td.num{vertical-align:top}
.colA{box-shadow:inset 0 3px 0 var(--m1)} .colB{box-shadow:inset 0 3px 0 var(--m2)} .colC{box-shadow:inset 0 3px 0 var(--m3)} .colR{box-shadow:inset 0 3px 0 var(--rw)}
.gstart{border-left:1px solid var(--line)}
td.mname b{font-family:var(--mono);font-weight:500}
td.mname span{display:block;font-size:12px;color:var(--muted)}
.na{color:var(--muted)}
.note{color:var(--muted);font-size:13px;margin:0 0 10px}
.explain{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr));margin-bottom:12px}
.explain .card{padding:12px 14px}
.explain p{margin:4px 0 0;font-size:13px;color:var(--muted)}
.explain code{font-family:var(--mono);font-size:12px;color:var(--fg);background:var(--bg);padding:1px 5px;border-radius:4px}
.chartwrap{padding:12px 12px 4px;position:relative}
svg text{font-family:var(--mono);font-size:11px;fill:var(--muted)}
svg text.ytitle{font-family:var(--sans);font-size:11px;fill:var(--muted)}
svg text.dl{fill:var(--fg);font-weight:500;paint-order:stroke;stroke:var(--panel);stroke-width:3px;stroke-linejoin:round}
.keys{display:flex;flex-wrap:wrap;gap:6px 18px;padding:4px 14px 14px;font-size:12px}
.keys span{display:inline-flex;align-items:center;gap:6px}
.sw{width:16px;height:3px;border-radius:2px;display:inline-block}
.swb{width:14px;height:10px;border-radius:2px;display:inline-block}
.rank td:nth-child(2),.rank th:nth-child(2),.rank td:nth-child(3),.rank th:nth-child(3){text-align:left}
.sel{color:var(--accent);font-weight:600}
.bar{display:inline-block;height:6px;border-radius:3px;background:var(--accent);opacity:.55;vertical-align:middle;margin-left:8px}
.empty{padding:28px 16px;color:var(--muted);text-align:center}
.tip{position:absolute;pointer-events:none;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:6px 9px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.12);display:none;z-index:2;min-width:150px}
.tip .yr{font-family:var(--mono);color:var(--muted);font-size:11px;margin-bottom:2px}
.tip .r{display:flex;align-items:center;gap:6px;white-space:nowrap}
.tip .r strong{font-family:var(--mono);font-weight:600;color:var(--fg)}
.tip .r em{font-style:normal;color:var(--muted)}
.grid{display:grid;gap:12px;grid-template-columns:repeat(auto-fill,minmax(min(330px,100%),1fr))}
.mini{padding:10px 10px 6px}
.mini .chartwrap{padding:4px 0 0}
.mini .fc{font-size:12px;color:var(--muted);margin:2px 0 0;font-variant-numeric:tabular-nums}
.mini .fc b{color:var(--fg);font-family:var(--mono);font-weight:500}
details{padding:12px 16px}
summary{cursor:pointer;font-family:var(--cond);font-size:15px;font-weight:600}
a{color:var(--accent)} a:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.meta a,td.mname a{color:var(--accent);text-decoration:none;border-bottom:1px solid currentColor}
pre.code{font-family:var(--mono);font-size:12.5px;background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:12px 14px;overflow-x:auto;margin:8px 0 0;line-height:1.55}
button.copy{font:inherit;font-size:13px;border:1px solid var(--line);background:var(--panel);color:var(--fg);border-radius:6px;padding:6px 12px;cursor:pointer}
.sub{font-family:var(--cond);font-size:15px;margin:18px 0 6px}
.tabs{display:flex;gap:4px;border-bottom:2px solid var(--line);margin-top:14px}
.tabs button{font:inherit;font-family:var(--cond);font-size:15px;font-weight:600;border:0;background:none;color:var(--muted);padding:10px 16px;cursor:pointer;border-bottom:3px solid transparent;margin-bottom:-2px}
.tabs button[aria-selected="true"]{color:var(--fg);border-bottom-color:var(--accent)}
.tabs button:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
[hidden]{display:none!important}
.mdoc{display:grid;gap:18px}
.mdoc>p,.mcard p{margin:0;color:var(--fg)}
.mcard{padding:16px 18px;display:grid;gap:8px}
.mcard h3{font-size:18px}
.mcard h4{font-family:var(--cond);font-size:14px;margin:8px 0 0;color:var(--accent)}
.mcard mjx-container[display="true"],.mdoc>mjx-container[display="true"]{overflow-x:auto;overflow-y:hidden;max-width:100%}
.mgrid3{display:grid;gap:10px;grid-template-columns:repeat(auto-fit,minmax(min(300px,100%),1fr))}
.mgrid3 .eq{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:6px 12px;overflow-x:auto}
.mgrid3 .eq p{margin:0 0 6px;font-size:12px;color:var(--muted);text-align:center}
.mtoc{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:13px}
.ptab td,.ptab th{white-space:normal;text-align:left;vertical-align:top}
.ptab .rk{display:block;font-family:var(--mono);font-size:11px;font-weight:400;color:var(--muted)}
.refs{font-size:12px;color:var(--muted)!important}
.mdoc code{font-family:var(--mono);font-size:12px}
tr.kept td:first-child b{color:var(--accent)}
tr.drop td{color:var(--muted)}
</style>
</head><body>
<div class="wrap">
  <header>
    <div class="eyebrow" id="eyebrow"></div>
    <h1>Forecast Factory Leaderboard</h1>
    <p class="lede" id="lede"></p>
    <div class="tabs" role="tablist" aria-label="Page sections">
      <button type="button" role="tab" id="tab-lb" aria-controls="view-lb" aria-selected="true">Leaderboard</button>
      <button type="button" role="tab" id="tab-models" aria-controls="view-models" aria-selected="false">Model specifications</button>
    </div>
  </header>

  <div id="view-models" role="tabpanel" aria-labelledby="tab-models" hidden>
<!--__MODELS__-->
  </div>

  <div id="view-lb" role="tabpanel" aria-labelledby="tab-lb" style="display:grid;gap:28px">

  <section class="controls" aria-label="Choose country, variable and models">
    <div class="row">
      <div class="pick"><label for="country">Country</label><select id="country"></select></div>
      <div class="pick"><label for="variable">Variable</label><select id="variable"></select></div>
      <div class="pick"><label>Horizon</label><span class="seg" id="horizon"></span></div>
    </div>
    <div class="row">
      <div class="pick"><label for="mA"><span class="dot" style="background:var(--m1)"></span>Model A</label><select id="mA"></select><div class="meta" id="iA"></div></div>
      <div class="pick"><label for="mB"><span class="dot" style="background:var(--m2)"></span>Model B</label><select id="mB"></select><div class="meta" id="iB"></div></div>
      <div class="pick"><label for="mC"><span class="dot" style="background:var(--m3)"></span>Model C</label><select id="mC"></select><div class="meta" id="iC"></div></div>
    </div>
  </section>

  <section>
    <h2 id="mtitle">Error matrix</h2>
    <p class="note" id="mnote"></p>
    <div class="explain">
      <div class="card"><h3>Theil U2: does the model beat “no change”?</h3>
        <p><code>U2 = RMSE(model) ÷ RMSE(no-change)</code>, on the same forecasts. The no-change forecast simply says next year equals the last observed value. <b>U2 &lt; 1</b>: the model’s typical error is smaller (0.92 = 8% smaller). <b>U2 &gt; 1</b>: assuming no change would have been more accurate. It has no units, so it can be compared across variables and countries, and it is the measure the leaderboard ranks on.</p></div>
      <div class="card"><h3>Directional (sign) accuracy, DA</h3>
        <p><code>DA = share of forecasts with sign(forecast − last value) = sign(outturn − last value)</code>. Did the model call the direction, up or down, correctly? <b>0.5</b> is a coin flip, <b>0.66</b> means two out of three directions right; higher is better. It ignores the size of the miss, which is why it is read next to RMSE. Not defined for the no-change forecast, which never predicts a change.</p></div>
    </div>
    <div class="card scroll"><table id="matrix"></table></div>
  </section>

  <section>
    <h2 id="ctitle">Forecasts against outturns</h2>
    <div class="toggles">
      <div><span class="seglabel">Fan chart around</span><span class="seg" id="fanm"></span></div>
      <div><span class="seglabel">Show</span><span class="seg" id="period"></span></div>
    </div>
    <p class="note" id="cnote"></p>
    <div class="card"><div class="chartwrap scroll" id="chart"></div><div class="keys" id="keys"></div></div>
  </section>

  <section>
    <h2 id="gtitle">Fan charts for every macro variable</h2>
    <div class="toggles">
      <div><label class="seglabel" for="gc">Country</label><select id="gc"></select></div>
      <div><label class="seglabel" for="gm">Model</label><select id="gm"></select></div>
    </div>
    <p class="note" id="gnote"></p>
    <div class="grid" id="grid"></div>
  </section>

  <section>
    <h2 id="rtitle">All models</h2>
    <div class="toggles"><div><span class="seglabel">Rank on</span><span class="seg" id="sample"></span></div></div>
    <div class="card scroll"><table id="rank" class="rank"></table></div>
  </section>

  <section class="card" style="padding:14px 16px">
    <h2>Use a model in your own code</h2>
    <p class="note" id="usenote"></p>
    <div class="toggles" style="margin:0"><div><span class="seglabel">Code for</span><span class="seg" id="usem"></span></div><button type="button" class="copy" id="copy">Copy code</button><span class="seglabel" id="copied" aria-live="polite"></span></div>
    <pre class="code" id="snippet"></pre>
  </section>

  <section class="card" style="padding:14px 16px">
    <h2>How to read the measures</h2>
    <p class="note"><b>RMSE</b> root mean squared error and <b>MAE</b> mean absolute error: level variables in % (100·log of forecast over outturn), rates in percentage points (pp). RMSE squares the errors, so a few large misses weigh more than in MAE. <b>MAPE</b> median absolute percentage error, the miss as a share of the outturn (rates only where |outturn| ≥ 0.5). <b>Theil U2</b> RMSE relative to the no-change forecast on the same cases; below 1 beats it. <b>DA</b> directional (sign) accuracy, the share of forecasts that get the direction of change right; 0.5 is a coin flip. Shaded cell = best of the three models. Lower is better except for DA. Single-country scores rest on few forecasts (about 10 out-of-sample per horizon), so read them with care. <b>All variables (median)</b>: the median of the per-variable scores, because the variables have different units.</p>
  </section>

  <section>
    <h2>Data</h2>
    <p class="note">Transformation codes follow FRED-MD (McCracken &amp; Ng 2016): 1 = level, 2 = first difference, 5 = log difference. Models forecast the transformed series and map forecasts back to original units before scoring. Series are extended back in time with other official releases, linked by their year-to-year changes so the levels do not jump (every value's source: <code>data_cache/provenance.csv</code>).<span id="estnote"></span></p>
    <div class="card" id="refreshbox" style="padding:12px 14px;margin-bottom:12px"></div>
    <div class="card scroll"><table id="data"></table></div>
  </section>
  </div>
</div>

<script>
const D = /*__DATA__*/null;
const MEAS = [
  ["RMSE",-1,"Root mean squared error","Typical size of a miss. Squares the errors first, so big misses count extra. Lower is better."],
  ["MAE",-1,"Mean absolute error","Average size of a miss, ignoring its sign. Lower is better."],
  ["MAPE %",-1,"Median absolute percentage error","Miss as a % of the outturn (median). Lower is better."],
  ["Theil U2",-1,"Theil U2","Model RMSE ÷ no-change RMSE. Below 1 = beats “same as last year”."],
  ["DA",1,"Directional (sign) accuracy","Share of forecasts with the direction of change right. 0.5 = coin flip; higher is better."]];
const RWI = D.models.length - 1, LEV = new Set(D.levels), MCOL = ["var(--m1)","var(--m2)","var(--m3)"];
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const ext = (href, text, title) => `<a href="${esc(href)}" target="_blank" rel="noopener"${title?` title="${esc(title)}"`:""}>${esc(text)}</a>`;
const codeLink = f => f ? ext(D.repo.blob + f, f + " ↗", "Open the code on GitHub: view, copy or download it") : "";
const fdate = d => { if(!d) return ""; const t = new Date(d + "T12:00:00Z"); return isNaN(t) ? d : t.toLocaleDateString("en-GB", {day:"numeric", month:"short", year:"numeric"}); };
const firstC = D.countries.find(c => c !== "All countries");
let st = {c:"All countries", v:"All variables (median)", h:1, sample:"Out-of-sample",
          picks:D.default.map(m => D.models.indexOf(m)), fan:0, from:2005, gc:"USA", gm:null, use:0};
try{const s=JSON.parse(localStorage.getItem("ffl3")||"null");
  if(s && s.picks && s.picks.every(i => i>=0 && i<D.nModels) && D.countries.includes(s.c) && D.variables.includes(s.v)) st = {...st, ...s};}catch(e){}
if(!D.countries.includes(st.gc) || st.gc==="All countries") st.gc = D.countries.includes("USA") ? "USA" : firstC;
if(st.gm==null || st.gm<0 || st.gm>=D.nModels) st.gm = st.picks[0];

document.getElementById("eyebrow").textContent = `Forecast Factory · model evaluation · cut-off ${D.cutoff}` + (D.refresh.checked ? ` · data checked ${fdate(D.refresh.checked)}` : "");
const nCat = new Set(Object.values(D.info).map(x => x.cat)).size;
document.getElementById("lede").textContent =
 `${D.nModels} models: the best specification of each of ${nCat} model families plus the next-best ones. All are estimated on the same panel of ${D.countries.length-1} countries (World Bank, IMF, FRED, OECD, BIS)${D.est_start ? ` using data from ${D.est_start} onwards (the stored data reach further back, see Data)` : ""}, and re-estimated at every forecast origin with data up to that year only. In-sample: origins ${D.ins[0]}–${D.ins[1]}. Out-of-sample: origins ${D.oos[0]}–${D.oos[1]}, scored against outturns up to ${D.cutoff}. Fan charts show the ${D.cutoff+1}–${D.cutoff+2} forecasts with ranges sized by each model's past errors.`;

const fill = (id, opts, val) => { const s=document.getElementById(id);
  s.innerHTML = opts.map(([v,l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join(""); s.value = val; return s; };
fill("country", D.countries.map(c => [c, D.cname[c]||c]), st.c).addEventListener("change", e => {st.c=e.target.value; if(st.c!=="All countries") st.gc=st.c; render();});
fill("variable", D.variables.map(v => [v, D.vlabel[v]||v]), st.v).addEventListener("change", e => {st.v=e.target.value; render();});
const mOpts = D.models.slice(0,D.nModels).map((m,j) => [j, `${j+1}. ${m}`]);
["A","B","C"].forEach((k,i) => fill("m"+k, mOpts, st.picks[i])
  .addEventListener("change", e => {st.picks[i]=+e.target.value; if(i===st.fan) st.gm=st.picks[i]; render();}));
fill("gc", D.countries.filter(c => c!=="All countries").map(c => [c, D.cname[c]||c]), st.gc).addEventListener("change", e => {st.gc=e.target.value; render();});
fill("gm", mOpts, st.gm).addEventListener("change", e => {st.gm=+e.target.value; render();});
function seg(id, opts, key, after){ const el=document.getElementById(id);
  el.innerHTML = opts.map(([v,l]) => `<button type="button" data-v="${v}">${l}</button>`).join("");
  el.addEventListener("click", e => {const b=e.target.closest("button"); if(!b) return;
    st[key] = typeof opts[0][0]==="number" ? +b.dataset.v : b.dataset.v; if(after) after(); render();}); }
seg("horizon", [[1,"1 year"],[2,"2 years"]], "h");
seg("sample", [["In-sample","In-sample"],["Out-of-sample","Out-of-sample"]], "sample");
seg("fanm", [[0,"A"],[1,"B"],[2,"C"]], "fan", () => { st.gm = st.picks[st.fan]; });
seg("period", [[2005,"Since 2005"],[1990,"Since 1990"]], "from");
seg("usem", [[0,"A"],[1,"B"],[2,"C"]], "use");
const pressed = (id, val) => document.querySelectorAll(`#${id} button`).forEach(b => b.setAttribute("aria-pressed", String(b.dataset.v)===String(val)));

const score = (sample, mi) => ((D.S[`${st.c}|${st.v}|${st.h}`]||{})[sample]||{})[mi];
function fmt(x, k){ if(x==null) return '<span class="na">–</span>';
  return (k===3||k===4) ? x.toFixed(2) : Math.abs(x)>=100 ? x.toFixed(0) : x.toFixed(2); }

// ---------- error matrix: every cell says what its number means ----------
function errUnit(){ if(st.v==="All variables (median)") return "median over variables";
  return LEV.has(st.v) ? "% error" : "pp error"; }
function caption(k, x, isRW){
  if(x==null) return "";
  if(k===0||k===1) return errUnit();
  if(k===2) return "of the outturn";
  if(k===3){ if(isRW) return "benchmark = 1";
    const d = Math.round(Math.abs(1-x)*100);
    return d===0 ? "same as no-change" : x<1 ? `${d}% better than no-change` : `${d}% worse than no-change`; }
  if(k===4){ const p = Math.round(x*100); return `${p}% right${p<=52 ? ", ≈ coin flip" : ""}`; }
}
function tipText(k, x, who){
  if(x==null) return "No score";
  const u = st.v==="All variables (median)" ? "" : LEV.has(st.v) ? " %" : " pp";
  return [`${who}: typical miss of ${x.toFixed(2)}${u}, with big misses weighted extra.`,
          `${who}: average miss of ${x.toFixed(2)}${u}, sign ignored.`,
          `${who}: the median miss is ${x.toFixed(1)}% of the outturn.`,
          `${who}: RMSE is ${x.toFixed(2)} × the no-change RMSE${x<1?" — beats no-change":" — no-change was more accurate"}.`,
          `${who}: direction of change right in ${Math.round(x*100)}% of forecasts.`][k];
}
function matrix(){
  const P = st.picks, cols = [...P, RWI], cls = ["colA","colB","colC","colR"], S = ["In-sample","Out-of-sample"];
  const any = S.some(s => cols.some(m => score(s,m)));
  const t = document.getElementById("matrix");
  if(!any){ t.innerHTML = `<tbody><tr><td class="empty">No forecasts to score for ${esc(D.vlabel[st.v])} in ${esc(D.cname[st.c])}. Pick another variable or country.</td></tr></tbody>`; return; }
  let h = `<thead><tr class="grp"><th></th>${S.map(s => `<th colspan="4" class="gstart">${s}</th>`).join("")}</tr><tr><th>Measure · what it tells you</th>`;
  S.forEach(() => cols.forEach((m,i) => h += `<th class="${cls[i]}${i===0?" gstart":""}" title="${esc(D.models[m])}">${i<3?"ABC"[i]:"No-change"}</th>`));
  h += "</tr></thead><tbody>";
  MEAS.forEach(([name,dir,long,desc],k) => {
    h += `<tr><td class="mdesc"><b>${name}${name==="DA"?" · sign accuracy":""}</b><span>${desc}</span></td>`;
    S.forEach(s => { const vals = P.map(m => (score(s,m)||[])[k] ?? null), ok = vals.filter(x => x!=null);
      const best = ok.length>1 ? (dir<0 ? Math.min(...ok) : Math.max(...ok)) : null;
      vals.forEach((x,i) => h += `<td class="num${i===0?" gstart":""}${x!=null&&x===best?" best":""}" title="${esc(tipText(k,x,"Model "+"ABC"[i]))}">${fmt(x,k)}<span class="cap">${caption(k,x,false)}</span></td>`);
      const r = (score(s,RWI)||[])[k];
      h += k===4 ? `<td class="num rw" title="Not defined: the no-change forecast never predicts a change">–<span class="cap">n/a</span></td>`
                 : `<td class="num rw" title="${esc(tipText(k,r??null,"No-change"))}">${fmt(r ?? null,k)}<span class="cap">${caption(k,r??null,true)}</span></td>`; });
    h += "</tr>"; });
  h += `<tr><td class="mdesc"><b>Forecasts scored</b><span>Number of forecast–outturn pairs behind each score.</span></td>`;
  S.forEach(s => cols.forEach((m,i) => h += `<td class="num rw${i===0?" gstart":""}">${(score(s,m)||[])[5] ?? "–"}</td>`));
  t.innerHTML = h + "</tr></tbody>";
}

// ---------- number formatting for axes and tooltips ----------
const SUF = [[1e12,"tn"],[1e9,"bn"],[1e6,"M"],[1e3,"k"]];
const minus = s => s.replace(/^-/, "−").replace(/^−0(\.0+)?$/, "0$1");
function scaleOf(maxAbs){ if(maxAbs < 1e4) return [1,""]; for(const [d,s] of SUF) if(maxAbs >= d) return [d,s]; return [1,""]; }
function tickFormatter(step, maxAbs){ const [d,s] = scaleOf(maxAbs);
  const dec = Math.min(3, Math.max(0, Math.ceil(-Math.log10(step/d) - 1e-9)));
  return v => minus((v/d).toFixed(dec)) + s; }
function fmtVal(v){ if(v==null || !isFinite(v)) return "–"; const [d,s] = scaleOf(Math.abs(v)), a = Math.abs(v/d);
  return minus((v/d).toFixed(a>=100 ? 0 : a>=10 ? 1 : 2)) + s; }
function niceStep(r, n){ const raw = r/n, p = Math.pow(10, Math.floor(Math.log10(raw))), q = raw/p;
  return (q<1.5?1:q<3.5?2:q<7.5?5:10)*p; }

// ---------- fan bands for one model, country, variable ----------
function fanQ(iso, v, h, m){ const a = (D.Q[`${iso}|${v}|${h}`]||{})[m]; if(a) return [a, false];
  const b = (D.Q[`*|${v}|${h}`]||{})[m]; return b ? [b, true] : [null, false]; }
function fanPath(iso, v, m){
  const act = D.A[`${iso}|${v}`] || {}, yrs = Object.keys(act).map(Number).filter(y => act[y]!=null);
  const path = (D.P[`${iso}|${v}`]||{})[m];
  if(!yrs.length || !path || !path.length) return null;
  const ly = Math.max(...yrs), lv = act[ly];
  const pts = [[ly, lv, [[lv,lv],[lv,lv],[lv,lv]]]], pooled = [];
  for(const [y, p, h] of path){ if(y <= ly || p==null) continue;
    const [q, pool] = fanQ(iso, v, h, m); if(!q) continue; if(pool) pooled.push(h);
    pts.push([y, p, q.slice(0,3).map(w => LEV.has(v) ? [p*Math.exp(-w/100), p*Math.exp(w/100)] : [p-w, p+w])]); }
  return pts.length > 1 ? {pts, pooled, n: path.map(([, , h]) => (fanQ(iso, v, h, m)[0]||[])[3])} : null;
}

// ---------- generic line chart with optional fan and hover readout ----------
function plot(el, o){
  const {x0, x1, series, fan, W, H, small} = o, L = small ? 46 : 60, R = 12, T = small ? 18 : 24, B = 24;
  const inWin = p => p.filter(([y,v]) => y>=x0 && y<=x1 && v!=null && isFinite(v));
  series.forEach(s => s.p = inWin(s.pts).sort((a,b) => a[0]-b[0]));
  const act = series[0].p.map(p => p[1]);
  const fanVals = fan ? fan.pts.flatMap(([, , b]) => b[2]) : [];
  const all = series.flatMap(s => s.p.map(p => p[1])).concat(fanVals);
  if(!all.length){ el.innerHTML = `<div class="empty">No data for this selection.</div>`; return false; }
  // y-range: driven by the outturn and the fan, widened by forecasts but capped so a blow-up cannot flatten the chart
  const base = act.length ? act.concat(fanVals) : all, bmin = Math.min(...base), bmax = Math.max(...base);
  const span = (bmax-bmin) || Math.abs(bmax)*0.1 || 1;
  let lo = Math.max(Math.min(...all), bmin - 0.25*span), hi = Math.min(Math.max(...all), bmax + 0.25*span);
  if(hi - lo < 1e-9){ lo -= 1; hi += 1; }
  const step = niceStep(hi-lo, small ? 4 : 6); lo = Math.floor(lo/step)*step; hi = Math.ceil(hi/step)*step;
  const tf = tickFormatter(step, Math.max(Math.abs(lo), Math.abs(hi)));
  const sx = y => L + (y-x0)/(x1-x0)*(W-L-R), sy = v => T + (hi-v)/(hi-lo)*(H-T-B);
  const clip = v => Math.max(lo, Math.min(hi, v));
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" ${small ? "" : 'style="min-width:560px"'} role="img" tabindex="0" aria-label="${esc(o.label)}">`;
  if(o.oos && D.oos[0]+1 > x0) s += `<rect x="${sx(D.oos[0]+1)}" y="${T}" width="${sx(D.cutoff)-sx(D.oos[0]+1)}" height="${H-T-B}" fill="var(--oos)"/>`;
  s += `<rect x="${sx(D.cutoff)}" y="${T}" width="${sx(x1)-sx(D.cutoff)}" height="${H-T-B}" fill="var(--fc)"/>`;
  for(let v = lo; v <= hi + step*1e-6; v += step){
    s += `<line x1="${L}" x2="${W-R}" y1="${sy(v)}" y2="${sy(v)}" stroke="var(--grid)"/>`;
    s += `<text x="${L-6}" y="${sy(v)+4}" text-anchor="end">${tf(v)}</text>`; }
  if(lo < 0 && hi > 0) s += `<line x1="${L}" x2="${W-R}" y1="${sy(0)}" y2="${sy(0)}" stroke="var(--muted)" stroke-width="1" opacity=".6"/>`;
  s += `<text class="ytitle" x="2" y="${T-8}" text-anchor="start">${esc(o.unit||"")}</text>`;
  const xstep = (x1-x0) > 24 ? 5 : (x1-x0) > 12 ? (small ? 4 : 2) : 1;
  for(let y = Math.ceil(x0/xstep)*xstep; y <= x1; y += xstep) s += `<text x="${sx(y)}" y="${H-6}" text-anchor="middle">${y}</text>`;
  if(!small){ if(o.oos && D.oos[0]+1 > x0) s += `<text x="${(sx(D.oos[0]+1)+sx(D.cutoff))/2}" y="${T+13}" text-anchor="middle">out-of-sample</text>`;
    s += `<text x="${(sx(D.cutoff)+sx(x1))/2}" y="${T+13}" text-anchor="middle">forecast</text>`; }
  if(fan){ const op = [0.36, 0.24, 0.14];
    [2,1,0].forEach(b => { const up = fan.pts.map(([y, , bd]) => `${sx(y).toFixed(1)},${sy(clip(bd[b][1])).toFixed(1)}`);
      const dn = fan.pts.slice().reverse().map(([y, , bd]) => `${sx(y).toFixed(1)},${sy(clip(bd[b][0])).toFixed(1)}`);
      s += `<polygon points="${up.concat(dn).join(" ")}" fill="${fan.col}" fill-opacity="${op[b]}" stroke="none"/>`; }); }
  series.forEach(sr => { if(!sr.p.length) return;
    s += `<polyline fill="none" stroke="${sr.col}" stroke-width="${sr.act?2.2:sr.w||1.6}" stroke-linejoin="round" ${sr.dash?`stroke-dasharray="${sr.dash}"`:""} points="${sr.p.map(([y,v])=>`${sx(y).toFixed(1)},${sy(clip(v)).toFixed(1)}`).join(" ")}"/>`;
    if(sr.end){ const [y,v] = sr.p[sr.p.length-1]; s += `<circle cx="${sx(y)}" cy="${sy(clip(v))}" r="4" fill="${sr.col}" stroke="var(--panel)" stroke-width="2"/>`;
      if(sr.label) s += `<text class="dl" x="${sx(y)-7}" y="${sy(clip(v))-9}" text-anchor="end">${fmtVal(v)}</text>`; } });
  s += `<line class="xh" x1="0" x2="0" y1="${T}" y2="${H-B}" stroke="var(--muted)" stroke-width="1" visibility="hidden"/>`;
  s += `<rect class="hit" x="${L}" y="${T}" width="${W-L-R}" height="${H-T-B}" fill="transparent"/></svg>`;
  el.innerHTML = s + `<div class="tip"></div>`;
  // hover / keyboard readout: one tooltip lists every series at the year under the pointer
  const svg = el.querySelector("svg"), tip = el.querySelector(".tip"), xh = svg.querySelector(".xh");
  const years = [...new Set(series.flatMap(sr => sr.p.map(p => p[0])).concat(fan ? fan.pts.map(p => p[0]) : []))].sort((a,b)=>a-b);
  let cur = null;
  function show(y){
    if(y==null){ tip.style.display="none"; xh.setAttribute("visibility","hidden"); return; }
    cur = y; xh.setAttribute("x1", sx(y)); xh.setAttribute("x2", sx(y)); xh.setAttribute("visibility","visible");
    tip.replaceChildren(); const hd = document.createElement("div"); hd.className="yr"; hd.textContent = String(y); tip.append(hd);
    const row = (col, val, name) => { const r = document.createElement("div"); r.className="r";
      const k = document.createElement("i"); k.className="sw"; k.style.background=col;
      const b = document.createElement("strong"); b.textContent = val; const e = document.createElement("em"); e.textContent = name;
      r.append(k,b,e); tip.append(r); };
    series.forEach(sr => { const p = sr.p.find(q => q[0]===y); if(p && !(sr.legend===false && p===sr.p[0])) row(sr.col, fmtVal(p[1]), sr.name); });
    if(fan){ const f = fan.pts.find(q => q[0]===y); if(f && f !== fan.pts[0]) row(fan.col, `${fmtVal(f[2][2][0])} – ${fmtVal(f[2][2][1])}`, "90% range"); }
    const box = el.getBoundingClientRect(), sv = svg.getBoundingClientRect(), px = sv.left - box.left + sx(y)/W*sv.width;
    tip.style.display = "block"; const tw = tip.offsetWidth;
    tip.style.left = `${px + 12 + tw > box.width ? px - tw - 12 : px + 12}px`; tip.style.top = `${sv.top - box.top + 8}px`;
  }
  const near = x => years.length ? years.reduce((a,b) => Math.abs(b-x)<Math.abs(a-x) ? b : a) : null;
  svg.addEventListener("pointermove", e => { const r = svg.getBoundingClientRect(); show(near(x0 + ((e.clientX-r.left)/r.width*W - L)/(W-L-R)*(x1-x0))); });
  svg.addEventListener("pointerleave", () => show(null));
  svg.addEventListener("blur", () => show(null));
  svg.addEventListener("keydown", e => { if(!years.length) return; let i = years.indexOf(cur);
    if(e.key==="ArrowRight") i = Math.min(years.length-1, i<0 ? years.length-1 : i+1); else if(e.key==="ArrowLeft") i = Math.max(0, i<0 ? years.length-1 : i-1); else return;
    e.preventDefault(); show(years[i]); });
  return true;
}

function fanKeys(col, label){ return `<span><i class="swb" style="background:${col};opacity:.75"></i><i class="swb" style="background:${col};opacity:.45;margin-left:-4px"></i><i class="swb" style="background:${col};opacity:.22;margin-left:-4px"></i>${esc(label)}</span>`; }

function chart(){
  const box = document.getElementById("chart"), keys = document.getElementById("keys");
  pressed("fanm", st.fan); pressed("period", st.from);
  const ok = st.c !== "All countries" && st.v !== "All variables (median)";
  document.getElementById("ctitle").textContent = ok ? `${D.vlabel[st.v]}, ${D.cname[st.c]}` : "Forecasts against outturns";
  if(!ok){ box.innerHTML = `<div class="empty">Choose one country and one variable to see the forecasts against the outturns and the fan chart.</div>`;
    keys.innerHTML=""; document.getElementById("cnote").textContent=""; return; }
  const act = D.A[`${st.c}|${st.v}`] || {}, F = D.F[`${st.c}|${st.v}|${st.h}`] || {}, P = D.P[`${st.c}|${st.v}`] || {};
  const ly = Math.max(...Object.keys(act).map(Number).filter(y => act[y]!=null), -Infinity);
  const ent = d => Object.entries(d||{}).map(([y,v]) => [+y,v]);
  const path = m => (isFinite(ly) && act[ly]!=null ? [[ly, act[ly]]] : []).concat((P[m]||[]).filter(([y]) => y>ly).map(([y,v]) => [y,v]));
  const series = [{name:"Outturn", col:"var(--act)", pts:ent(act), act:true, end:true}];
  st.picks.forEach((m,i) => {
    series.push({name:`${"ABC"[i]}: ${D.models[m]}`, col:MCOL[i], pts:ent(F[m]).filter(([y]) => y<=D.cutoff)});
    const pm = path(m);
    if(pm.length > 1) series.push({name:`${"ABC"[i]}: forecast ${D.cutoff+1}–${D.cutoff+2}`, col:MCOL[i], pts:pm, w:2.2, end:true, label:i===st.fan, legend:false}); });
  series.push({name:"No-change", col:"var(--rw)", pts:ent(F[RWI]).filter(([y]) => y<=D.cutoff), dash:"4 3"});
  const fm = st.picks[st.fan], fp = fanPath(st.c, st.v, fm), fan = fp ? {...fp, col:MCOL[st.fan]} : null;
  plot(box, {x0:st.from, x1:D.cutoff+2, series, fan, W:880, H:340, unit:D.unit[st.v], oos:true, label:`${D.vlabel[st.v]}, ${D.cname[st.c]}: forecasts against outturns`});
  keys.innerHTML = series.filter(s => s.legend!==false).map(s => `<span><i class="sw" style="background:${s.col}"></i>${esc(s.name)}</span>`).join("")
    + (fan ? fanKeys(MCOL[st.fan], `Fan around ${"ABC"[st.fan]}: 30% / 60% / 90% ranges`) : "");
  const pool = fan && fan.pooled.length ? " Too few past errors for this country, so the fan uses the errors of all countries." : "";
  document.getElementById("cnote").textContent =
   `Thin lines: each model's ${st.h}-year-ahead forecasts from the evaluation, plotted at the year forecast. Thick lines from the last outturn: the ${D.cutoff+1} and ${D.cutoff+2} forecasts. The fan around model ${"ABC"[st.fan]} shows the ranges that 30%, 60% and 90% of its past errors (forecasts made ${D.fan.from}–${D.oos[1]}) fell within.${pool} Shaded: out-of-sample years ${D.oos[0]+1}–${D.cutoff}; forecast years beyond the ${D.cutoff} cut-off. Values far outside the outturn range are clipped to the chart edge. Hover or use the arrow keys for values.`;
}

function fanGrid(){
  const g = document.getElementById("grid"), m = st.gm, col = "var(--m1)";
  document.getElementById("gc").value = st.gc; document.getElementById("gm").value = m;
  document.getElementById("gtitle").textContent = `Fan charts for every macro variable · ${D.cname[st.gc]}`;
  document.getElementById("gnote").textContent = `Model: ${D.models[m]}. Outturns since 2014 and the ${D.cutoff+1}–${D.cutoff+2} forecast from the last outturn, with 30%, 60% and 90% ranges from the model's own past forecast errors for this country (all countries pooled where there are fewer than ${D.fan.minN}). Each chart has its own scale, in the units shown at its top left.`;
  g.replaceChildren();
  D.variables.slice(1).forEach(v => {
    const card = document.createElement("div"); card.className = "card mini";
    const h = document.createElement("h3"); h.textContent = D.vlabel[v]; card.append(h);
    const fc = document.createElement("p"); fc.className = "fc"; card.append(fc);
    const w = document.createElement("div"); w.className = "chartwrap"; card.append(w); g.append(card);
    const act = D.A[`${st.gc}|${v}`] || {}, fp = fanPath(st.gc, v, m);
    const pts = Object.entries(act).map(([y,x]) => [+y,x]);
    const series = [{name:"Outturn", col:"var(--act)", pts, act:true}];
    if(fp) series.push({name:"Forecast", col, pts:fp.pts.map(([y,p]) => [y,p]), w:2.2, end:true, label:true});
    const okp = plot(w, {x0:2014, x1:D.cutoff+2, series, fan: fp ? {...fp, col} : null, W:360, H:200, small:true, unit:D.unit[v], label:`${D.vlabel[v]}, ${D.cname[st.gc]}: fan chart`});
    if(!okp || !fp){ fc.textContent = okp ? "No forecast from this model for this variable." : ""; return; }
    fc.innerHTML = fp.pts.slice(1).map(([y,p,b]) => `${y}: <b>${esc(fmtVal(p))}</b> <span>(90% range ${esc(fmtVal(b[2][0]))} to ${esc(fmtVal(b[2][1]))})</span>`).join("<br>")
      + (fp.pooled.length ? "<br>range from all countries' errors" : "");
  });
}

function rank(){
  pressed("sample", st.sample);
  document.getElementById("rtitle").textContent = `All ${D.nModels} models · ${D.vlabel[st.v]} · ${D.cname[st.c]}`;
  const rk = D.models.map((m,i) => ({m,i,r:score(st.sample,i)})).filter(x => x.r && x.r[3]!=null).sort((a,b) => a.r[3]-b.r[3]);
  const t = document.getElementById("rank");
  if(!rk.length){ t.innerHTML = `<tbody><tr><td class="empty">No scores for this selection.</td></tr></tbody>`; return; }
  const mx = Math.max(...rk.map(x => Math.min(x.r[3],3)), 1);
  let h = `<thead><tr><th>#</th><th>Model</th><th>Category</th><th>Theil U2</th><th>RMSE</th><th>MAE</th><th>MAPE %</th><th>DA</th><th>n</th></tr></thead><tbody>`;
  rk.forEach((x,j) => { const sel = st.picks.includes(x.i), inf = D.info[x.m]||{};
    h += `<tr><td class="num">${j+1}</td><td class="mname"><b class="${sel?"sel":""}">${esc(x.m)}</b><span>${inf.file ? codeLink(inf.file) + " · " + ext(D.repo.raw + inf.file, "raw file", "Plain Python file, to save with right-click → Save link as") : "benchmark"}</span></td><td>${esc(inf.cat||"Benchmark")}</td>
      <td class="num">${fmt(x.r[3],3)}<span class="bar" style="width:${Math.round(60*Math.min(x.r[3],3)/mx)}px"></span></td>
      <td class="num">${fmt(x.r[0],0)}</td><td class="num">${fmt(x.r[1],1)}</td><td class="num">${fmt(x.r[2],2)}</td><td class="num">${fmt(x.r[4],4)}</td><td class="num">${x.r[5]}</td></tr>`; });
  t.innerHTML = h + "</tbody>";
}

function useCode(){
  pressed("usem", st.use);
  const m = D.models[st.picks[st.use]], inf = D.info[m] || {}, mod = (inf.file||"").replace(/\.py$/, "");
  let kw = (inf.params || "{}").replace(/\btrue\b/g, "True").replace(/\bfalse\b/g, "False").replace(/\bnull\b/g, "None");
  if(inf.cls === "PCACountryV3") kw = kw.replace(/}$/, ', "regions": REGIONS}').replace("{, ", "{");
  document.getElementById("usenote").innerHTML = `Every model is one Python file with a class that has <code>fit(panel, cutoff_year)</code> and <code>predict(panel, cutoff_year, horizons)</code>. The files import helpers from <code>support/</code>, so take the whole repository: ${ext(D.repo.zip, "download it as ZIP")} or ${ext(D.repo.tree, "open it on GitHub")} and clone it. Needs Python 3.10+ with numpy, pandas, scikit-learn and linearmodels. Below: model ${"ABC"[st.use]}, ${esc(m)} (${codeLink(inf.file)}).`;
  document.getElementById("snippet").textContent =
`# run from the repository folder:  pip install numpy pandas scikit-learn linearmodels
import sys; sys.path[:0] = [".", "support"]
from fetch_data import build_panel, REGIONS
from ${mod} import ${inf.cls}

panel = build_panel()                        # official data (World Bank, IMF, FRED, ECB), cached in data_cache/
panel = panel[panel.year <= ${D.cutoff}]
model = ${inf.cls}(**${kw})                  # the leaderboard specification "${m}"
model.fit(panel, ${D.cutoff})                       # estimated on data up to ${D.cutoff} only
print(model.predict(panel, ${D.cutoff}, [1, 2]))    # forecasts for ${D.cutoff+1} and ${D.cutoff+2}`;
}
document.getElementById("copy").addEventListener("click", async () => {
  const o = document.getElementById("copied");
  try{ await navigator.clipboard.writeText(document.getElementById("snippet").textContent); o.textContent = "Copied"; }
  catch(e){ o.textContent = "Select the code and copy it by hand"; }
  setTimeout(() => o.textContent = "", 2500); });

function refreshBox(){
  const R = D.refresh, b = document.getElementById("refreshbox");
  let h = `<h3>Data refresh</h3><p class="note" style="margin:4px 0 8px">Data last checked against the sources: <b>${esc(fdate(R.checked) || "unknown")}</b>${D.estimated ? ` · models last estimated: <b>${esc(fdate(D.estimated))}</b>` : ""}. ${esc(R.note||"")}</p>`;
  if(R.sources.length) h += `<div class="scroll"><table><thead><tr><th>Source</th><th>Downloaded</th><th>Source's own last update</th><th>Rows</th></tr></thead><tbody>` +
    R.sources.map(x => `<tr><td>${esc(x.name)}</td><td class="num">${esc(fdate(x.downloaded))}</td><td class="num">${x.updated ? esc(fdate(x.updated)) : '<span class="na">not published by the source</span>'}</td><td class="num">${x.rows ?? "–"}</td></tr>`).join("") + `</tbody></table></div>`;
  b.innerHTML = h;
}

function render(){
  try{localStorage.setItem("ffl3", JSON.stringify(st));}catch(e){}
  pressed("horizon", st.h);
  ["A","B","C"].forEach((k,i) => { const inf = D.info[D.models[st.picks[i]]]||{};
    document.getElementById("m"+k).value = st.picks[i];
    document.getElementById("i"+k).innerHTML = `${esc(inf.cat||"")} · ${codeLink(inf.file)} · ${esc(inf.params||"")}`; });
  document.getElementById("mtitle").textContent = `Error matrix · ${D.vlabel[st.v]} · ${D.cname[st.c]}`;
  document.getElementById("mnote").textContent = `${st.h}-year-ahead forecasts. Columns A, B and C are your three models; the no-change forecast is the benchmark that Theil U2 divides by. Each cell gives the number and, below it, what that number means; hover a cell for a full sentence.${st.c==="All countries" ? " All countries pools every country's forecast errors." : ""}`;
  matrix(); chart(); fanGrid(); rank(); useCode();
}
document.getElementById("data").innerHTML = `<thead><tr><th>Variable</th><th style="text-align:left">Source</th><th>FRED-MD tcode</th><th>Data from</th>${D.est_start ? "<th>Estimated from</th>" : ""}<th>To</th><th>Countries</th></tr></thead><tbody>` +
  D.data.map(r => `<tr><td>${esc(r.label)}</td><td style="text-align:left;white-space:normal">${esc(r.source)}${r.ext.length ? `<span class="meta" style="display:block">earlier years and gaps: ${esc(r.ext.join("; "))}</span>` : ""}</td><td class="num">${r.tcode}</td><td class="num">${r.first}</td>${D.est_start ? `<td class="num">${r.est}</td>` : ""}<td class="num">${r.last}</td><td class="num">${r.countries}</td></tr>`).join("") + "</tbody>";
refreshBox();
if(D.est_start) document.getElementById("estnote").textContent = ` Estimation sample: the models use data from ${D.est_start} onwards (earliest year of a series or ${D.est_start}, whichever is later); the older years are stored but not used.`;
render();

// ---------- tabs: #models opens the model specifications ----------
let mathLoaded = false;
function typeset(){
  const el = document.getElementById("view-models");
  if(mathLoaded){ if(window.MathJax && MathJax.typesetPromise) MathJax.typesetPromise([el]).catch(() => {}); return; }
  mathLoaded = true;
  window.MathJax = {tex:{inlineMath:[["\\(","\\)"]], displayMath:[["\\[","\\]"]]}, svg:{fontCache:"global"},
                    startup:{typeset:false, ready(){ MathJax.startup.defaultReady(); MathJax.typesetPromise([el]).catch(() => {}); }}};
  const sc = document.createElement("script");
  sc.src = "https://cdnjs.cloudflare.com/ajax/libs/mathjax/3.2.2/es5/tex-svg.min.js"; sc.async = true;
  document.head.append(sc);
}
function showTab(name, push){
  const models = name === "models";
  document.getElementById("view-models").hidden = !models;
  document.getElementById("view-lb").hidden = models;
  document.getElementById("tab-models").setAttribute("aria-selected", String(models));
  document.getElementById("tab-lb").setAttribute("aria-selected", String(!models));
  if(models) typeset();
  if(push && location.hash !== (models ? "#models" : "")) history.replaceState(null, "", models ? "#models" : location.pathname + location.search);
}
document.getElementById("tab-lb").addEventListener("click", () => showTab("lb", true));
document.getElementById("tab-models").addEventListener("click", () => showTab("models", true));
document.querySelector(".tabs").addEventListener("keydown", e => {
  if(e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
  const nxt = document.activeElement.id === "tab-lb" ? "tab-models" : "tab-lb";
  document.getElementById(nxt).focus(); document.getElementById(nxt).click(); });
const fromHash = () => showTab(location.hash === "#models" || location.hash.startsWith("#m-") ? "models" : "lb", false);
window.addEventListener("hashchange", fromHash);
fromHash();
if(location.hash.startsWith("#m-")) setTimeout(() => document.querySelector(location.hash)?.scrollIntoView(), 50);
</script>
</body></html>
"""
