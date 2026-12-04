"""Download an annual country panel from official sources: World Bank, IMF, FRED (OECD, BIS, BLS), ECB.

Output format (forecast-factory): ISO3, variable, year, value.  Written to data_cache/:
  panel_<year>.csv     the panel the models use
  provenance.csv       where every series (and every filled gap) comes from
  refresh_log.json     when each source was downloaded, its own last-update stamp, row counts

Base sources
  World Bank WDI (1960-) : CPI, infl, rGDP, M2, USDfx, CA_GDP, nGDP_USD, unemp (fallback only)
  IMF WEO DataMapper     : unemp (1980-, preferred), gen_govdebt_GDP
  FRED (OECD MEI, BIS)   : strate (3-month), ltrate (10-year), REER (BIS broad, annual mean)

Gap fills and long history (SUPPLEMENTS below): official series from other releases that
  fill    years the base series lacks (same concept, e.g. the monthly release of an OECD rate)
  back    extend a series BACKWARD before its first year (e.g. OECD CPI from 1955, BLS CPI from
          1913, BEA real GDP from 1929, Fed T-bill rate from 1934, BIS narrow REER from 1964,
          IMF historical debt databases, OECD unemployment from 1955)
  splice  extend a series FORWARD after its last year
Extensions borrow only the supplement's change (growth ratio for levels and the debt ratio,
difference for rates), so the series never jumps at the seam; an extension whose own change
at the seam is a definitional break (> SEAM_BREAK x its median change) is not used.
Monthly data become annual by the mean (rates, prices; at least 9 of 12 months, since some
sources skip months, e.g. US CPI has no October 2025) or the December value (money stocks,
like the end-of-year WDI stocks).

Run:  python support/fetch_data.py      (downloads everything, rewrites the cache)
"""
from __future__ import annotations

import datetime as dt
import io
import json
import os
import time
import urllib.request

import numpy as np
import pandas as pd

COUNTRIES = {  # ISO3: (ISO2, region)
    "USA": ("US", "AME"), "CAN": ("CA", "AME"), "MEX": ("MX", "AME"), "BRA": ("BR", "AME"),
    "DEU": ("DE", "EUR"), "FRA": ("FR", "EUR"), "ITA": ("IT", "EUR"), "ESP": ("ES", "EUR"),
    "NLD": ("NL", "EUR"), "GBR": ("GB", "EUR"), "SWE": ("SE", "EUR"), "NOR": ("NO", "EUR"),
    "CHE": ("CH", "EUR"), "DNK": ("DK", "EUR"), "POL": ("PL", "EUR"),
    "JPN": ("JP", "APAC"), "KOR": ("KR", "APAC"), "AUS": ("AU", "APAC"), "NZL": ("NZ", "APAC"),
    "IND": ("IN", "APAC"), "ZAF": ("ZA", "APAC"),
}
REGIONS = {k: v[1] for k, v in COUNTRIES.items()}

WB = {"CPI": "FP.CPI.TOTL", "infl": "FP.CPI.TOTL.ZG", "rGDP": "NY.GDP.MKTP.KD",
      "M2": "FM.LBL.BMNY.CN", "USDfx": "PA.NUS.FCRF", "CA_GDP": "BN.CAB.XOKA.GD.ZS",
      "nGDP_USD": "NY.GDP.MKTP.CD", "unemp": "SL.UEM.TOTL.ZS"}
IMF = {"unemp": "LUR", "gen_govdebt_GDP": "GGXWDG_NGDP"}
SOURCE = {**{v: "World Bank WDI" for v in WB}, "unemp": "IMF WEO (World Bank where IMF has no data)",
          "gen_govdebt_GDP": "IMF WEO", "strate": "FRED / OECD MEI", "ltrate": "FRED / OECD MEI",
          "REER": "FRED / BIS"}

# ---------------------------------------------------------------- gap fills and long history
# Each entry fills or extends one country x variable from another official series.
#   fill    years the series lacks take the supplement's value (same concept, other release)
#   splice  carried FORWARD after the last year with the supplement's change
#   back    carried BACKWARD before the first year with the supplement's change
# "Change" = growth ratio for level variables (CPI, GDP, money, FX, REER) and the debt ratio,
# and the difference in
# points for rates, so a series and its extension never jump at the seam. Entries apply in
# order, so a chain extends a series step by step (e.g. 3-month rate <- call-money rate <-
# discount rate). Every series below was checked to exist on the date in VERIFIED.
VERIFIED = "2026-12-03"
SEAM_BREAK = 7       # a back extension is dropped if its change at the seam exceeds 7x its median change
                     # (on 2026-12-03 this drops only India debt before 1991: IMF series break 50.8 -> 76.7)
_C2 = {k: v[0] for k, v in COUNTRIES.items()}
_HAS = {   # ISO2 codes with the series on FRED (probe of 2026-12-03; PL probed 2026-12-04)
    "ib_m":  "US CA MX DE FR IT ES NL GB SE NO CH DK JP KR AU NZ ZA PL",      # IR3TIB01..M156N
    "call":  "US CA MX BR DE FR IT ES NL GB SE NO CH DK JP KR AU NZ IN ZA PL",  # IRSTCI01..M156N
    "disc":  "US CA MX BR DE IT ES GB JP KR AU IN ZA PL",                      # INTDSR..M193N (IMF IFS)
    "lt_m":  "US CA MX DE FR IT ES NL GB SE NO CH DK JP KR AU NZ ZA PL",       # IRLTLT01..M156N
    "lt_ifs": "US CA MX DE FR IT ES GB JP KR AU IN ZA PL",                     # INTGSB..M193N (IMF IFS)
    "u_h":   "US CA MX DE FR IT ES NL GB SE NO CH DK JP KR AU NZ PL",          # LRHUTTTT..A156S
    "u_reg": "US CA MX BR DE FR IT ES NL GB SE NO CH DK JP KR AU NZ ZA PL",    # LRUNTTTT..A156S
    "fx":    "CA MX BR DE FR IT ES NL GB SE NO CH DK JP KR AU NZ IN ZA PL",    # CCUSMA02..M618N
    "reer_n": "US CA MX DE FR IT ES NL GB SE NO CH DK JP KR AU NZ",         # RN..BIS (narrow)
}
_has = lambda k, iso: _C2[iso] in _HAS[k].split()


def _chain() -> list[dict]:
    S = []
    add = lambda iso, var, how, src, sid, agg="mean", label="", **kw: S.append(
        dict(iso=iso, var=var, how=how, src=src, id=sid, agg=agg, label=label, verified=VERIFIED, **kw))
    for iso, c in _C2.items():
        # 3-month rate: monthly release of the same OECD series, then call-money and discount rates
        if _has("ib_m", iso):
            add(iso, "strate", "fill", "FRED", f"IR3TIB01{c}M156N", label="OECD MEI 3-month rate, monthly")
        if _has("call", iso):
            add(iso, "strate", "back" if _has("ib_m", iso) else "fill", "FRED", f"IRSTCI01{c}M156N",
                label="OECD MEI call-money rate" + ("" if _has("ib_m", iso) else " (no 3-month rate published)"))
        if iso == "USA":
            add(iso, "strate", "back", "FRED", "TB3MS", label="Federal Reserve 3-month Treasury bill rate")
        if _has("disc", iso):
            add(iso, "strate", "back", "FRED", f"INTDSR{c}M193N", label="IMF IFS central bank discount rate")
        # 10-year yield: monthly OECD release, then IMF IFS government bond yield
        if _has("lt_m", iso):
            add(iso, "ltrate", "fill", "FRED", f"IRLTLT01{c}M156N", label="OECD MEI 10-year yield, monthly",
                **({"min_months": 6} if iso == "MEX" else {}))
        if iso == "IND":
            add(iso, "ltrate", "fill", "FRED", "INDIRLTLT01STM", label="OECD MEI 10-year yield")
        if _has("lt_ifs", iso):
            add(iso, "ltrate", "back", "FRED", f"INTGSB{c}M193N",
                label="IMF IFS government bond yield")
        # unemployment: IMF WEO from 1980; before that OECD harmonised, then registered unemployment
        if iso == "USA":
            add(iso, "unemp", "back", "FRED", "UNRATE", label="BLS unemployment rate")
        if _has("u_h", iso):
            add(iso, "unemp", "back", "FRED", f"LRHUTTTT{c}A156S", label="OECD harmonised unemployment rate")
        if _has("u_reg", iso):
            add(iso, "unemp", "back", "FRED", f"LRUNTTTT{c}A156S", label="OECD registered unemployment rate")
        # prices before 1960
        if iso == "USA":
            add(iso, "CPI", "back", "FRED", "CPIAUCNS", label="BLS CPI-U")
        if iso in ("AUS", "NZL", "CAN"):
            add(iso, "CPI", "back", "FRED", f"{iso}CPIALLAINMEI", label="OECD MEI CPI, annual")
        else:
            add(iso, "CPI", "back", "FRED", f"{iso}CPIALLMINMEI", label="OECD MEI CPI, monthly")
        # real GDP before 1960 (US only has an official long series)
        if iso == "USA":
            add(iso, "rGDP", "back", "FRED", "GDPCA", label="BEA real GDP (chained dollars)")
        # exchange rate before 1960, REER before 1994 (BIS narrow index from 1964)
        if _has("fx", iso):
            add(iso, "USDfx", "back", "FRED", f"CCUSMA02{c}M618N", label="OECD MEI national currency per USD")
        if _has("reer_n", iso):
            add(iso, "REER", "back", "FRED", f"RN{c}BIS", label="BIS narrow real effective exchange rate",
                min_months=12)
        # government debt: IMF Global Debt Database, then Public Finances in Modern History
        add(iso, "gen_govdebt_GDP", "back", "IMF", "GG_DEBT_GDP", label="IMF Global Debt Database, general government")
        add(iso, "gen_govdebt_GDP", "back", "IMF", "d", label="IMF Public Finances in Modern History, gross public debt")
        # current account: IMF WEO from 1980 where WDI starts later
        add(iso, "CA_GDP", "fill", "IMF", "BCA_NGDPD", label="IMF WEO current account, % of GDP")
    # gap fills found earlier (forward splices, ECB money)
    add("CAN", "M2", "splice", "FRED", "MABMM301CAM189S", "dec", "OECD MEI broad money, growth spliced onto WDI after 2008")
    add("CHE", "M2", "splice", "FRED", "MABMM301CHM189S", "dec", "OECD MEI broad money, growth spliced onto WDI after 2016")
    add("USA", "CPI", "splice", "FRED", "CPIAUCNS", "mean", "BLS CPI-U (Oct 2025 missing at source), growth spliced onto WDI")
    for i, c in [("DEU", "DE"), ("FRA", "FR"), ("ITA", "IT"), ("ESP", "ES"), ("NLD", "NL")]:
        S.append(dict(iso=i, var="M2", how="fill", src="ECB", id=f"BSI/M.{c}.Y.V.M30.X.1.U2.2300.Z01.E", agg="dec",
                      label="ECB national contribution to euro-area M3", verified=None))
    return S


SUPPLEMENTS = _chain()
DERIVED = [  # computed after the gap fills, for every country, only where the variable is missing
    dict(var="infl", from_var="CPI", label="% change of the CPI, as WDI computes inflation"),
]

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_cache")
_now = lambda: dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _get(url: str, tries: int = 3, timeout: int = 90) -> bytes:
    for i in range(tries):
        try:
            # default urllib User-Agent: the IMF API answers 403 to custom agent strings
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(3 * (i + 1))


# ---------------------------------------------------------------- base sources
def world_bank(last_year: int):
    """All WDI indicators; one request per indicator, per-country requests if that fails.
    (A `date=` range in the request made the API stall, so years are filtered here.)"""
    rows, meta = [], {}

    def parse(data, var):
        for d in data[1] or []:
            if d["value"] is not None and int(d["date"]) <= last_year:
                rows.append((d["countryiso3code"], var, int(d["date"]), float(d["value"])))
        return data[0].get("lastupdated")

    for var, code in WB.items():
        base = "https://api.worldbank.org/v2/country/{}/indicator/" + code + "?format=json&per_page={}"
        try:
            meta[var] = parse(json.loads(_get(base.format(";".join(COUNTRIES), 20000), tries=2)), var)
        except Exception:
            for iso in COUNTRIES:
                meta[var] = parse(json.loads(_get(base.format(iso, 200), tries=4, timeout=30)), var)
    return pd.DataFrame(rows, columns=["ISO3", "variable", "year", "value"]), {"last_updated": meta}


def imf_weo(last_year: int):
    rows = []
    for var, code in IMF.items():
        data = json.loads(_get(f"https://www.imf.org/external/datamapper/api/v1/{code}/"
                               + "/".join(COUNTRIES)))
        for iso, series in data.get("values", {}).get(code, {}).items():
            for y, v in series.items():
                if v is not None and int(y) <= last_year:
                    rows.append((iso, var, int(y), float(v)))
    df = pd.DataFrame(rows, columns=["ISO3", "variable", "year", "value"])
    return df[df.ISO3.isin(COUNTRIES)], {}


def _fred_monthly(sid: str) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", tries=2)))
    df.columns = ["date", "value"]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"])
    return df.dropna()


def _annual(df: pd.DataFrame, agg: str, full_years: bool = True, min_months: int | None = None) -> pd.Series:
    """Annual value of a monthly, quarterly or annual series. A year counts when it has at least
    75% of the series' periods (9 of 12 months, 3 of 4 quarters; min_months overrides for monthly
    data) and, for agg='dec', a December value."""
    if df is None or df.empty:
        return pd.Series(dtype=float)
    d = df.assign(year=pd.to_datetime(df.date).dt.year, month=pd.to_datetime(df.date).dt.month)
    if full_years:
        n = d.groupby("year").size()
        freq = int(n.max())
        need = int(np.ceil(0.75 * freq)) if not (min_months and freq == 12) else min_months
        d = d[d.year.isin(n[n >= max(1, need)].index)]
    if agg == "dec":
        return d[d.month == d.groupby("year").month.transform("max")].groupby("year").value.last() \
            if d.groupby("year").size().max() == 1 else d[d.month == 12].set_index("year").value
    return d.groupby("year").value.mean()


def fred(last_year: int):
    rows, last_obs = [], {}
    for iso, (c2, _) in COUNTRIES.items():
        for var, sid in (("strate", f"IR3TIB01{c2}A156N"), ("ltrate", f"IRLTLT01{c2}A156N"),
                         ("REER", f"RB{c2}BIS")):
            try:
                df = _fred_monthly(sid)
            except Exception:
                continue
            last_obs[sid] = str(df.date.max().date())
            ann = (_annual(df, "mean", min_months=12) if var == "REER"   # rate series are annual already
                   else _annual(df, "mean", full_years=False))
            rows += [(iso, var, int(y), float(v)) for y, v in ann.items() if y <= last_year]
    return pd.DataFrame(rows, columns=["ISO3", "variable", "year", "value"]), {"last_observation": last_obs}


_IMF_CACHE: dict = {}


def _imf_annual(code: str, iso: str) -> pd.DataFrame:
    """One IMF DataMapper series as a dated frame (annual, 1 Jan)."""
    if code not in _IMF_CACHE:
        _IMF_CACHE[code] = json.loads(_get(f"https://www.imf.org/external/datamapper/api/v1/{code}/"
                                           + "/".join(COUNTRIES), tries=3)).get("values", {}).get(code, {})
    ser = _IMF_CACHE[code].get(iso) or {}
    df = pd.DataFrame([(pd.Timestamp(int(y), 1, 1), float(v)) for y, v in ser.items() if v is not None],
                      columns=["date", "value"])
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date")


def _ecb_monthly(key: str) -> pd.DataFrame:
    raw = _get(f"https://data-api.ecb.europa.eu/service/data/{key}?format=csvdata", tries=2)
    df = pd.read_csv(io.BytesIO(raw))[["TIME_PERIOD", "OBS_VALUE"]]
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna()


# ---------------------------------------------------------------- assembly
def assemble(wb: pd.DataFrame, imf: pd.DataFrame, fr: pd.DataFrame) -> pd.DataFrame:
    """unemployment: IMF WEO (from 1980) preferred; World Bank only fills gaps."""
    wb_u, imf_u = wb[wb.variable == "unemp"], imf[imf.variable == "unemp"]
    have = set(zip(imf_u.ISO3, imf_u.year))
    wb_fill = wb_u[[(i, y) not in have for i, y in zip(wb_u.ISO3, wb_u.year)]]
    panel = pd.concat([wb[wb.variable != "unemp"], wb_fill, imf, fr], ignore_index=True)
    panel = panel[panel.ISO3.isin(COUNTRIES)]
    return (panel.drop_duplicates(["ISO3", "variable", "year"], keep="last")
                 .sort_values(["ISO3", "variable", "year"]).reset_index(drop=True))


def _key(s: dict) -> tuple:
    return (s["src"], s["id"], s["iso"] if s["src"] == "IMF" else "")


def _prefetch(sups: list, workers: int = 8) -> dict:
    """Download every supplement series once, in parallel. Value = frame or the exception."""
    from concurrent.futures import ThreadPoolExecutor
    for code in {s["id"] for s in sups if s["src"] == "IMF"}:      # one request per IMF indicator
        try:
            _imf_annual(code, "USA")
        except Exception:                                           # noqa: BLE001
            pass

    def one(s):
        try:
            if s["src"] == "FRED":
                return _key(s), _fred_monthly(s["id"])
            if s["src"] == "IMF":
                return _key(s), _imf_annual(s["id"], s["iso"])
            return _key(s), _ecb_monthly(s["id"])
        except Exception as e:                                      # noqa: BLE001
            return _key(s), e

    uniq = list({_key(s): s for s in sups}.values())
    with ThreadPoolExecutor(workers) as ex:
        return dict(ex.map(one, uniq))


def add_supplements(panel: pd.DataFrame, last_year: int):
    """Apply SUPPLEMENTS and DERIVED in order. Returns (panel, provenance rows, status per supplement)."""
    from var_classification import LEVEL_VARS
    p = panel.copy()
    prov, status = [], []
    fetched = _prefetch(SUPPLEMENTS)
    for s in SUPPLEMENTS:
        m = fetched.get(_key(s))
        if isinstance(m, Exception) or m is None:
            status.append({**_slim(s), "status": f"failed: {type(m).__name__}"})
            continue
        sup = _annual(m, s["agg"], min_months=s.get("min_months"))
        sup = sup[sup.index <= last_year].dropna()
        cur = p[(p.ISO3 == s["iso"]) & (p.variable == s["var"])].set_index("year").value.sort_index()
        ratio = s["var"] in LEVEL_VARS or s["var"] == "gen_govdebt_GDP"   # positive ratios scale, rates shift
        if ratio:
            sup = sup[sup > 0]
        if s["how"] == "fill":
            new = sup[~sup.index.isin(cur.index)]
        else:
            if cur.empty:
                status.append({**_slim(s), "status": "no base series to extend"})
                continue
            common = cur.index.intersection(sup.index)
            if s["how"] == "back":
                common = common[common <= cur.index.min() + 10]          # anchor near the seam
                if common.empty:
                    status.append({**_slim(s), "status": "no overlap with base series"})
                    continue
                t0 = int(common.min())
                part = sup[sup.index < cur.index.min()]
                # a definitional break in the supplement at the seam would enter as a fake change
                chg = (np.log(sup) if ratio else sup).diff()
                if t0 in chg.index and t0 - 1 in sup.index and chg.abs().median() > 0 \
                        and abs(chg[t0]) > SEAM_BREAK * chg.abs().median():
                    status.append({**_slim(s), "status": f"break at seam {t0 - 1}-{t0}: not used"})
                    continue
            else:                                                    # forward splice
                if cur.index.max() not in sup.index:
                    status.append({**_slim(s), "status": "no overlap with base series"})
                    continue
                t0 = int(cur.index.max())
                part = sup[sup.index > t0]
            new = cur[t0] * part / sup[t0] if ratio else cur[t0] + (part - sup[t0])
        new = new.replace([np.inf, -np.inf], np.nan).dropna()
        if len(new):
            p = pd.concat([p, pd.DataFrame({"ISO3": s["iso"], "variable": s["var"],
                                            "year": new.index.astype(int), "value": new.values})])
            prov.append({"ISO3": s["iso"], "variable": s["var"], "source": f"{s['src']} {s['id']}",
                         "method": s["how"], "first_year": int(new.index.min()),
                         "last_year": int(new.index.max()), "n": int(len(new)), "note": s["label"]})
        status.append({**_slim(s), "status": "ok", "years_added": int(len(new)),
                       "last_observation": str(pd.to_datetime(m.date).max().date()) if len(m) else ""})
    for d in DERIVED:
        for iso in COUNTRIES:
            base = p[(p.ISO3 == iso) & (p.variable == d["from_var"])].set_index("year").value.sort_index()
            cur = p[(p.ISO3 == iso) & (p.variable == d["var"])].set_index("year").value
            g = (100 * (base / base.shift(1) - 1))
            g = g[base.index.to_series().diff() == 1].dropna()            # consecutive years only
            new = g[~g.index.isin(cur.index)]
            if len(new):
                p = pd.concat([p, pd.DataFrame({"ISO3": iso, "variable": d["var"],
                                                "year": new.index.astype(int), "value": new.values})])
                prov.append({"ISO3": iso, "variable": d["var"], "source": f"derived from {d['from_var']}",
                             "method": "derived", "first_year": int(new.index.min()),
                             "last_year": int(new.index.max()), "n": int(len(new)), "note": d["label"]})
    p = p.sort_values(["ISO3", "variable", "year"]).reset_index(drop=True)
    return p, prov, status


def _slim(s: dict) -> dict:
    return {"ISO3": s["iso"], "variable": s["var"], "series": f"{s['src']} {s['id']}", "how": s["how"],
            "verified": s.get("verified")}


def base_provenance(panel: pd.DataFrame, filled: list) -> list:
    """One row per country x variable for the base sources (years not from a gap fill)."""
    rows = []
    fills = {(r["ISO3"], r["variable"]): r for r in filled}
    for (iso, v), g in panel.groupby(["ISO3", "variable"]):
        f = fills.get((iso, v))
        yrs = g.year if f is None else g.year[(g.year < f["first_year"]) | (g.year > f["last_year"])]
        if len(yrs):
            rows.append({"ISO3": iso, "variable": v, "source": SOURCE.get(v, ""), "method": "base",
                         "first_year": int(yrs.min()), "last_year": int(yrs.max()), "n": int(len(yrs)),
                         "note": ""})
    return rows


def write_outputs(panel, prov, log, last_year):
    os.makedirs(CACHE, exist_ok=True)
    panel.to_csv(os.path.join(CACHE, f"panel_{last_year}.csv"), index=False)
    pd.DataFrame(base_provenance(panel, prov) + prov).to_csv(os.path.join(CACHE, "provenance.csv"), index=False)
    with open(os.path.join(CACHE, "refresh_log.json"), "w") as f:
        json.dump(log, f, indent=2, default=str)


def download_all(last_year: int):
    """Download every source. Returns (panel, provenance rows, refresh log). Raises if a base source fails."""
    log = {"downloaded_at": _now(), "sources": {}}
    parts = {}
    for name, fn in [("World Bank WDI", world_bank), ("IMF WEO", imf_weo), ("FRED", fred)]:
        t0 = time.time()
        df, meta = fn(last_year)
        parts[name] = df
        log["sources"][name] = {"downloaded_at": _now(), "rows": int(len(df)), "seconds": round(time.time() - t0),
                                **meta}
    panel = assemble(parts["World Bank WDI"], parts["IMF WEO"], parts["FRED"])
    panel, prov, status = add_supplements(panel, last_year)
    log["supplements"] = status
    log["rows"] = int(len(panel))
    return panel, prov, log


def build_panel(last_year: int = 2026, refresh: bool = False) -> pd.DataFrame:
    path = os.path.join(CACHE, f"panel_{last_year}.csv")
    if os.path.exists(path) and not refresh:
        return pd.read_csv(path)
    panel, prov, log = download_all(last_year)
    write_outputs(panel, prov, log, last_year)
    return panel


def refresh_info() -> dict:
    """The refresh log of the cached panel (empty if none)."""
    p = os.path.join(CACHE, "refresh_log.json")
    return json.load(open(p)) if os.path.exists(p) else {}


if __name__ == "__main__":
    p = build_panel(refresh=True)
    print(p.groupby("variable").agg(n=("value", "size"), first=("year", "min"),
                                    last=("year", "max"), countries=("ISO3", "nunique")))
