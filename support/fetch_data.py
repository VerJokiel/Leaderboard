"""Download an annual country panel from official sources: World Bank, IMF, FRED (OECD, BIS, BLS), ECB.

Output format (forecast-factory): ISO3, variable, year, value.  Written to data_cache/:
  panel_<year>.csv     the panel the models use
  provenance.csv       where every series (and every filled gap) comes from
  refresh_log.json     when each source was downloaded, its own last-update stamp, row counts

Base sources
  World Bank WDI (1960-) : CPI, infl, rGDP, M2, USDfx, CA_GDP, nGDP_USD, unemp (fallback only)
  IMF WEO DataMapper     : unemp (1980-, preferred), gen_govdebt_GDP
  FRED (OECD MEI, BIS)   : strate (3-month), ltrate (10-year), REER (BIS broad, annual mean)

Gap fills (SUPPLEMENTS below) - official series for country/variable pairs the base sources miss:
  fill    years the base series lacks take the supplement's annual value (same concept, other release)
  splice  the base level is carried forward with the supplement's growth rate after its last year
          (different definition, so only growth rates are borrowed, never levels)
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
    "CHE": ("CH", "EUR"), "DNK": ("DK", "EUR"),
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

# Gap fills. verified = series checked to exist and to return data (date of the check).
SUPPLEMENTS = [
    dict(iso="MEX", var="ltrate", how="fill", agg="mean", fred="IRLTLT01MXM156N", min_months=6,
         label="OECD MEI 10-year yield, mean of the 6-11 months published a year (annual series stopped 2006)",
         verified="2026-12-03"),
    dict(iso="BRA", var="strate", how="fill", agg="mean", fred="IRSTCI01BRM156N",
         label="OECD MEI call-money rate (no 3-month rate published)", verified="2026-12-03"),
    dict(iso="IND", var="strate", how="fill", agg="mean", fred="IRSTCI01INM156N",
         label="OECD MEI call-money rate (no 3-month rate published)", verified="2026-12-03"),
    dict(iso="IND", var="ltrate", how="fill", agg="mean", fred="INDIRLTLT01STM",
         label="OECD MEI 10-year yield", verified="2026-12-03"),
    dict(iso="CAN", var="M2", how="splice", agg="dec", fred="MABMM301CAM189S",
         label="OECD MEI broad money, growth spliced onto WDI after 2008", verified="2026-12-03"),
    dict(iso="CHE", var="M2", how="splice", agg="dec", fred="MABMM301CHM189S",
         label="OECD MEI broad money, growth spliced onto WDI after 2016", verified="2026-12-03"),
    dict(iso="USA", var="CPI", how="splice", agg="mean", fred="CPIAUCNS",
         label="BLS CPI-U (annual mean; Oct 2025 missing at source), growth spliced onto WDI", verified="2026-12-03"),
    # Euro area: WDI has no national broad money after 1998. National contributions to euro-area
    # M3 (ECB BSI, excl. currency in circulation, EUR m). Not reachable from the environment the
    # page was built in, so these fill on the first run that can reach data-api.ecb.europa.eu.
    *[dict(iso=i, var="M2", how="fill", agg="dec", ecb=f"BSI/M.{c}.Y.V.M30.X.1.U2.2300.Z01.E",
           label="ECB national contribution to euro-area M3", verified=None)
      for i, c in [("DEU", "DE"), ("FRA", "FR"), ("ITA", "IT"), ("ESP", "ES"), ("NLD", "NL")]],
]
DERIVED = [  # computed after the gap fills
    dict(iso="USA", var="infl", from_var="CPI", label="% change of the (spliced) CPI, as WDI computes it"),
]

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data_cache")
_now = lambda: dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def _get(url: str, tries: int = 3, timeout: int = 90) -> bytes:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "forecast-factory/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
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


def _annual(df: pd.DataFrame, agg: str, full_years: bool = True, min_months: int = 9) -> pd.Series:
    """Annual value of a monthly series. A year counts when it has min_months observations
    (full_years=True; 12 for the BIS REER) and, for agg='dec', a December value."""
    d = df.assign(year=df.date.dt.year, month=df.date.dt.month)
    if full_years:
        n = d.groupby("year").size()
        d = d[d.year.isin(n[n >= min_months].index)]
    if agg == "dec":
        return d[d.month == 12].set_index("year").value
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


def add_supplements(panel: pd.DataFrame, last_year: int):
    """Apply SUPPLEMENTS and DERIVED. Returns (panel, provenance rows, status per supplement)."""
    p = panel.copy()
    prov, status = [], []
    for s in SUPPLEMENTS:
        sid = s.get("fred") or s.get("ecb")
        src = "FRED" if "fred" in s else "ECB"
        try:
            m = _fred_monthly(sid) if src == "FRED" else _ecb_monthly(sid)
        except Exception as e:                                      # noqa: BLE001
            status.append({**_slim(s), "status": f"failed: {type(e).__name__}"})
            continue
        sup = _annual(m, s["agg"], min_months=s.get("min_months", 9))
        sup = sup[sup.index <= last_year]
        cur = p[(p.ISO3 == s["iso"]) & (p.variable == s["var"])].set_index("year").value
        if s["how"] == "fill":
            new = sup[~sup.index.isin(cur.index)]
        else:                                                       # splice growth onto the base
            if cur.empty or cur.index.max() not in sup.index:
                status.append({**_slim(s), "status": "no overlap with base series"})
                continue
            t0 = cur.index.max()
            new = (cur[t0] * sup[sup.index > t0] / sup[t0])
        new = new.dropna()
        if len(new):
            p = pd.concat([p, pd.DataFrame({"ISO3": s["iso"], "variable": s["var"],
                                            "year": new.index.astype(int), "value": new.values})])
            prov.append({"ISO3": s["iso"], "variable": s["var"], "source": f"{src} {sid}",
                         "method": s["how"], "first_year": int(new.index.min()),
                         "last_year": int(new.index.max()), "n": int(len(new)), "note": s["label"]})
        status.append({**_slim(s), "status": "ok", "years_added": int(len(new)),
                       "last_observation": str(m.date.max().date())})
    for d in DERIVED:
        base = p[(p.ISO3 == d["iso"]) & (p.variable == d["from_var"])].set_index("year").value.sort_index()
        cur = p[(p.ISO3 == d["iso"]) & (p.variable == d["var"])].set_index("year").value
        g = (100 * (base / base.shift(1) - 1)).dropna()
        new = g[~g.index.isin(cur.index)]
        if len(new):
            p = pd.concat([p, pd.DataFrame({"ISO3": d["iso"], "variable": d["var"],
                                            "year": new.index.astype(int), "value": new.values})])
            prov.append({"ISO3": d["iso"], "variable": d["var"], "source": f"derived from {d['from_var']}",
                         "method": "derived", "first_year": int(new.index.min()),
                         "last_year": int(new.index.max()), "n": int(len(new)), "note": d["label"]})
    p = p.sort_values(["ISO3", "variable", "year"]).reset_index(drop=True)
    return p, prov, status


def _slim(s: dict) -> dict:
    return {"ISO3": s["iso"], "variable": s["var"], "series": s.get("fred") or s.get("ecb"),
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
