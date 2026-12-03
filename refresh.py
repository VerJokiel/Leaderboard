"""Daily data refresh: download every source, check it, and re-run the leaderboard if anything changed.

Steps
  1. DOWNLOAD   all base sources and gap fills (support/fetch_data.py) into memory
  2. CHECK      quality gates against the panel in use; a failed gate keeps the old panel
                - every base source answered and returned >= 95% of its previous rows
                - no country x variable series that existed before has vanished
                - no duplicate keys, no non-finite values
                - large revisions (> 10% on levels, > 2 points on rates) stay under 5% of values
  3. DIFF       new, revised and removed observations -> data_cache/changes/<date>.csv
  4. PUBLISH    only if something changed (or --force): write the new panel, re-estimate the
                10 models (python evaluate_models.py), rebuild results/ and docs/
                if nothing changed: record the check and rebuild the page (fast) so the
                "data checked" date on the page moves on
  5. RECORD     data_cache/refresh_log.json (latest), data_cache/refresh_history.csv (every run),
                results/refresh_summary.md (text for the commit message or pull request)

Exit code: 0 ok (changed or not), 2 a quality gate failed (nothing published), 1 error.

Run:  python refresh.py              daily run
      python refresh.py --dry-run    download and check only, write nothing
      python refresh.py --force      re-estimate even if the data did not change
      python refresh.py --no-eval    publish new data without re-estimating (page from old forecasts)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "support")]

import fetch_data as fd                                    # noqa: E402
from var_classification import LEVEL_VARS                  # noqa: E402

LAST_YEAR = 2026            # panel_<LAST_YEAR>.csv; raise together with CUTOFF in evaluate_models.py
MIN_ROW_SHARE = 0.95
BIG_LEVEL, BIG_RATE, MAX_BIG_SHARE = 0.10, 2.0, 0.05
KEY = ["ISO3", "variable", "year"]
SOURCE_VARS = {"World Bank WDI": set(fd.WB) - {"unemp"}, "IMF WEO": {"gen_govdebt_GDP"},
               "FRED": {"strate", "ltrate", "REER"}}


def diff(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    m = old.merge(new, on=KEY, how="outer", suffixes=("_old", "_new"), indicator=True)
    m["change"] = np.select([m._merge == "right_only", m._merge == "left_only"], ["new", "removed"], "same")
    both = m._merge == "both"
    moved = both & ~np.isclose(m.value_old, m.value_new, rtol=1e-9, atol=1e-9)
    m.loc[moved, "change"] = "revised"
    return m[m.change != "same"].drop(columns="_merge")


def gates(old: pd.DataFrame, new: pd.DataFrame, ch: pd.DataFrame, log: dict) -> list[str]:
    fails = []
    for src, vars_ in SOURCE_VARS.items():
        n_old, n_new = old.variable.isin(vars_).sum(), new.variable.isin(vars_).sum()
        if n_old and n_new < MIN_ROW_SHARE * n_old:
            fails.append(f"{src}: {n_new} rows, was {n_old} (< {MIN_ROW_SHARE:.0%})")
    gone = set(map(tuple, old[["ISO3", "variable"]].drop_duplicates().values)) - \
        set(map(tuple, new[["ISO3", "variable"]].drop_duplicates().values))
    if gone:
        fails.append(f"series vanished: {sorted(gone)[:10]}")
    if new.duplicated(KEY).any():
        fails.append("duplicate ISO3/variable/year keys")
    if not np.isfinite(new.value).all():
        fails.append("non-finite values")
    rev = ch[ch.change == "revised"]
    lvl = rev.variable.isin(LEVEL_VARS)
    big = np.where(lvl, (rev.value_new / rev.value_old - 1).abs() > BIG_LEVEL,
                   (rev.value_new - rev.value_old).abs() > BIG_RATE)
    if len(new) and big.sum() > MAX_BIG_SHARE * len(new):
        fails.append(f"{int(big.sum())} large revisions (> {MAX_BIG_SHARE:.0%} of values)")
    log["large_revisions"] = int(big.sum())
    return fails


def summary_md(log: dict, ch: pd.DataFrame) -> str:
    c = log["changes"]
    lines = [f"# Data refresh {log['run_at'][:10]}: {log['status']}", "",
             f"- new observations: {c['new']}, revised: {c['revised']}, removed: {c['removed']}",
             f"- large revisions: {log.get('large_revisions', 0)}"]
    if log.get("gate_failures"):
        lines += ["- quality gates FAILED, nothing published:"] + [f"  - {f}" for f in log["gate_failures"]]
    for name, s in log.get("sources", {}).items():
        upd = s.get("last_updated")
        upd = f", source last updated {max(upd.values())}" if isinstance(upd, dict) and upd else ""
        lines.append(f"- {name}: {s.get('rows')} rows{upd}")
    bad = [s for s in log.get("supplements", []) if s.get("status") != "ok"]
    if bad:
        lines.append("- gap fills not available: " + ", ".join(f"{s['ISO3']} {s['variable']} ({s['status']})" for s in bad))
    if len(ch):
        top = ch.groupby(["variable", "change"]).size().unstack(fill_value=0)
        try:
            table = top.to_markdown()
        except ImportError:                                  # tabulate not installed
            table = "```\n" + top.to_string() + "\n```"
        lines += ["", "Changes by variable:", "", table]
    if log.get("leaderboard"):
        lines += ["", "Leaderboard (out-of-sample Theil U2, h=1, all countries, median over variables):", ""]
        lines += [f"{i+1}. {m} {u:.3f}" for i, (m, u) in enumerate(log["leaderboard"])]
    return "\n".join(lines) + "\n"


def leaderboard() -> list:
    s = pd.read_csv(os.path.join(HERE, "results", "scores.csv"))
    o = s[(s["sample"] == "Out-of-sample") & (s.variable == "All variables (median)")
          & (s.ISO3 == "All countries") & (s.horizon == 1)].sort_values("TheilU")
    return [(r.model, float(r.TheilU)) for r in o.itertuples()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    args = ap.parse_args()
    run_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    path = os.path.join(fd.CACHE, f"panel_{LAST_YEAR}.csv")
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=KEY + ["value"])
    prev = fd.refresh_info()

    try:
        new, prov, log = fd.download_all(LAST_YEAR)
    except Exception as e:                                  # a base source did not answer
        print(f"download failed: {type(e).__name__}: {e}")
        _history(run_at, "download failed", {}, str(e))
        return 2
    log["run_at"] = run_at
    new, kept_prov = _keep_failed_fills(old, new, log)
    prov = prov + kept_prov
    ch = diff(old, new)
    log["changes"] = {k: int((ch.change == k).sum()) for k in ("new", "revised", "removed")}
    fails = gates(old, new, ch, log)
    changed = len(ch) > 0
    log["status"] = ("rejected" if fails else "updated" if changed or args.force else "no change")
    log["gate_failures"] = fails
    print(summary_md(log, ch))
    if args.dry_run:
        return 2 if fails else 0

    os.makedirs(os.path.join(fd.CACHE, "changes"), exist_ok=True)
    if len(ch):
        ch.to_csv(os.path.join(fd.CACHE, "changes", f"{run_at[:10]}.csv"), index=False)
    if fails:
        _history(run_at, "rejected", log["changes"], "; ".join(fails))
        _write_summary(log, ch)
        return 2
    if log["status"] == "no change":
        prev.update({"checked_at": run_at, "last_check_status": "no change"})
        with open(os.path.join(fd.CACHE, "refresh_log.json"), "w") as f:
            json.dump(prev or log, f, indent=2, default=str)
        subprocess.run([sys.executable, "evaluate_models.py", "--rescore"], cwd=HERE, check=True)
    else:
        log["checked_at"] = run_at
        fd.write_outputs(new, prov, log, LAST_YEAR)
        cmd = ["evaluate_models.py", "--rescore"] if args.no_eval else ["evaluate_models.py"]
        subprocess.run([sys.executable, *cmd], cwd=HERE, check=True)
        log["leaderboard"] = leaderboard()
        with open(os.path.join(fd.CACHE, "refresh_log.json"), "w") as f:
            json.dump(log, f, indent=2, default=str)
    _history(run_at, log["status"], log["changes"], "")
    _write_summary(log, ch)
    return 0


def _keep_failed_fills(old: pd.DataFrame, new: pd.DataFrame, log: dict) -> pd.DataFrame:
    """A gap-fill source that did not answer today keeps yesterday's values (flagged in the log)."""
    pp = os.path.join(fd.CACHE, "provenance.csv")
    if not os.path.exists(pp) or old.empty:
        return new, []
    prov = pd.read_csv(pp)
    kept, kept_prov = [], []
    for s in log.get("supplements", []):
        if s.get("status") == "ok":
            continue
        r = prov[(prov.ISO3 == s["ISO3"]) & (prov.variable == s["variable"]) & (prov.method != "base")]
        for row in r.itertuples():
            o = old[(old.ISO3 == row.ISO3) & (old.variable == row.variable)
                    & old.year.between(row.first_year, row.last_year)]
            o = o[~o.set_index(KEY).index.isin(new.set_index(KEY).index)]
            if len(o):
                new = pd.concat([new, o], ignore_index=True)
                kept.append(f"{row.ISO3} {row.variable}")
                kept_prov.append({**row._asdict(), "note": f"{row.note} (kept from an earlier download)"})
                s["status"] += " (previous values kept)"
    log["kept_previous"] = kept
    for d in kept_prov:
        d.pop("Index", None)
    return new.sort_values(KEY).reset_index(drop=True), kept_prov


def _write_summary(log, ch):
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "refresh_summary.md"), "w") as f:
        f.write(summary_md(log, ch))


def _history(run_at, status, changes, note):
    p = os.path.join(fd.CACHE, "refresh_history.csv")
    row = pd.DataFrame([{"run_at": run_at, "status": status, **changes, "note": note}])
    row.to_csv(p, mode="a", header=not os.path.exists(p), index=False)


if __name__ == "__main__":
    sys.exit(main())
