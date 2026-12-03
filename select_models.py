"""Pick the leaderboard models: the best specification per model category, topped up to 10.

Input   results/scores.csv from a run of all candidate specifications
        (python evaluate_models.py --all)
Rule    1. score = out-of-sample Theil U2, all countries, median over variables,
           averaged over the 1- and 2-year horizons (lower is better; < 1 beats no-change)
        2. keep the best specification of every category (Panel AR, Ridge, LASSO, ...)
        3. fill the remaining places up to N_KEEP with the next-best specifications,
           at most MAX_PER_CAT per category so that one family cannot crowd out the rest
Output  results/model_selection.csv (all candidates, their scores and whether they are kept)
        and the list to paste into SELECTED in evaluate_models.py

Run:    python select_models.py
"""
from __future__ import annotations

import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
N_KEEP, MAX_PER_CAT = 10, 2
RW, ALL_C, ALL_V = "No-change (random walk)", "All countries", "All variables (median)"
CATEGORY = {
    "panel_ar_country_fe.py": "Panel AR", "panel_ridge_multivar.py": "Ridge",
    "panel_lasso_targeted.py": "LASSO", "panel_random_forest.py": "Random forest",
    "pca_panel_v2.py": "Panel PCA", "multivar_dfm_v2.py": "DFM", "pca_country_v2.py": "Country PCA",
}


def selection_table(scores: pd.DataFrame, log: pd.DataFrame) -> pd.DataFrame:
    s = scores[(scores.ISO3 == ALL_C) & (scores.variable == ALL_V) & (scores.model != RW)]
    t = s.pivot_table(index="model", columns=["sample", "horizon"], values="TheilU")
    out = pd.DataFrame({
        "U2_in_h1": t[("In-sample", 1)], "U2_in_h2": t[("In-sample", 2)],
        "U2_oos_h1": t[("Out-of-sample", 1)], "U2_oos_h2": t[("Out-of-sample", 2)]})
    out["score"] = out[["U2_oos_h1", "U2_oos_h2"]].mean(axis=1)
    oos1 = s[(s["sample"] == "Out-of-sample") & (s.horizon == 1)].set_index("model")
    out["RMSE_oos_h1"], out["DA_oos_h1"], out["n_oos_h1"] = oos1.RMSE, oos1.DA, oos1.n
    lg = log.set_index("model")
    out["category"] = lg.file.map(CATEGORY)
    out["failed_origins"] = lg.failed_origins
    out = out.reset_index().sort_values("score").reset_index(drop=True)

    keep = set(out.groupby("category").score.idxmin())          # best per category
    out["reason"] = ""
    out.loc[list(keep), "reason"] = "best in category"
    for i in out.index:                                            # top up to N_KEEP
        if len(keep) >= N_KEEP:
            break
        if i in keep:
            continue
        if sum(out.loc[j, "category"] == out.loc[i, "category"] for j in keep) < MAX_PER_CAT:
            keep.add(i)
            out.loc[i, "reason"] = "next best overall"
    out["kept"] = out.index.isin(keep)
    return out


def main():
    scores = pd.read_csv(os.path.join(RES, "scores.csv"))
    log = pd.read_csv(os.path.join(RES, "model_run_log.csv"))
    tab = selection_table(scores, log)
    tab.to_csv(os.path.join(RES, "model_selection.csv"), index=False)
    cols = ["model", "category", "score", "U2_oos_h1", "U2_oos_h2", "U2_in_h1", "DA_oos_h1", "reason"]
    print(tab[cols].round(3).to_string(index=False))
    print("\nSELECTED = [")
    for m in tab[tab.kept].model:
        print(f'    "{m}",')
    print("]")


if __name__ == "__main__":
    main()
