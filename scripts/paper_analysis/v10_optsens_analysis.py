# Optimistic sensitivity (4 demand-side cases) vs optimistic placebo (200) and vs optimistic central (50 vs 50).
import os, sys, json, pandas as pd, numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "v10_sens_analysis.py"), encoding="utf8").read()
exec(src[:src.index("CASES =")])
C0 = load("optimistic_inf40_sev60")
rows = [compare(PL["optimistic"], C0, dict(case="central (optimistic)"))]
for c in ["uptake55", "uptake75", "startcons", "startstd"]:
    C = load(f"optsens_{c}_inf40_sev60"); r = compare(PL["optimistic"], C, dict(case=f"opt_{c}"))
    # case hospitalisations minus central, in percentage points of the placebo mean (positive = case prevents LESS)
    base = PL["optimistic"].h65.mean(); _, d, lo, hi = welch(C, C0, "h65")
    r.update(diff_pp=100*d/base, diff_lo=100*lo/base, diff_hi=100*hi/base); rows.append(r)
O = pd.DataFrame(rows); O.to_csv(f"{OUT}/sensitivity_optimistic_vs_placebo.csv", index=False)
print(O[["case","n","pct_65","pct_65_lo","pct_65_hi","prev_65","diff_pp","diff_lo","diff_hi","courses","produced","discarded","reached65","cn"]].round(2).to_string())
# same diff for the standard sensitivity (for the text) - check existing claims
