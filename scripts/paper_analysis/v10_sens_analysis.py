# v10 (round 9, never-treated first): the sensitivity cases and the central case of each supply level,
# against the pooled placebo (600 runs: 200 seeds x 3 supply levels), Welch 95% CI.
# Output in outputs/covasim/scenarios/v10/: sensitivity_vs_placebo.csv, central_by_supply.csv,
# representative_seeds.csv
import pandas as pd, numpy as np, scipy.stats as st, json, os
ROOT = "outputs/covasim/scenarios/v10/round9"
OUT = "outputs/covasim/scenarios/v10"

def run(d):
    df = pd.read_csv(os.path.join(d, "daily.csv"), usecols=["hosp_ccp", "hosp65_ccp"])
    s = json.load(open(os.path.join(d, "summary.json")))
    return dict(total=df.hosp_ccp.sum(), h65=df.hosp65_ccp.sum(), courses=s["courses_allocated"],
                produced=s["courses_produced"], discarded=s["courses_discarded"],
                reached=s["high_risk_population_reached"], cn=s["mean_delivered_cn"])

def load(sid, seeds=range(1, 51)):
    rows = []
    for k in seeds:
        if os.path.exists(f"{ROOT}/{sid}/seed{k}/summary.json"):
            rows.append(dict(seed=k, **run(f"{ROOT}/{sid}/seed{k}")))
    return pd.DataFrame(rows).set_index("seed")

def welch(P, C, col):
    nP, nC = len(P), len(C); base = P[col].mean(); diff = base - C[col].mean()
    a, b = P[col].var(ddof=1) / nP, C[col].var(ddof=1) / nC
    se = np.sqrt(a + b); df = (a + b) ** 2 / (a ** 2 / (nP - 1) + b ** 2 / (nC - 1)); t = st.t.ppf(.975, df)
    return base, diff, diff - t * se, diff + t * se

def compare(P, C, r):
    for col, lab in [("h65", "65"), ("total", "all")]:
        base, d, lo, hi = welch(P, C, col)
        r.update({f"prev_{lab}": d, f"prev_{lab}_lo": lo, f"prev_{lab}_hi": hi, f"pct_{lab}": 100 * d / base,
                  f"pct_{lab}_lo": 100 * lo / base, f"pct_{lab}_hi": 100 * hi / base, f"placebo_{lab}": base})
    r.update(courses=C.courses.mean(), produced=C.produced.mean(), discarded=C.discarded.mean(),
             reached65=C.reached.mean(), cn=C.cn.mean(), n=len(C))
    return r

PL = {s: load(f"{s}_inf1_sev0", range(1, 201)) for s in ["conservative", "standard", "optimistic"]}
print({s: len(p) for s, p in PL.items()})
# 2026-12-10 (user decision): pooled placebo. The three placebo sets are the same no-effect intervention and do not differ
# beyond chance; every scenario is compared with the mean of all 600 placebo runs.
PL_OWN = PL; POOL = pd.concat(PL.values(), ignore_index=True); PL = {s: POOL for s in PL_OWN}

CASES = ["dose600", "dose100", "donors10", "donors50", "donations1", "donations5", "uptake55", "uptake95",
         "capacity500", "capacity1800", "startlate", "startearly", "storage360", "mincn05"]
rows = [compare(PL["standard"], load("standard_inf40_sev60"), dict(case="central (standard)"))]
for c in CASES:
    rows.append(compare(PL["standard"], load(f"sens_{c}_inf40_sev60"), dict(case=c)))
S = pd.DataFrame(rows); S.to_csv(f"{OUT}/sensitivity_vs_placebo.csv", index=False)
print(S[["case", "n", "pct_65", "pct_65_lo", "pct_65_hi", "prev_65", "pct_all", "courses", "reached65", "discarded"]].round(2).to_string())

# central case of each supply level (read by v10_coverage.py and v10_slopes.py)
# 2026-12-17 (user decision): the comparison with random allocation instead of never-treated first was dropped.
# Allocating at random was a bug, not an analysis, and the paper does not report it.
rows = [compare(PL[s], load(f"{s}_inf40_sev60"), dict(supply=s))
        for s in ["conservative", "standard", "optimistic"]]
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/central_by_supply.csv", index=False)
print(R[["supply", "n", "pct_65", "pct_65_lo", "pct_65_hi", "prev_65", "prev_all", "reached65"]].round(2).to_string())

# representative seed (prevented 65+ closest to the mean) for the central case of each supply level
rep = []
for s in ["conservative", "standard", "optimistic"]:
    C = load(f"{s}_inf40_sev60"); prev = PL[s].h65.mean() - C.h65   # 65+ (until 10 Dec: all ages, which did not match the text)
    k = (prev - prev.mean()).abs().idxmin(); rep.append(dict(supply=s, seed=k, prev=prev[k], mean_prev=prev.mean()))
pd.DataFrame(rep).to_csv(f"{OUT}/representative_seeds.csv", index=False); print(pd.DataFrame(rep))
