# Impact numbers for all complete (50-seed) protection combinations, against the pooled placebo
# (600 runs: 200 seeds x 3 supply levels), Welch 95% CI.
# Output: outputs/covasim/scenarios/v10/impact_vs_placebo_partial.csv
import sys, glob, os, re, pandas as pd
sys.argv = ["x"]; src = open(os.path.join(os.path.dirname(__file__), "v10_sens_analysis.py"), encoding="utf8").read()
exec(src[:src.index("CASES =")])
rows = []
for d in sorted(glob.glob(f"{ROOT}/*_inf*_sev*")):
    sid = os.path.basename(d); m = re.match(r"(conservative|standard|optimistic)_inf(\d+)_sev(\d+)$", sid)
    if not m or m.group(2) == "1": continue
    C = load(sid)
    if len(C) < 50: continue
    s = m.group(1); r = compare(PL[s], C, dict(supply=s, pinf=int(m.group(2)), psev=int(m.group(3))))
    P, Cu = PL[s].assign(u=PL[s].total - PL[s].h65), C.assign(u=C.total - C.h65)
    base, dd, lo, hi = welch(P, Cu, "u"); r.update(pct_u65=100*dd/base, pct_u65_lo=100*lo/base, pct_u65_hi=100*hi/base)
    rows.append(r)
D = pd.DataFrame(rows).sort_values(["supply", "pinf", "psev"]); D.to_csv(f"{OUT}/impact_vs_placebo_partial.csv", index=False)
pd.set_option("display.width", 250)
print(D[["supply","pinf","psev","pct_65","pct_65_lo","pct_65_hi","prev_65","prev_65_lo","prev_65_hi","pct_all","pct_all_lo","pct_all_hi","pct_u65","pct_u65_lo","pct_u65_hi","courses"]].round(1).to_string())
for s in PL: print(s, "placebo all", round(PL[s].total.mean()), "65+", round(PL[s].h65.mean()), round(100*PL[s].h65.mean()/PL[s].total.mean(),1))
