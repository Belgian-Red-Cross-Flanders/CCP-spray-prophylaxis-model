# Slope of reduction (65+) vs mean share on a course: central case (21 points incl. optimistic sensitivity) and per protection combo.
# Check against the direct-effect expectation f = 1 - (1 - Pinf*CN)(1 - Psev*CN), CN = mean delivered CN.
import pandas as pd, numpy as np, json, scipy.stats as st
OUT = "outputs/covasim/scenarios/v10"; R = f"{OUT}/round9"
pop65 = json.load(open(f"{R}/standard_inf40_sev60/seed1/summary.json"))["high_risk_population"]; days = 1209
cov = lambda c: 100 * c * 90 / (pop65 * days)
def thru0(x, y):
    b = (x*y).sum()/(x**2).sum(); r = y - b*x; n = len(x); se = np.sqrt((r**2).sum()/(n-1)/(x**2).sum()); t = st.t.ppf(.975, n-1)
    return b, b-t*se, b+t*se
S = pd.read_csv(f"{OUT}/sensitivity_vs_placebo.csv"); S = S[S.case != "central (standard)"]
Rr = pd.read_csv(f"{OUT}/central_by_supply.csv").assign(case=lambda d: d.supply + " (central)")
O = pd.read_csv(f"{OUT}/sensitivity_optimistic_vs_placebo.csv"); O = O[O.case != "central (optimistic)"]
D = pd.concat([S.assign(kind="std"), Rr.assign(kind="supply"), O.assign(kind="opt")], ignore_index=True); D["coverage"] = cov(D.courses)
# coverage_vs_reduction.csv is written by v10_coverage.py, which labels the cases in full. This script used to
# overwrite it with shorter labels and one column fewer, so the file depended on which script ran last (fixed 17 Dec).
for lab, d in [("17 points", D[D.kind != "opt"]), ("21 points", D)]:
    b, lo, hi = thru0(d.coverage, d.pct_65); lr = st.linregress(d.coverage, d.pct_65)
    print(lab, "slope0 %.3f (%.3f-%.3f)" % (b, lo, hi), "ols slope %.3f int %.2f (+-%.2f) R2 %.3f" % (lr.slope, lr.intercept, st.t.ppf(.975, len(d)-2)*lr.intercept_stderr, lr.rvalue**2))
d = D[D.case != "optimistic (central)"]; lr = st.linregress(d.coverage, d.pct_65); print("21 without optimistic central R2 %.3f" % lr.rvalue**2)
print("mean CN central:", D[["case","cn","coverage","pct_65"]].round(3).to_string())
cn = D.cn.mean(); print("f(0.4,0.6) with mean CN %.3f: %.3f" % (cn, 1-(1-.4*cn)*(1-.6*cn)))
G = pd.read_csv(f"{OUT}/impact_vs_placebo_partial.csv"); G["coverage"] = cov(G.courses)
rows = []
for (pi, ps), g in G.groupby(["pinf", "psev"]):
    b, lo, hi = thru0(g.coverage, g.pct_65); c = g.cn.mean(); f = 1-(1-pi/100*c)*(1-ps/100*c)
    rows.append(dict(pinf=pi, psev=ps, slope=b, lo=lo, hi=hi, f=f, ratio=b/f, slope_opt=(g[g.supply=="optimistic"].pct_65/g[g.supply=="optimistic"].coverage).iloc[0]))
T = pd.DataFrame(rows); T.to_csv(f"{OUT}/slopes_by_protection.csv", index=False); print(T.round(3).to_string())
print("ratio slope/f: median %.2f range %.2f-%.2f" % (T.ratio.median(), T.ratio.min(), T.ratio.max()))
lr = st.linregress(T.f, T.slope); print("slope vs f: b %.2f int %.3f R2 %.3f" % (lr.slope, lr.intercept, lr.rvalue**2))
