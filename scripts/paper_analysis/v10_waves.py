# Hospitalisations among people aged 65+ by wave: placebo share, share prevented and mean share on a course,
# central protection case (Pinf 0.4, Psev 0.6), three supply scenarios. Pooled placebo (600 runs), Welch CI.
# Wave boundaries: first wave until 31 Jul 2020; then the dominance dates of Table 4 (Alpha 20 Feb 2021,
# Delta 29 Jun 2021, Omicron-like 31 Dec 2021).
# Output: outputs/covasim/scenarios/v10/waves_central.csv
import pandas as pd, numpy as np, scipy.stats as st, json, os
ROOT = "outputs/covasim/scenarios/v10/round9"; OUT = "outputs/covasim/scenarios/v10"
W = [("first wave", "2020-03-01", "2020-07-31"), ("autumn 2020", "2020-08-01", "2021-02-19"),
     ("Alpha", "2021-02-20", "2021-06-28"), ("Delta", "2021-06-29", "2021-12-30"),
     ("Omicron-like", "2021-12-31", "2023-12-31"), ("later waves (Alpha to end)", "2021-02-20", "2023-12-31"),
     ("whole period", "2020-03-01", "2023-12-31")]
POP65 = json.load(open(f"{ROOT}/standard_inf40_sev60/seed1/summary.json"))["high_risk_population"]

def run(d):
    x = pd.read_csv(f"{d}/daily.csv", usecols=["date", "hosp65_ccp", "active_patients"], parse_dates=["date"]).set_index("date")
    return {n: dict(h=x.hosp65_ccp.loc[a:b].sum(), cov=x.active_patients.loc[a:b].mean() / POP65) for n, a, b in W}

def runs(sid, seeds):
    return [run(f"{ROOT}/{sid}/seed{k}") for k in seeds if os.path.exists(f"{ROOT}/{sid}/seed{k}/daily.csv")]

def welch(p, c):
    p, c = np.asarray(p), np.asarray(c); a, b = p.var(ddof=1) / len(p), c.var(ddof=1) / len(c)
    d = p.mean() - c.mean(); se = np.sqrt(a + b); df = (a + b) ** 2 / (a ** 2 / (len(p) - 1) + b ** 2 / (len(c) - 1))
    t = st.t.ppf(.975, df); return p.mean(), d, d - t * se, d + t * se

PL = sum((runs(f"{s}_inf1_sev0", range(1, 201)) for s in ["conservative", "standard", "optimistic"]), [])
print("placebo runs:", len(PL), " pop65:", round(POP65))
tot = np.mean([r["whole period"]["h"] for r in PL])
rows = []
for s in ["conservative", "standard", "optimistic"]:
    C = runs(f"{s}_inf40_sev60", range(1, 51))
    for n, _, _ in W:
        base, d, lo, hi = welch([r[n]["h"] for r in PL], [r[n]["h"] for r in C])
        rows.append(dict(supply=s, wave=n, placebo_h65=base, placebo_share_pct=100 * base / tot, prevented=d,
                         prevented_lo=lo, prevented_hi=hi, pct=100 * d / base, pct_lo=100 * lo / base, pct_hi=100 * hi / base,
                         on_course_pct=100 * np.mean([r[n]["cov"] for r in C]), n=len(C)))
D = pd.DataFrame(rows); D.to_csv(f"{OUT}/waves_central.csv", index=False)
print(D.round(1).to_string())
