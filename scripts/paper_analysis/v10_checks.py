# Three checks on the central case (Pinf 0.4, Psev 0.6), 50 seeds per supply scenario:
#   1. each sensitivity case minus standard supply (the same placebo cancels, so this is a Welch test on
#      50 vs 50 runs, expressed in percentage points of the pooled placebo mean);
#   2. how long the delivered plasma had been stored, and how well it matched the circulating variant;
#   3. the period of the sawtooth in treatment courses started with optimistic supply.
# Output in outputs/covasim/scenarios/v10/: sensitivity_vs_standard.csv, storage_and_matching.csv
import pandas as pd, numpy as np, scipy.stats as st, os, glob
R = "outputs/covasim/scenarios/v10/round9"
def h65(sid): return pd.Series({k: pd.read_csv(f"{R}/{sid}/seed{k}/daily.csv", usecols=["hosp65_ccp"]).hosp65_ccp.sum() for k in range(1, 51)})
std = h65("standard_inf40_sev60"); P = pd.Series([pd.read_csv(f"{R}/{s}_inf1_sev0/seed{k}/daily.csv", usecols=["hosp65_ccp"]).hosp65_ccp.sum()
                for s in ["conservative", "standard", "optimistic"] for k in range(1, 201)]).mean()   # pooled placebo (600 runs; 10 Dec)
rows = []
for c in ["dose600","dose100","donors10","donors50","donations1","donations5","uptake55","uptake95","capacity500","capacity1800","startlate","startearly","storage360","mincn05"]:
    x = h65(f"sens_{c}_inf40_sev60"); d = std.mean() - x.mean()   # positive = case prevents more than standard
    a, b = std.var(ddof=1)/50, x.var(ddof=1)/50; se = np.sqrt(a+b); df = (a+b)**2/(a**2/49+b**2/49); t = st.t.ppf(.975, df)
    rows.append(dict(case=c, diff_pp=100*d/P, lo_pp=100*(d-t*se)/P, hi_pp=100*(d+t*se)/P, chance=(d-t*se) < 0 < (d+t*se)))
D = pd.DataFrame(rows); D.to_csv("outputs/covasim/scenarios/v10/sensitivity_vs_standard.csv", index=False); print(D.round(1).to_string())
# Storage age of the delivered plasma, and how well it matched the variant the patient met.
# Every statistic is weighted by the number of courses in the row, not by the number of rows.
# Poorly matched = cross-neutralisation below 0.5, which only happens for Omicron-like patients (Table 3),
# so the delay is counted from the day the Omicron-like variant became dominant (as in v10_waves.py).
DELTA, OMICRON = pd.Timestamp("2021-06-29"), pd.Timestamp("2021-12-31")   # first day each variant is dominant
def wq(d, q, col="age"):          # weighted quantile
    d = d.sort_values(col); c = d.courses.cumsum() / d.courses.sum()
    return float(d[col][c >= q].iloc[0])
rows = []
for s in ["conservative", "standard", "optimistic"]:
    per_run, A = [], []
    for k in range(1, 51):
        a = pd.read_csv(f"{R}/{s}_inf40_sev60/seed{k}/delivered.csv", parse_dates=["date"])
        poor = a[a.cn < 0.5]
        per_run.append(100 * poor.courses.sum() / a.courses.sum())
        A.append(a)
    a = pd.concat(A, ignore_index=True); w = a.courses; per_run = pd.Series(per_run)
    poor = a[a.cn < 0.5].assign(days=lambda d: (d.date - OMICRON).dt.days)
    share = lambda m: 100 * w[m].sum() / w.sum()
    alpha_in_delta = (a.donor_variant == "alpha") & (a.date >= DELTA) & (a.date < OMICRON)
    rows.append(dict(supply=s, mean_age=(a.age * w).sum() / w.sum(), median_age=wq(a, .5), p90_age=wq(a, .9),
                     p99_age=wq(a, .99), max_age=a.age.max(), same_day_pct=share(a.age == 0), over30d_pct=share(a.age > 30),
                     poor_pct=per_run.mean(), poor_pct_min_run=per_run.min(), poor_pct_max_run=per_run.max(),
                     poor_p99_days_after_omicron=wq(poor, .99, "days"),
                     poor_last_day_after_omicron=poor.days.max(),    # the latest in any of the 50 runs
                     alpha_plasma_in_delta_period_pct=share(alpha_in_delta)))
S = pd.DataFrame(rows); S.to_csv("outputs/covasim/scenarios/v10/storage_and_matching.csv", index=False)
print(S.round(2).to_string())
d = pd.read_csv(f"{R}/optimistic_inf40_sev60/seed{pd.read_csv("outputs/covasim/scenarios/v10/representative_seeds.csv").set_index("supply").seed["optimistic"]}/daily.csv", parse_dates=["date"]).set_index("date").treatment_starts
w = d["2022-01-01":].resample("W").sum(); pk = w[(w > w.shift(1)) & (w > w.shift(-1)) & (w > w.quantile(.7))]
print("optimistic weekly peaks:", list(pk.index.date)); print("gaps (days):", list(np.diff(pk.index).astype("timedelta64[D]").astype(int)))
