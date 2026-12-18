# Builds the small data set the app reads (outputs/app/), from the full scenario runs (outputs/covasim/scenarios/v10/round9/,
# not in git: too large). Run after the paper analysis (scripts/paper_analysis/v10_impact.py makes impact_vs_placebo_partial.csv):
#   py scripts/app_data.py
# outputs/app/
#   impact.csv             each supply x protection combination vs the pooled placebo (600 runs), Welch 95% CI
#                          (copy of the paper's impact_vs_placebo_partial.csv) + the representative seed
#   mean_daily.csv.gz      daily hospitalisations (all ages, 65+): mean of the 50 runs of each combination,
#                          and of the 600 placebo runs (sid "placebo")
#   runs/<sid>/            the representative run of each combination (daily.csv.gz, delivered.csv.gz, summary.json)
# Representative run = the seed whose hospitalisations prevented among people aged 65 or older (vs the placebo mean) is
# closest to the mean of the 50 seeds (as in the paper, Figure 3).
import os, json, shutil
import numpy as np
import pandas as pd

V10 = "outputs/covasim/scenarios/v10"
RUNS = f"{V10}/round9"
OUT = "outputs/app"
SUPPLY = ["conservative", "standard", "optimistic"]
SEEDS = range(1, 51)
PLACEBO_SEEDS = range(1, 201)
COLS = ["hosp_ccp", "hosp65_ccp"]
# columns of daily.csv kept for the app (the *_baseline columns are the untouched runs without CCP: not a fair control)
KEEP = ["date", "hosp_ccp", "hosp65_ccp", "waiting_list", "treatment_starts", "active_patients", "remaining_courses",
        "delivered_courses", "delivered_cn", "delivered_wild", "delivered_alpha", "delivered_delta", "delivered_omicron_like"]


def daily(sid, seed):
    return pd.read_csv(f"{RUNS}/{sid}/seed{seed}/daily.csv", usecols=["date"] + COLS)


if __name__ == "__main__":
    os.makedirs(f"{OUT}/runs", exist_ok=True)
    placebo = [daily(f"{s}_inf1_sev0", k) for s in SUPPLY for k in PLACEBO_SEEDS]   # pooled placebo, 600 runs
    dates = placebo[0]["date"]
    placebo_mean = pd.concat([d[COLS] for d in placebo]).groupby(level=0).mean()
    placebo_h65 = np.mean([d.hosp65_ccp.sum() for d in placebo])
    means = [placebo_mean.assign(sid="placebo", date=dates)]

    impact = pd.read_csv(f"{V10}/impact_vs_placebo_partial.csv")
    rep = []
    for _, r in impact.iterrows():
        sid = f"{r.supply}_inf{r.pinf}_sev{r.psev}"
        runs = {k: daily(sid, k) for k in SEEDS}
        means.append(pd.concat([d[COLS] for d in runs.values()]).groupby(level=0).mean().assign(sid=sid, date=dates))
        prevented = pd.Series({k: placebo_h65 - d.hosp65_ccp.sum() for k, d in runs.items()})
        seed = int((prevented - prevented.mean()).abs().idxmin())
        rep.append(seed)
        src, dst = f"{RUNS}/{sid}/seed{seed}", f"{OUT}/runs/{sid}"
        os.makedirs(dst, exist_ok=True)
        pd.read_csv(f"{src}/daily.csv", usecols=KEEP).to_csv(f"{dst}/daily.csv.gz", index=False, float_format="%.6g")
        pd.read_csv(f"{src}/delivered.csv", usecols=["date", "age", "cn", "donor_variant"]).to_csv(
            f"{dst}/delivered.csv.gz", index=False, float_format="%.4g")
        shutil.copy(f"{src}/summary.json", dst)
        print(sid, "seed", seed, flush=True)
    impact["rep_seed"] = rep
    impact.to_csv(f"{OUT}/impact.csv", index=False)
    pd.concat(means)[["sid", "date"] + COLS].to_csv(f"{OUT}/mean_daily.csv.gz", index=False, float_format="%.6g")
    print("saved", OUT)
