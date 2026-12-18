# Appendix check of the number of agents: one run of the round-9 epidemic (no CCP) with 500,000 agents compared with the
# 200 runs with 100,000 agents (seeds 1-200, saved by covasim_scenarios.baseline()). Takes a few hours and ~3 GB of memory.
#   python scripts/paper_analysis/population_size_check.py          run (if not saved yet) and compare
# Output in outputs/covasim/calibration/round9/: pop500000_daily.csv, population_size_check.csv / .png
import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import json
import numpy as np
import pandas as pd

OUT = "outputs/covasim/calibration/round9"
POP = 500_000
LARGE = f"{OUT}/pop{POP}_daily.csv"
SEEDS = range(1, 201)


def run_large():
    import covasim_calibration as cal
    import covasim_simulation as base
    import covasim_scenarios as sc
    params_file, overrides = sc.EPIDEMICS[sc.EPIDEMIC]
    p = {**cal.DEFAULTS, **json.load(open(params_file)), **overrides}
    primary, booster = cal.load_vaccination()
    sim = cal.make_sim(p, cal.load_stringency(), primary, booster, seed=1, pop_size=POP)
    sim["analyzers"] = [base.SevereByAge()]
    sim.run()
    base.daily_outputs(sim).to_csv(LARGE, index=False)


if __name__ == "__main__":
    if not os.path.exists(LARGE):
        run_large()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    big = pd.read_csv(LARGE, parse_dates=["date"])
    runs = {k: pd.read_csv(f"outputs/covasim/baseline_round9_seed{k}.csv", parse_dates=["date"]) for k in SEEDS}
    rows = []
    for col, lab in [("new_infections", "Infections"), ("new_severe", "Hospitalisations"),
                     ("new_severe_65plus", "Hospitalisations, 65+"), ("new_deaths", "Deaths")]:
        tot = np.array([d[col].sum() for d in runs.values()])
        x = big[col].sum()
        rows.append(dict(outcome=lab, agents_500k=x, mean_100k=tot.mean(), p10_100k=np.percentile(tot, 10),
                         p90_100k=np.percentile(tot, 90), min_100k=tot.min(), max_100k=tot.max(),
                         ratio=x / tot.mean(), percentile=100 * (tot < x).mean()))
    T = pd.DataFrame(rows)
    T.to_csv(f"{OUT}/population_size_check.csv", index=False)
    print(T.round(2).to_string())

    W = pd.concat([d.set_index("date").new_severe for d in runs.values()], axis=1).rolling(7, center=True).mean()
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.fill_between(W.index, W.quantile(0.1, axis=1), W.quantile(0.9, axis=1), color="#2a78d6", alpha=0.25, lw=0,
                    label="100,000 agents: 10th-90th percentile of 200 runs")
    ax.plot(W.index, W.median(axis=1), color="#2a78d6", lw=1.2, label="100,000 agents: median")
    ax.plot(big.date, big.new_severe.rolling(7, center=True).mean(), color="#eb6834", lw=1.2, label="500,000 agents: one run")
    ax.set_ylabel("Hospital admissions per day\n(7-day mean)")
    ax.grid(color="#e5e5e5", lw=0.5); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/population_size_check.png", dpi=300)
    print("saved")
