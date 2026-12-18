# Paper figure (Supplementary Figure S1): calibrated epidemic vs Belgian data.
#   A: daily new hospital admissions, Sciensano vs calibrated model (mean of the 3 calibration seeds, as in the fit)
#   B: share of new infections per variant, Sciensano genomic surveillance vs model (same 3 seeds)
# Uses the fitted values in PARAMS_FILE (or a file given as argument).
#   py scripts/covasim_figure_calibration.py [params.json]
import os
import sys
import json
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
import covasim_calibration as cal

params_file = sys.argv[1] if len(sys.argv) > 1 else cal.PARAMS_FILE
fitted = json.load(open(params_file))
data = cal.load_belgian_data()
shares_data = cal.load_variant_shares()
stringency = cal.load_stringency()
primary, booster = cal.load_vaccination()

hosp, shares = [], []
for seed in cal.CAL_SEEDS:
    sim = cal.make_sim({**cal.DEFAULTS, **fitted}, stringency, primary, booster, seed=seed)
    sim.run()
    hosp.append(pd.Series(sim.results["new_severe"].values, index=pd.DatetimeIndex(sim.datevec)))
    shares.append(cal.model_variant_shares(sim))
    print(f"  seed {seed} done", flush=True)
hosp = pd.concat(hosp, axis=1)
model_shares = sum(shares) / len(shares)
pd.DataFrame({"hosp_mean": hosp.mean(axis=1), **{f"hosp_seed{s}": hosp[i] for i, s in enumerate(cal.CAL_SEEDS)},
              **{f"share_{v}": model_shares[v] for v in model_shares}}).to_csv(
    os.path.join(cal.OUT, "figure_calibration_model.csv"), index_label="date")

obs = data.set_index("date")["hospitalizations"].rolling(7, center=True).mean()
fig, (a, b) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
a.plot(obs.index, obs, color=cal.DATA_COLOR, linewidth=2.5, label="Belgium (Sciensano)")
a.plot(hosp.index, hosp.mean(axis=1).rolling(7, center=True).mean(), color=cal.MODEL_COLOR, linewidth=1.8,
       label=f"Model (mean of {len(cal.CAL_SEEDS)} runs)")
a.set_ylabel("Hospital admissions per day\n(7-day mean)")
a.set_title("A  Daily new hospital admissions", loc="left")
a.legend(frameon=False, loc="upper right")

for color, name in zip(cal.RUN_COLORS, ["Alpha", "Delta", "Omicron"]):
    b.plot(shares_data.index, shares_data[name] * 100, color=color,   # Sciensano shares are fractions
           linewidth=2.5, label=f"{name}, Sciensano")
    b.plot(model_shares.index, model_shares[name] * 100, color=color, linewidth=1.5, linestyle="--",
           label=f"{name}, model")
b.set_ylabel("Share of new infections (%)")
b.set_ylim(0, 102)
b.set_title("B  Variant shares (solid: sequencing data; dashed: model)", loc="left")
b.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")   # 2020 is empty there

for ax in (a, b):
    for period in cal.PERIODS[:-1]:
        ax.axvline(pd.Timestamp(period["end"]), color="#8a8986", linewidth=0.8, linestyle=":")
    ax.grid(alpha=0.3, linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
b.set_xlim(pd.Timestamp(cal.START), pd.Timestamp(cal.END))
fig.tight_layout()
out = os.path.join(cal.OUT, "figure_calibration.png")
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
