# Validation (not used in the fit): COVID-19 deaths in the calibrated model vs Sciensano (COVID19BE_MORT).
# Death probabilities are Covasim's defaults (Verity et al. 2020 / Hazelton), not calibrated, so this only checks the
# order of magnitude. Note: Sciensano counts include suspected deaths in nursing homes (mainly spring 2020).
# Runs the 3 calibration seeds with the fitted parameters; saves a table, a csv and a figure in the round folder.
#   py scripts/covasim_deaths_check.py [params.json] [output folder]
import os
import sys
import json
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
import covasim_calibration as cal

params_file = sys.argv[1] if len(sys.argv) > 1 else cal.PARAMS_FILE
out = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(params_file)
fitted = json.load(open(params_file))
stringency = cal.load_stringency()
primary, booster = cal.load_vaccination()

deaths = []
for seed in cal.CAL_SEEDS:
    sim = cal.make_sim({**cal.DEFAULTS, **fitted}, stringency, primary, booster, seed=seed)
    sim.run()
    deaths.append(pd.Series(sim.results["new_deaths"].values, index=pd.DatetimeIndex(sim.datevec)))
    print(f"  seed {seed} done", flush=True)
model = pd.concat(deaths, axis=1).mean(axis=1)

mort = pd.read_csv("data_raw/COVID19BE_MORT.csv", parse_dates=["DATE"])
data = mort.groupby("DATE")["DEATHS"].sum().reindex(model.index, fill_value=0)

# Same periods as the hospital-admission comparison in Appendix A (dominant-variant periods of the calibration)
periods = {"Mar-Jun 2020": (cal.START, "2020-06-30"), "Jul 2020-19 Feb 2021": ("2020-07-01", "2021-02-19"),
           "Alpha": ("2021-02-20", "2021-06-28"), "Delta": ("2021-06-29", "2021-12-30"),
           "Omicron, to Mar 2022": ("2021-12-31", "2022-03-31"), "Omicron, Apr-Sep 2022": ("2022-04-01", "2022-09-30"),
           "Omicron, Oct 2022-Jan 2023": ("2022-10-01", "2023-01-31"), "Omicron, Feb-Jun 2023": ("2023-02-01", cal.END),
           "Omicron, all": ("2021-12-31", cal.END), "Total": (cal.START, cal.END)}
pd.DataFrame({"model": model, "data": data}).to_csv(os.path.join(out, "validation_deaths_daily.csv"), index_label="date")
table = pd.DataFrame([dict(period=k, data=int(data[a:b].sum()), model=int(round(model[a:b].sum())))
                      for k, (a, b) in periods.items()])
table["model/data"] = (table["model"] / table["data"]).round(2)
table.to_csv(os.path.join(out, "validation_deaths.csv"), index=False)
print(table.to_string(index=False))

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(data.index, data.rolling(7, center=True).mean(), color=cal.DATA_COLOR, linewidth=2.5, label="Belgium (Sciensano)")
ax.plot(model.index, model.rolling(7, center=True).mean(), color=cal.MODEL_COLOR, linewidth=1.8,
        label=f"Model (mean of {len(cal.CAL_SEEDS)} runs; not calibrated to deaths)")
ax.set_ylabel("Deaths per day (7-day mean)")
ax.set_title("COVID-19 deaths: model vs data", loc="left")
ax.legend(frameon=False)
ax.grid(alpha=0.3, linewidth=0.5)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.set_xlim(pd.Timestamp(cal.START), pd.Timestamp(cal.END))
fig.tight_layout()
fig.savefig(os.path.join(out, "validation_deaths.png"), dpi=300, bbox_inches="tight")
