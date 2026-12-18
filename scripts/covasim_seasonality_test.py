# Quick test before round 7: can seasonal transmission produce the autumn 2020 wave?
#
# Seasonality as in Gavenciak et al. 2022 (PLoS Comput Biol, doi 10.1371/journal.pcbi.1010435), eq. 3:
#   transmission x (1 + gamma * cos(2 pi (day of year - 1 Jan) / 365)), peak on 1 January.
#   Their estimate: R drops 42.1% (95% CI 24.7-53.4%) from 1 January to 1 July = 1 - (1-gamma)/(1+gamma)
#   -> gamma = 0.27 (0.14-0.36).
# Wild-virus period only (to 2021-02-19), round 6 values, mean of the 3 calibration seeds, for several gamma and k.
# Does NOT change covasim_calibration.py: the stringency intervention is replaced here only.
#
#   py scripts/covasim_seasonality_test.py
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import covasim as cv

sys.path.insert(0, os.path.dirname(__file__))
import covasim_calibration as cal
import covasim_validation as val

# Second test: + school holidays (school contacts off). "py scripts/covasim_seasonality_test.py holidays"
# Third test: + school holidays + autumn multiplier on transmission 1 Sep - 18 Oct 2020 (time-specific factor as in
#   Willem et al. 2024), seasonality 0 or 0.18 (Alleman et al. 2023), k 0.88. "py scripts/covasim_seasonality_test.py autumn"
MODE = sys.argv[1] if len(sys.argv) > 1 else ""
HOLIDAYS = MODE in ("holidays", "autumn")
if MODE == "autumn":
    GAMMAS = [0, 0.18]
    PANELS = [(0.88, 1.0), (0.88, 1.15), (0.88, 1.3)]                 # (k, autumn multiplier)
elif MODE == "holidays":
    GAMMAS = [0, 0.14]
    PANELS = [(0.85, 1.0), (0.88, 1.0), (0.91, 1.0)]
else:
    GAMMAS = [0, 0.14, 0.27, 0.36]
    PANELS = [(0.85, 1.0), (0.91, 1.0), (0.97, 1.0)]                  # round 6 fitted k = 0.914
AUTUMN = ("2020-09-01", "2020-10-18")   # until the measures of 19 Oct 2020
TAG = f"_{MODE}" if MODE else ""
# Belgian school holidays, www.feestdagen-belgie.be/schoolvakanties-20xx-belgie (checked 3 Dec 2026; Flemish calendar,
# the same for the French-speaking community until 2021-22; it changed from 2022-23, not yet included).
# Covid closures of spring 2020 are in the stringency index. Covid changes NOT on that site: no classes 29 Mar - 2 Apr
# 2021 (week before Easter), Christmas 2021 one week earlier from 20 Dec (primary schools) - TO CHECK.
# Not included: half-time distance learning in secondary schools from 16 Nov 2020 (code orange).
SCHOOL_HOLIDAYS = [
    ("2020-07-01", "2020-08-31"), ("2020-11-02", "2020-11-15"), ("2020-12-21", "2021-01-03"),
    ("2021-02-15", "2021-02-21"), ("2021-03-29", "2021-04-18"), ("2021-05-13", "2021-05-14"), ("2021-07-01", "2021-08-31"),
    ("2021-11-01", "2021-11-07"), ("2021-12-20", "2022-01-09"), ("2022-02-28", "2022-03-06"),
    ("2022-04-04", "2022-04-18"), ("2022-05-26", "2022-05-27"), ("2022-07-01", "2022-08-31"), ("2022-10-31", "2022-11-06"),
    ("2022-12-26", "2023-01-08"), ("2023-02-20", "2023-02-26"), ("2023-04-03", "2023-04-16"), ("2023-05-18", "2023-05-19"),
]


def school_holidays():
    """School contact layer off during the school holidays."""
    days, changes = [], []
    for start, end in SCHOOL_HOLIDAYS:
        days += [start, str((pd.Timestamp(end) + pd.Timedelta(days=1)).date())]
        changes += [0.0, 1.0]
    return cv.change_beta(days=days, changes=changes, layers="s", label="school_holidays")


if HOLIDAYS:
    _vacc = cal.vaccination_interventions
    cal.vaccination_interventions = lambda *a, **kw: _vacc(*a, **kw) + [school_holidays()]
END = "2021-02-19"              # end of the wild period
PEAK = pd.Timestamp("2020-01-01")


def seasonal_stringency(gamma, autumn=1.0):
    def intervention(stringency, k):
        dates = pd.date_range(cal.START, periods=len(stringency))
        season = 1 + gamma * np.cos(2 * np.pi * (dates - PEAK).days / 365)
        season = season * np.where((dates >= AUTUMN[0]) & (dates <= AUTUMN[1]), autumn, 1.0)
        changes = (1 - k * stringency["stringency_index"].to_numpy() / 100) * season
        return cv.change_beta(days=list(range(len(stringency))), changes=list(changes), label=f"stringency_k{k}")
    return intervention


if __name__ == "__main__":
    p0 = {**cal.DEFAULTS, **json.load(open(cal.PARAMS_FILE)), "sev_imm_odds": 3}
    data = cal.load_belgian_data()
    stringency = cal.load_stringency()
    primary, booster = cal.load_vaccination()
    curves, rows = {}, []
    for gamma in GAMMAS:
        for k, autumn in PANELS:
            cal.stringency_intervention = seasonal_stringency(gamma, autumn)
            p = {**p0, "k": k}
            sims, infected = [], []
            for seed in cal.CAL_SEEDS:
                sim = cal.make_sim(p, stringency, primary, booster, end_day=END, seed=seed)
                sim["analyzers"] = [val.Validation(label="validation")]
                sim.run()
                infected += sim.get_analyzer("validation").infected
                sim.shrink()
                sims.append(sim)
            curves[(gamma, k, autumn)] = pd.concat([pd.Series(s.results["new_severe"].values, index=pd.DatetimeIndex(s.datevec))
                                            for s in sims], axis=1).mean(axis=1)
            inf = pd.DataFrame(infected).groupby(["date", "group"])["model"].mean()
            row = dict(gamma=gamma, k=k, autumn=autumn, error=round(cal.period_error(sims, data, cal.START, END), 3))
            for (d, g), v in inf.items():
                row[f"{g} {d[:7]}"] = round(v, 1)
            c = curves[(gamma, k, autumn)].rolling(7).mean()
            row["autumn peak"] = round(c["2020-09-01":"2021-01-31"].max())
            row["autumn peak date"] = str(c["2020-09-01":"2021-01-31"].idxmax().date())
            rows.append(row)
            print(row, flush=True)
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("\nData: autumn peak 740/day around 2020-11-03; ever infected Jul 2020 5.6/4.0/2.4, Jan 2021 18.9/13.5/10.7")
    print(table.to_string(index=False))
    table.to_csv(os.path.join(cal.OUT, f"seasonality_test{TAG}.csv"), index=False)

    fig, ax = plt.subplots(1, len(PANELS), figsize=(15, 4.5), sharey=True)
    obs = data.set_index("date")["hospitalizations"].rolling(7, center=True).mean()[cal.START:END]
    colors = ["#7d7d7d"] + cal.RUN_COLORS   # gamma 0 = gray
    for a, (k, autumn) in zip(ax, PANELS):
        a.plot(obs.index, obs, color=cal.DATA_COLOR, linewidth=2.5, label="Belgium (Sciensano)")
        for color, gamma in zip(colors, GAMMAS):
            a.plot(curves[(gamma, k, autumn)].rolling(7, center=True).mean(), color=color, linewidth=1.5,
                   label=f"seasonality {gamma}")
        a.set_title(f"k = {k}" + (f", autumn x{autumn}" if MODE == "autumn" else ""), loc="left")
        a.grid(alpha=0.3, linewidth=0.5)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    ax[0].set_ylabel("Daily new hospitalizations (7-day mean)")
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle(("School holidays + s" if HOLIDAYS else "S") + "easonality test, wild period (round 6 values, mean of 3 seeds)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(cal.OUT, f"seasonality_test{TAG}.png"), dpi=200, bbox_inches="tight")
    print("saved", os.path.join(cal.OUT, f"seasonality_test{TAG}.png"))
