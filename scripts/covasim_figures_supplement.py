# Paper versions of Supplementary Figures S1, S3 and S4 (S2: covasim_figure_calibration.py). No simulations: they
# read the data and the saved calibration / validation results of one calibration round.
#   S1  model inputs: stringency index, school holidays, autumn 2020 factor; Belgian hospital admissions
#   S3  calibration progress: fit error of every trial per dominant-variant period
#   S4  validation: share ever infected (serosurveys) and protection of earlier infection vs Omicron (Bobrovitz)
#   py scripts/covasim_figures_supplement.py [round folder]   (default outputs/covasim/calibration/round9, the epidemic of the paper)
import os
import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
import covasim_calibration as cal

ROUND = sys.argv[1] if len(sys.argv) > 1 else os.path.join(cal.OUT, "round9")
PERIOD_NAMES = {"wild": "Wuhan", "alpha": "Alpha", "delta": "Delta", "omicron": "Omicron"}
GREY = "#8a8986"


def tidy(ax):
    ax.grid(alpha=0.3, linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ---------- S1: inputs ----------
data = cal.load_belgian_data()
stringency = cal.load_stringency()
dates = pd.to_datetime(stringency["date"])
fig, ax = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.2, 0.45, 1.4]})
ax[0].plot(dates, stringency["stringency_index"], color=GREY, linewidth=2)
ax[0].axvspan(pd.Timestamp(cal.AUTUMN_2020[0]), pd.Timestamp(cal.AUTUMN_2020[1]), color=cal.MODEL_COLOR, alpha=0.2,
              linewidth=0, label="additional transmission factor (fitted)")
ax[0].axvline(pd.Timestamp("2022-12-31"), color=GREY, linewidth=1, linestyle="--")
ax[0].text(pd.Timestamp("2023-01-10"), 60, "index ends;\nlast value kept", color=GREY, fontsize=8)
ax[0].set_ylim(0, 100)
ax[0].set_ylabel("Index (0-100)")
ax[0].set_title("A  Stringency index, Belgium (OxCGRT via Our World in Data)", loc="left")
ax[0].legend(frameon=False, fontsize=8, loc="upper center")
f = cal.SHARE_FL * cal.school_open(cal.SCHOOL_HOLIDAYS_FL, dates) + \
    (1 - cal.SHARE_FL) * cal.school_open(cal.SCHOOL_HOLIDAYS_FWB, dates)
ax[1].fill_between(dates, 0, f, step="post", color=GREY, alpha=0.5, linewidth=0)
ax[1].set_ylim(0, 1.05)
ax[1].set_yticks([0, 1])
ax[1].set_ylabel("School\ncontacts")
ax[1].set_title("B  School contacts in the model (0 = holidays; closures in 2020 are in the index)", loc="left")
ax[2].plot(data["date"], data["hospitalizations"].rolling(7, center=True).mean(), color=cal.DATA_COLOR, linewidth=2)
ax[2].set_ylabel("Hospital admissions per day\n(7-day mean)")
ax[2].set_title("C  Daily new hospital admissions, Belgium (Sciensano)", loc="left")
for a in ax:
    tidy(a)
ax[2].set_xlim(pd.Timestamp(cal.START), pd.Timestamp(cal.END))
fig.tight_layout()
fig.savefig(os.path.join(ROUND, "figure_S1_inputs.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------- S3: calibration progress ----------
fig, axes = plt.subplots(1, len(cal.PERIODS), figsize=(12, 3.4), sharey=True)
for ax, period in zip(axes, cal.PERIODS):
    err = pd.read_csv(os.path.join(ROUND, f"step4_trials_{period['name']}.csv"))["error"].to_numpy()
    trial = np.arange(1, len(err) + 1)
    ax.scatter(trial, err, s=10, color=GREY, alpha=0.6, label="trial")
    ax.plot(trial, np.minimum.accumulate(err), color=cal.MODEL_COLOR, linewidth=2, label="best so far")
    ax.scatter([1], [err[0]], s=40, color=cal.DATA_COLOR, zorder=3, label="starting values")
    ax.set_title(f"{PERIOD_NAMES[period['name']]}: {err[0]:.2f} → {err.min():.2f}", loc="left", fontsize=10)
    ax.set_xlabel("Trial")
    ax.set_yscale("log")
    tidy(ax)
axes[0].set_ylabel("Fit error (log scale)")
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(ROUND, "figure_S3_calibration_progress.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------- S4: validation ----------
sero = pd.read_csv(os.path.join(ROUND, "step7_serosurveys.csv"))
prot = pd.read_csv(os.path.join(ROUND, "step7_prior_infection_protection.csv"))
month = lambda d: pd.Timestamp(d).strftime("%b %Y")
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.3, 1]})
x = np.arange(len(sero))
ax[0].scatter(x, sero["data"], s=70, color=cal.DATA_COLOR, label="serosurvey estimate", zorder=3)
ax[0].scatter(x, sero["model"], s=35, marker="s", color=cal.MODEL_COLOR, label="model (mean of 3 runs)", zorder=4)
fit = sero["source"].str.startswith("Braeye")
ax[0].axvline(fit.sum() - 0.5, color=GREY, linewidth=1, linestyle=":")
ax[0].text(fit.sum() / 2 - 0.5, 62, "used in the fit\n(Braeye et al. 2025)", ha="center", fontsize=8, color=GREY)
ax[0].text(fit.sum() + (len(sero) - fit.sum()) / 2 - 0.5, 62, "not used\n(SalivaHIS)", ha="center", fontsize=8,
           color=GREY)
ax[0].set_xticks(x, [f"{month(r.date)}\n{r.group.replace('unvaccinated 18+', 'unvacc. 18+')}"
                     for r in sero.itertuples()], fontsize=8)
ax[0].set_ylim(0, 70)
ax[0].set_ylabel("Adults ever infected (%)")
ax[0].set_title("A  Share of adults ever infected", loc="left")
ax[0].legend(frameon=False, fontsize=8, loc="center left")

# protection: the value used (sev_imm_odds = 3) in colour, the other values tested in grey
cols = {float(re.findall(r"[\d.]+", c)[-1]): c for c in prot.columns if c.startswith("sev_imm_odds")}
used = cal.SEV_IMM_ODDS
x = np.arange(len(prot))
ax[1].scatter(x, prot["data"], s=70, color=cal.DATA_COLOR, label="Bobrovitz et al. 2022", zorder=3)
for i, (v, c) in enumerate(sorted((v, c) for v, c in cols.items() if v != used)):
    ax[1].scatter(x + 0.12 * (i - 1), prot[c], s=14, marker="s", color=GREY, alpha=0.4 + 0.2 * i,
                  label=f"model, other values tested ({', '.join(f'{w:g}' for w in sorted(cols) if w != used)})"
                  if i == 0 else None)
ax[1].scatter(x, prot[cols[float(used)]], s=35, marker="s", color=cal.MODEL_COLOR, zorder=4,
              label=f"model, immunity multiplier {used} (used)")
ax[1].set_xticks(x, [("infection +\nvaccination" if r.immunity == "hybrid" else f"{r.months} months\nafter infection")
                     + ("\nvs reinfection" if r.outcome == "infection" else "\nvs hospitalization")
                     for r in prot.itertuples()], fontsize=7.5)
ax[1].set_ylim(0, 105)
ax[1].set_ylabel("Protection against Omicron (%)")
ax[1].set_title("B  Protection after earlier infection", loc="left")
ax[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.24))
for a in ax:
    tidy(a)
fig.tight_layout()
fig.savefig(os.path.join(ROUND, "figure_S4_validation.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("saved S1, S3, S4 in", ROUND)
