# Reduction in 65+ hospitalisations vs supply delivered, central protection (Pinf 0.4, Psev 0.6), all v10 cases so far.
# Coverage = courses delivered x 90 days / (65+ population x study days) = mean share of people aged 65+ on a course.
import pandas as pd, numpy as np, json, os, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "outputs/covasim/scenarios/v10"; R = f"{OUT}/round9"
S = pd.read_csv(f"{OUT}/sensitivity_vs_placebo.csv")
Rr = pd.read_csv(f"{OUT}/central_by_supply.csv")
Rr = Rr.assign(case=Rr.supply + " (central)")
D = pd.concat([S[S.case != "central (standard)"].assign(kind="sensitivity (standard + one change)"),
               Rr.assign(kind="supply scenario"),
               (lambda O: O[O.case != "central (optimistic)"])(pd.read_csv(f"{OUT}/sensitivity_optimistic_vs_placebo.csv")).assign(kind="sensitivity (optimistic + one change)")], ignore_index=True)
d0 = pd.read_csv(f"{R}/standard_inf40_sev60/seed1/daily.csv", usecols=["date"]); days = len(d0)
pop65 = json.load(open(f"{R}/standard_inf40_sev60/seed1/summary.json"))["high_risk_population"]
D["coverage"] = 100 * D.courses * 90 / (pop65 * days)
D["courses_per_person_year"] = D.courses / pop65 / (days / 365.25)
D.to_csv(f"{OUT}/coverage_vs_reduction.csv", index=False)
print(days, round(pop65)); print(D[["case", "courses", "coverage", "courses_per_person_year", "pct_65", "pct_65_lo", "pct_65_hi"]].round(2).to_string())
fit = np.polyfit(D.coverage, D.pct_65, 1); print("fit slope, intercept", fit.round(3))
# through-origin slope
b = (D.coverage * D.pct_65).sum() / (D.coverage ** 2).sum(); print("slope through 0:", round(b, 3))

plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.5, 3.6))
for kind, col, mk in [("sensitivity (standard + one change)", "#2a78d6", "o"), ("sensitivity (optimistic + one change)", "#2e9e5b", "s"), ("supply scenario", "#eb6834", "D")]:
    x = D[D.kind == kind]
    ax.errorbar(x.coverage, x.pct_65, yerr=[x.pct_65 - x.pct_65_lo, x.pct_65_hi - x.pct_65], fmt=mk, ms=4, color=col,
                elinewidth=0.7, capsize=0, label=kind[0].upper() + kind[1:])
xx = np.linspace(0, 90, 2); ax.plot(xx, b * xx, color="#888", lw=0.8, ls="--", label=f"Proportional fit: reduction = {b:.2f} × share on a course")
LAB = {"dose600": "600 µL", "dose100": "100 µL", "donors10": "donors 0.1", "donors50": "donors 0.5", "donations1": "1 donation",
       "donations5": "5 donations", "capacity500": "500/day", "capacity1800": "1,800/day", "conservative (central)": "Conservative",
       "standard (central)": "Standard", "optimistic (central)": "Optimistic",
       "opt_uptake55": "adoption 0.55", "opt_uptake75": "adoption 0.75", "opt_startcons": "start day 90", "opt_startstd": "start day 30"}
POS = {"dose600": (12, 0.3), "capacity500": (12, 3.2), "donations1": (1.0, 11.0), "donors10": (5.0, 15.5),
       "donations5": (19, 6.5), "capacity1800": (23, 11.5), "donors50": (19.5, 17.5), "standard (central)": (6.5, 21),
       "conservative (central)": (4.0, -4.5), "dose100": (46, 23), "optimistic (central)": (70, 62),
       "opt_uptake55": (51, 41), "opt_uptake75": (58, 52), "opt_startcons": (84, 46), "opt_startstd": (84, 50)}
for _, r in D.iterrows():
    if r.case in LAB:
        ax.annotate(LAB[r.case], (r.coverage, r.pct_65), xytext=POS[r.case], textcoords="data", fontsize=6.5, color="#333",
                    va="center", arrowprops=dict(arrowstyle="-", color="#aaa", lw=0.5, shrinkA=1, shrinkB=3))
ax.axhline(0, color="#999", lw=0.6)
ax.set_xlabel("Mean share of people aged 65 or older on a treatment course (%)")
ax.set_ylabel("Reduction in hospitalisations\namong people aged 65+ (%)")
ax.set_xlim(0, 90); ax.grid(color="#e5e5e5", lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/figure_coverage_reduction.png", dpi=300); print("saved")
