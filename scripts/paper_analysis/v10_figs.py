# v10 figures: tornado (sensitivity, 65+ % prevented) and Figure 3 (supply chain, representative seed, central case).
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
OUT = "outputs/covasim/scenarios/v10"; ROOT = f"{OUT}/round9"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "xtick.color": "#444", "ytick.color": "#444"})
CONS, OPT = "#eb6834", "#2a78d6"

# ---------------- tornado ----------------
# 11 Dec: drawn as the difference from the scenario each analysis was varied around (percentage points of the pooled
# placebo mean, Welch 50 vs 50 runs), so the faded bars (CI of the difference includes 0) can be read off the figure.
# Panel A: standard supply (sensitivity_vs_standard.csv); panel B: optimistic supply (sensitivity_optimistic_vs_placebo.csv).
S = pd.read_csv(f"{OUT}/sensitivity_vs_placebo.csv").set_index("case")
D = pd.read_csv(f"{OUT}/sensitivity_vs_standard.csv").set_index("case")          # case minus standard, positive = prevents more
O = pd.read_csv(f"{OUT}/sensitivity_optimistic_vs_placebo.csv").set_index("case")
# v10_optsens_analysis.py stores case hospitalisations minus central (positive = prevents less): flip the sign
DO = pd.DataFrame({"diff_pp": -O.diff_pp, "lo_pp": -O.diff_hi, "hi_pp": -O.diff_lo}).dropna()
DO["chance"] = (DO.lo_pp < 0) & (DO.hi_pp > 0)
STD_COL = "#8a63c8"   # standard value (used only in panel B)
A = [("Dose volume per nostril", ("dose600", "600 µL", CONS), ("dose100", "100 µL", OPT)),
     ("Donor participation rate", ("donors10", "0.1", CONS), ("donors50", "0.5", OPT)),
     ("Donations per donor", ("donations1", "1", CONS), ("donations5", "5", OPT)),
     ("Maximum donations per day", ("capacity500", "500", CONS), ("capacity1800", "1,800", OPT)),
     ("Maximum adoption", ("uptake55", "0.55", CONS), ("uptake95", "0.95", OPT)),
     ("Start time and rollout time", ("startlate", "90 and 90 days", CONS), ("startearly", "0 and 14 days", OPT)),
     ("Maximum storage age", ("storage360", "360 days", CONS)),
     ("Minimum cross-neutralisation", ("mincn05", "0.5", CONS))]
A.sort(key=lambda p: -max(abs(D.loc[k, "diff_pp"]) for k, _, _ in p[1:]))
B = [("Maximum adoption", ("opt_uptake55", "0.55", CONS), ("opt_uptake75", "0.75", STD_COL)),
     ("Start time and rollout time", ("opt_startcons", "90 and 90 days", CONS), ("opt_startstd", "30 and 30 days", STD_COL))]
fig, axes = plt.subplots(2, 1, figsize=(6.5, 5.2), sharex=True, gridspec_kw=dict(height_ratios=[len(A), len(B) + 0.6]))
for ax, rows, DD, absval, title in [
        (axes[0], A, D, S.pct_65, f"A  Standard supply: difference from the standard scenario ({S.loc['central (standard)', 'pct_65']:.1f}% prevented)"),
        (axes[1], B, DO, O.pct_65, f"B  Optimistic supply: difference from the optimistic scenario ({O.loc['central (optimistic)', 'pct_65']:.1f}% prevented)")]:
    ax.axvline(0, color="#555", lw=0.8, zorder=1)
    for y, (lab, *items) in enumerate(rows):
        y = len(rows) - 1 - y
        for (k, v, col), dy in zip(items, [0.17, -0.17] if len(items) == 2 else [0]):
            r = DD.loc[k]; d = r.diff_pp; faded = bool(r.chance)
            w = d if abs(d) >= 0.15 else (0.15 if d >= 0 else -0.15)
            ax.barh(y + dy, w, left=0, height=0.32, color=col, alpha=0.35 if faded else 1, zorder=2)
            ax.plot([r.lo_pp, r.hi_pp], [y + dy] * 2, color="#333", lw=0.6, alpha=0.45 if faded else 1, zorder=3)
            right = d >= 0
            ax.text((r.hi_pp + 0.6) if right else (r.lo_pp - 0.6), y + dy, f"{v}: {absval[k]:.1f}%",
                    va="center", ha="left" if right else "right", fontsize=7, color="#333")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([p[0] for p in rows][::-1]); ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="x", color="#e5e5e5", lw=0.5); ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=8, color="#222")
axes[1].set_xlim(-38, 32)
axes[1].set_xlabel("Difference in hospitalisations prevented among people aged 65 or older (percentage points of placebo)")
from matplotlib.patches import Patch
axes[1].legend(handles=[Patch(color=CONS, label="Conservative value"), Patch(color=STD_COL, label="Standard value"),
                        Patch(color=OPT, label="Optimistic value"),
                        Patch(color="#999", alpha=0.35, label="Faded: within chance (95% CI includes 0)")],
               loc="upper center", bbox_to_anchor=(0.4, -0.42), frameon=False, fontsize=7, ncol=4)
fig.tight_layout(); fig.savefig(f"{OUT}/figure_tornado.png", dpi=300); plt.close(fig)

# ---------------- Figure 3 ----------------
REP = pd.read_csv(f"{OUT}/representative_seeds.csv").set_index("supply")
VAR = [("delivered_wild", "Ancestral", "#2a78d6"), ("delivered_alpha", "Alpha", "#eb6834"),
       ("delivered_delta", "Delta", "#1baf7a"), ("delivered_omicron_like", "Omicron-like", "#eda100")]
SW = [pd.Timestamp(x) for x in ["2021-02-20", "2021-06-29", "2021-12-31"]]
SUP = ["conservative", "standard", "optimistic"]
fig, axs = plt.subplots(3, 3, figsize=(6.5, 5.9), sharex=True)
for j, s in enumerate(SUP):
    d = pd.read_csv(f"{ROOT}/{s}_inf40_sev60/seed{REP.loc[s, 'seed']}/daily.csv", parse_dates=["date"]).set_index("date")
    m = d.resample("W").sum()
    a = axs[0, j]
    a.stackplot(m.index, *[m[k] / 1000 for k, _, _ in VAR], colors=[v[2] for v in VAR], labels=[v[1] for v in VAR], lw=0)
    a.set_title(s.capitalize(), fontsize=9)
    a = axs[1, j]
    a.plot(d.index, d.active_patients / 1e6, color="#2a78d6", lw=1.2, label="On a treatment course")
    a.plot(d.index, d.waiting_list / 1e6, color="#eb6834", lw=1.2, label="On the waiting list")
    a = axs[2, j]
    a.plot(d.index, d.remaining_courses / 1000, color="#2a78d6", lw=1.0)
    for a in axs[:, j]:
        for t in SW: a.axvline(t, color="#bbb", lw=0.5, ls=":")
        a.grid(axis="y", color="#e5e5e5", lw=0.5); a.set_axisbelow(True)
    axs[2, j].xaxis.set_major_locator(mdates.YearLocator()); axs[2, j].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axs[0, 0].set_ylabel("Courses started per week\n(thousands)")
axs[1, 0].set_ylabel("People aged 65+\n(millions)")
axs[2, 0].set_ylabel("Courses in stock\n(thousands, end of day)")
for a in axs[1]: a.set_ylim(0, 2.3)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, title=None, loc="upper center", bbox_to_anchor=(0.55, 0.955), ncol=5, frameon=False, fontsize=7,
           handlelength=1.2, columnspacing=1.2)
fig.text(0.13, 0.9345, "Donor variant of the plasma:", fontsize=7, va="center")
axs[1, 0].legend(loc="upper left", frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f"{OUT}/figure3_supply_chain.png", dpi=300); plt.close(fig)
print("saved")
