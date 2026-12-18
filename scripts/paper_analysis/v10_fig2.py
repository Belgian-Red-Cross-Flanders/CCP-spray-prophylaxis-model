# Figure 2: A = cumulative 65+ hospitalisations (placebo vs central case per supply), B = protection grid.
# Both panels use the pooled placebo (600 runs: 200 seeds x 3 supply levels).
# Output: outputs/covasim/scenarios/v10/figure2_panels.png
import pandas as pd, numpy as np, scipy.stats as st, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
R = "outputs/covasim/scenarios/v10/round9"; OUT = "outputs/covasim/scenarios/v10"
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
S = {"conservative": ("Conservative", "#eb6834"), "standard": ("Standard", "#7a4fc1"), "optimistic": ("Optimistic", "#2a78d6")}
def cum(sid, seeds, col):
    M = pd.concat([pd.read_csv(f"{R}/{sid}/seed{k}/daily.csv", usecols=["date", col]).set_index("date")[col].cumsum() for k in seeds], axis=1)
    M.index = pd.to_datetime(M.index); return M
fig = plt.figure(figsize=(6.5, 6.6)); gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.55, wspace=0.12)
ax = fig.add_subplot(gs[0, :]); col = "hosp65_ccp"; P_all = []; rows = []
PP = pd.concat([cum(f"{s2}_inf1_sev0", range(1, 201), col) for s2 in S], axis=1)  # pooled placebo, 600 runs
for s, (lab, c) in S.items():
    C = cum(f"{s}_inf40_sev60", range(1, 51), col)
    m = C.mean(axis=1); se = C.std(axis=1, ddof=1) / np.sqrt(C.shape[1]); t = st.t.ppf(.975, C.shape[1] - 1)
    ax.fill_between(m.index, m - t*se, m + t*se, color=c, alpha=0.15, lw=0); ax.plot(m.index, m, color=c, lw=1.6, label=f"{lab} supply")
    p, q = PP.iloc[-1], C.iloc[-1]; a, b = p.var(ddof=1)/len(p), q.var(ddof=1)/len(q); d = p.mean()-q.mean(); sd = np.sqrt(a+b)
    df = (a+b)**2/(a**2/(len(p)-1)+b**2/(len(q)-1)); tt = st.t.ppf(.975, df)
    rows.append(dict(supply=s, prevented=d, lo=d-tt*sd, pct=100*d/p.mean(), pct_lo=100*(d-tt*sd)/p.mean(), pct_hi=100*(d+tt*sd)/p.mean()))
ax.plot(PP.index, PP.mean(axis=1), color="black", lw=2, label="Placebo (mean of 600 runs)", zorder=5)
y = 0.22
for r in reversed(rows):
    lab, c = S[r["supply"]]
    txt = (f"{lab}: {r['prevented']/1000:.1f}k prevented ({r['pct']:.1f}%, 95% CI {r['pct_lo']:.1f} to {r['pct_hi']:.1f})" if r["lo"] > 0
           else f"{lab}: not distinguishable from chance ({r['pct']:.1f}%, 95% CI {r['pct_lo']:.1f} to {r['pct_hi']:.1f})")
    ax.text(0.985, y, txt, transform=ax.transAxes, ha="right", fontsize=7, color=c); y -= 0.08
ax.set_ylabel("Cumulative hospitalisations,\naged 65 or older")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "0" if v == 0 else f"{v/1000:.0f}k"))
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.grid(color="#e5e5e5", lw=0.5); ax.set_axisbelow(True); ax.set_ylim(0, None); ax.legend(frameon=False, loc="upper left", fontsize=7)
ax.set_title("A. Central protection case (Pinf = 0.4, Psev = 0.6)", fontsize=8, loc="left", fontweight="bold")
G = pd.read_csv(f"{OUT}/impact_vs_placebo_partial.csv")
COL = {0: "#86b6ef", 20: "#5598e7", 40: "#2a78d6", 60: "#1c5cab", 80: "#0d366b"}
axes = [fig.add_subplot(gs[1, k]) for k in range(3)]
for k2, (a2, sup) in enumerate(zip(axes, S)):
    D = G[G.supply == sup]
    for k, sev in enumerate([0, 20, 40, 60, 80]):
        d = D[D.psev == sev].sort_values("pinf")
        a2.errorbar(d.pinf/100 + (k-2)*0.012, d.pct_65, yerr=[d.pct_65-d.pct_65_lo, d.pct_65_hi-d.pct_65], color=COL[sev], lw=1.2,
                    marker="o", ms=2.6, capsize=0, elinewidth=0.7, label=f"{sev/100:.1f}")
    a2.set_title(f"{S[sup][0]} supply\n{D.courses.mean()/1e6:.1f} million courses delivered", fontsize=7.5, loc="left")
    a2.axhline(0, color="#999", lw=0.6); a2.set_ylim(-10, 80)
    a2.set_xticks([0, .2, .4, .6, .8], ["0", "0.2", "0.4", "0.6", "0.8"]); a2.set_xlabel("Pinf")
    a2.grid(axis="y", color="#e5e5e5", lw=0.5); a2.set_axisbelow(True)
    if k2: a2.tick_params(labelleft=False)
axes[0].set_ylabel("Hospitalisations prevented,\naged 65 or older (%)")
fig.text(0.115, 0.505, "B. All protection combinations", fontsize=8, fontweight="bold")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, title="Psev", ncol=5, frameon=False, loc="lower center", bbox_to_anchor=(0.55, 0.0), title_fontsize=7.5, fontsize=7.5)
fig.subplots_adjust(left=0.12, right=0.98, top=0.96, bottom=0.14)
fig.savefig(f"{OUT}/figure2_panels.png", dpi=300); print("saved")
