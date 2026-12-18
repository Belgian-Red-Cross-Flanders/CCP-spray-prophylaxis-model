# Cumulative hospitalisations over time: placebo vs CCP (central protection 0.4/0.6), per supply scenario.
# Means over runs (placebo: 600 runs, 200 seeds x 3 supply levels, pooled; CCP: 50 seeds); shaded = pointwise 95% CI of the CCP mean.
# Final-day reductions vs the pooled placebo (Welch 95% CI; same numbers as the Results text).
import pandas as pd, numpy as np, scipy.stats as st, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.dates as mdates
R = "outputs/covasim/scenarios/v10/round9"; OUT = "outputs/covasim/scenarios/v10"
S = {"conservative": ("Conservative", "#eb6834"), "standard": ("Standard", "#7a4fc1"), "optimistic": ("Optimistic", "#2a78d6")}
def cum(sid, seeds, col):
    M = [pd.read_csv(f"{R}/{sid}/seed{k}/daily.csv", usecols=["date", col]).set_index("date")[col].cumsum() for k in seeds]
    M = pd.concat(M, axis=1); M.index = pd.to_datetime(M.index); return M
for col, who, fn in [("hosp65_ccp", "people aged 65 years or older", "figure_cumulative_hosp65.png"),
                     ("hosp_ccp", "the whole population", "figure_cumulative_hosp_all.png")]:
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    P_all = []; rows = []
    PP = pd.concat([cum(f"{s2}_inf1_sev0", range(1, 201), col) for s2 in S], axis=1)  # pooled placebo, 600 runs
    for s, (lab, c) in S.items():
        C = cum(f"{s}_inf40_sev60", range(1, 51), col)
        m = C.mean(axis=1); se = C.std(axis=1, ddof=1) / np.sqrt(C.shape[1]); t = st.t.ppf(.975, C.shape[1] - 1)
        ax.fill_between(m.index, m - t * se, m + t * se, color=c, alpha=0.15, lw=0)
        ax.plot(m.index, m, color=c, lw=1.6, label=f"{lab} supply")
        # final-day comparison with own placebo (Welch)
        p, q = PP.iloc[-1], C.iloc[-1]; a, b = p.var(ddof=1)/len(p), q.var(ddof=1)/len(q); d = p.mean()-q.mean(); sd = np.sqrt(a+b)
        df = (a+b)**2/(a**2/(len(p)-1)+b**2/(len(q)-1)); tt = st.t.ppf(.975, df)
        rows.append(dict(supply=s, placebo=p.mean(), ccp=q.mean(), prevented=d, lo=d-tt*sd, hi=d+tt*sd, pct=100*d/p.mean(), pct_lo=100*(d-tt*sd)/p.mean(), pct_hi=100*(d+tt*sd)/p.mean()))
    ax.plot(PP.index, PP.mean(axis=1), color="black", lw=2, label="Placebo (mean of 600 runs)", zorder=5)
    T = pd.DataFrame(rows); T.to_csv(f"{OUT}/{fn.replace('.png', '.csv')}", index=False); print(who); print(T.round(1).to_string())
    y = 0.20
    for _, r in T.iloc[::-1].iterrows():
        lab, c = S[r.supply]
        txt = (f"{lab}: {r.prevented/1000:.1f}k prevented ({r.pct:.1f}%, 95% CI {r.pct_lo:.1f} to {r.pct_hi:.1f})" if r.lo > 0
               else f"{lab}: not distinguishable from chance ({r.pct:.1f}%, 95% CI {r.pct_lo:.1f} to {r.pct_hi:.1f})")
        ax.text(0.985, y, txt, transform=ax.transAxes, ha="right", fontsize=7, color=c); y -= 0.07
    ax.set_ylabel(f"Cumulative hospitalisations,\n{who}"); ax.set_xlabel("")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "0" if v == 0 else f"{v/1000:.0f}k"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(color="#e5e5e5", lw=0.5); ax.set_axisbelow(True); ax.set_ylim(0, None)
    ax.legend(frameon=False, loc="upper left", fontsize=7)
    fig.tight_layout(); fig.savefig(f"{OUT}/{fn}", dpi=300); plt.close(fig); print("saved", fn)
