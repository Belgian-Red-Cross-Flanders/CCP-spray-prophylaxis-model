# Validation of the calibrated model against data NOT used in the fit (step 7).
#
# 1. Share of people ever infected vs Belgian serosurveys
#    Braeye et al. 2025 (medRxiv 10.1101/2025.07.02.25330709): cumulative incidence by age, estimated from two
#    serosurveys (residual lab sera, blood donors) + hospitalizations + deaths, corrected for test sensitivity.
#    SalivaHIS (Leclercq et al. 2022, Sciensano, DOI 10.25608/vjwb-kw86): saliva antibodies, unvaccinated adults,
#    April -> July 2021 (16.6% -> 21.9%; not corrected for test sensitivity, small group).
#    Model: share of agents with at least one infection (n_infections > 0), mean of the calibration seeds.
#
# 2. Protection of prior infection against Omicron vs Bobrovitz et al. 2022 (meta-analysis,
#    medRxiv 10.1101/2022.10.02.22280610):
#      prior infection only, vs hospitalization/severe disease: 82.5% at 3 months, 74.6% at 12 months
#      prior infection only, vs reinfection:                    65.2% at 3 months, 24.7% at 12 months
#      hybrid immunity (infection + vaccination), vs hospitalization: > 95%
#    Model: protection read from Covasim (as in covasim_vaccine_check.py) during the Omicron period, in adults not
#    currently infected, by time since the last infection:
#      vs infection        = sus_imm
#      vs hospitalization  = 1 - (1-sus)(1-symp)(1-sev)
#    Run for the fitted sev_imm_odds and for other values, since sev_imm_odds sets protection against severe disease.
#
#   py scripts/covasim_validation.py [params file]     (default: the current fitted_params.json)
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import covasim as cv
import covasim.immunity as cvi

sys.path.insert(0, os.path.dirname(__file__))
import covasim_calibration as cal

OUT = cal.OUT

# --- targets ---
SEROSURVEYS = pd.DataFrame([
    # source, date, group, % ever infected
    ("Braeye 2025", "2020-07-05", "18-49", 5.6), ("Braeye 2025", "2020-07-05", "50-64", 4.0),
    ("Braeye 2025", "2020-07-05", "65-74", 2.4),
    ("Braeye 2025", "2021-01-31", "18-49", 18.9), ("Braeye 2025", "2021-01-31", "50-64", 13.5),
    ("Braeye 2025", "2021-01-31", "65-74", 10.7),
    ("SalivaHIS", "2021-04-15", "unvaccinated 18+", 16.6), ("SalivaHIS", "2021-07-15", "unvaccinated 18+", 21.9),
], columns=["source", "date", "group", "data"])
AGE_GROUPS = {"18-49": (18, 50), "50-64": (50, 65), "65-74": (65, 75), "unvaccinated 18+": (18, 200)}

BOBROVITZ = pd.DataFrame([
    # immunity, months since last infection, outcome, protection (%)
    ("prior infection", "3", "infection", 65.2), ("prior infection", "12", "infection", 24.7),
    ("prior infection", "3", "hospitalization", 82.5), ("prior infection", "12", "hospitalization", 74.6),
    ("hybrid", "any", "hospitalization", 95.0),   # "> 95%"
], columns=["immunity", "months", "outcome", "data"])
MONTH_BINS = {"3": (60, 120), "12": (300, 420), "any": (0, 10000)}   # days since last infection
OMICRON = ("2022-01-04", "2022-05-26")   # Omicron period (as in the vaccine check)
SEV_ODDS = [1, 3, 10, 30]               # other sev_imm_odds values tested (besides the fitted one)


class Validation(cv.Analyzer):
    """Ever-infected shares on the serosurvey dates; protection after prior infection every 7 days vs Omicron."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.infected, self.protection = [], []

    def apply(self, sim):
        date = pd.Timestamp(sim.date(sim.t))
        ppl = sim.people
        alive = ~ppl.dead
        for d in SEROSURVEYS["date"].unique():
            if date == pd.Timestamp(d):
                for group, (lo, hi) in AGE_GROUPS.items():
                    sel = alive & (ppl.age >= lo) & (ppl.age < hi)
                    if group.startswith("unvaccinated"):
                        sel &= ~ppl.vaccinated
                    self.infected.append(dict(date=d, group=group, model=100 * (ppl.n_infections[sel] > 0).mean()))
        start, end = map(pd.Timestamp, OMICRON)
        if start <= date <= end and (date - start).days % 7 == 0:
            cvi.check_immunity(ppl)
            v = list(sim["variant_map"].values()).index("omicron_like")
            sus, symp, sev = ppl.sus_imm[v], ppl.symp_imm[v], ppl.sev_imm[v]
            veh = 1 - (1 - sus) * (1 - symp) * (1 - sev)
            days = sim.t - ppl.date_exposed   # since the last infection
            base = alive & (ppl.age >= 18) & (ppl.n_infections > 0) & ~ppl.exposed
            groups = {"prior infection": base & ~ppl.vaccinated, "hybrid": base & ppl.vaccinated}
            for immunity, sel0 in groups.items():
                for months, (lo, hi) in MONTH_BINS.items():
                    sel = sel0 & (days >= lo) & (days < hi)
                    if sel.sum() >= 20:
                        self.protection.append(dict(immunity=immunity, months=months, n=int(sel.sum()),
                                                    infection=100 * sus[sel].mean(),
                                                    hospitalization=100 * veh[sel].mean()))


def run(p, seed, end_day):
    primary, booster = cal.load_vaccination()
    sim = cal.make_sim(p, cal.load_stringency(), primary, booster, end_day=end_day, seed=seed)
    sim["analyzers"] = [Validation(label="validation")]
    sim.run()
    return sim.get_analyzer("validation")


if __name__ == "__main__":
    params_file = sys.argv[1] if len(sys.argv) > 1 else cal.PARAMS_FILE
    p = {**cal.DEFAULTS, **json.load(open(params_file))}
    tag = os.path.splitext(os.path.basename(params_file))[0]
    pd.set_option("display.width", 200)

    # 1. ever infected (fitted parameters, mean of the calibration seeds)
    infected = []
    for seed in cal.CAL_SEEDS:
        infected += [dict(r, seed=seed) for r in run(p, seed, OMICRON[0]).infected]
        print(f"  seed {seed} done", flush=True)
    model = pd.DataFrame(infected).groupby(["date", "group"])["model"].mean().reset_index()
    sero = SEROSURVEYS.merge(model, on=["date", "group"], how="left")
    print(f"\nEver infected (%), {params_file}\n" + sero.round(1).to_string(index=False))
    sero.to_csv(os.path.join(OUT, f"step7_serosurveys_{tag}.csv"), index=False)

    # 2. protection after prior infection vs Omicron (seed 1), for the fitted and other sev_imm_odds values
    prot = BOBROVITZ.copy()
    values = {f"fitted ({p['sev_imm_odds']:.1f})": p["sev_imm_odds"], **{f"{v}": v for v in SEV_ODDS}}
    for name, value in values.items():
        rows = pd.DataFrame(run({**p, "sev_imm_odds": value}, cal.SEED, OMICRON[1]).protection)
        rows = rows.groupby(["immunity", "months"])[["infection", "hospitalization"]].mean().reset_index()
        long = rows.melt(id_vars=["immunity", "months"], var_name="outcome", value_name=f"sev_imm_odds {name}")
        prot = prot.merge(long, on=["immunity", "months", "outcome"], how="left")
        print(f"  sev_imm_odds {name} done", flush=True)
    print("\nProtection vs Omicron (%), Bobrovitz 2022 vs model\n" + prot.round(0).to_string(index=False))
    prot.to_csv(os.path.join(OUT, f"step7_prior_infection_protection_{tag}.csv"), index=False)

    # figure: two panels, data (dots) vs model (squares)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(sero))
    ax[0].scatter(x, sero["data"], s=70, color=cal.DATA_COLOR, label="serosurvey estimate", zorder=3)
    ax[0].scatter(x, sero["model"], s=30, marker="s", color=cal.RUN_COLORS[0], label="model (mean of seeds)")
    ax[0].set_xticks(x, [f"{r.source}\n{r.date}\n{r.group}" for r in sero.itertuples()], fontsize=7)
    ax[0].set_ylabel("Ever infected (%)")
    ax[0].set_title("People ever infected", loc="left")
    x = np.arange(len(prot))
    ax[1].scatter(x, prot["data"], s=70, color=cal.DATA_COLOR, label="Bobrovitz et al. 2022", zorder=3)
    for color, name in zip(cal.RUN_COLORS + ["#7d7d7d"], [c for c in prot.columns if c.startswith("sev_imm_odds")]):
        ax[1].scatter(x, prot[name], s=30, marker="s", color=color, label=f"model, {name}")
    ax[1].set_xticks(x, [f"{r.immunity}\n{r.months} m\nvs {r.outcome}" for r in prot.itertuples()], fontsize=7)
    ax[1].set_ylim(0, 100)
    ax[1].set_ylabel("Protection vs Omicron (%)")
    ax[1].set_title("Protection after prior infection", loc="left")
    for a in ax:
        a.grid(alpha=0.3, linewidth=0.5)
        a.legend(frameon=False, fontsize=7)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.suptitle(f"Validation against data not used in the calibration ({tag})", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"step7_validation_{tag}.png"), dpi=200, bbox_inches="tight")
    print("saved", os.path.join(OUT, f"step7_validation_{tag}.png"))
