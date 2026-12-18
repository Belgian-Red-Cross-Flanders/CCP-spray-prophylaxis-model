# Vaccine protection in the calibrated model vs Belgian vaccine effectiveness (Braeye et al. 2023, Euro Surveill 28(26)).
#
# Covasim multiplies each person's antibody (NAb) level by a factor for the variant, then turns antibodies into
# protection with the Khoury et al. (2021) curve. So the vaccine-vs-Omicron value is an ANTIBODY factor:
#   Covasim's own convention (its Pfizer values vs Alpha and Delta): factor = 1 / fold drop in neutralization
#   our CCP convention (protection):                                  factor = 1 / sqrt(fold drop)
# Omicron: >20-fold drop (Sullivan) -> 1/20 = 0.05 (Covasim convention) or 1/sqrt(20) = 0.22 (CCP convention).
#
# Model protection is read directly from Covasim: for every person and variant it stores the protection against
# infection (sus_imm), against symptoms once infected (symp_imm) and against severe disease once symptomatic (sev_imm).
#   protection against symptomatic infection   VEi = 1 - (1-sus)(1-symp)
#   protection against hospitalization          VEh = 1 - (1-sus)(1-symp)(1-sev)
# Measured in vaccinated adults never infected (protection relative to an unvaccinated, never-infected person = 0),
# by time since the last dose, in Braeye's Delta and Omicron periods, every 7 days.
#
#   py scripts/covasim_vaccine_check.py            -> runs every value in VALUES, saves table + figure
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
VALUES = {"0.05 (1/fold, Covasim convention, used)": 0.05, "0.10": 0.10, "0.22 (1/sqrt(fold))": 0.22}

# Braeye et al. 2023: periods with >= 80% of sequenced samples, and the estimates in the abstract/results
PERIODS = {"delta": ("2021-07-12", "2021-12-22"), "omicron_like": ("2022-01-04", "2022-05-26")}
BRAEYE = pd.DataFrame([
    # variant, dose, days since last dose, outcome, VE (%)
    ("delta", "primary", "0-50", "VEi", 80), ("delta", "primary", "100-150", "VEi", 55),
    ("delta", "booster", "0-50", "VEi", 85),
    ("delta", "primary", "0-50", "VEh", 93), ("delta", "booster", "0-50", "VEh", 96),
    ("omicron_like", "primary", "0-50", "VEi", 33), ("omicron_like", "primary", "100-150", "VEi", 17),
    ("omicron_like", "booster", "0-50", "VEi", 50), ("omicron_like", "booster", "100-150", "VEi", 20),
    ("omicron_like", "booster", "0-50", "VEh", 87), ("omicron_like", "booster", "100-150", "VEh", 73),
], columns=["variant", "dose", "days", "outcome", "braeye"])
BINS = {"0-50": (0, 50), "100-150": (100, 150)}


class Protection(cv.Analyzer):
    """Every 7 days in Braeye's periods: mean protection of vaccinated, never-infected adults (18+)."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.rows = []

    def apply(self, sim):
        date = pd.Timestamp(sim.date(sim.t))
        for variant, (start, end) in PERIODS.items():
            if not (pd.Timestamp(start) <= date <= pd.Timestamp(end)) or (date - pd.Timestamp(start)).days % 7:
                continue
            ppl = sim.people
            cvi.check_immunity(ppl)
            v = list(sim["variant_map"].values()).index(variant)
            sus, symp, sev = ppl.sus_imm[v], ppl.symp_imm[v], ppl.sev_imm[v]
            vei = 1 - (1 - sus) * (1 - symp)
            veh = 1 - (1 - sus) * (1 - symp) * (1 - sev)
            days = sim.t - ppl.date_vaccinated
            base = ppl.vaccinated & (ppl.n_infections == 0) & (ppl.age >= 18)
            for dose, n in [("primary", 2), ("booster", 3)]:
                for label, (lo, hi) in BINS.items():
                    sel = base & (ppl.doses == n) & (days >= lo) & (days < hi)
                    if sel.sum() >= 20:
                        self.rows.append(dict(variant=variant, dose=dose, days=label, date=date, n=int(sel.sum()),
                                              VEi=100 * vei[sel].mean(), VEh=100 * veh[sel].mean()))


def measure(value):
    fitted = json.load(open(cal.PARAMS_FILE))
    primary, booster = cal.load_vaccination()
    p = {**cal.DEFAULTS, **fitted, "vacc_omicron": value}
    sim = cal.make_sim(p, cal.load_stringency(), primary, booster, end_day=PERIODS["omicron_like"][1])
    sim["analyzers"] = [Protection(label="protection")]
    sim.run()
    df = pd.DataFrame(sim.get_analyzer("protection").rows)
    return df.groupby(["variant", "dose", "days"])[["VEi", "VEh"]].mean().reset_index()


def compare(results):
    """One row per Braeye estimate, with the model value for every option."""
    table = BRAEYE.copy()
    for name, df in results.items():
        long = df.melt(id_vars=["variant", "dose", "days"], value_vars=["VEi", "VEh"], var_name="outcome")
        table = table.merge(long.rename(columns={"value": name}), on=["variant", "dose", "days", "outcome"], how="left")
    return table


def plot(table, filename):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    labels = [f"{'Delta' if r.variant == 'delta' else 'Omicron'} {r.outcome}\n{r.dose} {r.days} d"
              for r in table.itertuples()]
    x = np.arange(len(table))
    ax.scatter(x, table["braeye"], s=70, color=cal.DATA_COLOR, label="Braeye et al. 2023 (Belgium)", zorder=3)
    for color, name in zip(cal.RUN_COLORS, VALUES):
        ax.scatter(x, table[name], s=30, color=color, marker="s", label=f"model, vaccine vs Omicron = {name}")
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Protection (%)")
    ax.set_title("Vaccine protection: model vs Belgian vaccine effectiveness", loc="left")
    ax.grid(alpha=0.3, linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    results = {}
    for name, value in VALUES.items():
        results[name] = measure(value)
        print(f"  {name} done", flush=True)
    table = compare(results)
    table.to_csv(os.path.join(OUT, "step6_vaccine_protection.csv"), index=False)
    pd.set_option("display.width", 200)
    print(table.round(0).to_string(index=False))
    plot(table, "step6_vaccine_protection.png")
