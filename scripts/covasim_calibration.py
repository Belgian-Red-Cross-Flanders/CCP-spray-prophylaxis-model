# Calibration of the Covasim epidemic (no CCP) to Belgian surveillance data, step by step.
# Each step saves a figure in outputs/covasim/calibration/.
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import covasim as cv

OUT = "outputs/covasim/calibration"
os.makedirs(OUT, exist_ok=True)

DATA_COLOR = "#2a78d6"    # Belgian data
MODEL_COLOR = "#eb6834"   # Covasim
RUN_COLORS = ["#eb6834", "#1baf7a", "#eda100", "#e87ba4"]   # one per test run, fixed order

# --- Epidemic set-up: SAME values as covasim_simulation.py (no CCP).
#     Once calibrated, the fitted values go back into covasim_simulation.py.
POP_SIZE = 100_000
POPFILE = f"outputs/covasim/belgium_{POP_SIZE}.ppl"   # population file made by covasim_simulation.py
POP_SCALE = np.mean([11492641, 11697557]) / POP_SIZE  # Statbel 2020 / 2023
START, END = "2020-03-06", "2023-06-27"
SEED = 1


def epidemic_pars():
    """Covasim parameters of the epidemic, as in covasim_simulation.py (without the CCP intervention)."""
    imports = lambda k: int(np.ceil(k * POP_SCALE))   # k agents -> real-world imports
    variants = [
        cv.variant('alpha', days='2020-12-15', n_imports=imports(3)),
        cv.variant('delta', days='2021-04-05', n_imports=imports(3)),
        cv.variant(label='omicron_like', variant=dict(rel_beta=3.0, rel_severe_prob=0.5),
                   days='2021-11-21', n_imports=imports(3)),
    ]
    # Immunity after infection against another variant, as an ANTIBODY factor (Covasim convention, like its vaccine
    # values): 1 / fold drop in neutralization, same fold drops as the CCP table (CCP itself uses 1/sqrt(fold)).
    immunity = np.array([
        [1.00,    1/2.3,  1/1.6,  1/20],
        [1/2.3,   1.00,   1/2.2,  1/50],
        [1/1.6,   1/2.2,  1.00,   1/11],
        [1/20,    1/50,   1/11,   1.00],
    ])
    return dict(
        pop_type='hybrid', location='belgium',
        pop_size=POP_SIZE, pop_scale=POP_SCALE, rescale=False,
        pop_infected=max(10, int(POP_SIZE * 1e-3)),
        start_day=START, end_day=END,
        variants=variants, immunity=immunity,
    )


IMPORTS_PER_DAY = 50   # ASSUMPTION: average imported infections/day (real people), e.g. travel.
                       # Keeps the epidemic from dying out between waves.

# Round 9 (2026-12-08): the daily imports are of the DOMINANT variant (rounds 4-8: always the ancestral strain,
# Covasim's n_imports, which let the ancestral strain come back to ~10% of infections in the second half of 2022).
# Switch dates = first day a variant was above 50% of sequenced samples in Belgium (the period boundaries below).
DOMINANCE = [("2021-02-20", "alpha"), ("2021-06-29", "delta"), ("2021-12-31", "omicron_like")]


class DominantImports(cv.Intervention):
    """Each day, Poisson(per_day / pop_scale) agents are infected with the variant dominant on that day."""

    def __init__(self, per_day=IMPORTS_PER_DAY, dominance=DOMINANCE, **kwargs):
        super().__init__(**kwargs)
        self.per_day = per_day
        self.dominance = dominance

    def initialize(self, sim):
        super().initialize(sim)
        index = {label: i for i, label in sim["variant_map"].items()}
        self.variant_on_day = np.zeros(sim.npts, dtype=int)            # 0 = wild type
        for date, label in self.dominance:
            self.variant_on_day[sim.day(date):] = index[label]

    def apply(self, sim):
        n = cv.utils.poisson(self.per_day / sim.rescale_vec[sim.t])   # real people -> agents, as Covasim's n_imports
        if n > 0:
            inds = cv.utils.choose(max_n=sim["pop_size"], n=n)
            sim.people.infect(inds=inds, layer="importation", variant=int(self.variant_on_day[sim.t]))


def load_vaccination():
    """Daily vaccine doses in Belgium (Sciensano COVID19BE_VACC.csv), summed over region/age/sex/brand.
    Returns two dicts {date: doses}: primary course (A = 1st dose, B = 2nd dose, C = single-dose vaccine)
    and first booster (E). Later boosters (E2, E3, E4+) are left out."""
    vacc = pd.read_csv("data_raw/COVID19BE_VACC.csv", usecols=["DATE", "DOSE", "COUNT"])
    daily = vacc.pivot_table(index="DATE", columns="DOSE", values="COUNT", aggfunc="sum", fill_value=0)
    daily = daily[(daily.index >= START) & (daily.index <= END)]
    primary = (daily["A"] + daily["B"] + daily["C"]).to_dict()
    booster = daily["E"].to_dict()
    return primary, booster


# Vaccine antibodies vs Omicron-like, relative to the ancestral strain. Covasim convention (as its own Pfizer values
# vs Alpha/Delta): antibody level / fold drop -> 1/20 = 0.05. Checked against Braeye et al. 2023 in
# covasim_vaccine_check.py: 0.22 (1/sqrt(fold), the CCP rule) overestimated protection much more than 0.05.
VACC_OMICRON = 0.05


def vaccination_interventions(primary, booster, vacc_omicron=VACC_OMICRON):
    """Covasim's built-in vaccination, oldest first, with Pfizer parameters.
    num_doses is in real people/day; Covasim converts it to agents.
    Covasim has no vaccine data for our custom omicron_like variant, so we use VACC_OMICRON = 0.05
    (antibody level / 20-fold drop, the same as wild-type -> omicron in the immunity matrix)."""
    base = {**cv.parameters.get_vaccine_variant_pars()["pfizer"], **cv.parameters.get_vaccine_dose_pars()["pfizer"],
            "omicron_like": vacc_omicron}
    primary_vaccine = {**base, "label": "primary"}                                    # 2 doses, 21 days apart
    booster_vaccine = {**base, "label": "booster", "doses": 1, "interval": None}     # one extra dose
    return [
        cv.vaccinate_num(vaccine=primary_vaccine, num_doses=primary, sequence="age"),
        cv.vaccinate_num(vaccine=booster_vaccine, num_doses=booster, sequence="age", booster=True),
    ]


AUTUMN_2020 = ("2020-09-01", "2020-10-18")   # until the measures of 19 Oct 2020 (round 7)


def stringency_intervention(stringency, k, autumn_mult=1.0):
    """Transmission each day = normal x (1 - k * stringency/100).
    k = how strongly measures reduce transmission (k=0: no effect, k=1: index 100 stops all transmission).
    autumn_mult (round 7): extra factor on transmission from 1 Sep to 18 Oct 2020, for behaviour the stringency index
    does not capture (time-specific factor for this period, as in Willem et al. 2024, BMC Public Health 24:1171)."""
    dates = pd.date_range(START, periods=len(stringency))   # sim day 0 = START
    changes = 1 - k * stringency["stringency_index"].to_numpy() / 100
    changes = changes * np.where((dates >= AUTUMN_2020[0]) & (dates <= AUTUMN_2020[1]), autumn_mult, 1.0)
    return cv.change_beta(days=list(range(len(stringency))), changes=list(changes), label=f"stringency_k{k}")


# --- School calendar (round 7): school contacts (Covasim layer "s") off during the official school holidays.
# Holidays: www.feestdagen-belgie.be/schoolvakanties-20xx-belgie (same calendar in both communities until 2021-22).
# COVID-related extensions for all pupils: autumn break 2020 to 15 Nov (Overlegcomite 30 Oct 2020; VRT NWS 16 Nov
# 2020); Easter pause 2021 from 29 Mar (3 weeks; VRT NWS 19 Apr 2021). Partial measures (half-time secondary school,
# universities online) are not modelled separately: they are part of the stringency index.
# Spring 2020 school closures are in the stringency index.
SCHOOL_HOLIDAYS_FL = [
    ("2020-07-01", "2020-08-31"), ("2020-11-02", "2020-11-15"), ("2020-12-21", "2021-01-03"),
    ("2021-02-15", "2021-02-21"), ("2021-03-29", "2021-04-18"), ("2021-05-13", "2021-05-14"),
    ("2021-07-01", "2021-08-31"), ("2021-11-01", "2021-11-07"), ("2021-12-27", "2022-01-09"),
    ("2022-02-28", "2022-03-06"), ("2022-04-04", "2022-04-18"), ("2022-05-26", "2022-05-27"),
    ("2022-07-01", "2022-08-31"), ("2022-10-31", "2022-11-06"), ("2022-12-26", "2023-01-08"),
    ("2023-02-20", "2023-02-26"), ("2023-04-03", "2023-04-16"), ("2023-05-18", "2023-05-19"),
]
# French-speaking community from 2022-23 (reform of the school year; FWB 2022-23 school calendar, TO CITE).
SCHOOL_HOLIDAYS_FWB = ([h for h in SCHOOL_HOLIDAYS_FL if h[1] < "2022-07-01"] + [
    ("2022-07-01", "2022-08-28"), ("2022-10-22", "2022-11-06"), ("2022-12-24", "2023-01-08"),
    ("2023-02-18", "2023-03-05"), ("2023-04-29", "2023-05-14")])
SHARE_FL = 0.576  # share of pupils (nursery+primary+secondary, 2020-21) in Dutch-speaking schools: about 1,210,000
                  # (Statistisch jaarboek Vlaams onderwijs 2020-2021) vs about 890,000 French-speaking
                  # (statistiques.cfwb.be). Only matters when one community is on holiday (2022-23).


def school_open(holidays, dates):
    """1 on school days, 0 on holidays (one community's calendar)."""
    f = pd.Series(1.0, index=dates)
    for start, end in holidays:
        f[start:end] = 0.0
    return f


def school_calendar_intervention(n_days):
    dates = pd.date_range(START, periods=n_days)
    f = SHARE_FL * school_open(SCHOOL_HOLIDAYS_FL, dates) + (1 - SHARE_FL) * school_open(SCHOOL_HOLIDAYS_FWB, dates)
    return cv.change_beta(days=list(range(n_days)), changes=list(f.to_numpy()), layers="s", label="school_calendar")


def run_k_values(stringency, k_values):
    """One run (no CCP) per k value, ONE AFTER THE OTHER (Covasim's parallel mode hangs on this machine).
    Each run has measures (stringency), vaccination and daily imports. Returns {k: daily DataFrame}."""
    primary, booster = load_vaccination()
    runs = {}
    for k in k_values:
        pars = epidemic_pars()
        pars["n_imports"] = IMPORTS_PER_DAY
        interventions = [stringency_intervention(stringency, k)] + vaccination_interventions(primary, booster)
        s = cv.Sim(pars, interventions=interventions, rand_seed=SEED, popfile=POPFILE, label=f"k={k}", verbose=0)
        s.run()
        print(f"  run k = {k} done")
        runs[k] = pd.DataFrame({"date": s.datevec,
                                "new_infections": s.results["new_infections"].values,
                                "new_severe": s.results["new_severe"].values})
    return runs


def plot_k_runs(data, runs, filename):
    """Hospitalizations: data vs one model run per k (7-day means, log scale)."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(data["date"], data["hospitalizations"].rolling(7, center=True).mean(),
            color=DATA_COLOR, linewidth=2.5, label="Belgium (Sciensano)")
    for color, (k, df) in zip(RUN_COLORS, runs.items()):
        ax.plot(df["date"], df["new_severe"].rolling(7, center=True).mean(),
                color=color, linewidth=1.5, label=f"Covasim, k = {k}")
    ax.set_yscale("log")
    ax.set_ylim(1, None)
    ax.set_title("Daily new hospitalizations (7-day mean, log scale)", loc="left")
    ax.set_ylabel("People/day")
    ax.grid(alpha=0.3, linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    fig.suptitle("Step 3 - measures (stringency) + vaccination + daily imports", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename), dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_belgian_data():
    """Daily confirmed cases and new hospital admissions, aligned on the hospitalization dates
    (same loading as app.py / model_hospitalization.py)."""
    df_hosp = pd.read_csv("data_processed/hospitalizations_clean.csv", parse_dates=["DATE"])
    df_cases = pd.read_csv("data_processed/cases_clean.csv", parse_dates=["DATE"])
    df = pd.merge(df_hosp, df_cases, on="DATE", how="inner").sort_values("DATE")
    return df.rename(columns={"DATE": "date", "NEW_IN": "hospitalizations", "CASES": "cases"})


def load_stringency(start="2020-03-06", end="2023-06-27"):
    """Oxford COVID-19 Government Response Tracker stringency index (0-100) for Belgium,
    as republished by Our World in Data. The tracker stops on 2022-12-31: the last value is carried forward."""
    owid = pd.read_csv("data_raw/OWID_COVID.csv", usecols=["country", "date", "stringency_index"],
                       parse_dates=["date"])
    s = owid[owid["country"] == "Belgium"].set_index("date")["stringency_index"]
    days = pd.date_range(start, end, freq="D")
    return s.reindex(days).ffill().rename_axis("date").reset_index()


def plot_stringency_vs_hosp(data, stringency, filename):
    """Stringency index above, hospitalizations below (two panels, one axis each)."""
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [1, 1.4]})
    ax[0].plot(stringency["date"], stringency["stringency_index"], color=DATA_COLOR, linewidth=2)
    ax[0].axvline(pd.Timestamp("2022-12-31"), color="#52514e", linewidth=1, linestyle="--")
    ax[0].text(pd.Timestamp("2023-01-10"), 70, "tracker ends,\nlast value kept", color="#52514e", fontsize=9)
    ax[0].set_title("Stringency index, Belgium (OxCGRT via Our World in Data)", loc="left")
    ax[0].set_ylabel("Index (0-100)")
    ax[0].set_ylim(0, 100)
    ax[1].plot(data["date"], data["hospitalizations"].rolling(7, center=True).mean(),
               color=DATA_COLOR, linewidth=2)
    ax[1].set_title("Daily new hospitalizations, Belgium (Sciensano)", loc="left")
    ax[1].set_ylabel("People/day (7-day mean)")
    for a in ax:
        a.grid(alpha=0.3, linewidth=0.5)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.suptitle("Step 2 - government measures vs hospitalizations", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename), dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_data_vs_model(data, model, title, filename):
    """Two panels (cases | hospitalizations), data vs model, 7-day averages, log scale."""
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    panels = [
        ("cases", "new_infections", "Daily cases (data) vs infections (model)"),
        ("hospitalizations", "new_severe", "Daily new hospitalizations"),
    ]
    for a, (data_col, model_col, panel_title) in zip(ax, panels):
        a.plot(data["date"], data[data_col].rolling(7, center=True).mean(),
               color=DATA_COLOR, linewidth=2, label="Belgium (Sciensano)")
        a.plot(model["date"], model[model_col].rolling(7, center=True).mean(),
               color=MODEL_COLOR, linewidth=2, label="Covasim")
        a.set_yscale("log")
        a.set_title(panel_title, loc="left")
        a.set_ylabel("People/day (7-day mean, log)")
        a.grid(alpha=0.3, linewidth=0.5)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    ax[0].legend(frameon=False, loc="upper right")
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename), dpi=200, bbox_inches="tight")
    plt.close(fig)


def print_comparison(data, model):
    """Totals and peaks, data vs model."""
    rows = [
        ("cases / infections", data["cases"], model["new_infections"]),
        ("hospitalizations", data["hospitalizations"], model["new_severe"]),
    ]
    for name, d, m in rows:
        print(f"{name:20s} total data {d.sum():>12,.0f} | model {m.sum():>12,.0f}"
              f" || peak (7d) data {d.rolling(7).mean().max():>9,.0f} | model {m.rolling(7).mean().max():>9,.0f}")


# =====================================================================================
# STEP 4: calibration per dominant-variant period (optuna), fitted to hospital admissions
# =====================================================================================
import json
import sys

PARAMS_FILE = os.path.join(OUT, "fitted_params.json")
N_TRIALS = 40
CAL_SEEDS = [1, 2, 3]   # each trial = error of the MEAN curve over these seeds (one seed fitted chance; averaging the
                         # error of each seed instead rewarded flat curves, round 5; see calibration_notes.md)

# Round 3: variant values from ONE study, Perez-Guzman et al. 2023 (Nat Commun 14:4279), England, "basic" values
# (immunologically naive population), expressed relative to the wild type:
#   R0: wild 2.6 (2.4-2.8), Alpha 4.2 (4.0-4.6), Delta 7.2 (6.7-7.8), Omicron BA.1 8.4 (7.8-9.1)
#   basic infection-hospitalization ratio (IHR): wild 2.2%, Alpha 3.4%, Delta 4.2%, Omicron 3.1%
# SEVERITY (IHR ratio) is fixed; TRANSMISSIBILITY (R0 ratio) is fitted within the 95% CrI divided by the wild R0 2.6.
# Omicron (round 8): intrinsic severity vs Delta from Nyberg et al. 2022 (Lancet 399:1303), HR hospital admission
# omicron vs delta in unvaccinated cases 0.30 (0.28-0.32); x Delta 4.2/2.2 (Perez-Guzman) -> 0.57 x wild.
# Alpha (round 8): no increase in severity vs wild type, as in the two Belgian models: Alleman et al. 2023 (Table C3,
# hospitalisation propensity 1.00; a +62% multiplier "did not yield satisfactory results") and Willem et al. 2024
# (BMC Public Health 24:1171, "no change in the probability of hospital admission" for Alpha). Was 3.4 / 2.2 (Perez-Guzman).
FIXED_SEVERITY = {"alpha_rel_severe_prob": 1.0, "delta_rel_severe_prob": 4.2 / 2.2, "omicron_rel_severe_prob": 0.30 * 4.2 / 2.2}

# Periods split at the Sciensano dominance dates; earlier periods stay fixed.
# Round 7: Alpha and Delta ranges widened to cover both Perez-Guzman et al. 2023 (England, R0 ratios) and Alleman et al.
# 2023 (Belgium, Appl Math Model 123:507: Alpha 1.40 (1.29-1.50), Delta 2.00 (1.77-2.18) x wild type).
# n_trials: wild has 4 parameters (round 7), so more trials.
PERIODS = [
    dict(name="wild",    end="2021-02-19", n_trials=60,
         params={"k": (0.6, 1.3), "rel_severe_prob": (0.05, 1.5),
                 "pop_infected": (20, 2000),     # agents infected on day 0
                 "autumn_mult": (1.0, 1.5)}),    # transmission factor 1 Sep - 18 Oct 2020
    dict(name="alpha",   end="2021-06-28", n_trials=40, params={"alpha_rel_beta": (1.29, 4.6 / 2.6)}),
    dict(name="delta",   end="2021-12-30", n_trials=40, params={"delta_rel_beta": (1.77, 7.8 / 2.6)}),
    dict(name="omicron", end=END,          n_trials=40,
         params={"omicron_rel_beta": (7.8 / 2.6, 9.1 / 2.6),
                 "omicron_imports": (1, 20)}),   # imported agents/day for IMPORT_DAYS
]
# Round 7: sev_imm_odds FIXED at 3 (protection of earlier infection vs Omicron hospitalization closest to the
# meta-analysis of Bobrovitz et al. 2022; round 6 validation, calibration_notes.md). Was fitted in round 6 (1.58).
SEV_IMM_ODDS = 3
# Starting values: the Perez-Guzman central estimates
DEFAULTS = {"k": 1.0, "rel_severe_prob": 1.0, "pop_infected": 100,
            "alpha_rel_beta": 4.2 / 2.6, "delta_rel_beta": 7.2 / 2.6, "omicron_rel_beta": 8.4 / 2.6, "omicron_imports": 1,
            "sev_imm_odds": SEV_IMM_ODDS, "autumn_mult": 1.0, "dominant_imports": True, **FIXED_SEVERITY}

# Serology target (round 7, wild period): share of adults ever infected, Braeye et al. 2025 (medRxiv
# 10.1101/2025.07.02.25330709; two serosurveys + hospitalizations + deaths, corrected for test sensitivity).
# The 2021 SalivaHIS survey and Bobrovitz 2022 stay as independent checks (covasim_validation.py).
SEROLOGY = pd.DataFrame([
    ("2020-07-05", 18, 50, 5.6), ("2020-07-05", 50, 65, 4.0), ("2020-07-05", 65, 75, 2.4),
    ("2021-01-31", 18, 50, 18.9), ("2021-01-31", 50, 65, 13.5), ("2021-01-31", 65, 75, 10.7),
], columns=["date", "age_lo", "age_hi", "data"])
SERO_WEIGHT = 1.0   # error = mean squared log ratio model/data; a 2-fold gap adds about 0.5, like the hospital error


class EverInfected(cv.Analyzer):
    """% of agents (by age) with at least one infection on the serology dates."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.values = {}

    def apply(self, sim):
        d = str(sim.date(sim.t))
        if d in set(SEROLOGY["date"]):
            ppl = sim.people
            for r in SEROLOGY[SEROLOGY["date"] == d].itertuples():
                sel = ~ppl.dead & (ppl.age >= r.age_lo) & (ppl.age < r.age_hi)
                self.values[(d, r.age_lo)] = 100 * (ppl.n_infections[sel] > 0).mean()


# Variant introductions. Delta and Omicron: first detection in the Sciensano sequencing data.
# Alpha: the Sciensano data start on 2021-02-15 when Alpha is already at 45%, so its arrival is not in the data;
# 2020-12-15 is kept, and the fit checks it against the Sciensano Alpha share.
# Each variant is imported for IMPORT_DAYS days in a row (1 agent = ~116 people per day), so it cannot die out by chance.
VARIANT_INTRO = {"alpha": "2020-12-15", "delta": "2021-04-05", "omicron_like": "2021-11-21"}
IMPORT_DAYS = 28
SHARE_WEIGHT = 10   # weight of the variant-share mismatch in the error (a 0.3 share gap on all days adds 0.9)


def make_sim(p, stringency, primary, booster, end_day=END, seed=SEED, pop_size=POP_SIZE):
    """The full epidemic (measures + vaccination + imports) with parameter set p.
    seed: random seed. pop_size: number of agents (other sizes only for the population-size check)."""
    pars = epidemic_pars()
    dominant = p.get("dominant_imports", False)   # round 9: imports of the dominant variant (see DominantImports)
    pars.update(end_day=end_day, n_imports=0 if dominant else IMPORTS_PER_DAY, rel_severe_prob=p["rel_severe_prob"],
                pop_infected=int(round(p["pop_infected"] * pop_size / POP_SIZE)))   # same share of the population
    if "immunity" in p:   # only to reproduce an earlier round (e.g. round 4 used the 1/sqrt(fold) matrix)
        pars["immunity"] = np.array(p["immunity"])
    popfile = POPFILE
    if pop_size != POP_SIZE:
        pars.update(pop_size=pop_size, pop_scale=POP_SCALE * POP_SIZE / pop_size)
        popfile = f"outputs/covasim/belgium_{pop_size}.ppl"
        if not os.path.exists(popfile):   # make the population once (no interventions, so the file stays clean)
            gen_sim = cv.Sim(pars, rand_seed=SEED, verbose=0)   # with the variants, or the file cannot be loaded
            gen_sim.initialize(init_infections=False)   # same way as covasim_simulation.py
            cv.save(popfile, gen_sim.people)
    days = lambda label: [str(d.date()) for d in pd.date_range(VARIANT_INTRO[label], periods=IMPORT_DAYS)]
    one_agent = int(np.ceil(POP_SCALE))   # n_imports is in real people
    pars["variants"] = [
        cv.variant(dict(rel_beta=p["alpha_rel_beta"], rel_severe_prob=p["alpha_rel_severe_prob"]),
                   label="alpha", days=days("alpha"), n_imports=one_agent),
        cv.variant(dict(rel_beta=p["delta_rel_beta"], rel_severe_prob=p["delta_rel_severe_prob"]),
                   label="delta", days=days("delta"), n_imports=one_agent),
        cv.variant(dict(rel_beta=p["omicron_rel_beta"], rel_severe_prob=p["omicron_rel_severe_prob"]),
                   label="omicron_like", days=days("omicron_like"),
                   n_imports=int(round(p["omicron_imports"] * one_agent))),   # Omicron arrived through heavy holiday travel
    ]
    interventions = ([stringency_intervention(stringency, p["k"], p.get("autumn_mult", 1.0))]
                     + vaccination_interventions(primary, booster, p.get("vacc_omicron", VACC_OMICRON)))
    if p.get("school_calendar", True):   # False only to reproduce rounds 4-6
        interventions.append(school_calendar_intervention(len(stringency)))
    if dominant:
        interventions.append(DominantImports())
    analyzers = [EverInfected(label="ever_infected")] if p.get("serology") else []   # serology target (round 7)
    sim = cv.Sim(pars, interventions=interventions, analyzers=analyzers, rand_seed=seed, popfile=popfile, verbose=0)
    # Protection of immunity (vaccine or infection) against severe disease, given symptoms. Covasim: odds of protection
    # = exp(alpha_sev_symp) * NAb^beta_sev_symp. sev_imm_odds multiplies these odds (1 = Covasim default).
    sim["nab_eff"] = dict(sim["nab_eff"], alpha_sev_symp=sim["nab_eff"]["alpha_sev_symp"] + np.log(p["sev_imm_odds"]))
    return sim


def model_variant_shares(sim):
    """Model share of new infections per variant (14-day window), columns Alpha / Delta / Omicron."""
    by_variant = sim.results["variant"]["new_infections_by_variant"].values
    labels = list(sim["variant_map"].values())
    m = pd.DataFrame({lab: by_variant[i] for i, lab in enumerate(labels)}, index=pd.DatetimeIndex(sim.datevec))
    m = m.rolling(14, min_periods=1).sum()
    m = m.div(m.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    return m.rename(columns={"alpha": "Alpha", "delta": "Delta", "omicron_like": "Omicron"})[["Alpha", "Delta", "Omicron"]]


def period_error(sims, data, start, end, shares=None):
    """Error within [start, end] for the MEAN of the runs in `sims` (one per seed) =
    mean squared difference of log(1 + 7-day mean hospitalizations), model vs data
    + SHARE_WEIGHT x mean squared difference of the variant shares, model vs Sciensano (days with sequencing data)."""
    model = pd.concat([pd.Series(s.results["new_severe"].values, index=pd.DatetimeIndex(s.datevec)) for s in sims],
                      axis=1).mean(axis=1)
    obs = data.set_index("date")["hospitalizations"]
    m = np.log1p(model.rolling(7, min_periods=1).mean()[start:end])
    o = np.log1p(obs.rolling(7, min_periods=1).mean()[start:end])
    error = float(((m - o.reindex(m.index)) ** 2).mean())
    if shares is not None:
        d = shares[start:end]
        if len(d):
            ms = sum(model_variant_shares(s) for s in sims).div(len(sims)).reindex(d.index)
            error += SHARE_WEIGHT * float(((ms - d) ** 2).sum(axis=1).mean())
    sero = SEROLOGY[(SEROLOGY["date"] >= start) & (SEROLOGY["date"] <= end)]
    if len(sero) and all(hasattr(s, "get_analyzer") and s["analyzers"] for s in sims):
        model_sero = [np.mean([s.get_analyzer("ever_infected").values[(r.date, r.age_lo)] for s in sims])
                      for r in sero.itertuples()]
        error += SERO_WEIGHT * float(np.mean((np.log(np.maximum(model_sero, 0.1)) - np.log(sero["data"])) ** 2))
    return error


def _period_sim(args):
    """One calibration run (for the process pool): parameter set p, run up to end_day with this seed."""
    p, end_day, seed = args
    sim = make_sim(p, load_stringency(), *load_vaccination(), end_day=end_day, seed=seed)
    sim.run()
    sim.shrink()   # keep the results, drop the agents (memory)
    return sim


def calibrate_periods(data, stringency):
    """Fit each period in turn; best values are saved to fitted_params.json after each period (resumable).
    The CAL_SEEDS runs of one trial run in parallel (round 9); results are identical to running them one by one."""
    import optuna
    from concurrent.futures import ProcessPoolExecutor
    pool = ProcessPoolExecutor(len(CAL_SEEDS))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    primary, booster = load_vaccination()
    shares = load_variant_shares()
    fitted = json.load(open(PARAMS_FILE)) if os.path.exists(PARAMS_FILE) else {}
    start = START
    for period in PERIODS:
        if all(name in fitted for name in period["params"]):
            print(f"{period['name']}: already fitted {[(n, fitted[n]) for n in period['params']]}")
            start = (pd.Timestamp(period["end"]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            continue

        trials_log = []

        def objective(trial):
            p = {**DEFAULTS, **fitted, "serology": True}
            for name, (lo, hi) in period["params"].items():
                p[name] = trial.suggest_float(name, lo, hi, log=True)
            sims = list(pool.map(_period_sim, [(p, period["end"], seed) for seed in CAL_SEEDS]))
            err = period_error(sims, data, start, period["end"], shares)
            trials_log.append({**{n: p[n] for n in period["params"]}, "error": err})
            print(f"  {period['name']} trial {trial.number + 1}/{period['n_trials']}: "
                  f"{ {n: round(p[n], 3) for n in period['params']} } error {err:.3f}", flush=True)
            return err

        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
        study.enqueue_trial({n: DEFAULTS[n] for n in period["params"]})   # trial 1 = starting values
        study.optimize(objective, n_trials=period["n_trials"])
        fitted.update(study.best_params)
        json.dump(fitted, open(PARAMS_FILE, "w"), indent=2)
        pd.DataFrame(trials_log).to_csv(os.path.join(OUT, f"step4_trials_{period['name']}.csv"), index=False)
        print(f"{period['name']}: best {study.best_params} error {study.best_value:.3f}", flush=True)
        start = (pd.Timestamp(period["end"]) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return fitted


def plot_calibrated(data, model, fitted, filename):
    """Hospitalizations, data vs calibrated model, with the period boundaries."""
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(data["date"], data["hospitalizations"].rolling(7, center=True).mean(),
            color=DATA_COLOR, linewidth=2.5, label="Belgium (Sciensano)")
    ax.plot(model["date"], model["new_severe"].rolling(7, center=True).mean(),
            color=MODEL_COLOR, linewidth=1.8, label="Covasim, calibrated")
    for period in PERIODS[:-1]:
        ax.axvline(pd.Timestamp(period["end"]), color="#52514e", linewidth=1, linestyle="--")
    for period, x in zip(PERIODS, ["2020-06-01", "2021-03-10", "2021-08-01", "2022-06-01"]):
        ax.text(pd.Timestamp(x), 0.97, period["name"], transform=ax.get_xaxis_transform(),
                color="#52514e", fontsize=9, va="top")
    ax.set_title("Daily new hospitalizations (7-day mean)", loc="left")
    ax.set_ylabel("People/day")
    ax.grid(alpha=0.3, linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.suptitle("Step 4 - calibrated per dominant-variant period", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename), dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_fit_progress(filename):
    """Does the fit work? Error of every trial per period (dots) and the best so far (line).
    Trial 1 = starting values, so the drop from trial 1 to the line's end is what the fit gained."""
    fig, axes = plt.subplots(1, len(PERIODS), figsize=(12, 3.2), sharey=True)
    for ax, period in zip(axes, PERIODS):
        f = os.path.join(OUT, f"step4_trials_{period['name']}.csv")
        if not os.path.exists(f):
            ax.set_title(f"{period['name']}: not fitted", loc="left", fontsize=9)
            continue
        err = pd.read_csv(f)["error"].to_numpy()
        trial = np.arange(1, len(err) + 1)
        ax.scatter(trial, err, s=10, color="#52514e", alpha=0.5, label="trial")
        ax.plot(trial, np.minimum.accumulate(err), color=MODEL_COLOR, linewidth=2, label="best so far")
        ax.scatter([1], [err[0]], s=40, color=DATA_COLOR, zorder=3, label="starting values")
        ax.set_title(f"{period['name']}: {err[0]:.2f} -> {err.min():.2f}", loc="left", fontsize=9)
        ax.set_xlabel("Trial")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, linewidth=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Error (0 = perfect fit)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Calibration progress per variant period (error = mean squared log difference, 7-day hospitalizations)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename), dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_variant_shares():
    """Sciensano variant shares (14-day moving average), with all Omicron sub-lineages summed as Omicron."""
    df = pd.read_excel("data_raw/sciensano_data_covid_variants.xlsx", sheet_name="data", parse_dates=["date"])
    wide = df.pivot_table(index="date", columns="variant", values="ma_variant_perc_14d", aggfunc="first").fillna(0)
    omicron_cols = [c for c in wide.columns if c not in ("Alpha", "Delta", "Gamma", "Other", "UNK")]
    return pd.DataFrame({"Alpha": wide["Alpha"], "Delta": wide["Delta"],
                         "Omicron": wide[omicron_cols].sum(axis=1)})


def plot_variant_shares(sim, filename):
    """Share of new infections per variant: model vs Sciensano sequencing."""
    model = model_variant_shares(sim)
    data = load_variant_shares()
    fig, ax = plt.subplots(figsize=(11, 4))
    for color, name in zip(RUN_COLORS, ["Alpha", "Delta", "Omicron"]):
        ax.plot(data.index, data[name], color=color, linewidth=2.5, label=f"{name}, Sciensano")
        ax.plot(model.index, model[name], color=color, linewidth=1.5, linestyle="--", label=f"{name}, Covasim")
    ax.set_xlim(pd.Timestamp(START), pd.Timestamp(END))
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Share of infections (14-day)")
    ax.set_title("Variant shares: model (dashed) vs Sciensano sequencing (solid)", loc="left")
    ax.grid(alpha=0.3, linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="center left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename), dpi=200, bbox_inches="tight")
    plt.close(fig)

# =====================================================================================
# STEP 5: uncertainty band (50 seeds) and population-size check
# =====================================================================================
N_SEEDS = 50
BAND_FILE = os.path.join(OUT, "step5_band_daily.csv")


def run_band(stringency, n_seeds=N_SEEDS):
    """The calibrated parameters run with seeds 1..n_seeds. Saves daily results of every run (resumable)."""
    fitted = json.load(open(PARAMS_FILE))
    primary, booster = load_vaccination()
    done = pd.read_csv(BAND_FILE) if os.path.exists(BAND_FILE) else pd.DataFrame()
    for seed in range(1, n_seeds + 1):
        if len(done) and seed in set(done["seed"]):
            continue
        sim = make_sim({**DEFAULTS, **fitted}, stringency, primary, booster, seed=seed)
        sim.run()
        run = pd.DataFrame({"seed": seed, "date": sim.datevec,
                            "new_infections": sim.results["new_infections"].values,
                            "new_severe": sim.results["new_severe"].values,
                            "new_deaths": sim.results["new_deaths"].values})
        done = pd.concat([done, run], ignore_index=True)
        done.to_csv(BAND_FILE, index=False)
        print(f"  seed {seed}/{n_seeds} done", flush=True)
    return done


def run_large(stringency, pop_size=500_000):
    """One run of the calibrated parameters with more agents (seed 1), to compare with the band."""
    fitted = json.load(open(PARAMS_FILE))
    primary, booster = load_vaccination()
    sim = make_sim({**DEFAULTS, **fitted}, stringency, primary, booster, pop_size=pop_size)
    sim.run()
    run = pd.DataFrame({"date": sim.datevec, "new_infections": sim.results["new_infections"].values,
                        "new_severe": sim.results["new_severe"].values, "new_deaths": sim.results["new_deaths"].values})
    run.to_csv(os.path.join(OUT, f"step5_pop{pop_size}_daily.csv"), index=False)
    return run


def plot_band(data, band, filename, large=None):
    """Hospitalizations: data vs median and 10-90% range of the seed runs (7-day means)."""
    wide = band.pivot(index="date", columns="seed", values="new_severe").rolling(7, center=True).mean()
    wide.index = pd.to_datetime(wide.index)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.fill_between(wide.index, wide.quantile(0.1, axis=1), wide.quantile(0.9, axis=1), color=MODEL_COLOR,
                    alpha=0.25, linewidth=0, label=f"Covasim, 10-90% of {wide.shape[1]} seeds")
    ax.plot(wide.index, wide.median(axis=1), color=MODEL_COLOR, linewidth=1.8, label="Covasim, median")
    if large is not None:
        ax.plot(pd.to_datetime(large["date"]), large["new_severe"].rolling(7, center=True).mean(), color="#1baf7a",
                linewidth=1.2, label="Covasim, 500,000 agents (seed 1)")
    ax.plot(data["date"], data["hospitalizations"].rolling(7, center=True).mean(),
            color=DATA_COLOR, linewidth=2.5, label="Belgium (Sciensano)")
    ax.set_title("Daily new hospitalizations (7-day mean)", loc="left")
    ax.set_ylabel("People/day")
    ax.grid(alpha=0.3, linewidth=0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, filename), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    data = load_belgian_data()
    stringency = load_stringency()

    if len(sys.argv) > 1 and sys.argv[1] == "check":
        # Diagnostics of the current fit:  py scripts/covasim_calibration.py check
        plot_fit_progress("step4_fit_progress.png")
        fitted = json.load(open(PARAMS_FILE))
        primary, booster = load_vaccination()
        sim = make_sim({**DEFAULTS, **fitted}, stringency, primary, booster)
        sim.run()
        plot_variant_shares(sim, "step4_variant_shares.png")
        sys.exit()

    if len(sys.argv) > 1 and sys.argv[1] == "band":
        # STEP 5:  py scripts/covasim_calibration.py band   (50 seeds, then one run with 500,000 agents)
        band = run_band(stringency)
        large_file = os.path.join(OUT, "step5_pop500000_daily.csv")
        large = pd.read_csv(large_file) if os.path.exists(large_file) else run_large(stringency)
        plot_band(data, band, "step5_band.png", large)
        sys.exit()

    if len(sys.argv) > 1 and sys.argv[1] == "fit":
        # STEP 4 only:  py scripts/covasim_calibration.py fit
        fitted = calibrate_periods(data, stringency)
        primary, booster = load_vaccination()
        runs = []   # the fitted model = mean of the calibration seeds (what the fit compared with the data)
        for seed in CAL_SEEDS:
            sim = make_sim({**DEFAULTS, **fitted}, stringency, primary, booster, seed=seed)
            sim.run()
            runs.append(pd.DataFrame({"date": sim.datevec, "new_infections": sim.results["new_infections"].values,
                                      "new_severe": sim.results["new_severe"].values}))
        model = pd.concat(runs).groupby("date", as_index=False).mean()
        model.to_csv(os.path.join(OUT, "step4_calibrated_daily.csv"), index=False)
        print("fitted:", fitted)
        print_comparison(data, model)
        plot_calibrated(data, model, fitted, "step4_calibrated_vs_data.png")
        sys.exit()

    # STEP 1: starting point = the current uncalibrated baseline (no CCP) vs the data
    model = pd.read_csv("outputs/covasim/baseline_no_ccp_100000_seed1.csv", parse_dates=["date"])
    print_comparison(data, model)
    plot_data_vs_model(data, model, "Step 1 - uncalibrated Covasim vs Belgian data",
                       "step1_uncalibrated_vs_data.png")

    # STEP 2: the stringency index that will drive transmission in the model
    print("stringency days:", len(stringency), "| missing:", stringency["stringency_index"].isna().sum(),
          "| max:", stringency["stringency_index"].max())
    plot_stringency_vs_hosp(data, stringency, "step2_stringency_vs_hospitalizations.png")

    # STEP 3: a few test values of k, to see roughly where it should lie (no fitting yet)
    K_VALUES = [0.6, 0.8, 1.0]
    runs = run_k_values(stringency, K_VALUES)
    for k, df in runs.items():
        print(f"k = {k}:", end=" ")
        print_comparison(data, df)
    plot_k_runs(data, runs, "step3_stringency_k_values.png")
