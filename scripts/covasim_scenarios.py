# The CCP scenarios: 3 supply levels x 24 protection combinations (infection x severity, 0-80%) = 72 runs,
# + saving their results for the app.
#
# Run one scenario:   py scripts/covasim_scenarios.py standard 40 60 [workers]   (infection %, severity %; all seeds)
# Run all:            py scripts/covasim_scenarios.py all [workers]
# Results go to:      outputs/covasim/scenarios/<epidemic>/<operational>_inf<i>_sev<s>/seed<n>/
#   params.json    scenario parameters
#   summary.json   summary outputs (real people, treatment courses)
#   daily.csv      daily series (real people, treatment courses)
#   delivered.csv  every delivery of CCP (for the age / cross-neutralization plot)
# The baseline without CCP is run once per epidemic version and saved (see baseline()).
import os
import sys
import json
import copy

# --- Scenario definitions (no Covasim needed; the app imports these) ---

# Supply / operational assumptions (Table "Updated model v2"), independent of how well CCP protects
OPERATIONAL = {
    "conservative": dict(potential_donor_rate=0.1, donations_per_donor=1,
                         capacity_per_day=500, max_storage_age=360, dose_volume_ul=600,
                         A_max=0.55, t_start=90, T_rollout=90),
    "standard":     dict(potential_donor_rate=0.2, donations_per_donor=3,
                         capacity_per_day=1000, max_storage_age=730, dose_volume_ul=300,
                         A_max=0.75, t_start=30, T_rollout=30),
    "optimistic":   dict(potential_donor_rate=0.5, donations_per_donor=5,
                         capacity_per_day=1800, max_storage_age=730, dose_volume_ul=100,
                         A_max=0.95, t_start=0, T_rollout=14),
}

# Protection of a treated person with plasma matching the circulating variant. Infection and severity protection are
# varied on the same grid (0-80%, steps of 20%); the hamster data (about 40% against infection, 40-80% against
# severity) fall inside it. Infection 0% = CCP only reduces severity; severity 0% = CCP only blocks infection.
PROTECTION_LEVELS = [0.0, 0.2, 0.4, 0.6, 0.8]
PROTECTION_GRID = [(i, s) for i in PROTECTION_LEVELS for s in PROTECTION_LEVELS if (i, s) != (0.0, 0.0)]
HAMSTER_CASE = (0.4, 0.6)   # central case based on the hamster model
# Placebo = the control group: the same CCP programme with 1% protection against infection. Too small to prevent
# anything noticeable, but the run diverges from its baseline like a real CCP run does (one Covasim random stream).
# CCP effect = CCP runs vs placebo runs of the same supply level (2026-12-04: the untouched baselines were
# systematically higher than diverged runs, so they are not a fair control).
PLACEBO_CASE = (0.01, 0.0)

OPERATIONAL_LABELS = {"conservative": "Conservative", "standard": "Standard", "optimistic": "Optimistic"}

# Parameters equal in all scenarios
FIXED = dict(over_titre_donor_rate=0.2, minimum_cross_neutralization=0.0,   # 0 = no threshold (0.5 in a sensitivity analysis)
             donation_volume=0.6,
             min_donation_interval=14, window_start=30, window_end=180, doses_per_patient_per_day=2,
             treatment_duration=90, symptom_protection=0.0,
             priority_never_treated=True)   # people never treated start a course before those treated before (2026-12-08)

SCENARIO_DIR = "outputs/covasim/scenarios/v10"   # runs of the paper (v10)


def scenario_id(operational, infection, severity):
    return f"{operational}_inf{round(infection * 100)}_sev{round(severity * 100)}"


def scenario_params(operational, infection, severity):
    """All CCPIntervention arguments of one scenario (plus readable extras)."""
    o = OPERATIONAL[operational]
    return dict(
        **FIXED,
        infection_protection=infection,
        severity_protection=severity,
        potential_donor_rate=o["potential_donor_rate"],
        donations_per_donor=o["donations_per_donor"],
        capacity_per_day=o["capacity_per_day"],
        max_storage_age=o["max_storage_age"],
        dose_volume=o["dose_volume_ul"] / 500000,       # µL per nostril -> L per dose (2 nostrils)
        A_max=o["A_max"],
        t_start=o["t_start"],
        T_rollout=o["T_rollout"],
    )


# --- Epidemic used for the scenario runs ---
# Each epidemic version = (fitted parameter file, values that override it). Results are saved per version.
#   round4: PRELIMINARY (vaccine vs Omicron 0.22, infection matrix 1/sqrt(fold), one calibration seed)
#   round5: rejected (poor fit; see calibration_notes.md)
#   round6: rejected (no autumn 2020 wave; see calibration_notes.md)
#   round7: school calendar + autumn 2020 factor + serology target (Alpha too high, Omicron too high)
#   round8: as round 7 + Alpha severity 1.0 (Alleman 2023, Willem 2024) + Omicron severity 0.30 x Delta (Nyberg 2022)
#   round9: as round 8, but each day's imported infections are of the dominant variant (used in the paper)
# Rounds 4-6 had no school calendar and no autumn factor (school_calendar False, autumn_mult default 1).
# Rounds 4-7 used the Perez-Guzman severities for Alpha and Omicron; FIXED_SEVERITY in covasim_calibration.py changed
# in round 8, so those rounds must override it (OLD_SEVERITY) to reproduce their epidemic.
OLD_SEVERITY = {"alpha_rel_severe_prob": 3.4 / 2.2, "omicron_rel_severe_prob": 3.1 / 2.2}
# Rounds 4-8 imported the ancestral strain every day (Covasim n_imports); round 9 imports the dominant variant.
OLD_IMPORTS = {"dominant_imports": False}
EPIDEMICS = {
    "round4": ("outputs/covasim/calibration/round4/round4_fitted_params.json",
               {**OLD_SEVERITY, **OLD_IMPORTS, "vacc_omicron": 0.22, "school_calendar": False,
                "immunity": [[1.00, 0.66, 0.79, 0.22], [0.66, 1.00, 0.67, 0.14],
                             [0.79, 0.67, 1.00, 0.30], [0.22, 0.14, 0.30, 1.00]]}),
    "round5": ("outputs/covasim/calibration/round5/round5_fitted_params.json", {**OLD_SEVERITY, **OLD_IMPORTS, "school_calendar": False}),
    "round6": ("outputs/covasim/calibration/round6/round6_fitted_params.json", {**OLD_SEVERITY, **OLD_IMPORTS, "school_calendar": False}),
    "round7": ("outputs/covasim/calibration/round7/round7_fitted_params.json", {**OLD_SEVERITY, **OLD_IMPORTS}),
    "round8": ("outputs/covasim/calibration/round8/round8_fitted_params.json", {**OLD_IMPORTS}),
    "round9": ("outputs/covasim/calibration/round9/round9_fitted_params.json", {}),   # dominant-variant imports
}
EPIDEMIC = "round9"   # epidemic of the paper (dominant-variant imports, 2026-12-08)

# Random seeds per scenario: each seed is a different chance course of the same epidemic. The CCP run and its
# baseline share the seed, but they diverge as soon as the first person is treated (Covasim has one random stream),
# so the effect is estimated by comparing the 50 CCP runs with the 50 baselines as two groups, not seed by seed.
SEEDS = list(range(1, 51))


def scenario_dir(sid, seed):
    return os.path.join(SCENARIO_DIR, EPIDEMIC, sid, f"seed{seed}")


def make_epidemic_sim(seed=1, ccp=None):
    """The calibrated Belgian epidemic (measures, vaccination, imports, variants), optionally with a CCP intervention."""
    import covasim_calibration as cal
    import covasim_simulation as base
    params_file, overrides = EPIDEMICS[EPIDEMIC]
    p = {**cal.DEFAULTS, **json.load(open(params_file)), **overrides}
    primary, booster = cal.load_vaccination()
    sim = cal.make_sim(p, cal.load_stringency(), primary, booster, seed=seed)
    if ccp is not None:
        sim["interventions"] = sim["interventions"] + [ccp]
    sim["analyzers"] = [base.SevereByAge()]
    return sim


def baseline_file(seed=1):
    return f"outputs/covasim/baseline_{EPIDEMIC}_seed{seed}.csv"


def baseline(seed=1):
    """Daily results without CCP for the current epidemic; run once, then read from file."""
    import pandas as pd
    import covasim_simulation as base
    f = baseline_file(seed)
    if not os.path.exists(f):
        sim = make_epidemic_sim(seed)
        sim.run()
        base.daily_outputs(sim).to_csv(f, index=False)
    return pd.read_csv(f)


# --- Running and saving (needs Covasim) ---

def run_and_save(operational, infection, severity, seed=1):
    import numpy as np
    import pandas as pd
    import covasim as cv
    import covasim_simulation as base          # epidemic pars, CCPIntervention, analyzers
    import covasim_model_methods as methods

    params = scenario_params(operational, infection, severity)
    out = scenario_dir(scenario_id(operational, infection, severity), seed)
    os.makedirs(out, exist_ok=True)

    df_base = baseline(seed)
    sim = make_epidemic_sim(seed, ccp=base.CCPIntervention(debug=False, **params))
    sim.run()
    iv = sim.get_intervention(base.CCPIntervention)
    scale = sim["pop_scale"]
    courses = lambda doses: np.asarray(doses, dtype=float) * scale / iv.doses_per_treatment

    df_ccp = base.daily_outputs(sim)
    summary = methods.summarize_run(iv, df_ccp, df_base, scale)

    # delivered courses per day by donor variant
    by_variant = {v: np.zeros(len(df_ccp)) for v in methods.CROSS_NEUTRALIZATION}
    deliveries = []
    for day, batches in enumerate(iv.delivered_ccp_batches):
        for b in batches:
            c = b["doses"] * scale / iv.doses_per_treatment
            by_variant[b["donor_variant"]][day] += c
            deliveries.append({"date": df_ccp["date"][day], "courses": c, "age": b["age"],
                               "cn": b["cn"], "donor_variant": b["donor_variant"],
                               "patient_variant": b["patient_variant"]})

    daily = pd.DataFrame({
        "date": df_ccp["date"],
        "hosp_baseline": df_base["new_severe"], "hosp_ccp": df_ccp["new_severe"],
        "hosp65_baseline": df_base["new_severe_65plus"], "hosp65_ccp": df_ccp["new_severe_65plus"],
        "infections_baseline": df_base["new_infections"], "infections_ccp": df_ccp["new_infections"],
        "potential_donations": np.asarray(iv.potential_donations) * scale,
        "donations": np.asarray(iv.daily_donations) * scale,
        "enrollment": np.asarray(iv.daily_enrollment) * scale,
        "waiting_list": np.asarray(iv.waiting_high_risk) * scale,
        "treatment_starts": np.asarray(iv.daily_treated) * scale,
        "active_patients": np.asarray(iv.active_patients) * scale,
        "available_courses": courses(iv.available_inventory),
        "delivered_courses": courses(iv.daily_allocated_doses),
        "remaining_courses": courses(iv.remaining_inventory),
        "discarded_courses": courses(iv.discarded_doses),
        "delivered_cn": iv.delivered_cn,
        "waiting_list_coverage": iv.waiting_list_coverage,
        "adoption": iv.adoption[:len(df_ccp)],
        "supply_limited": iv.supply_limited,
        **{f"delivered_{v}": by_variant[v] for v in by_variant},
    })

    daily.to_csv(os.path.join(out, "daily.csv"), index=False)
    pd.DataFrame(deliveries).to_csv(os.path.join(out, "delivered.csv"), index=False)
    json.dump({"operational": operational, "seed": seed, "epidemic": EPIDEMIC, **params},
              open(os.path.join(out, "params.json"), "w"), indent=2)
    json.dump({k: float(v) for k, v in summary.items()}, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print(f"saved to {out}: {summary['total_hospitalizations_prevented']:,.0f} hospitalizations prevented")


def run_job(job):
    """One (operational, infection, severity, seed) run; used by the parallel workers."""
    run_and_save(*job)
    return job


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from concurrent.futures import ProcessPoolExecutor
    # one scenario, all seeds:  py scripts/covasim_scenarios.py standard 40 60 [workers]   (infection %, severity %)
    # all scenarios, all seeds: py scripts/covasim_scenarios.py all [workers]
    # Runs already saved are skipped. workers = simulations run at the same time (default 4; each needs ~1 GB RAM).
    if sys.argv[1] == "all":
        # the hamster case of each supply level first, so the central results are ready early
        grid = [HAMSTER_CASE, PLACEBO_CASE] + [c for c in PROTECTION_GRID if c != HAMSTER_CASE]
        scenarios = [(op, inf, sev) for inf, sev in grid for op in OPERATIONAL]
        workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    else:
        scenarios = [(sys.argv[1], int(sys.argv[2]) / 100, int(sys.argv[3]) / 100)]
        workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    jobs = [(*sc, seed) for sc in scenarios for seed in SEEDS
            if not os.path.exists(os.path.join(scenario_dir(scenario_id(*sc), seed), "summary.json"))]
    print(f"epidemic {EPIDEMIC}: {len(jobs)} runs to do, {workers} at a time")
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(baseline, SEEDS))          # baselines first, so two workers never write the same file
        for job in pool.map(run_job, jobs):
            print("done", job, flush=True)
