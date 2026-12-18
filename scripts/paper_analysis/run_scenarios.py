# Runs every simulation of the paper (round-9 epidemic, never-treated first; results in outputs/covasim/scenarios/v10/round9/).
# Saved runs are skipped, so it can be stopped and restarted. Each run takes a few minutes and ~1 GB of memory.
#   python scripts/paper_analysis/run_scenarios.py [workers]     run everything (about 6,000 runs)
#   python scripts/paper_analysis/run_scenarios.py --check       list the sensitivity cases and the number of runs left
# Queue, most useful first:
#   1. placebo (Pinf 0.01, Psev 0), seeds 1-200, each supply level
#   2. central case (Pinf 0.4, Psev 0.6), seeds 1-50, each supply level
#   3. the other 23 protection combinations, seeds 1-50, each supply level
#   4. one-at-a-time sensitivity around STANDARD supply (14 cases), central case, seeds 1-50
#   5. sensitivity around OPTIMISTIC supply (4 demand-side cases), central case, seeds 1-50
# Replaces the run drivers used at the time (v10_all.py, v10_reverse.py, v10_optsens.py, v9_sensitivity.py; archived),
# which ran the same queue over several processes.
import os, sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import covasim_scenarios as sc

SUPPLY = ["conservative", "standard", "optimistic"]
CENTRAL = (0.4, 0.6)
# case name: (supply level it starts from, changed supply parameters, changed fixed parameters)
SENSITIVITY = {
    "sens_dose600":      ("standard", {"dose_volume_ul": 600}, {}),
    "sens_dose100":      ("standard", {"dose_volume_ul": 100}, {}),
    "sens_donors10":     ("standard", {"potential_donor_rate": 0.1}, {}),
    "sens_donors50":     ("standard", {"potential_donor_rate": 0.5}, {}),
    "sens_donations1":   ("standard", {"donations_per_donor": 1}, {}),
    "sens_donations5":   ("standard", {"donations_per_donor": 5}, {}),
    "sens_uptake55":     ("standard", {"A_max": 0.55}, {}),
    "sens_uptake95":     ("standard", {"A_max": 0.95}, {}),
    "sens_capacity500":  ("standard", {"capacity_per_day": 500}, {}),
    "sens_capacity1800": ("standard", {"capacity_per_day": 1800}, {}),
    "sens_startlate":    ("standard", {"t_start": 90, "T_rollout": 90}, {}),
    "sens_startearly":   ("standard", {"t_start": 0, "T_rollout": 14}, {}),
    "sens_storage360":   ("standard", {"max_storage_age": 360}, {}),
    "sens_mincn05":      ("standard", {}, {"minimum_cross_neutralization": 0.5}),
    "optsens_uptake55":  ("optimistic", {"A_max": 0.55}, {}),
    "optsens_uptake75":  ("optimistic", {"A_max": 0.75}, {}),
    "optsens_startcons": ("optimistic", {"t_start": 90, "T_rollout": 90}, {}),
    "optsens_startstd":  ("optimistic", {"t_start": 30, "T_rollout": 30}, {}),
}
for name, (base, ops, _) in SENSITIVITY.items():
    sc.OPERATIONAL[name] = {**sc.OPERATIONAL[base], **ops}

_params = sc.scenario_params
def scenario_params(operational, infection, severity):
    p = _params(operational, infection, severity)
    if operational in SENSITIVITY:
        p.update(SENSITIVITY[operational][2])
    return p
sc.scenario_params = scenario_params   # run_and_save uses it


def done(op, i, s, seed):
    try:
        json.load(open(os.path.join(sc.scenario_dir(sc.scenario_id(op, i, s), seed), "summary.json")))
        return True
    except Exception:
        return False


def queue():
    q = [(op, *sc.PLACEBO_CASE, seed) for op in SUPPLY for seed in range(1, 201)]
    q += [(op, *CENTRAL, seed) for seed in sc.SEEDS for op in SUPPLY]
    q += [(op, i, s, seed) for i, s in sc.PROTECTION_GRID if (i, s) != CENTRAL for op in SUPPLY for seed in sc.SEEDS]
    q += [(n, *CENTRAL, seed) for seed in sc.SEEDS for n in SENSITIVITY if n.startswith("sens_")]
    q += [(n, *CENTRAL, seed) for seed in sc.SEEDS for n in SENSITIVITY if n.startswith("optsens_")]
    return [a for a in q if not done(*a)]


def job(args):
    if not done(*args):
        sc.run_and_save(*args)
    return args


if __name__ == "__main__":
    if "--check" in sys.argv:
        for name, (base, _, _) in SENSITIVITY.items():
            b, p = scenario_params(base, *CENTRAL), scenario_params(name, *CENTRAL)
            print(name, {k: (b[k], v) for k, v in p.items() if b[k] != v})
        print(len(queue()), "runs to do")
        sys.exit()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    jobs = queue()
    print(f"{len(jobs)} runs to do, {workers} at a time", flush=True)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as pool:
        for a in pool.map(job, jobs):
            print("done", a, flush=True)
