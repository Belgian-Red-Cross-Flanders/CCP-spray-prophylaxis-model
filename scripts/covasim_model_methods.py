# Helper functions shared by the simulation, the calibration and the analyses: the cross-neutralisation
# table between variants (Table 3 of the paper), the protection formula, allocation and summary statistics.
import numpy as np
import covasim as cv
from dataclasses import dataclass, field


# Cross-neutralization: fraction of neutralization kept when plasma from a donor infected with
# the OUTER (donor) variant is used against the INNER (patient) variant. Keys are Covasim variant labels, so Wuhan is called wild.
# Same values as custom_immunity in covasim_simulation.py - TODO: decide which constants belong here or there
# Only the forward direction is needed: plasma is labelled with the variant dominant at the donor's infection,
# which is never newer than the variant dominant when the plasma is used.
def cross_neutralization_table():
    return {
        "wild":         {"wild": 1.00, "alpha": 1/np.sqrt(2.3), "delta": 1/np.sqrt(1.6), "omicron_like": 1/np.sqrt(20)},
        "alpha":        {"alpha": 1.00, "delta": 1/np.sqrt(2.2), "omicron_like": 1/np.sqrt(50)},
        "delta":        {"delta": 1.00, "omicron_like": 1/np.sqrt(11)},
        "omicron_like": {"omicron_like": 1.00},
    }


CROSS_NEUTRALIZATION = cross_neutralization_table()


def restore_cross_neutralization():
    """Loading a population file saved with an old analyzer can replace this module's table with a stale copy.
    CCPIntervention.initialize() calls this after the population is loaded, so the table above is always the one used."""
    import covasim_model_methods as m
    m.CROSS_NEUTRALIZATION = cross_neutralization_table()


@dataclass
class Donor:
    """
    Individual recovered donor eligible for CCP collection.
    Tracks donor characteristics and donation history throughout the simulation.
    """
    donor_id: int
    infection_day: int
    donor_variant: str
    donation_days: list          # PLANNED schedule (from build_donation_schedule)
    window_end_day: int          # last day (inclusive) this donor may donate

    donations_completed: int = 0
    participated: bool = False
    next_planned: int = 0        # index in donation_days of the donation currently queued
    due_day: int = -1            # day the queued donation first fell due (kept while it is bumped)
    completed_days: list = field(default_factory=list)  # days donations were actually collected

def calculate_treatments_per_donor(
    donation_volume,
    dose_volume,
    donations_per_donor,
    doses_per_patient_per_day,
    treatment_duration
):
    # Derive treatment and donor productivity metrics
    doses_per_donation = donation_volume/dose_volume
    doses_per_donor = donations_per_donor * doses_per_donation
    doses_per_treatment = doses_per_patient_per_day * treatment_duration
    treatments_per_donor = doses_per_donor/doses_per_treatment

    return treatments_per_donor


def get_variant(variant_start_dominance_days, day):
    """
    Returns the dominant variant on a given day.

    Assumes variant_changes is sorted chronologically.
    """

    variant = "wild"

    for name, info in sorted(
        variant_start_dominance_days.items(),
        key=lambda x: x[1]["dominance_day"]
    ):

        if day >= info["dominance_day"]:
            variant = name
        else:
            break

    return variant
    

def build_donation_schedule(
        first_donation_day, donations_per_donor, min_donation_interval, window_end, variant_start_dominance_days, n_days
):
    """
    Construct a donor's collection schedule within the eligible donation window.

    Donations are spread across the donation window while attempting to
    maximize collections before the next variant-dominance transition.
    """

    if donations_per_donor == 1:
        donation_days = np.array([first_donation_day], dtype=int)
        return donation_days[donation_days < n_days]

    # After the first donation, we maximize the spacing between donations (constrained by the minimum spacing and the window_end and getting as many donations as possible before next variant)
    last_donation_day = (first_donation_day + window_end) # hypothetical latest possible donation within the eligibility window

    # cap donations so the minimum interval can fit in the window
    n = min(donations_per_donor, window_end // min_donation_interval + 1)
    donation_days = np.linspace(first_donation_day, last_donation_day, n).round().astype(int)

    # Look for the next variant dominance transition after 1st collection (we have a cross-neutralization table so it can be more than 1 variant of distance between infection and usage, that's ok)
    next_variant_day = next(
        (d for d in sorted(i["dominance_day"] for i in variant_start_dominance_days.values())
         if d > first_donation_day), None)

    if next_variant_day is not None and next_variant_day <= last_donation_day:
        # donations that fit before the transition at the minimum spacing
        n_pre = min(n, (next_variant_day - 1 - first_donation_day) // min_donation_interval + 1)
        if n_pre > 1:
            donation_days[:n_pre] = np.linspace(first_donation_day, next_variant_day - 1, n_pre).round().astype(int)
        n_post = n - n_pre
        if n_post > 0:
            donation_days[n_pre:] = np.linspace(next_variant_day, last_donation_day, n_post + 1).round().astype(int)[1:]

    # enforce chronological order + minimum interval, stay inside window
    donation_days = np.sort(donation_days)
    out = [donation_days[0]]
    for d in donation_days[1:]:
        out.append(max(d, out[-1] + min_donation_interval))
    schedule = np.array([d for d in out if d <= last_donation_day and d < n_days], dtype=int)
    return schedule


def update_inventory(inventory, daily_batches, day):
    """Age existing inventory by 1 day and add the batches collected today."""
    # All stored batches get one day older (no decay of neutralization with age, as in the previous model)
    for batch in inventory:
        batch["age"] += 1

    # Today's production enters storage with age 0
    for batch in daily_batches[day]:
        inventory.append({
            "age": 0,
            "doses": batch["doses"],
            "donor_variant": batch["donor_variant"],
            "donation_day": day
        })
    return inventory


def classify_inventory(inventory, variant_today, minimum_cross_neutralization, max_storage_age):
    """
    Cross-neutralization of each batch against the variant dominant today ("cn", 1 = matched).
    Discard batches that are too old or whose cn is below the minimum.
    Returns (surviving_inventory, expired_today) where expired_today is in doses.
    """
    expired_today = 0
    surviving_inventory = []

    for batch in inventory:
        # Too old: discard
        if batch["age"] > max_storage_age:
            expired_today += batch["doses"]
            continue

        # Cross-neutralization if used today (donor variant -> today's variant)
        batch["cn"] = CROSS_NEUTRALIZATION[batch["donor_variant"]][variant_today]

        if batch["cn"] >= minimum_cross_neutralization:
            surviving_inventory.append(batch)      # still usable
        else:
            expired_today += batch["doses"]        # too poorly matched to today's variant: discard

    return surviving_inventory, expired_today


def summarize_inventory(inventory):
    """Total doses currently available."""
    return sum(batch["doses"] for batch in inventory)


def remove_empty_batches(inventory):
    """Drop batches whose doses have all been used."""
    return [batch for batch in inventory if batch["doses"] > 0]


def calculate_stock_metrics(inventory):
    """Total doses in storage and their dose-weighted mean cross-neutralization against today's variant."""
    stock = sum(batch["doses"] for batch in inventory)
    mean_cn = sum(batch["doses"] * batch["cn"] for batch in inventory) / max(stock, 1)
    return stock, mean_cn


def variant_accounting(inventory):
    """Doses in storage, split by donor variant."""
    counts = {name: 0 for name in CROSS_NEUTRALIZATION}
    for batch in inventory:
        key = batch["donor_variant"].lower()
        if key in counts:
            counts[key] += batch["doses"]
    return counts

def stochastic_round(x, rng):
    """Round x to an integer at random so the average over many calls equals x.
    rng: the CCP intervention's own generator (not Covasim's random stream)."""
    return int(x) + int(rng.random() < x % 1)

def calculate_adoption(
    n_days,
    A_max,
    t_start,
    T_rollout
):
    """
    Generate the prophylaxis adoption trajectory over time. Adoption(t) = A_max × ramp(t)
    """
    adoption = np.zeros(n_days, dtype=float)
    # Adoption follows a linear rollout:
    # 0 before deployment,
    # linearly increasing during rollout,
    # and constant at A_max after.
    for i in range(n_days):
        if i < t_start:
            adoption[i] = 0
        elif t_start <= i <= (t_start + T_rollout):
            adoption[i] = A_max * (i - t_start) / T_rollout
        else:
            adoption[i] = A_max

    return adoption



def identify_target_population(sim):
    """Agent ids of the target population (65+). Fixed at the start of the run."""
    return cv.true(sim.people.age >= 65)

def identify_eligible(
    sim
):
    eligible = cv.true(
                    (sim.people.age >= 65) # this actually gives us a population very close to the real one of 65+ in Belgium (3.3% error)
                        &
                    (sim.people.susceptible)
                )
    return eligible


def calculate_supply_coverage(treated_patients, requested_patients):
    """Fraction of today's treatment demand that was fulfilled."""
    if requested_patients > 0:
        return treated_patients / requested_patients
    return 1.0   # nobody asked, so demand is fully met


def match_fifo_allocate(inventory, requested_patients, doses_per_treatment, available_stock, variant_today):
    """
    Allocate CCP to patients, best-matched batches (highest cross-neutralization) first.
    CHANGED from the old model: treatments are whole agents, so starts are rounded down to integers.
    """
    # Best-matched (highest cn) first; age is only a tiebreaker (older first)
    candidates = sorted(inventory, key=lambda b: (-b["cn"], -b["age"]))

    # Whole treatment courses that the stock can cover
    max_new_patients = int(available_stock // doses_per_treatment)

    # Patients that can actually start today
    requested_starts = int(min(requested_patients, max_new_patients))
    doses_needed = requested_starts * doses_per_treatment

    remaining = doses_needed
    effective_treatments = 0   # running total (doses x cn) for the mean cn
    doses_age = []             # characteristics of the doses delivered today

    for batch in candidates:
        if remaining <= 0:
            break
        take = min(batch["doses"], remaining)
        effective_treatments += take * batch["cn"]
        batch["doses"] -= take
        remaining -= take
        doses_age.append({"doses": take, "age": batch["age"],
                          "cn": batch["cn"],
                          "donor_variant": batch["donor_variant"],
                          "patient_variant": variant_today})

    allocated_doses = doses_needed - remaining
    new_patients = int(round(allocated_doses / doses_per_treatment))

    # Mean cross-neutralization of the CCP delivered today
    mean_cn = effective_treatments / allocated_doses if allocated_doses > 0 else 0

    return (inventory, new_patients, max_new_patients,
            allocated_doses, mean_cn, doses_age)


def calculate_protection(delivered_cn,
                         infection_protection, symptom_protection, severity_protection):
    """
    Turn the cross-neutralization of the CCP delivered today into multipliers for the treated agents' Covasim risks.
    All three protections start from their own value and are scaled by the same cross-neutralization factor.
      infection_protection: reduction of P(infected | exposed)
      symptom_protection:   reduction of P(symptomatic | infected)  -> fewer detected cases
      severity_protection:  reduction of P(severe | infected)       -> hospitalization reduction
    Returns the multipliers (rel_sus, symp_prob, severe_prob).
    """
    if symptom_protection > severity_protection:
        raise ValueError("symptom_protection cannot exceed severity_protection")

    # Cross-neutralization of the delivered CCP (1 = perfect match with today's variant)
    cn_factor = delivered_cn
    inf_prot = infection_protection * cn_factor
    symp_prot = symptom_protection * cn_factor
    sev_prot = severity_protection * cn_factor

    # Covasim's severe_prob is conditional on being symptomatic:
    # P(severe | infected) = P(symptomatic) x P(severe | symptomatic).
    # Symptoms already fall by symp_prot, so severe_prob must fall by the rest,
    # otherwise the severity reduction would be applied twice.
    severe_mult = (1 - sev_prot) / (1 - symp_prot) if symp_prot < 1 else 0.0
    return 1 - inf_prot, 1 - symp_prot, severe_mult




def summarize_run(iv, df_ccp, df_base, pop_scale):
    """
    Summary outputs of one CCP run, as in model_hospitalization.py.
    df_ccp / df_base: daily outputs (real people) of the CCP run and of the baseline without CCP.
    Intervention counters are in agents, so they are multiplied by pop_scale -> real people.
    Doses are reported as treatment courses (doses / doses_per_treatment).
    """
    courses = lambda doses: doses * pop_scale / iv.doses_per_treatment   # agent doses -> real courses

    # Hospitalizations: baseline minus CCP run (can be slightly negative by chance when the effect is small)
    H_base, H_ccp = df_base["new_severe"].sum(), df_ccp["new_severe"].sum()
    H65_base, H65_ccp = df_base["new_severe_65plus"].sum(), df_ccp["new_severe_65plus"].sum()
    prevented = H_base - H_ccp
    prevented_65 = H65_base - H65_ccp

    # Target population (agent counts)
    target = len(iv.target_population)
    treated = iv.cumulative_protected[-1]
    enrolled = int(iv.enrolled.sum())
    remaining_waiting = iv.waiting_high_risk[-1]

    # Inventory (agent doses)
    produced = sum(sum(b["doses"] for b in iv.daily_batches[d]) for d in iv.daily_batches)
    allocated = sum(iv.daily_allocated_doses)
    positive_cn = [e for e in iv.delivered_cn if e > 0]
    donors = iv.get_donor_statistics()

    return {
        # Epidemiological outcomes (real people)
        "total_hospitalizations_baseline": H_base,
        "total_hospitalizations_ccp": H_ccp,
        "total_hospitalizations_prevented": prevented,
        "overall_hospitalization_reduction_pct": 100 * prevented / max(H_base, 1),
        "high_risk_hospitalizations_baseline": H65_base,
        "high_risk_hospitalizations_prevented": prevented_65,
        "high_risk_hospitalization_reduction_pct": 100 * prevented_65 / max(H65_base, 1),
        "hospitalizations_prevented_per_1000_treated": 1000 * prevented / max(treated * pop_scale, 1),

        # Target-population outcomes (real people)
        "high_risk_population": target * pop_scale,
        "cumulative_high_risk_treated": treated * pop_scale,
        "high_risk_population_reached": treated / max(target, 1),
        "total_enrollment": enrolled * pop_scale,
        "enrollment_coverage": treated / max(enrolled, 1),
        "peak_waiting_high_risk": max(iv.waiting_high_risk) * pop_scale,
        "remaining_waiting_high_risk": remaining_waiting * pop_scale,
        "unmet_population_pct": 100 * remaining_waiting / max(target, 1),

        # Supply (treatment courses, real)
        "courses_produced": courses(produced),
        "courses_allocated": courses(allocated),
        "courses_discarded": courses(sum(iv.discarded_doses)),
        "courses_remaining": courses(iv.remaining_inventory[-1]),
        "inventory_utilization": allocated / max(produced, 1),
        "supply_limited_days": sum(iv.supply_limited),
        "no_stock_days": iv.no_stock_days,

        # Product effectiveness
        "mean_delivered_cn": float(np.mean(positive_cn)) if positive_cn else 0.0,

        # Donations (real people)
        "participating_donors": donors["unique_participating_donors"] * pop_scale,
        "donations_collected": sum(iv.daily_donations) * pop_scale,
        "average_donations_per_participating_donor": donors["average_donations_per_participating_donor"],
        "treatments_per_donor": iv.treatments_per_donor,
    }


def print_summary(s):
    """Print the summary like model_hospitalization.py does."""
    print("\n=== HIGH-RISK CCP MODEL SUMMARY (Covasim, real people) ===")
    print(f"Hospitalizations without CCP: {s['total_hospitalizations_baseline']:,.0f}")
    print(f"Hospitalizations with CCP:    {s['total_hospitalizations_ccp']:,.0f}")
    print(f"Hospitalizations prevented:   {s['total_hospitalizations_prevented']:,.0f}")
    print(f"Reduction in all hospitalizations:       {s['overall_hospitalization_reduction_pct']:.2f}%")
    print(f"Reduction in 65+ hospitalizations:       {s['high_risk_hospitalization_reduction_pct']:.2f}%")
    print(f"Prevented per 1,000 treated:             {s['hospitalizations_prevented_per_1000_treated']:.1f}")

    print("\n--- Population Reach ---")
    print(f"High-risk population (65+): {s['high_risk_population']:,.0f}")
    print(f"Individuals treated:        {s['cumulative_high_risk_treated']:,.0f}")
    print(f"Population reached:         {s['high_risk_population_reached']:.2%}")
    print(f"Enrollment coverage:        {s['enrollment_coverage']:.2%}")
    print(f"Peak waiting list:          {s['peak_waiting_high_risk']:,.0f}")
    print(f"Remaining waiting list:     {s['remaining_waiting_high_risk']:,.0f}")
    print(f"Population still untreated: {s['unmet_population_pct']:.2f}%")

    print("\n--- Supply (treatment courses) ---")
    print(f"Courses produced:  {s['courses_produced']:,.0f}")
    print(f"Courses allocated: {s['courses_allocated']:,.0f}")
    print(f"Courses discarded: {s['courses_discarded']:,.0f}")
    print(f"Courses remaining: {s['courses_remaining']:,.0f}")
    print(f"Inventory utilization: {100 * s['inventory_utilization']:.2f}%")
    print(f"Supply-limited days: {s['supply_limited_days']} | no-stock days: {s['no_stock_days']}")

    print("\n--- Treatment Quality ---")
    print(f"Mean cross-neutralization of delivered CCP: {s['mean_delivered_cn']:.3f}")

    print("\n--- Donations ---")
    print(f"Participating donors: {s['participating_donors']:,.0f} | donations: {s['donations_collected']:,.0f}"
          f" | per donor: {s['average_donations_per_participating_donor']:.2f}")
    print("===================================")
