# a COVID-19 pandemic in Belgium without other mitigation strategies and treatments
import covasim as cv
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from collections import defaultdict
import os
import copy

import covasim_model_methods

os.makedirs("outputs/covasim", exist_ok=True)

pop_size_debug = 100_000 # agents; each agent stands for pop_scale Belgians (~116)
POPFILE = f"outputs/covasim/belgium_{pop_size_debug}.ppl"   # note the .ppl extension


# Statbel population data
pop_bel_2020 = 11492641 
pop_bel_2023 = 11697557
average_pop_bel = np.mean([pop_bel_2020,pop_bel_2023])

pop_scale = average_pop_bel / pop_size_debug
agents = lambda k: int(np.ceil(k * pop_scale))   # k agents → real-world imports

# beta value scenarios
default_beta = 0.016 # from covasim 
low_beta     = 0.8 * default_beta
baseline     = default_beta
high_beta    = 1.2 * default_beta


# n_imports is the first n infected people with this variant, like travelers or external introductions
alpha = cv.variant(
    'alpha',
    days='2020-12-15', # This is before dominance. # TODO: actually have an estimation for the introduction date from sciensano
    n_imports=agents(3)
)

delta = cv.variant(
    'delta',
    days='2021-04-05',
    n_imports=agents(3)
)

omicron = cv.variant(
    label='omicron_like',
    variant=dict(
        rel_beta=3.0,
        rel_severe_prob=0.5,
    ),
    days='2021-11-21',
    n_imports=agents(3),
)
custom_immunity = np.array([
    [1.00, 0.66, 0.79, 0.22],
    [0.66, 1.00, 0.67, 0.14],
    [0.79, 0.67, 1.00, 0.30],
    [0.22, 0.14, 0.30, 1.00],
])


class CCPIntervention(cv.Intervention):
    def __init__(self, 
                severity_protection=0.70,
                minimum_cross_neutralization=0.0,    # discard plasma whose cn vs today's variant is lower (0 = no threshold)
                infection_protection=1.0,
                symptom_protection=0.0,        # no data -> scenarios; must be <= severity_protection
                max_storage_age = 730,
                A_max=1.0,
                capacity_per_day=100,  # max donations collected per day, in REAL people (converted to agents in apply())
                treatment_duration=90,
                potential_donor_rate=0.2,
                over_titre_donor_rate=0.2,
                doses_per_patient_per_day=2,
                donation_volume=0.6,
                donations_per_donor=3,
                min_donation_interval=14, 
                dose_volume=0.0012,
                t_start=30,
                T_rollout=30,
                window_start=30, # first donation no earlier than this many days after infection
                window_end=180, # donation window length (days after recovery)
                priority_never_treated=False,  # True: waiting agents never treated before start first (test 2026-12-08)

                debug = True
                
                ): 
        # Running before the simulation starts
        super().__init__()

        if symptom_protection > severity_protection:
            raise ValueError("symptom_protection cannot exceed severity_protection")
        self.severity_protection = severity_protection
        self.infection_protection = infection_protection
        self.symptom_protection = symptom_protection

        self.minimum_cross_neutralization = minimum_cross_neutralization

        self.max_storage_age = max_storage_age
        self.A_max = A_max
        self.capacity_per_day = capacity_per_day
        self.treatment_duration = treatment_duration
        self.potential_donor_rate = potential_donor_rate
        self.over_titre_donor_rate = over_titre_donor_rate
        self.doses_per_patient_per_day = doses_per_patient_per_day
        self.donation_volume = donation_volume
        self.donations_per_donor = donations_per_donor
        self.min_donation_interval = min_donation_interval
        self.dose_volume = dose_volume
        self.t_start = t_start
        self.priority_never_treated = priority_never_treated
        self.T_rollout = T_rollout
        self.window_start = window_start
        self.window_end = window_end

        self.debug = debug

        # needs the sim -> filled in initialize()
        self.variant_dominance_dates = None
        self.variant_start_dominance_days = None
        self.capacity_agents = None
        self.donor_window_end = None # per agent: last day of their donation window (-1 = never a donor)

        # does not need the sim (can be computed here)
        self.treatments_per_donor = covasim_model_methods.calculate_treatments_per_donor(
            donation_volume, dose_volume, donations_per_donor,
            doses_per_patient_per_day, treatment_duration)
        self.doses_per_donation = donation_volume / dose_volume   # doses obtained from one donation

        # --- records kept during the run ---
        self.donors = []                         # every Donor record created
        self.donors_by_day = defaultdict(list)   # day -> donors scheduled to donate that day
        self.potential_donations = []            # per day: donations that fell due that day (each counted once)
        self.queued_donors = []                  # per day: donors in the queue (new + carried over)
        self.bumped_donations = []               # per day: over capacity, moved to tomorrow
        self.dropped_donations = []              # per day: lost because tomorrow / next slot is past the window
        self.daily_donations = []                # per day: donations actually collected
        self.daily_recoveries = []               # per day: recoveries seen by this intervention

        self.available_treatments = 0
        self.daily_treated = []
        self.cumulative_protected = []
        self.eligible_history = []
        self.available_inventory = []
        self.daily_batches = {}   # day -> list of batch dicts 

        # --- inventory ---
        self.inventory = []                       # batches currently in storage (list of dicts)
        self.discarded_doses = []                 # per day: doses discarded (too old or too weak)
        self.remaining_inventory = []             # per day: doses in storage at end of day
        self.remaining_inventory_cn = []    # per day: dose-weighted mean cross-neutralization of the stock vs today's variant
        self.variant_series = {name: [] for name in covasim_model_methods.CROSS_NEUTRALIZATION}  # per day: doses by donor variant
        self.no_stock_days = 0                    # days with no usable stock

        # --- enrolment, waiting list, allocation (ported from the previous model) ---
        self.doses_per_treatment = doses_per_patient_per_day * treatment_duration  # doses in one course
        self.adoption = None                # fraction of target population enrolled over time
        self.new_program_enrollees = None   # daily change in adoption
        self.target_population = None       # agent ids of the 65+ target population
        self.enrolled = None                # per agent: enrolled in the programme?
        self.treatment_end = None           # per agent: day the dose course ends = day protection ends (-1 = never treated)
        self.ccp_mult = None                # per agent: CCP multipliers on rel_sus, symp_prob, severe_prob (1 = none)

        self.daily_enrollment = []          # per day: agents who enrolled
        self.waiting_high_risk = []         # per day: enrolled, not on a course, alive agents
        self.daily_allocated_doses = []     # per day: doses committed to new treatment courses
        self.delivered_cn = []              # per day: mean cross-neutralization of the CCP delivered (1 = matched)
        self.delivered_ccp_batches = []     # per day: list of delivered dose records
        self.waiting_list_coverage = []     # per day: fraction of startable demand met
        self.supply_limited = []            # per day: 1 if stock could not cover the demand
        self.active_patients = []           # per day: agents currently under a treatment course

        # diagnostics
        self.infections_protected = []    # per day: new infections in agents under protection
        self.infections_unprotected = []  # per day: new infections in agents without protection


    def initialize(self, sim):
        # Running when the simulation is prepared
        super().initialize()

        # Day (as a sim day number) at which each variant becomes dominant
        self.variant_dominance_dates = {
            "alpha": sim.day("2021-02-20"),
            "delta": sim.day("2021-06-29"),
            "omicron_like": sim.day("2021-12-31"),
        }
        self.variant_start_dominance_days = {
            variant.label: {
                "introduction_day": variant.days[0],
                "dominance_day": self.variant_dominance_dates[variant.label]
            }
            for variant in sim.pars["variants"]
        }

        sim.people.ccp_treated = np.zeros(sim.n, dtype=bool)
        covasim_model_methods.restore_cross_neutralization()   # the population file may have replaced the table

        # The CCP code's OWN random number generator, seeded from the sim's seed.
        # Covasim's random stream is then untouched, so a run with and without CCP (same seed)
        # play out the same epidemic until the first treatment.
        self.rng = np.random.default_rng(sim["rand_seed"])

        # One number per agent: -1 means "has never been a donor"
        self.donor_window_end = np.full(sim.n, -1)

        self.target_population = covasim_model_methods.identify_target_population(sim)
        self.enrolled = np.zeros(sim.n, dtype=bool)
        self.treatment_end = np.full(sim.n, -1)
        self.ccp_mult = np.ones((3, sim.n))

        # sim.npts = n_days + 1, because Covasim also runs the last day
        self.adoption = covasim_model_methods.calculate_adoption(
            sim.npts, self.A_max, self.t_start, self.T_rollout)
        self.new_program_enrollees = np.diff(np.concatenate(([0], self.adoption)))



    def generate_donors(self, sim):
        """Turn today's recoveries into donors and schedule their donations."""
        # Fraction of infected individuals that ultimately become eligible donors
        donor_rate = self.potential_donor_rate * self.over_titre_donor_rate    
        recovered_today = cv.true(sim.people.date_recovered == sim.t) # Agents who recovered today
        self.daily_recoveries.append(len(recovered_today))

        # Only agents whose previous donor window already ended can become donors again 
        eligible = recovered_today[self.donor_window_end[recovered_today] < sim.t]
        # Only agents who had symptoms are identified as cases, so only they can be recruited
        eligible = eligible[~np.isnan(sim.people.date_symptomatic[eligible])]
        # Only adults of donor age can donate (Belgian rule for new donors: 18-65 years)
        eligible = eligible[(sim.people.age[eligible] >= 18) & (sim.people.age[eligible] < 66)]
        new_donor_ids = eligible[self.rng.random(len(eligible)) < donor_rate]   # each eligible agent kept with probability donor_rate
        if len(new_donor_ids) == 0:
            return
        # Open their donation window
        self.donor_window_end[new_donor_ids] = sim.t + self.window_end
        window_end_day = sim.t + self.window_end

        for donor_id in new_donor_ids:
            infection_day = int(sim.people.date_exposed[donor_id])
            # First donation: recovery day, but no earlier than window_start days after infection
            first_donation_day = max(sim.t, infection_day + self.window_start)
            # Schedule from the first donation up to the end of the window (window_end days after recovery)
            donation_days = covasim_model_methods.build_donation_schedule(
                first_donation_day, self.donations_per_donor, self.min_donation_interval,
                window_end_day - first_donation_day, self.variant_start_dominance_days,
                sim.pars["n_days"]).tolist()
            if not donation_days:
                continue
            donor = covasim_model_methods.Donor(
                donor_id=int(donor_id),
                infection_day=infection_day,
                # Label = variant DOMINANT on the infection day: a blood service does not know the donor's own
                # variant (Covasim does, via people.recovered_variant, but a real programme could not use it)
                donor_variant=covasim_model_methods.get_variant(
                    self.variant_start_dominance_days, infection_day),
                donation_days=donation_days,
                window_end_day=sim.t + self.window_end,
            )
            self.donors.append(donor)
            # Queue ONLY the first donation; the next one is booked once this one is collected.
            # A donor therefore has at most one entry in donors_by_day at any time.
            donor.due_day = donation_days[0]
            self._queue(donor, donation_days[0], sim)

    def _queue(self, donor, day, sim):
        """Put the donor in the queue for `day`, or drop them if `day` is past their window / the run.
        Returns True if queued."""
        if day > donor.window_end_day or day > sim.pars["n_days"]:
            return False
        self.donors_by_day[day].append(donor)
        return True

    def get_donor_statistics(self):
        """Summary of donor participation."""
        unique_ids = {d.donor_id for d in self.donors}
        participating_ids = {d.donor_id for d in self.donors if d.participated}
        total_donation_events = sum(d.donations_completed for d in self.donors)
        return {
            "unique_donors_created": len(unique_ids),             # unique agents (not records)
            "unique_participating_donors": len(participating_ids),
            "total_donation_events": total_donation_events,
            "average_donations_per_participating_donor":
                total_donation_events / len(participating_ids) if participating_ids else 0,
        }
    
    def apply(self, sim):
        # Running every day
        t = sim.t
        # 0. DIAGNOSTIC: yesterday's new infections, split by protected (under a treatment course yesterday) or not
        if t > 0:
            new_inf = cv.true(sim.people.date_exposed == t - 1)
            n_prot = int((self.treatment_end[new_inf] >= t).sum())   # course ran on day t-1
            self.infections_protected.append(n_prot)
            self.infections_unprotected.append(len(new_inf) - n_prot)

        # 0b. END OF PROTECTION: protection lasts only during the 90-day course (Elise, 2026-12-04).
        #     Undo the multipliers of agents whose course ends today. Agents infected during the course keep the
        #     symptom/severity outcome Covasim drew at infection.
        ending = cv.true(self.treatment_end == t)
        if len(ending):
            sim.people.rel_sus[ending]     /= self.ccp_mult[0, ending]
            sim.people.symp_prob[ending]   /= self.ccp_mult[1, ending]
            sim.people.severe_prob[ending] /= self.ccp_mult[2, ending]
            self.ccp_mult[:, ending] = 1.0

        # 1. New recoveries -> new donors (populates self.donors_by_day)
        self.generate_donors(sim)
        # 2. Donors scheduled for today (new and from earlier days)
        queue_today = self.donors_by_day.pop(t, []) # new + carried over from earlier days
        # Safety net: one entry per donor per day, and nobody past their window
        seen = set()
        scheduled = []
        for donor in queue_today:
            if donor.donor_id in seen or t > donor.window_end_day:
                continue
            seen.add(donor.donor_id) # to remove duplicates of the same record
            scheduled.append(donor)
        # Potential donations = donations that fell due TODAY. A carried-over donor was already
        # counted on the day it first fell due, so it is not counted again (no double counting).
        self.potential_donations.append(sum(d.due_day == t for d in scheduled))
        self.queued_donors.append(len(scheduled))   # everyone in today's queue, carried-over included

        # 3. Capacity: only this many donations can be collected today.
        #    Real capacity (people/day) converted to agents, rounded down (a day never exceeds the real capacity)
        cap = int(self.capacity_per_day / sim.rescale_vec[t])
        bumped = []
        if len(scheduled) > cap:
            # Most recently infected first (stable sort: ties keep queue order); the rest try again tomorrow
            scheduled = sorted(scheduled, key=lambda d: d.infection_day, reverse=True)
            bumped = scheduled[cap:] # the ones to try again tomorrow
            scheduled = scheduled[:cap]

        n_dropped = 0
        for donor in bumped:
            # Tomorrow only if still inside their window, otherwise this donation is lost
            if not self._queue(donor, t + 1, sim):
                n_dropped += 1
        self.bumped_donations.append(len(bumped) - n_dropped)
        self.dropped_donations.append(n_dropped)

        # Book each collected donor's NEXT donation: the planned day, but never closer than
        # min_donation_interval to today (a bumped donation pushes the rest back)
        for donor in scheduled:
            donor.next_planned += 1
            if donor.next_planned < len(donor.donation_days):
                next_day = max(donor.donation_days[donor.next_planned], t + self.min_donation_interval)
                donor.due_day = next_day
                if not self._queue(donor, next_day, sim):
                    self.dropped_donations[-1] += 1  # pushed past the window

        # 4. Record donations and group them into batches
        #    A batch = all donations collected today from the same infection day AND same donor variant
        batches_today = {}
        for donor in scheduled:
            donor.participated = True
            donor.donations_completed += 1
            donor.completed_days.append(t)

            key = (donor.infection_day, donor.donor_variant)
            if key not in batches_today:
                batches_today[key] = {
                    "donations": 0,
                    "doses": 0,
                    "donor_variant": donor.donor_variant,
                    "infection_day": donor.infection_day,
                    "donation_day": t,
                    "days_post_infection": t - donor.infection_day,
                }
            batches_today[key]["donations"] += 1
            batches_today[key]["doses"] += self.doses_per_donation

        self.daily_batches[t] = list(batches_today.values())
        self.daily_donations.append(len(scheduled))

        # 5. INVENTORY
        # 5a. Age stored batches and add today's batches
        self.inventory = covasim_model_methods.update_inventory(self.inventory, self.daily_batches, t)

        # 5b. Variant faced by people treated today (= dominant variant today)
        variant_today = covasim_model_methods.get_variant(self.variant_start_dominance_days, t)

        # 5c. Reclassify against variant_today and discard expired / too-weak stock
        self.inventory, expired_today = covasim_model_methods.classify_inventory(
            self.inventory, variant_today, self.minimum_cross_neutralization, self.max_storage_age)
        self.discarded_doses.append(expired_today)

        # 5d. Doses available for treatment today
        available_inventory = covasim_model_methods.summarize_inventory(self.inventory)
        self.available_inventory.append(available_inventory)
        if available_inventory == 0:
            self.no_stock_days += 1

        # 6. ENROLMENT: the adoption ramp decides how many target agents join today
        n_new = covasim_model_methods.stochastic_round(
            self.new_program_enrollees[t] * len(self.target_population), self.rng) # new_program_enrolles is a fraction of the adoption
        candidates = self.target_population[
            ~self.enrolled[self.target_population] & ~sim.people.dead[self.target_population]]
        n_new = min(n_new, len(candidates))
        if n_new > 0:
            self.enrolled[self.rng.choice(candidates, n_new, replace=False)] = True
        self.daily_enrollment.append(n_new)

        # 7. WAITING LIST: enrolled, not on a course right now, alive (includes agents who are infected right now)
        waiting = self.enrolled & (self.treatment_end <= t) & ~sim.people.dead
        self.waiting_high_risk.append(int(waiting.sum()))

        # Who can START today: enrolled AND eligible (65+, susceptible) AND not on a course (re-treatment allowed)
        eligible = covasim_model_methods.identify_eligible(sim)
        waiting_today = eligible[self.enrolled[eligible] & (self.treatment_end[eligible] <= t)]

        # 8. ALLOCATION: stock decides how many of them can start (best-matched CCP first)
        (self.inventory,
        treatment_starts_today,
        max_treatment_starts_today,
        allocated_doses_today,
        delivered_cn,
        doses_age_high_risk) = covasim_model_methods.match_fifo_allocate(
            self.inventory, len(waiting_today), self.doses_per_treatment,
            available_inventory, variant_today)

        # 9. START TREATMENT for randomly chosen waiting agents
        if treatment_starts_today > 0:
            if self.priority_never_treated:
                # never-treated agents first (at random among them); remaining courses at random among the others
                never = waiting_today[~sim.people.ccp_treated[waiting_today]]
                before = waiting_today[sim.people.ccp_treated[waiting_today]]
                n_never = min(treatment_starts_today, len(never))
                treated_today = np.concatenate([
                    self.rng.choice(never, n_never, replace=False),
                    self.rng.choice(before, treatment_starts_today - n_never, replace=False)])
            else:
                treated_today = self.rng.choice(waiting_today, treatment_starts_today, replace=False)
            sim.people.ccp_treated[treated_today] = True                      # ever treated (count of people reached)
            self.treatment_end[treated_today] = t + self.treatment_duration   # end of the course = end of protection

            inf_mult, symp_mult, severe_mult = covasim_model_methods.calculate_protection(
                delivered_cn,
                self.infection_protection, self.symptom_protection, self.severity_protection)

            # A new course starts only after the previous one ended and its multipliers were undone (step 0b),
            # so these multiplications cannot compound.
            # Stored so that they can be undone when the course ends (step 0b).
            self.ccp_mult[:, treated_today] = np.array([inf_mult, symp_mult, severe_mult], dtype=float).reshape(3, -1)
            sim.people.rel_sus[treated_today]     *= inf_mult      # less likely to be infected
            sim.people.symp_prob[treated_today]   *= symp_mult     # less likely to show symptoms (and be detected)
            sim.people.severe_prob[treated_today] *= severe_mult   # less likely to become severe once symptomatic

        # 10. Reporting series
        self.daily_treated.append(treatment_starts_today)
        self.cumulative_protected.append(int(sim.people.ccp_treated.sum()))
        self.active_patients.append(int((self.treatment_end > t).sum()))
        self.daily_allocated_doses.append(allocated_doses_today)
        self.delivered_cn.append(delivered_cn)
        self.delivered_ccp_batches.append(doses_age_high_risk)
        self.waiting_list_coverage.append(
            covasim_model_methods.calculate_supply_coverage(treatment_starts_today, len(waiting_today)))
        self.supply_limited.append(int(max_treatment_starts_today < len(waiting_today)))

        # 5e. Reporting series (end of day)
        self.inventory = covasim_model_methods.remove_empty_batches(self.inventory)
        stock, mean_cn = covasim_model_methods.calculate_stock_metrics(self.inventory)
        self.remaining_inventory.append(stock)
        self.remaining_inventory_cn.append(mean_cn)
        for name, doses in covasim_model_methods.variant_accounting(self.inventory).items():
            self.variant_series[name].append(doses)        



class SevereByAge(cv.Analyzer):
    """Counts new severe cases (= hospitalizations) among 65+ agents each day.
    Covasim only gives new_severe for all ages, but the high-risk reduction needs the 65+ part."""
    def initialize(self, sim):
        super().initialize()
        self.new_severe_65plus = []   # per day, in agents

    def apply(self, sim):
        became_severe = (sim.people.date_severe == sim.t) & (sim.people.age >= 65)
        self.new_severe_65plus.append(int(became_severe.sum()))


def daily_outputs(sim):
    """Daily epidemic series of a finished sim, in real people."""
    severe_65 = sim.get_analyzer(SevereByAge).new_severe_65plus
    return pd.DataFrame({
        "date": sim.datevec,
        "new_infections": sim.results["new_infections"].values,
        "new_severe": sim.results["new_severe"].values, # these are actually hospitalizations in Covasim API
        "new_severe_65plus": np.array(severe_65) * sim["pop_scale"],
        "new_deaths": sim.results["new_deaths"].values,
        "new_recoveries": sim.results["new_recoveries"].values, # where donors should come from
    })


SEED = 1
# Baseline = same population and seed, no CCP. Saved once and reused.
# DELETE THIS FILE whenever an epidemic parameter changes (beta, variants, immunity, pop_infected, dates...)
BASELINE_FILE = f"outputs/covasim/baseline_no_ccp_{pop_size_debug}_seed{SEED}.csv"


pars = dict(
    pop_type = 'hybrid', # synthpops is the best pop_type but slower. hybrid is still good
    location = 'belgium', # Use population characteristics for Japan
    pop_size = pop_size_debug, # average_pop_bel is too much for memory. scale afterwards, 
    pop_scale=pop_scale,
    pop_infected=max(10, int(pop_size_debug * 1e-3)), # initial number of people infected
    # Study period is between March 6, 2020 and June 27, 2023. 
    start_day = '2020-03-06', 
    end_day = '2023-06-27',
    variants=[alpha, delta, omicron],
    #beta is the transmission parameter - higher beta, more infectons and larger waves. now set to the standard
    #standard beta:0.016
    immunity = custom_immunity,
    rescale = False, # fixed scale: every agent = pop_scale people for the whole run, so stored doses keep their meaning
    interventions=CCPIntervention(debug=False), # parameters as in model_hospitalization.py / app.py defaults
    analyzers=SevereByAge(),
)

# Everything below runs only when this file is run directly
# (not when covasim_scenarios.py imports CCPIntervention, pars, ... from it)
if __name__ == "__main__":
    # Step 1: build the population once, without infections, and save the People object
    if not os.path.exists(POPFILE):
        gen_pars = copy.deepcopy(pars)
        gen_pars.pop("interventions", None)
        gen_pars.pop("analyzers", None)   # otherwise the file stores copies of our own code/tables that come back on load
        gen_sim = cv.Sim(gen_pars, rand_seed=SEED)
        gen_sim.initialize(init_infections=False)
        cv.save(POPFILE, gen_sim.people)

    # Step 2: baseline without CCP, only if not saved yet
    if not os.path.exists(BASELINE_FILE):
        base_pars = copy.deepcopy(pars)
        base_pars.pop("interventions", None)
        base_sim = cv.Sim(base_pars, rand_seed=SEED, popfile=POPFILE)
        base_sim.run()
        daily_outputs(base_sim).to_csv(BASELINE_FILE, index=False)
    df_base = pd.read_csv(BASELINE_FILE)

    # Step 3: the CCP sim (runs every time), loads the population through popfile
    sim = cv.Sim(pars, rand_seed=SEED, popfile=POPFILE)
    sim.run()

    iv = sim.get_intervention(CCPIntervention)
    print("recoveries:", sum(iv.daily_recoveries),
          "| donors:", len(iv.donors),
          "| potential donations:", sum(iv.potential_donations),
          "| actual donations:", sum(iv.daily_donations),
          "| bumped (donor-days):", sum(iv.bumped_donations),
          "| dropped at window end:", sum(iv.dropped_donations))

    produced = sum(sum(b["doses"] for b in iv.daily_batches[d]) for d in iv.daily_batches)
    allocated = sum(iv.daily_allocated_doses)
    print("produced:", produced,
          "| discarded:", sum(iv.discarded_doses),
          "| allocated:", allocated,
          "| remaining:", iv.remaining_inventory[-1])
    print("conserved:", np.isclose(produced, sum(iv.discarded_doses) + allocated + iv.remaining_inventory[-1]),
          "| allocated = starts x course:", np.isclose(allocated, sum(iv.daily_treated) * iv.doses_per_treatment))
    print("treated:", iv.cumulative_protected[-1], "| enrolled:", int(iv.enrolled.sum()),
          "| target:", len(iv.target_population), "| supply-limited days:", sum(iv.supply_limited))


    df = daily_outputs(sim)

    summary = covasim_model_methods.summarize_run(iv, df, df_base, sim["pop_scale"])
    covasim_model_methods.print_summary(summary)

    df.to_csv(
        "outputs/covasim/test_intervention_daily_outputs.csv",
        index=False
    )


    # Combined figure
    fig, ax = plt.subplots(
        4,
        1,
        figsize=(12, 10),
        sharex=True
    )

    # Infections
    ax[0].plot(
        df["date"],
        df["new_infections"],
        color="tab:blue",
        linewidth=1
    )

    ax[0].set_title(
        "Daily infections"
    )

    ax[0].set_ylabel(
        "People/day"
    )

    # Severe cases
    ax[1].plot(
        df["date"],
        df["new_severe"],
        color="tab:red",
        linewidth=1
    )

    ax[1].set_title(
        "Daily severe cases"
    )

    ax[1].set_ylabel(
        "People/day"
    )

    # Deaths
    ax[2].plot(
        df["date"],
        df["new_deaths"],
        color="black",
        linewidth=1
    )

    ax[2].set_title(
        "Daily deaths"
    )

    ax[2].set_ylabel(
        "People/day"
    )

    # Recoveries (future donor source)
    ax[3].plot(
        df["date"],
        df["new_recoveries"],
        color="tab:green",
        linewidth=1
    )

    ax[3].set_title(
        "Daily recoveries"
    )

    ax[3].set_ylabel(
        "People/day"
    )

    for axis in ax:
        axis.grid(alpha=0.3)

    plt.tight_layout()

    fig.savefig(
        "outputs/covasim/test_intervention_simplified.png",
        dpi=300,
        bbox_inches="tight"
    )


