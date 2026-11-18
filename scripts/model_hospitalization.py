import pandas as pd
import numpy as np
import model_methods


def run_model_high_risk(
    H,
    I,
    variant_changes,
    target_groups = ["total_high_risk"],
    initial_ccp_activity=0.70,
    minimum_usable_activity = 0.05,
    max_storage_age = 730,
    A_max=1.0,
    capacity_per_day=100,
    treatment_duration=90,
    potential_donor_rate=0.2,
    over_titre_donor_rate=0.2,
    doses_per_patient_per_day=2,
    donation_volume=0.6,
    donations_per_donor=3,
    min_donation_interval=14, 
    dose_volume=0.0012,
    delay_inf_to_hosp=7,
    t_start=30,
    T_rollout=30,
    window_start=30,
    window_end=180,
    debug=False
):
    """
    Orchestrator: Simulate the collection, storage, allocation, and delivery of intranasal
    CCP prophylaxis and estimate the resulting reduction in hospitalizations.
    """

    # Calibrate a hospitalization risk for the selected target population.
    #
    # The model targets one or more predefined subgroups
    # (e.g. ≥65 years, adults aged 45–64 with comorbidities,
    # healthcare workers).
    # The hospitalization risk is then approximated as:
    #
    #     target-population hospitalizations
    #     ----------------------------------
    #         target population size
    #
    # This approximation should be replaced once surveillance data
    # become available for the target subgroups.

    total_hospitalizations = np.sum(H)
    high_risk_share_hospitalizations = 0.85  # placeholder for how many of the hospitalizations came from the high-risk population

    # Subgroup selection
    #
    # The model can target one or multiple predefined population
    # groups, specified through target_groups.
    #
    # Examples:
    #
    #     ["sixty_five_plus"]
    #
    #     ["sixty_five_plus", "comorbidities"]
    #
    #     ["total_high_risk"]
    #
    # Each subgroup contributes:
    #   - a population size
    #   - a placeholder share of hospitalizations
    #
    # The selected subgroup values are aggregated to determine the
    # size of the target population and the hospitalization burden
    # attributable to that population.
    #
    # TODO:
    # Replace placeholder hospitalization shares with surveillance-
    # based estimates once subgroup-specific hospitalization data
    # become available.


    target_population = sum(
        model_methods.SUBGROUPS[group]["population"]
        for group in target_groups
    )
    target_hospitalization_share = sum(
       model_methods.SUBGROUPS[group]["hospitalization_share"]
        for group in target_groups
    )
    hospitalization_risk_target_population = (
        total_hospitalizations
        * target_hospitalization_share
        / target_population
    )

    # Derive treatment and donor productivity metrics
    doses_per_donation = donation_volume/dose_volume
    doses_per_donor = donations_per_donor * doses_per_donation
    doses_per_treatment = doses_per_patient_per_day * treatment_duration
    treatments_per_donor = doses_per_donor/doses_per_treatment

    # Fraction of infected individuals that ultimately become eligible donors
    donor_rate = potential_donor_rate * over_titre_donor_rate

    n_days = len(H)

    # Generate the prophylaxis adoption trajectory - fraction of the high-risk population enrolled in the prophylaxis program
    adoption = model_methods.calculate_adoption(
        n_days,
        A_max,
        t_start,
        T_rollout,
        debug
        )  
    new_program_enrollees = np.diff(
        np.concatenate(([0], adoption))
    )

    # Simulate donor recruitment and CCP collection
    daily_batches, daily_potential_donations, donor_statistics = model_methods.calculate_daily_batches_agent(
        I,
        n_days,
        donor_rate,
        capacity_per_day,
        doses_per_donation,
        donations_per_donor,
        min_donation_interval,
        window_start,
        window_end,
        initial_ccp_activity,
        variant_changes
        )

    # Aggregate donated doses and completed donations by day
    daily_doses = np.zeros(n_days)
    daily_donations = np.zeros(n_days)
    for day in range(n_days):
        daily_doses[day] = sum(
            batch["doses"]
            for batch in daily_batches[day]
        )
        daily_donations[day] = sum(
            batch["donations"]
            for batch in daily_batches[day]
        )


    # Storage arrays for model outputs
    remaining_inventory = np.zeros_like(H, dtype=float)
    active_patients = np.zeros_like(H, dtype=float) # high risk and general
    treatment_starts_today_series = np.zeros_like(H, dtype=float)
    daily_enrollment_series = np.zeros_like(H, dtype=float)
    allocated_doses_series = np.zeros_like(H, dtype=float)
    discarded_doses = np.zeros_like(H, dtype=float)
    delivered_ccp_efficacy_series = np.zeros_like(H, dtype=float)
    remaining_inventory_efficacy = np.zeros_like(H, dtype=float)
    available_inventory_series = np.zeros_like(H)
    waiting_high_risk_series = np.zeros_like(H, dtype=float)

    H_prevented_raw = np.zeros_like(H, dtype=float)
    # Track inventory composition by donor variant and eligibility class
    variant_series = {
        "wuhan": np.zeros_like(H, dtype=float),
        "alpha": np.zeros_like(H, dtype=float),
        "delta": np.zeros_like(H, dtype=float),
        "omicron": np.zeros_like(H, dtype=float),
    }

    waiting_list_coverage = np.zeros_like(H, dtype=float)

    supply_limited = np.zeros_like(H, dtype=int)


    inventory = []
    delivered_ccp_batches = []
    no_stock_days = 0
    waiting_high_risk = 0
    for i in range(n_days): # Simulate collection, allocation, and inventory dynamics day by day
        
        # Add newly collected CCP units to inventory
        inventory = model_methods.update_inventory(
            inventory,
            daily_batches,
            i
        )

        variant_today = model_methods.get_variant(variant_changes, i) # the COVID variant that the people treated today have

        # Reclassify inventory based on projected activity against
        # the currently circulating variant and remove expired stock
        inventory, expired_today = model_methods.classify_inventory_high_risk(
            inventory,
            variant_today,
            minimum_usable_activity,
            max_storage_age
        )
        discarded_doses[i] = expired_today
        
        # Adoption determines the fraction of the selected target
        # population that enrolls in the prophylaxis programme.
        new_enrollment = (
            new_program_enrollees[i]
            * target_population
        )

        waiting_high_risk += new_enrollment

        available_inventory = (
                model_methods.summarize_inventory_high_risk(inventory)
            )

        if available_inventory == 0:
            no_stock_days += 1

        # Allocate CCP to enrolled individuals from the selected
        # target population using activity-prioritized FIFO matching.
        #
        # All eligible inventory can be used to initiate treatment.
        (   inventory,
            treatment_starts_today, # actual patients that started (can be less than capacity)
            max_treatment_starts_today, # capacity implied by inventory
            allocated_doses_today,
            delivered_ccp_efficacy,
            doses_age_high_risk
        ) = model_methods.match_fifo_allocate(
                inventory,
                waiting_high_risk,
                doses_per_treatment,
                available_inventory,
                variant_today,
            )

        waiting_high_risk -= treatment_starts_today

        waiting_high_risk = max(
            waiting_high_risk,
            0
        )
        waiting_high_risk_series[i] = waiting_high_risk
        # Store characteristics of CCP units delivered today
        delivered_ccp_batches.append(doses_age_high_risk)
        
        daily_enrollment_series[i] = new_enrollment
        treatment_starts_today_series[i] = treatment_starts_today
        delivered_ccp_efficacy_series[i] = delivered_ccp_efficacy
        available_inventory_series[i] = available_inventory

        # Remove fully depleted inventory batches
        inventory = model_methods.remove_empty_batches(inventory)

        # Count patients currently receiving prophylaxis.
        # Inventory is reserved upfront, but patients remain active for the entire treatment duration (what I call treatment course)
        active_patients[i] = (
            np.sum(
                treatment_starts_today_series[
                    max(0, i - treatment_duration + 1): i + 1
                ]
            )
        )

        # Record inventory composition for reporting and visualization
        variant_counts = model_methods.variant_accounting_high_risk(inventory)

        for name, value in variant_counts.items():
            variant_series[name][i] = value

        # Calculate total inventory and mean projected efficacy
        remaining_inventory[i], remaining_inventory_efficacy[i] = (
            model_methods.calculate_stock_metrics(
                inventory
            )
        )

        # Expected hospitalizations averted among individuals
        # initiating prophylaxis today.
        # Assumption:
        # Each treated individual faces a baseline probability of hospitalization
        # (hospitalization_risk_target_population). CCP reduces that probability
        # according to the projected activity of the administered plasma
        # against the circulating variant.
        #
        # hospitalization_risk_target_population:
        # baseline probability of hospitalization in the
        # target high-risk population over the modeled period.
        #
        # delivered_ccp_efficacy:
        # effectiveness of the CCP administered today against
        # the currently circulating variant.        
        #
        # Result:
        # Expected prevented hospitalizations today =
        # treated individuals × baseline hospitalization risk × CCP activity.
        H_prevented_raw[i] = (
            treatment_starts_today
            * hospitalization_risk_target_population
            * delivered_ccp_efficacy
        )

        # Fraction of waiting-list demand that could be initiated on
        # treatment today.
        waiting_list_coverage[i] = model_methods.calculate_supply_coverage(
            treatment_starts_today,
            max(waiting_high_risk, 1)
        )
        
        
        # Flag days when available inventory cannot satisfy demand
        if max_treatment_starts_today < waiting_high_risk: # more requests than availability
            supply_limited[i] = 1


        # Record doses reserved for treatment courses initiated today 
        allocated_doses_series[i] = (
                allocated_doses_today
            )

    cumulative_high_risk_treated = np.sum(
            treatment_starts_today_series
        )

    high_risk_population_reached = (
            cumulative_high_risk_treated
            / target_population
        )

    total_enrollment = np.sum(
            daily_enrollment_series
        )

    enrollment_coverage = (
            cumulative_high_risk_treated
            / total_enrollment
            if total_enrollment > 0
            else 0
        )

    remaining_waiting_high_risk = waiting_high_risk
    peak_waiting_high_risk = np.max(waiting_high_risk_series)

    # Estimate hospitalizations under the CCP prophylaxis strategy.
    #
    # Hospitalizations prevented are shifted forward to account
    # for the delay between treatment initiation and the hospitalization
    # event that would otherwise have occurred.
    #
    # Observed hospitalizations are then reduced by the estimated
    # number of hospitalizations prevented through prophylaxis.

    # Shift coverage forward (to account for the delay between infection and potential hospitalization)
    H_prevented_shifted = np.roll(
        H_prevented_raw,
        delay_inf_to_hosp
    )

    H_prevented_shifted[:delay_inf_to_hosp] = 0


    # APPLY MODEL (prophylaxis impact on hospitalization incidence) 
    # Assumption: The fraction of hospitalizations is reduced proportionally to the fraction of treated high‑risk people
    # the model no longer needs the separate efficacy term in the final equation because efficacy is already embedded in coverage
    # A person treated with 70%-effective plasma contributes more than one treated with 20%-effective plasma.
    H_ccp = np.maximum(
        H - H_prevented_shifted,
        0
    )

    # Prevented hospitalizations
    H_prevented = H - H_ccp
    total_hospitalizations_prevented = np.sum(H_prevented)
    H_reduction_pct = np.divide(
        100 * H_prevented,
        H,
        out=np.zeros_like(H, dtype=float),
        where=H > 0
    ) # On day i, what percentage of observed hospitalizations were prevented?
    overall_hospitalization_reduction_pct = (
        100
        * total_hospitalizations_prevented
        / max(np.sum(H), 1)
    ) # Across the entire simulation period, what percentage of hospitalizations were prevented?

    estimated_high_risk_hospitalizations = (
        total_hospitalizations
        * high_risk_share_hospitalizations
    )

    high_risk_hospitalization_reduction_pct = (
        100
        * total_hospitalizations_prevented
        / max(estimated_high_risk_hospitalizations, 1)
    )

    unmet_population_pct = (
        100
        * remaining_waiting_high_risk
        / target_population
    )

    inventory_utilization = (
            np.sum(allocated_doses_series)
            / max(np.sum(daily_doses), 1)
        )

    # Doses remaining at the end of the simulation
    remaining_doses = sum(
    batch["doses"]
    for batch in inventory
    )

    return {
        # Epidemiological outcomes
        "total_hospitalizations": total_hospitalizations, # Observed hospitalizations in the absence of CCP prophylaxis.
        "H_ccp": H_ccp, # Daily hospitalizations after accounting for CCP prophylaxis.
        "H_prevented": H_prevented, # Daily hospitalizations prevented by CCP prophylaxis.
        "H_reduction_pct": H_reduction_pct,  # Daily percentage reduction in hospitalizations relative to the observed epidemic.
        "overall_hospitalization_reduction_pct": overall_hospitalization_reduction_pct, # Percentage reduction in total hospitalizations over the entire simulation period.
        "total_hospitalizations_prevented": total_hospitalizations_prevented, # Total number of hospitalizations prevented during the simulation.

        # Target-population outcomes
        "cumulative_high_risk_treated": cumulative_high_risk_treated, # Total number of high-risk individuals who initiated prophylaxis.
        "high_risk_population_reached": high_risk_population_reached, # Fraction of the Belgian high-risk population that received prophylaxis.
        "enrollment_coverage": enrollment_coverage, # Proportion of all enrolled high-risk individuals who initiated prophylaxis during the simulation.
        "waiting_high_risk": waiting_high_risk_series, # Number of enrolled high-risk individuals waiting to start prophylaxis on each day.
        "remaining_waiting_high_risk": remaining_waiting_high_risk, # Number of enrolled individuals still waiting for treatment at the end of the simulation.
        "peak_waiting_high_risk": peak_waiting_high_risk, # Largest treatment backlog observed during the simulation.    
        "unmet_population_pct": unmet_population_pct, # Percentage of the high-risk population not reached by the end of the simulation.

        # Target-population hospitalization assumptions
        "hospitalization_risk_target_population": hospitalization_risk_target_population, # Approximate hospitalization risk assigned to an individual in the selected target population.
        "high_risk_share_hospitalizations": high_risk_share_hospitalizations, # Assumed proportion of observed hospitalizations attributable to the selected target population.
        "high_risk_hospitalization_reduction_pct": high_risk_hospitalization_reduction_pct, # Percentage of high-risk hospitalizations prevented by prophylaxis.
        "estimated_high_risk_hospitalizations": estimated_high_risk_hospitalizations, # Estimated hospitalizations occurring within the selected target population.

        # Donations
        "daily_potential_donations": daily_potential_donations, # Potential donations available each day before collection constraints.
        "daily_donations": daily_donations, # Actual donations collected each day.
        "participating_donors": donor_statistics["unique_participating_donors"], # Number of unique donors contributing CCP.
        "average_donations_per_participating_donor": donor_statistics["average_donations_per_participating_donor"], # Mean number of donations made by each participating donor.

        # Demand/adoption
        "high_risk_population": target_population, # Target population eligible for prophylaxis
        "adoption": adoption, # Cumulative program uptake trajectory among the high-risk population.
        "daily_enrollment": daily_enrollment_series, # New high-risk individuals entering the prophylaxis program each day.
        "total_enrollment": total_enrollment, # Total number of individuals seeking enrollment during the simulation. to say: The program enrolled X individuals, corresponding to Y% of the high-risk population. 

        # Treatment delivery
        "daily_treatment_starts": treatment_starts_today_series, # Number of individuals starting prophylaxis each day.
        "active_patients": active_patients, # Number of individuals receiving prophylaxis on a given day.
        "delivered_ccp_activity": [[item["deploy_activity"] for item in day] for day in delivered_ccp_batches], # Activity of CCP units delivered to treated individuals.
        "delivered_ccp_age": [[item["age"] for item in day] for day in delivered_ccp_batches], # Storage age of CCP units delivered to treated individuals.
        "delivered_ccp_patient_variant": [[item["patient_variant"] for item in day] for day in delivered_ccp_batches], # Circulating variant faced by treated individuals.
        "delivered_ccp_donor_variant": [[item["donor_variant"] for item in day] for day in delivered_ccp_batches], # Donor variant from which administered CCP was derived.
        "delivered_ccp_batches": delivered_ccp_batches, # Doses delivered

        # Coverage
        "waiting_list_coverage": waiting_list_coverage, # Fraction of the waiting list that could be initiated on treatment each day.

        # Inventory
        "remaining_inventory": remaining_inventory, # CCP inventory remaining at the end of each day after treatment allocation.
        "daily_production": daily_doses, # CCP doses added to inventory each day.
        "daily_allocated_doses": allocated_doses_series, # Doses committed to treatment courses initiated each day.
        "discarded_doses": discarded_doses, # Doses discarded because of expiry or ineligibility.
        "remaining_doses": remaining_doses,  # Residual inventory at the end of the simulation.
        "available_inventory": available_inventory_series,  # CCP inventory available for allocation before treatment starts each day.
        "no_stock_days": no_stock_days,  # Number of days with no eligible CCP inventory available.
        "inventory_utilization": inventory_utilization, # to say: Only n% of available CCP doses were ultimately utilized.
        **variant_series, # Inventory composition by donor variant over time.


        # Product effectiveness
        "delivered_ccp_efficacy": delivered_ccp_efficacy_series,  # Mean projected efficacy of CCP delivered each day.

        # Capacity diagnostics
        "supply_limited": supply_limited,  # Indicator of days when the waiting list exceeded available treatment capacity.

        # Derived constants
        "donations_per_donor": donations_per_donor,  # Maximum collections permitted per donor.
        "doses_per_treatment": doses_per_treatment,  # CCP doses required for one complete prophylaxis course.
        "treatments_per_donor": treatments_per_donor  # Number of complete treatment courses generated by one donor.
    }


if __name__ == "__main__":

    # Load and align hospitalization and case data
    #region
    df_hosp = pd.read_csv("data_processed/hospitalizations_clean.csv")
    df_cases = pd.read_csv("data_processed/cases_clean.csv")

    df_hosp["DATE"] = pd.to_datetime(df_hosp["DATE"])
    df_cases["DATE"] = pd.to_datetime(df_cases["DATE"])

    # Merge on DATE (inner join keeps only common dates)
    df = pd.merge(df_hosp, df_cases, on="DATE", how="inner")

    # Sort just in case
    df = df.sort_values("DATE")

    # Extract aligned time series
    dates = df["DATE"]
    H = df["NEW_IN"].values
    I = df["CASES"].values

    # Hospitalizations
    H_mean = np.mean(H)
    H_max = np.max(H)
    H_min = np.min(H)
    H_std = np.std(H)

    # Infections
    I_mean = np.mean(I)
    I_max = np.max(I)
    I_min = np.min(I)
    I_std = np.std(I)

    print(f"Hospitalizations/day")
    print(f"  Mean: {H_mean:.1f}")
    print(f"  Max : {H_max:.0f}")
    print(f"  Min : {H_min:.0f}")
    print(f"  Std : {H_std:.1f}")

    print(f"\nInfections/day")
    print(f"  Mean: {I_mean:.1f}")
    print(f"  Max : {I_max:.0f}")
    print(f"  Min : {I_min:.0f}")
    print(f"  Std : {I_std:.1f}")
    #endregion

    # Variant dominance transition dates
    variant_changes = []

    # date in which the variant became dominant (exceded 50% proportion) https://epidata.sciensano.be/epistat/dashboard/#covid_variants
    variant_dates = {
        "Alpha": "2021-02-20",
        "Delta": "2021-06-29", 
        "Omicron": "2021-12-31" 
    }

    for variant, date_str in variant_dates.items():

        day = (
            pd.Timestamp(date_str)
            - pd.Timestamp(dates.iloc[0])
        ).days

        variant_changes.append({
            "day": day,
            "name": variant
        })
    
    variant_changes = sorted(
        variant_changes,
        key=lambda x: x["day"]
    )

    # Run the model with default parameters
    results = run_model_high_risk(
        H=H,
        I=I,
        capacity_per_day=1000,
        potential_donor_rate=0.6,
        variant_changes=variant_changes,
        debug=False
    )

    print("\n=== HIGH-RISK CCP MODEL SUMMARY ===")

    print(
        f"Baseline hospitalization risk: "
        f"{results['hospitalization_risk_target_population']:.2%}"
    )

    print(
        f"Estimated high-risk hospitalizations: "
        f"{results['estimated_high_risk_hospitalizations']:,.0f}"
    )

    print(
        f"Hospitalizations prevented: "
        f"{results['total_hospitalizations_prevented']:,.0f}"
    )

    print(
        f"Reduction in all hospitalizations: "
        f"{results['overall_hospitalization_reduction_pct']:.2f}%"
    )

    print(
        f"Reduction in high-risk hospitalizations: "
        f"{results['high_risk_hospitalization_reduction_pct']:.2f}%"
    )

    print("\n--- Population Reach ---")

    print(
        f"High-risk population: "
        f"{results['high_risk_population']:,.0f}"
    )

    print(
        f"Individuals treated: "
        f"{results['cumulative_high_risk_treated']:,.0f}"
    )

    print(
        f"Population reached: "
        f"{results['high_risk_population_reached']:.2%}"
    )

    print(
        f"Remaining waiting list: "
        f"{results['remaining_waiting_high_risk']:,.0f}"
    )

    print(
        f"Population still untreated: "
        f"{results['unmet_population_pct']:.2f}%"
    )

    print("\n--- Supply ---")

    print(
        f"Doses produced: "
        f"{results['daily_production'].sum():,.0f}"
    )

    print(
        f"Doses allocated: "
        f"{results['daily_allocated_doses'].sum():,.0f}"
    )

    print(
        f"Inventory utilization: "
        f"{100 * results['inventory_utilization']:.2f}%"
    )

    print(
        f"Supply-limited days: "
        f"{results['supply_limited'].sum()}"
    )

    print("\n--- Treatment Quality ---")

    positive = (
        results["delivered_ccp_efficacy"][
            results["delivered_ccp_efficacy"] > 0
        ]
    )

    print(
        f"Mean delivered efficacy: "
        f"{np.mean(positive):.3f}"
    )

    hospitalizations_prevented_per_1000_treated = (
        1000
        * results["total_hospitalizations_prevented"]
        / max(results["cumulative_high_risk_treated"], 1)
    )

    print(
        f"Hospitalizations prevented per 1,000 treated individuals: "
        f"{hospitalizations_prevented_per_1000_treated:.1f}"
    )

    print("===================================")