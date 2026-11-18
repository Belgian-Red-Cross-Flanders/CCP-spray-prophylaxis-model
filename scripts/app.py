import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
from io import BytesIO

from model_hospitalization import run_model_high_risk
from model_methods import SUBGROUPS


# HOW TO RUN: & "C:\Users\MCASTRO\AppData\Local\Python\pythoncore-3.14-64\python.exe" -m streamlit run scripts/app.py   

## FUNCTIONS
#region
def load_scaled_covid(
    hosp_path = "data_processed/hospitalizations_clean.csv",
    cases_path = "data_processed/cases_clean.csv",
    infection_multiplier = 1.0,
    hospitalization_multiplier = 1.0,
):
    """
    Load COVID-19 cases and hospitalizations and apply scaling factors to
    infection incidence and hospitalization severity.

    Returns scaled infections (I), scaled hospitalizations (H), and dates.
    """
    df_hosp = pd.read_csv(hosp_path)
    df_cases = pd.read_csv(cases_path)

    # Convert the csv DATE column to pandas datetime
    df_hosp["DATE"] = pd.to_datetime(df_hosp["DATE"])
    df_cases["DATE"] = pd.to_datetime(df_cases["DATE"])

    # Merge on DATE (inner join keeps only common dates, so the hospitalization dates)
    df = pd.merge(df_hosp, df_cases, on="DATE", how="inner")

    # Sort by date just in case
    df = df.sort_values("DATE")

    # Extract aligned series
    dates = df["DATE"]
    H_ori = df["NEW_IN"].values
    I_ori = df["CASES"].values

    # Multiply the infections by a constant to make the pandemic more "infectious"
    I = infection_multiplier * I_ori

    # Recalculate the hospitalization rate with the new infections
    hospitalization_rate = H_ori / I_ori

    # Recalculate the hospitalizations with the infections and the hospitalizations multiplier (makes the pandemic more "severe")
    H = (
        I
        * hospitalization_multiplier
        * hospitalization_rate
    )

    return I, H, dates

def load_covasim_pandemic(
    covasim_file
):
    """
    Load a Covasim-generated pandemic time series.

    Returns infections (I), hospitalizations (H), and dates.
    """

    df = pd.read_csv(
        covasim_file,
        parse_dates=["date"],
    )

    I = (
        df["infections"].to_numpy()
    )

    H = (
        df["hospitalizations"].to_numpy()
    )

    dates = pd.to_datetime(df["date"])

    return I, H, dates

def add_variant_lines(ax, start_date, variant_changes):
    """
    Draw vertical lines marking variant transitions.
    """

    # Wuhan dominance starts at simulation start
    ax.axvline(
        start_date,
        color="black",
        linestyle=":",
        linewidth=0.7,
        alpha=0.5
    )

    ymax = ax.get_ylim()[1]

    ax.text(
        start_date,
        ymax * 0.95,
        "Wuhan",
        rotation=90,
        va="top",
        fontsize=5,
        alpha=0.5
    )

    for event in variant_changes:

        transition_date = (
            start_date
            + pd.Timedelta(days=event["day"])
        )

        ax.axvline(
            transition_date,
            color="black",
            linestyle=":",
            linewidth=0.7,
            alpha=0.5
        )

        ax.text(
            transition_date,
            ymax * 0.95,
            event["name"],
            rotation=90,
            va="top",
            fontsize=5,
            alpha=0.5
        )

def smart_format(x, pos):
    """
    Format numbers for display with an appropriate number of decimals.
    """
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    elif (abs(x) >= 1) or (abs(x) == 0):
        return f"{x:.0f}"
    else:
        return f"{x:.2f}"

def format_axes(ax, months=True):
    """
    Apply consistent formatting to matplotlib axes.
    """
    # Standardize subplot margins across figures
    ax.figure.subplots_adjust(
        left=0.20,
        right=0.97,
        bottom=0.22,
        top=0.92
    )

    if months:
        # Show date ticks every 6 months
        ax.xaxis.set_major_locator(
            mdates.MonthLocator(interval=6)
        )
        ax.xaxis.set_major_formatter(
            mdates.DateFormatter('%Y-%m')
        )

    # Tick labels
    ax.tick_params(
        axis="both",
        labelsize=6
    )

    # Rotate date labels to avoid overlap
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_horizontalalignment("right")

    # Axis labels
    ax.xaxis.label.set_size(7)
    ax.yaxis.label.set_size(7)

    ax.yaxis.set_major_formatter(
        FuncFormatter(smart_format)
    )

    # Title
    ax.title.set_size(8)

    # Remove default x-axis padding
    ax.margins(x=0)

#endregion
# ------------------------------------------------------
# Application title and top-level navigation tabs
st.title(
    "High-Risk Population CCP Prophylaxis Model"
) 
tab_pandemic, tab_model, tab_sensitivity = st.tabs(
    [
        "Pandemic",
        "Model",
        "Sensitivity"
    ]
)

with tab_pandemic:
    st.header("Pandemic scenario")     # Pandemic scenario selection and parameterization

    pandemic_source = st.radio(
        "Pandemic source",
        [
            "COVID-19 (possible scaling)",
            "Covasim pandemic"
        ],
        horizontal=True,
        )

    if pandemic_source == "COVID-19 (possible scaling)":
        st.markdown("###### (relative to observed COVID-19 pandemic in Belgium)")

        # Scale infection incidence and severity relative to observed COVID-19
        infection_multiplier = st.slider(
            "Infection multiplier",
            min_value=1.0,
            max_value=10.0,
            value=1.0,
            step=0.5
        )
        hospitalization_multiplier = st.slider(
            "Hospitalization multiplier (severity - hospitalization risk of respiratory pandemic).",
            min_value=1.0,
            max_value=10.0,
            value=1.0,
            step=0.5
        )

        I, H, dates = load_scaled_covid(
            "data_processed/hospitalizations_clean.csv",
            "data_processed/cases_clean.csv",
            infection_multiplier,
            hospitalization_multiplier,
        )

        # Estimated lag between infections and hospital admissions
        delay_inf_to_hosp = 7 # 7 days according to cross-correlation between hospitalizations and infections


    else:
        st.markdown("###### (same population and demographics as Belgium, no treatments or containment measures)")
        I, H, dates = load_covasim_pandemic(
            "data_processed/covasim_belgium_unmitigated.csv",
        )

        # Estimated lag between infections and hospital admissions
        delay_inf_to_hosp = 11 # 11 days according to cross-correlation between hospitalizations and infections

    # Define dates at which a new variant becomes dominant
    variant_changes = []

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


    # PLOTS
    # Pandemic time-series visualizations
    #region

    fig, ax = plt.subplots(figsize=(6, 3))
    # Daily infections 
    ax.plot(
        dates,
        I,
        # label="Simulated pandemic", # Add this back if you want to use the simulations (plot was used to show just the regular COVID-19)
        color="black",
        linewidth=1
    )
    ax.set_ylabel(
        "New infections/day"
    )

    # ax.legend(loc='upper right', fontsize=7) # Add this back if you want to use the simulations (plot was used to show just the regular COVID-19)
    ax.grid(alpha=0.3)
    add_variant_lines(
            ax,
            dates[0],
            variant_changes
        )
    format_axes(ax)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3))
    # Daily hospital admissions
    ax.plot(
        dates,
        H,
        # label="Simulated pandemic",
        color="black",
        linewidth=1
    )
    ax.set_ylabel(
        "Hospital admissions/day"
    )
    # Combine legends
    # ax.legend(loc='upper right', fontsize=7)
    ax.grid(alpha=0.3)
    add_variant_lines(
            ax,
            dates[0],
            variant_changes
        )
    format_axes(ax)
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    #endregion


with tab_model:
    ## SIDEBAR - Model scenario configuration
    #region
    st.sidebar.header(
        "Scenario Parameters"
    )

    st.sidebar.subheader(
        "Target Population"
    )
    
    group_labels = {
        "sixty_five_plus": "≥65 years",
        "comorbidities": "45-64 years with comorbidities",
        "healthcare_workers": "Healthcare workers"
    }
    
    target_groups = st.sidebar.multiselect(
        "Population eligible for CCP prophylaxis",
        options=list(group_labels.keys()),
        format_func=lambda x: group_labels[x],
        default=list(group_labels.keys()),
        help=(
            "Select one or more population groups. "
            "Selecting all groups corresponds to the current "
            "high-risk population definition."
        )
    )    

    target_population = sum(
        SUBGROUPS[group]["population"]
        for group in target_groups
    )

    st.sidebar.caption(
        f"Target population: {target_population:,.0f} individuals"
    )

    # Clinical and biological assumptions
    st.sidebar.subheader(
        "Clinical/Biological"
    )

    # CCP effectiveness against hospitalization at 30 days post-infection
    initial_ccp_activity = st.sidebar.slider(
        "Initial CCP activity (effectiveness at 30 days after infection)",
        min_value=0.01,
        max_value=1.00,
        value=0.7,
        step=0.01
    )
    # Minimum activity required for a unit to remain in inventory    
    minimum_usable_activity = st.sidebar.slider(
        "CCP expiry activity (remove from stock)",
        min_value=0.001,
        max_value=0.8,
        value=0.05,
        step=0.001,
        format="%0.3f"
    )
    # Maximum storage duration before units expire
    max_storage_age = st.sidebar.slider(
        "Max storage age",
        min_value=90,
        max_value=800,
        value=730,
        step=10
    )

    # Treatment regimen assumptions
    st.sidebar.subheader(
        "Treatment design"
    )
    dose_volume_ul = st.sidebar.slider(
        "Dose volume per nostril (µL)",
        min_value=100,
        max_value=600,
        value=600,
        step=50
    )
    dose_volume = dose_volume_ul / 500000 # converting back to model units (L), for the 2 nostrils
    doses_per_patient_per_day = int(st.sidebar.text_input("Doses per patient per day", 2))
    treatment_duration = int(st.sidebar.text_input("Treatment duration (days)", 90))
    
    # Donor recruitment and eligibility assumptions
    st.sidebar.subheader(
        "Donor recruitment/availability"
    )
    # x% of recovered donate (in Belgium - Elise was using Flanders) 
    potential_donor_rate = st.sidebar.slider(
        "Potential donor rate",
        min_value=0.01,
        max_value=1.00,
        value=0.20,
        step=0.01
    )
    # 20% of the donors have antibody titres above 20 µg/mL (the threshold used for CP in our hamster study; see the EBioMedicine paper). 
    # This estimate is based on donor data from the Meuri & Confident studies in 2021 (approximately n = 70).
    over_titre_donor_rate = st.sidebar.slider(
        "Over titre threshold donor rate",
        min_value=0.01,
        max_value=1.00,
        value=0.20,
        step=0.01
    )
    # Assumption of donation window: Eligible donation period after infection
    st.sidebar.caption("People can donate in a window between [window_start] and [window_end] days post-infection")
    #  People can donate in a window between [window_start] and [window_end] days post-infection
    window_start = int(st.sidebar.text_input("Window start (days)", 30))
    window_end = int(st.sidebar.text_input("Window end (days)", 180))

    # Collection and inventory management assumptions
    st.sidebar.subheader(
        "Operational/supply chain"
    )
    donation_volume = float(st.sidebar.text_input("Donation volume (L)", 0.6))
    donations_per_donor = int(st.sidebar.text_input("Donations per donor", 3)) # how many times the donor can go donate in the window of donation pos-infection
    donation_interval = int(st.sidebar.text_input("Minimum interval between donations", 14)) # 2 weeks between donations
    capacity_per_day = st.sidebar.slider(
        "Maximum donations/day",
        min_value=10,
        max_value=1000,
        value=100,
        step=10
    )

    # Adoption and rollout assumptions
    st.sidebar.subheader(
        "Adoption/implementation"
    )
    A_max = st.sidebar.slider(
        "Maximum adoption",
        min_value=0.05,
        max_value=1.00,
        value=1.0,
        step=0.05
    )

    # Rollout timing parameters
    t_start = int(st.sidebar.text_input("Start time (days after pandemic/plot start)", 30))  # days after start
    T_rollout = int(st.sidebar.text_input("Rollout time (days after start time)", 30))  # days to reach max after t_start
    #endregion

    ## RUN MODEL (using the selected scenario parameters)
    #region
    ## PARAMETERS USED FOR THIS RUN - Store parameter values for export and reproducibility
    params_df = pd.DataFrame([{
        "Target groups": ", ".join(target_groups),
        "Target population": target_population,
        "Initial CCP activity": initial_ccp_activity,
        "Minimum usable activity": minimum_usable_activity,
        "Max storage age": max_storage_age,
        "Maximum adoption": A_max,
        "Maximum donations/day": capacity_per_day,
        "Treatment duration": treatment_duration,
        "Potential donor rate": potential_donor_rate,
        "Over-titre donor rate": over_titre_donor_rate,
        "Doses per patient per day": doses_per_patient_per_day,
        "Donation volume": donation_volume,
        "Donations per donor": donations_per_donor,
        "Minimum donation interval": donation_interval,
        "Dose volume": dose_volume,
        "Infection-to-hospitalization delay": delay_inf_to_hosp,
        "Start time": t_start,
        "Rollout time": T_rollout,
        "Donation window start": window_start,
        "Donation window end": window_end
    }])

    results = run_model_high_risk(
        H,
        I,
        variant_changes,
        target_groups = target_groups,
        initial_ccp_activity = initial_ccp_activity,
        minimum_usable_activity = minimum_usable_activity,
        max_storage_age = max_storage_age,
        A_max=A_max,
        capacity_per_day=capacity_per_day,
        treatment_duration=treatment_duration,
        potential_donor_rate=potential_donor_rate,
        over_titre_donor_rate=over_titre_donor_rate,
        doses_per_patient_per_day=doses_per_patient_per_day,
        donation_volume=donation_volume,
        donations_per_donor=donations_per_donor,
        min_donation_interval=donation_interval,
        dose_volume=dose_volume,
        delay_inf_to_hosp=delay_inf_to_hosp,
        t_start=t_start,
        T_rollout=T_rollout,
        window_start=window_start,
        window_end=window_end,
        debug=False
    )

    #endregion

    ## GLOSSARY
    #region
    with st.expander("Parameter glossary", expanded=False):

        st.markdown("""

    ## Target population

    Population eligible for CCP prophylaxis in the selected scenario.

    The model currently supports:

    - ≥65 years
    - Adults aged 45-64 with comorbidities
    - Healthcare workers

    One or more groups may be selected simultaneously.

    When all groups are selected, the target population corresponds to the original Belgian high-risk population used during COVID-19 vaccination prioritization.

    
    ### Target-population hospitalization share (in-script definition)

    Assumed proportion of all observed COVID-19 hospitalizations attributable to the selected target population.

    This parameter is currently based on placeholder values assigned to each subgroup.

    TODO: Future versions will replace these assumptions with subgroup-specific hospitalization estimates derived from surveillance data (Sciensano) or literature.

    ---

    ## Clinical / Biological Parameters

    ### Initial CCP activity
    Maximum prophylactic effectiveness of a CCP unit against a matching viral variant.

    This represents the hospitalization reduction that could be achieved if the donor infection variant and circulating variant are identical.
    
    Activity is subsequently adjusted according to the degree of cross-neutralization between the donor infection variant and the dominant circulating variant at the time of treatment.

    ---

    ### Infection-to-hospitalization delay 
    #### 7 days for Belgium data, 11 days for simulated data (fixed)
    Average delay between infection and potential hospitalization. 
    
    Coverage is shifted forward by this number of days when estimating effects on hospital admissions.
    
    This was estimated by cross-correlation between the infections and hospitalizations.

    ---  

    ### CCP expiry activity

    Minimum projected activity required for a CCP unit to remain eligible for treatment allocation.

    Projected activity depends on:
    - the donor infection variant,
    - the currently circulating variant,
    - the variant cross-neutralization matrix.

    Units falling below this threshold are removed from inventory and can no longer be allocated to patients.

    Example:
    - 0.05 = plasma projected to retain less than 5% activity against the currently circulating variant is discarded.

    ---

    ### Maximum storage age

    Maximum time (days) that a CCP unit can remain in inventory.

    Units exceeding this age are discarded regardless of their projected activity.

    ---

    ### Variant cross-neutralization matrix
    Variant-specific effectiveness coefficients describing how well plasma generated from infection with one variant is expected to neutralize a different dominant variant at the time of use.
    
    The matrix is based on published reductions in neutralization titres observed between SARS-CoV-2 variants:
    
    Sullivan, David J., et al. "Analysis of anti-SARS-CoV-2 Omicron-neutralizing antibody titers in different vaccinated and unvaccinated convalescent plasma sources." Nature Communications 13.1 (2022): 6478.
    
    Dupont, Liane, et al. "Neutralizing antibody activity in convalescent sera from infection in humans with SARS-CoV-2 and variants of concern." Nature microbiology 6.11 (2021): 1433-1442.
    
    |                |     Wuhan    |     Alpha    |     Delta    |     Omicron    |
    |----------------|--------------|--------------|--------------|----------------|
    |     Wuhan      |     1        |     0.66     |     0.79     |     0.22       |
    |     Alpha      |     x        |     1        |     0.67     |     0.14       |
    |     Delta      |     x        |     x        |     1        |     0.30       |
    |     Omicron    |     x        |     x        |     x        |     1          |

    Projected treatment activity is calculated as collection activity * cross-neutralization coefficient.

    --- 
                                                
    ## Treatment Design Parameters

    ### Dose volume per nostril
    Volume administered into each nostril at a single administration. Then, the model assumes administration in both nostrils.
    - 600 µL per nostril
                    
    ---

    ### Doses per patient per day
    Number of administrations received each day as part of the treatment
    - 2 doses/day
                    
    ---

    ### Treatment duration
    Duration of prophylaxis (days). The model reserves the complete treatment course at treatment initiation, so on day 1 of treatment we already take from the stock all the doses for all the days.
                    
    Example:
    - 3 donations × 600 mL = 1.8 L per donor
    - Total doses = total plasma volume / dose volume
    - current spray = 600 µL per nostril = 1.2 mL per dose 
    - 1.8 L / 0.0012 L ≈ 1500 doses per donor
    - treatment: 2 doses/day for 3 months (≈90 days) (so 180 doses per patient (treatment course))
    - patients_per_donor ≈ 1500 / 180 ≈ 8.3 people
                    
    ---

    ## Donor Recruitment / Availability Parameters

    ### Potential donor rate
    Fraction of recovered individuals willing and eligible to donate plasma.
    - 0.20 = 20% of recovered individuals donate
                    
    ---

    ### Over-titre threshold donor rate
    Fraction of donors whose plasma meets the antibody titre threshold required for use. \n
    Info: 20% of the donors have antibody titres above 20 µg/mL (the threshold used for CP in hamster study; see the EBioMedicine paper). 
    
    This estimate is based on donor data from the Meuri & Confident studies in 2021 (approximately n = 70).
                    
    The effective donor rate is, then:

    Potential donor rate × Over-titre donor rate

    ---

    ### Window start
    Earliest time after infection at which donation becomes possible and the date of the first donation. \n
    Example:
    - 30 = donation possible beginning 30 days after infection
                    
    ---

    ### Window end
    Latest time after infection at which donation is considered possible.
    - 180 = donation possible until 180 days after infection.
                    
    Together, Window start and Window end define the donation window used for donor recruitment.
                    
    ---

    ### Minimum donation interval 
    Minimum time allowed between two donations from the same donor. \n    
    Defaults to 14 days. \n   
    When a variant transition is approaching, donations may be moved closer together to this min interval in order to collect plasma before activity is affected.

    ---

    ## Operational / Supply Chain Parameters

    ### Donation volume
    Amount of plasma collected during a single donation. \n
    Current default:
    - 0.6 L (600 mL)
                    
    Larger volumes produce more doses per donation.
                    
    ---

    ### Donations per donor
    Maximum number of donations obtained from each eligible donor during the donation window. \n
    The collection schedule is optimized to maximize spacing between donations while preserving as many donations as possible before the next anticipated variant-dominance transition. 
    
    This represents anticipatory collection efforts to obtain plasma before a decline in expected cross-variant effectiveness.
    
    A value of 1 corresponds to a single collection 30 days after infection. Defaults to 3.
                    
    ---

    ### Maximum donations per day
    Operational collection capacity. \n
    Represents the maximum number of plasma donations that can be processed each day. \n
    If donor availability (from infections) exceeds this limit, capacity becomes the bottleneck.
                    
    ---

    ### Inventory status

    Throughout the simulation, CCP inventory can be described in three ways:

    **Available inventory**
    - CCP available for allocation before treatment starts on a given day.

    **Remaining inventory**
    - CCP remaining in storage after daily treatment allocation.

    **Discarded inventory**
    - CCP removed because it exceeded the maximum storage age or fell below the CCP expiry activity threshold.

    Comparing available and remaining inventory provides insight into stock turnover and whether supply exceeds treatment demand.

    ---

    ## Adoption / Implementation Parameters

    ### Maximum adoption
    Maximum fraction of the selected target population that seeks prophylaxis once implementation is complete.

    Examples:
    - 1.00 = all eligible individuals eventually enroll.
    - 0.50 = only half of the target population ultimately enrolls.

    Adoption creates treatment demand.
                    
    ---

    ### Start time
    Time (days after model start) when prophylaxis becomes available. \n
    Before this date, adoption is assumed to be zero.
                    
    ---

    ### Rollout time
    Time required to reach maximum adoption. \n
    Longer rollout periods delay uptake and reduce early population impact.
                    
    ---

    # Key Model Outputs

    ### Population reached

    Fraction of the selected target population that initiated prophylaxis during the simulation.

    The target population depends on the selected subgroup(s):
    - ≥65 years
    - Adults aged 45-64 with comorbidities
    - Healthcare workers
    - Any combination of these groups

    Population reached is calculated as:

    Individuals initiating prophylaxis
    /
    Target population size

    This metric reflects programme reach rather than biological effectiveness.

    ---

    ### Patients on prophylaxis

    Number of individuals actively receiving prophylaxis on a given day.

    A patient remains active for the entire treatment duration.

    This differs from treatment starts, which count only individuals initiating prophylaxis on a specific day.

    ---

    ### Hospitalizations prevented

    Estimated reduction in hospital admissions attributable to CCP prophylaxis.

    For each individual initiating prophylaxis, the model estimates:

    Expected prevented hospitalizations =
    treated individuals ×
    hospitalization risk of the selected target population ×
    delivered CCP efficacy

    The resulting prevention effect is shifted forward by the infection-to-hospitalization delay before being applied to the observed hospitalization series.

    ---

    ### Available inventory

    CCP inventory available for allocation before treatment starts on a given day.

    This represents the maximum number of treatment courses that could potentially be initiated.

    ---

    ### Remaining inventory

    CCP inventory remaining after treatment allocation has occurred.

    The difference between available inventory and remaining inventory reflects daily inventory turnover.

    High remaining inventory indicates stock accumulation.

    Low remaining inventory indicates that most collected plasma is immediately deployed.

    ---

    ### Remaining inventory activity

    Average projected activity of CCP remaining in storage after daily treatment allocation.

    This metric reflects the quality of stored inventory rather than the quality of CCP delivered to patients.

    ---

    ### Delivered CCP efficacy

    Average projected activity of CCP delivered to patients on a given day, after accounting for variant cross-neutralization.

    Delivered efficacy directly determines the expected reduction in hospitalization risk among treated individuals.

    ---

    ### Enrollment coverage

    Fraction of enrolled individuals who successfully initiated prophylaxis.

    Enrollment coverage is calculated as:

    Individuals initiating prophylaxis
    /
    Total enrolled individuals

    Low enrollment coverage indicates that treatment demand exceeded available CCP supply.

                        
    """)
        
    #endregion

    ## KEY RESULTS - Summary outcomes for the current scenario
    #region
    st.subheader("Key Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Hospitalizations prevented",
            f"{results['total_hospitalizations_prevented']:,.0f}"
        )
        st.caption(
            f"{results['overall_hospitalization_reduction_pct']:.1f}% of all hospitalizations"
        )

    with col2:
        st.metric(
            "High-risk population reached",
            f"{100 * results['high_risk_population_reached']:.1f}%"
        )
        st.caption(
            f"{results['cumulative_high_risk_treated']:,.0f} individuals"
        )

    col3, col4 = st.columns(2)

    with col3:
        st.metric(
            "Estimated high-risk hospitalizations",
            f"{results['estimated_high_risk_hospitalizations']:,.0f}"
        )
        st.caption(
            f"{results['high_risk_hospitalization_reduction_pct']:.1f}% prevented"
        )

    with col4:
        st.metric(
            "Waiting list at end",
            f"{results['remaining_waiting_high_risk']:,.0f}"
        )
        st.caption(
            f"{results['unmet_population_pct']:.1f}% unmet demand"
        )
    #endregion

    ## PLOTS
    #region
    fig, ax = plt.subplots(figsize=(6, 3))
    # Hospitalizations over time with and without CCP prophylaxis
    show_infections = st.toggle(
        "Show infections",
        value=False)
    # Hide periods before prophylaxis is deployed
    first_treatment = np.argmax(
        results["daily_treatment_starts"] > 0
    )

    H_ccp_plot = results["H_ccp"].copy()
    H_ccp_plot[:first_treatment] = np.nan


    # Baseline and CCP-adjusted hospitalizations
    ax.set_title(
        f"{results['total_hospitalizations_prevented']:,.0f} hospitalizations prevented "
        f"({results['overall_hospitalization_reduction_pct']:.1f}% reduction)"
    )
    ax.plot(
        dates,
        H,
        label="Observed hospitalizations",
        color="black",
        linewidth=0.5
    )
    ax.plot(
        dates,
        H_ccp_plot,
        label="Hospitalizations with CCP prophylaxis",
        color="blue",
        linewidth=0.5,
        alpha=0.7
    )
    ax.set_ylabel(
        "Hospital admissions/day"
    )
    ax.fill_between(
        dates,
        results["H_ccp"],
        H,
        color="green",
        alpha=0.25,
        label="Prevented hospitalizations"
    )
    # Optional infection incidence overlay
    if show_infections:  
        ax2 = ax.twinx()     
        ax2.fill_between(
            dates,
            0,
            I,
            color="orange",
            alpha=0.15
        )
        ax2.set_ylabel( "Reported infections/day")

        # Combine legends from both y-axes
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(handles=lines + lines2, labels=labels + labels2, loc='center right', fontsize=7)
        format_axes(ax2)

    ax.legend(loc='upper right', fontsize=5)
    ax.grid(alpha=0.3)
    format_axes(ax)
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.caption(
        "Observed hospitalizations are compared with the simulated hospitalization trajectory under CCP prophylaxis. "
    )

    ##

    # Cumulative hospitalization burden
    fig, ax = plt.subplots(figsize=(6, 3))

    # Cumulative hospitalizations without prophylaxis
    cum_hosp = np.cumsum(H)

    # Cumulative hospitalizations after accounting for prevented admissions (with CCP)
    cum_hosp_ccp = np.cumsum(
        H - results["H_prevented"]
    )

    # Plot cumulative lines
    ax.plot(
        dates,
        cum_hosp,
        color="black",
        linewidth=2,
        label="Without CCP prophylaxis"  #"Werkelijk (geen programma)"
    )

    ax.plot(
        dates,
        cum_hosp_ccp,
        color="tab:blue",
        linewidth=2,
        label="With CCP prophylaxis" #"Met CCP-profylaxe"
    )

    # Highlight prevented hospitalizations
    ax.fill_between(
        dates,
        cum_hosp_ccp,
        cum_hosp,
        color="red",
        alpha=0.25
    )

    # Summary statistics for annotation
    total_hosp = np.sum(H)
    total_prevented = np.sum(results["H_prevented"])
    pct_prevented = (
        100 * total_prevented / total_hosp
    )

    # annotation (option for dutch commented. uncomment if necessary)
    ax.text(
        0.75,   # almost at right edge
        0.1,   # almost at bottom edge
        #f"Totaal voorkomen:\n"
        f"Total prevented: "
        f"{total_prevented:,.0f}\n"
        f"({pct_prevented:.1f}% overall)\n"
        f"({results['high_risk_hospitalization_reduction_pct']:.1f}% high-risk)",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=5,
        bbox=dict(
            facecolor="white",
            alpha=0.9
        )
    )

    ax.set_ylabel(
        "Cumulative hospitalizations" #"Cumulatieve ziekenhuisopnames"
    )

    ax.set_title(
        "Cumulative hospitalizations with and without i.n. CCP" #"Cumulatieve ziekenhuisopnames met en zonder intranasaal CCP"
    )

    ax.legend(fontsize=5)
    ax.grid(alpha=0.3)

    format_axes(ax)

    st.pyplot(fig, width="stretch")
    plt.close(fig)


    # Prepare model inputs and outputs for export
    params_export = params_df.T.reset_index()
    params_export.columns = ["Parameter", "Value"]


    # Export daily and cumulative hospitalization outcomes
    hosp_export = pd.DataFrame({
        "Date": dates,
        "Baseline hospitalizations": H,
        "Hospitalizations with CCP": H - results["H_prevented"],
        "Hospitalizations prevented": results["H_prevented"],
        "Cumulative baseline hospitalizations": cum_hosp,
        "Cumulative hospitalizations with CCP": cum_hosp_ccp,
        "New enrollments": results["daily_enrollment"],
        "Waiting list": results["waiting_high_risk"],
        "Treatment starts": results["daily_treatment_starts"],
        "Active patients": results["active_patients"]
    })

    summary_export = pd.DataFrame({
        "Metric": [
            "High-risk population",
            "Individuals treated",
            "Population reached (%)",
            "Hospitalizations prevented",
            "Reduction in total hospitalizations (%)",
            "Reduction in high-risk hospitalizations (%)",
            "Remaining waiting list",
            "Inventory utilization (%)"
        ],
        "Value": [
            results["high_risk_population"],
            results["cumulative_high_risk_treated"],
            100 * results["high_risk_population_reached"],
            results["total_hospitalizations_prevented"],
            results["overall_hospitalization_reduction_pct"],
            results["high_risk_hospitalization_reduction_pct"],
            results["remaining_waiting_high_risk"],
            100 * results["inventory_utilization"]
        ]
    })

    # Create an in-memory Excel workbook
    excel_buffer = BytesIO()
    
    with pd.ExcelWriter(
        excel_buffer,
        engine="openpyxl"
    ) as writer:

        params_export.to_excel(
            writer,
            sheet_name="Parameters",
            index=False
        )

        hosp_export.to_excel(
            writer,
            sheet_name="Programme",
            index=False
        )

        summary_export.to_excel(
            writer,
            sheet_name="Summary",
            index=False
        )

    # Reset buffer position before download
    excel_buffer.seek(0)
    
    # Download model results as an Excel workbook
    st.download_button(
        label="Download results (Excel)",
        data=excel_buffer,
        file_name=f"hosp_results_{pct_prevented:.1f}pct.xlsx",
        mime=(
            "application/vnd.openxmlformats-officedocument."
            "spreadsheetml.sheet"
        ),
        key="download_hosp_results"
    )

    ## 

    # Hospitalizations by variant period 
    # Define variant periods from the dominance-transition dates
    period_names = ["Wuhan"]
    period_starts = [dates.iloc[0]]
    for event in variant_changes:
        period_names.append(event["name"])
        period_starts.append(
            dates.iloc[0] + pd.Timedelta(days=event["day"])
        )
    period_starts.append(dates.iloc[-1])

    # Aggregate outcomes within each variant period
    realized = []
    prevented = []
    for i in range(len(period_names)):
        start = period_starts[i]
        end = period_starts[i + 1]
        mask = (
            (dates >= start)
            &
            (dates < end)
        )

        realized.append(
            np.sum(results["H_ccp"][mask])
        )
        prevented.append(
            np.sum(results["H_prevented"][mask])
        )
    # Stacked bar chart of outcomes by variant period
    fig, ax = plt.subplots(figsize=(6, 3))
    x = np.arange(len(period_names))
    label_realized = "Hospitalizations prevented with i.n. CCP" #"Ziekenhuisopnames met CCP"
    label_prevented = "Prevented hospitalizations" #"Voorkomen ziekenhuisopnames"
    ylabel = "Hospitalizations" #"Ziekenhuisopnames"
    title = "Total hospitalizations and prevented hospitalizations by variant period" #"Voorkomen ziekenhuisopnames per variantperiode"


    # Remaining hospitalizations (or infections) after CCP
    ax.bar(
        x,
        realized,
        color="steelblue",
        label=label_realized
    )
    # Prevented hospitalizations (or reached infections)
    ax.bar(
        x,
        prevented,
        bottom=realized,
        color="red",
        alpha=0.8,
        label=label_prevented
    )
    # Annotate the prevented/reached component of each bar
    for i in range(len(period_names)):

        baseline = realized[i] + prevented[i]

        pct = (
            100 * prevented[i] / baseline
            if baseline > 0
            else 0
        )

        if prevented[i] > 0:
            ax.text(
                x[i],
                realized[i] + prevented[i] * 0.5,
                f"{pct:.1f}%",
                ha="center",
                va="center",
                fontsize=6,
                color="black"
            )

    ax.set_xticks(x)
    ax.set_xticklabels(period_names)
    ax.tick_params(
        axis="both",
        labelsize=6
    )
    ax.set_ylabel(
        ylabel,
        fontsize=8
    )
    ax.set_title(
        title,
        fontsize=8
    )
    ax.legend(
        fontsize=6
    )
    ax.grid(
        alpha=0.3,
        axis="y"
    )
    ax.yaxis.set_major_formatter(
            FuncFormatter(smart_format)
        )
    plt.tight_layout()
    st.pyplot(
        fig,
        width="stretch"
    )
    plt.close(fig)

    ##

    # Waterfall plot summarizing the overall impact of CCP prophylaxis
    fig, ax = plt.subplots(figsize=(6,3))
    total_hosp = np.sum(H)
    total_prevented = np.sum(results["H_prevented"])
    remaining = total_hosp - total_prevented # Hospitalizations remaining after CCP impact
    labels = [
        "All\nhospitalizations",
        "Prevented in\nhigh-risk population",
        "All hospitalizations\nafter CCP"
    ]
    # Waterfall bar positions
    x = np.arange(3)
    # first bar - Baseline hospitalization burden
    ax.bar(
        x[0],
        total_hosp,
        color="tab:gray"
    )
    # Reduction attributable to CCP prophylaxis (negative)
    ax.bar(
        x[1],
        -total_prevented,
        bottom=total_hosp,
        color="tab:green"
    )
    # Residual hospitalization burden after CCP
    ax.bar(
        x[2],
        remaining,
        color="tab:blue"
    )
    # connector lines between waterfall stages
    ax.plot(
        [x[0], x[1]],
        [total_hosp, total_hosp],
        color="gray",
        linestyle="--"
    )
    ax.plot(
        [x[1], x[2]],
        [remaining, remaining],
        color="gray",
        linestyle="--"
    )
    # Annotate bar values and overall percentage reduction
    ax.text(
        x[0],
        total_hosp + 5000,
        f"{total_hosp:,.0f}",
        ha="center",
        fontsize=7
    )
    ax.text(
        x[1],
        total_hosp - total_prevented/2,
        f"-{total_prevented:,.0f}",
        ha="center",
        va="center",
        fontsize=7,
        color="white"
    )
    ax.text(
        x[2],
        remaining + 5000,
        f"{remaining:,.0f}",
        ha="center",
        fontsize=7
    )
    pct = (
        100
        * total_prevented
        / total_hosp
    )
    ax.text(
        0.98,
        0.95,
        f"({pct:.1f}% reduction)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox=dict(
            facecolor="white",
            alpha=0.9
        ),
        fontsize=7
    )
    ax.set_ylim(0, 1.25*total_hosp)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel(
        "Hospitalizations", 
        fontsize=8
    )
    ax.tick_params(
        axis="both",
        labelsize=6
    )
    ax.set_title(
        "Impact of CCP prophylaxis on total hospitalizations",
        fontsize=8
    )
    ax.yaxis.set_major_formatter(
        FuncFormatter(smart_format)
    )
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    ##

    # High-risk population flow waterfall
    fig, ax = plt.subplots(figsize=(6, 3))

    population = results["high_risk_population"]
    treated = results["cumulative_high_risk_treated"]
    remaining = results["remaining_waiting_high_risk"]
    labels = [
        "Eligible\nhigh-risk population",
        "Started\nCCP prophylaxis",
        "Not reached\nby program"
    ]
    x = np.arange(3)

    # Entire high-risk population
    ax.bar(
        x[0],
        population,
        color="tab:gray"
    )
    # Population successfully reached
    ax.bar(
        x[1],
        -treated,
        bottom=population,
        color="tab:green"
    )
    # Population still untreated
    ax.bar(
        x[2],
        remaining,
        color="tab:orange"
    )
    # Connector lines
    ax.plot(
        [x[0], x[1]],
        [population, population],
        color="gray",
        linestyle="--"
    )
    ax.plot(
        [x[1], x[2]],
        [remaining, remaining],
        color="gray",
        linestyle="--"
    )
    # Labels
    ax.text(
        x[0],
        population * 1.01,
        f"{population:,.0f}",
        ha="center",
        fontsize=7
    )
    ax.text(
        x[1],
        population - treated / 2,
        f"-{treated:,.0f}",
        ha="center",
        va="center",
        fontsize=7,
        color="white"
    )
    ax.text(
        x[2],
        remaining * 1.01,
        f"{remaining:,.0f}",
        ha="center",
        fontsize=7
    )
    # Reach annotation
    ax.text(
        0.98,
        0.95,
        f"{100 * results['high_risk_population_reached']:.1f}% reached\n"
        f"{results['cumulative_high_risk_treated']:,.0f} treated",
        transform=ax.transAxes,
        ha="right",
        va="top",
        bbox=dict(
            facecolor="white",
            alpha=0.9
        ),
        fontsize=7
    )
    ax.set_ylim(0, 1.25 * population)
    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        fontsize=7
    )
    ax.set_ylabel(
        "Individuals",
        fontsize=8
    )
    ax.tick_params(
        axis="both",
        labelsize=6
    )
    ax.set_title(
        "Reach of CCP prophylaxis in the high-risk population",
        fontsize=8
    )
    ax.yaxis.set_major_formatter(
        FuncFormatter(smart_format)
    )
    ax.grid(
        axis="y",
        alpha=0.3
    )
    plt.tight_layout()
    st.pyplot(
        fig,
        width="stretch"
    )
    plt.close(fig)

    ##

    # CCP collection requirements relative to national plasma collection capacity
    total_belgium_plasma_capacity = 1000 # a maximum of 1000 donations per day in all plasma (Belgium)
    potential_pct = (np.array(results["daily_potential_donations"])/total_belgium_plasma_capacity * 100)
    donations_pct = (np.array(results["daily_donations"])/total_belgium_plasma_capacity * 100)
    capacity_pct = (capacity_per_day/total_belgium_plasma_capacity * 100)

    fig, ax = plt.subplots(figsize=(6, 3))
    # Potential and realized CCP collections as a percentage of national capacity
    ax.bar(dates, potential_pct, label="Potential donations (willing and over-titer)", color="orange", 
            width=0.3, alpha=0.5)
    ax.bar(dates, donations_pct, 
            label="Collected donations (capped by capacity)", color="green", 
            width=0.3, alpha=0.8)
    # ax.axhline(y=np.mean(donations_pct), color="blue",
    #         linestyle="--", linewidth=0.6, 
    #         label="Average donations")

    # Collection capacity allocated to the CCP program
    ax.axhline(
        y=capacity_pct,
        color="red",
        linestyle="--",
        linewidth=0.4,
        label="Maximum CCP collection capacity"
    )
    ax.set_ylim([0,101])

    ax.set_ylabel("% of total Belgian plasma donations (max 1000/day)")

    ax.text(
        0.98,
        0.93,
        f"Average: "
        f"{100*np.mean(donations_pct)/capacity_pct:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5,
        bbox=dict(facecolor="white", alpha=0.9)
    )
    ax.legend(fontsize=5, loc="lower right")
    ax.grid(alpha=0.3)
    ax.set_title("CCP donor recruitment relative to Belgian plasma collection capacity")
    add_variant_lines(
        ax,
        dates[0],
        variant_changes
    )
    format_axes(ax)
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    ## 

    fig, ax = plt.subplots(figsize=(6, 3))

    ax.plot(
        dates,
        results["waiting_high_risk"],
        color="tab:red",
        label="Waiting list",
        linewidth=2
    )
    ax.plot(
        dates,
        results["active_patients"],
        color="tab:blue",
        label="On prophylaxis",
        linewidth=2
    )
    ax.plot(
        dates,
        np.cumsum(results["daily_treatment_starts"]),
        "--",
        color="tab:green",
        label="Cumulative treated",
        linewidth=2
    )
    ax.set_ylabel("Individuals")
    ax.set_title(
        "Demand for CCP prophylaxis vs treatment capacity"
    )
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)

    add_variant_lines(
        ax,
        dates[0],
        variant_changes
    )
    format_axes(ax)
    st.pyplot(
        fig,
        width="stretch"
    )

    plt.close(fig)

    st.caption("Being 'on prophylaxis' means the patient started prophylaxis within the last 90 days")

    ##
    # Prophylaxis delivery
    fig, ax = plt.subplots(figsize=(6, 3))
    # Convert doses to treatment courses
    available = (
        results["available_inventory"]
        / results["doses_per_treatment"]
    )

    remaining = (
        results["remaining_inventory"]
        / results["doses_per_treatment"]
    )

    delivered = (
        results["daily_allocated_doses"]
        / results["doses_per_treatment"]
    )

    ylabel = "Treatment courses/day"

    ax.plot(
        dates,
        available,
        label="Available inventory",
        color="tab:blue",
        linewidth=0.4,
        alpha=0.7
    )
    ax.plot(
        dates,
        delivered,
        label="Delivered",
        color="tab:orange",
        linewidth=0.4,
        alpha=0.7
    )
    ax.plot(
        dates,
        remaining,
        label="Remaining inventory",
        color="tab:green",
        linewidth=0.4,
        alpha=0.7
    )
        
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=5)
    ax.grid(alpha=0.3)
    ax.set_title("Prophylaxis delivery")
    add_variant_lines(
        ax,
        dates[0],
        variant_changes
    )
    format_axes(ax)
    st.pyplot(fig, width="stretch")
    plt.close(fig)


    ##

    # Inventory composition by donor variant
    delivered = results["delivered_ccp_batches"]

    wuhan_delivered = np.zeros(len(dates))
    alpha_delivered = np.zeros(len(dates))
    delta_delivered = np.zeros(len(dates))
    omicron_delivered = np.zeros(len(dates))

    for i, day in enumerate(delivered):
        wuhan_delivered[i] = sum(
            item["doses"]/results["doses_per_treatment"]
            for item in day
            if item["donor_variant"] == "Wuhan"
        )
        alpha_delivered[i] = sum(
            item["doses"]/results["doses_per_treatment"]
            for item in day
            if item["donor_variant"] == "Alpha"
        )
        delta_delivered[i] = sum(
            item["doses"]/results["doses_per_treatment"]
            for item in day
            if item["donor_variant"] == "Delta"
        )
        omicron_delivered[i] = sum(
            item["doses"]/results["doses_per_treatment"]
            for item in day
            if item["donor_variant"] == "Omicron"
        )

    fig, ax = plt.subplots(figsize=(6, 3))

    # Stack inventory by donor variant and whether units are currently
    # eligible for high-risk population allocation
    ax.stackplot(
        dates,
        wuhan_delivered,
        alpha_delivered,
        delta_delivered,
        omicron_delivered,
        labels=["Wuhan","Alpha","Delta","Omicron"],
        colors=[
            "#08306b",
            "#ad2121",
            "#00441b",
            "#F7A205",
        ]
    )
    
    add_variant_lines(
        ax,
        dates[0],
        variant_changes
    )
    ax.set_ylabel("Delivered CCP treatment courses ")
    ax.set_title(
        "Donor variant composition of delivered CCP",
        pad=20
    )
    ax.legend(
        ncol=4,
        fontsize=5,
        loc="lower center",
        bbox_to_anchor=(0.5,1.02)
    )
    ax.grid(alpha=0.3)
    format_axes(ax)
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    ##

    # Delivered plasma age/activity by day (how variant matching and inventory aging influence the characteristics of CCP units delivered)
    # y = plasma age/projected activity
    # Point color = donor variant
    # background color = dominant circulating (patient) variant
    age_activity = st.radio(
    "Display age or activity of the delivered plasma",
    [
        "Age",
        "Activity"
    ],
    horizontal=True,
    )
    show_activity = age_activity == "Activity"
    if show_activity:
        key = "activity"
    else:
        key="age"

    fig, ax = plt.subplots(figsize=(6, 3))
    variant_colors = {
        "Wuhan": "#1f77b4",
        "Alpha": "#d62728",
        "Delta": "#2ca02c",
        "Omicron": "#ff7f0e"
    }
    # Background shading by patient variant
    patient_variant_day = []
    # Select deliveries to the high-risk population
    patient_variant_stock_delivered = results[
            "delivered_ccp_patient_variant"
        ]
    donor_variant_stock_delivered = results[
            "delivered_ccp_donor_variant"
        ]
    age_stock_delivered = results["delivered_ccp_age"]
    activity_stock_delivered = results["delivered_ccp_activity"]
    
    for variants in patient_variant_stock_delivered:
        if len(variants) == 0:
            patient_variant_day.append(None)
        else:
            # all deliveries from a day typically correspond to a single
            # dominant circulating variant
            patient_variant_day.append(
                variants[0]
            )
    start_idx = None
    # Shade periods according to the dominant circulating variant
    for i,_ in enumerate(patient_variant_day):
        if patient_variant_day[i] is None:
            continue
        if start_idx is None:
            start_idx = i
        is_end = (
            i == len(patient_variant_day) - 1
            or patient_variant_day[i + 1]
            != patient_variant_day[start_idx]
        )
        if is_end:
            variant = patient_variant_day[start_idx]
            ax.axvspan(
                dates[start_idx],
                dates[i],
                color=variant_colors.get(
                    variant,
                    "lightgray"
                ),
                alpha=0.10
            )
            start_idx = None

    # Scatter points - Plot delivered CCP units individually
    #
    # x-position: delivery date
    # y-position: plasma age or projected activity
    # color: donor infection variant
    for day_idx, (
        activities,
        ages,
        donor_variants,
        patient_variants
    ) in enumerate(
        zip(
            activity_stock_delivered,
            age_stock_delivered,
            donor_variant_stock_delivered,
            patient_variant_stock_delivered
        )
    ):
        if len(ages) == 0:
            continue
        x = [dates[day_idx]] * len(ages)
        colors = [
            variant_colors.get(
                donor_variant,
                "gray"
            )
            for donor_variant in donor_variants
        ]
        if show_activity:
            ax.scatter(
                x,
                activities,
                c=colors,
                s=0.2,
                alpha=0.2
            )
        else:
            ax.scatter(
                x,
                ages,
                c=colors,
                s=0.2,
                alpha=0.2
            )    

    # Legend (donor variant)
    for variant, color in variant_colors.items():
        ax.scatter(
            [],
            [],
            c=color,
            label=variant
        )
    if show_activity:
        ax.set_ylabel(
            "Projected CCP activity"
        )
        ax.axhline(
            y=minimum_usable_activity,
            color="red",
            linestyle="--",
            linewidth=0.5,
            label="Minimum usable activity"
        )
    else:
        ax.set_ylabel(
            "CCP age at deployment (days)"
        )

        ax.set_title(
        f"Delivered CCP {key}\n"
        "Point color = donor variant, background = circulating variant"
    )
    ax.grid(
        alpha=0.3
    )
    add_variant_lines(
        ax,
        dates[0],
        variant_changes
    )
    ax.legend(
        fontsize=5,
        loc="lower right"
    )      
    format_axes(ax)
    st.pyplot(
        fig,
        width="stretch"
    )
    plt.close(fig)

    ##

    # Access and coverage dynamics
    fig, ax = plt.subplots(figsize=(6, 3))

    ax.plot(
        dates,
        results["waiting_list_coverage"],
        label="Waiting-list coverage",
        linewidth=1
    )

    ax.plot(
        dates,
        results["adoption"],
        "--",
        color="orange",
        label="Adoption",
        linewidth=1
    )

    ax.fill_between(
        dates,
        0,
        1,
        where=results["supply_limited"].astype(bool),
        color="red",
        alpha=0.1,
        label="Supply limited"
    )

    ax.set_ylabel("Fraction")
    ax.set_ylim(0, 1.1)

    ax.set_title("Access and demand fulfillment", pad=20)

    ax.legend(
        fontsize=7,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.15)
    )

    ax.grid(alpha=0.3)

    add_variant_lines(
        ax,
        dates[0],
        variant_changes
    )

    format_axes(ax)

    st.pyplot(fig, width="stretch")
    plt.close(fig)

    ##

    # CCP efficacy dynamics
    fig, ax = plt.subplots(figsize=(6, 3))

    ax.plot(
        dates,
        results["delivered_ccp_efficacy"],
        label="Treatment efficacy",
        linewidth=1.2
    )

    ax.set_ylabel("Treatment Efficacy")
    ax.set_ylim(0, 1.1)

    ax.set_title("CCP efficacy dynamics", pad=20)

    ax.grid(alpha=0.3)

    add_variant_lines(
        ax,
        dates[0],
        variant_changes
    )

    format_axes(ax)

    st.pyplot(fig, width="stretch")
    plt.close(fig)

    # configs
    st.set_page_config(
        layout="wide",
    )
    #endregion

    ## RESULTS TABLE (Summary performance metrics for the current scenario)
    #region
    # Convert inventory and delivery outputs from doses to treatment courses
    doses_per_treatment = (
        doses_per_patient_per_day
        * treatment_duration
    )

    report = pd.DataFrame({
        "Metric": [

            # Population impact
            "High-risk population",
            "Individuals enrolled",
            "Individuals treated",
            "Population reached",
            "Remaining waiting list",
            "Peak waiting list",
            "Population still untreated",

            # Hospitalization outcomes
            "Total hospitalizations",
            "Estimated high-risk hospitalizations",
            "Hospitalizations prevented",
            "Reduction in all hospitalizations",
            "Reduction in high-risk hospitalizations",

            # Supply performance
            "Participating donors",
            "Total donations",
            "Average donations per donor",
            "Treatment courses produced",
            "Treatment courses delivered",
            "Inventory utilization",
            "Supply-limited days",
            "No-stock days",

            # Inventory
            "Remaining treatment courses",
            "Peak inventory",

            # Treatment quality
            "Mean delivered efficacy",
            "Hospitalizations prevented per 1,000 treated individuals"
        ],

        "Value": [

            # Population impact
            f"{results['high_risk_population']:,.0f}",
            f"{results['total_enrollment']:,.0f}",
            f"{results['cumulative_high_risk_treated']:,.0f}",
            f"{100 * results['high_risk_population_reached']:.2f}%",
            f"{results['remaining_waiting_high_risk']:,.0f}",
            f"{results['peak_waiting_high_risk']:,.0f}",
            f"{results['unmet_population_pct']:.2f}%",

            # Hospitalization outcomes
            f"{results['total_hospitalizations']:,.0f}",
            f"{results['estimated_high_risk_hospitalizations']:,.0f}",
            f"{results['total_hospitalizations_prevented']:,.0f}",
            f"{results['overall_hospitalization_reduction_pct']:.2f}%",
            f"{results['high_risk_hospitalization_reduction_pct']:.2f}%",

            # Supply performance
            f"{results['participating_donors']:,.0f}",
            f"{np.sum(results['daily_donations']):,.0f}",
            f"{results['average_donations_per_participating_donor']:.2f}",
            f"{np.sum(results['daily_production']) / results['doses_per_treatment']:,.0f}",
            f"{results['cumulative_high_risk_treated']:,.0f}",
            f"{100 * results['inventory_utilization']:.1f}%",
            f"{np.sum(results['supply_limited'])}",
            f"{results['no_stock_days']}",

            # Inventory
            f"{results['remaining_doses'] / results['doses_per_treatment']:,.0f}",
            f"{np.max(results['remaining_inventory']) / results['doses_per_treatment']:,.0f}",

            # Treatment quality
            f"{np.mean(results['delivered_ccp_efficacy'][results['delivered_ccp_efficacy'] > 0]):.3f}",
            f"{1000 * results['total_hospitalizations_prevented'] / max(results['cumulative_high_risk_treated'],1):.1f}"
        ]
    })

    st.dataframe(
        report,
        use_container_width=True
    )

    #endregion


with tab_sensitivity:
    st.subheader("Sensitivity Analysis")

    # Parameter ranges explored in the one-way sensitivity analysis
    parameters_dict = { "Potential donor rate": [0.01, 1.0],
                        "Initial CCP activity": [0.1, 1.0],
                        "High-risk usage activity threshold": [0.1, 0.6],
                        "Minimum usable activity": [0.01, 0.5],
                        "Max storage age": [30, 500],
                        "Dose volume per nostril": [100/ 500000, 600/ 500000],
                        "Donations per donor": [1, 10],
                        "Maximum donations/day": [10, 1000],
                        "Release threshold": [0.01, 1.0],
                        "Release fraction": [0.01, 1.0],
                        "Maximum adoption": [0.01, 1.00],
                        "Start time": [0, 200],
                        "Rollout time": [10, 400]
                         }
            
    parameter = st.selectbox(
        "Parameter",
        parameters_dict.keys()
    )

    # Generate evaluation points across the selected parameter range
    n_points = 20
    # Integer-valued parameters are evaluated on discrete values;
    # all others are sampled evenly across their range
    ranges = {
        parameter:
            (
                np.arange(
                    int(low),
                    int(high) + 1
                )
                if parameter == "Donations per donor"
                else np.round(
                    np.linspace(
                        low,
                        high,
                        n_points
                    )
                ).astype(int)
            )
            if parameter in [
                "Donations per donor",
                "Max storage age",
                "Start time",
                "Rollout time"
            ]
            else np.linspace(
                low,
                high,
                n_points
            )

        for parameter, (low, high)
        in parameters_dict.items()
    }

    x_values = ranges[parameter]
    prevented = []
    for value in x_values: # Vary one parameter while holding all others constant
        # Start from the baseline scenario
        test_potential_donor_rate = potential_donor_rate
        test_initial_ccp_activity = initial_ccp_activity
        test_minimum_usable_activity = minimum_usable_activity
        test_max_storage_age = max_storage_age
        test_dose = dose_volume
        test_donations_per_donor = donations_per_donor
        test_capacity = capacity_per_day
        test_A_max = A_max
        test_t_start = t_start
        test_rollout = T_rollout

        # Apply the test value to the selected parameter
        if parameter == "Potential donor rate":
            test_potential_donor_rate = value

        elif parameter == "Initial CCP activity":
                    test_initial_ccp_activity = value

        elif parameter == "Minimum usable activity":
            test_minimum_usable_activity = value

        elif parameter == "Max storage age":
            test_max_storage_age = value

        elif parameter == "Dose volume per nostril":
            # Convert µL per nostril to model units (L total dose)
            test_dose = value

        elif parameter == "Donations per donor":
            test_donations_per_donor = value

        elif parameter == "Maximum donations/day":
            test_capacity = value

        elif parameter == "Maximum adoption":
            test_A_max = value

        elif parameter == "Start time":
            test_t_start = value

        elif parameter == "Rollout time":
            test_rollout = value

        # Re-run the model with the modified parameter value
        results_sens = run_model_high_risk(
            H,
            I,
            variant_changes,
            initial_ccp_activity=test_initial_ccp_activity,
            minimum_usable_activity=test_minimum_usable_activity,
            max_storage_age=test_max_storage_age, #
            A_max=test_A_max, #
            capacity_per_day=test_capacity, #
            treatment_duration=treatment_duration,
            potential_donor_rate=test_potential_donor_rate,
            over_titre_donor_rate=over_titre_donor_rate,
            doses_per_patient_per_day=doses_per_patient_per_day,
            donation_volume=donation_volume,
            donations_per_donor=test_donations_per_donor,
            min_donation_interval=donation_interval,
            dose_volume=test_dose,
            delay_inf_to_hosp=delay_inf_to_hosp,
            t_start=test_t_start,
            T_rollout=test_rollout,
            window_start=window_start,
            window_end=window_end,
            debug=False
        )

        # Store outcome metrics for plotting
        prevented.append(
            np.sum(results_sens["H_prevented"])
        )

    # Total hospitalization reduction across the parameter range
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(
        x_values,
        prevented,
        marker="o"
    )
    ax.set_xlabel(parameter)
    ax.set_ylabel(
        "Total hospitalizations prevented"
    )
    ax.set_title(
        f"Sensitivity to {parameter}"
    )
    ax.set_xticks(x_values)
    ax.grid(alpha=0.3)
    format_axes(ax, False)
    st.pyplot(fig, width="stretch")
    plt.close(fig)
