# Streamlit app: shows the precomputed scenarios of the paper. It does not run the model.
import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter
from io import BytesIO

from covasim_scenarios import (OPERATIONAL, OPERATIONAL_LABELS, PROTECTION_LEVELS, HAMSTER_CASE, FIXED,
                               scenario_id, scenario_params)


# HOW TO RUN (from the repository root): python -m streamlit run scripts/app.py
# The app does NOT run the model. It shows the precomputed scenarios of the paper from outputs/app/
# (made with: py scripts/app_data.py, from the full runs in outputs/covasim/scenarios/v10/round9/).

st.set_page_config(layout="wide")   # must be the first Streamlit call

APP_DIR = "outputs/app"
# Dates at which a new variant becomes dominant in Belgium (Sciensano)
VARIANT_DATES = {"Alpha": "2021-02-20", "Delta": "2021-06-29", "Omicron": "2021-12-31"}
VARIANT_NAMES = {"wild": "Ancestral", "alpha": "Alpha", "delta": "Delta", "omicron_like": "Omicron"}
VARIANT_COLORS = {"Ancestral": "#2a78d6", "Alpha": "#eb6834", "Delta": "#1baf7a", "Omicron": "#eda100"}
SUPPLY_COLORS = {"conservative": "#eb6834", "standard": "#7a4fc1", "optimistic": "#2a78d6"}
PSEV_COLORS = {0: "#86b6ef", 20: "#5598e7", 40: "#2a78d6", 60: "#1c5cab", 80: "#0d366b"}


## FUNCTIONS
#region
@st.cache_data
def load_impact():
    return pd.read_csv(f"{APP_DIR}/impact.csv")


@st.cache_data
def load_means():
    return pd.read_csv(f"{APP_DIR}/mean_daily.csv.gz", parse_dates=["date"])


@st.cache_data
def load_run(sid):
    """The representative run of one combination: daily series, deliveries and summary."""
    folder = f"{APP_DIR}/runs/{sid}"
    daily = pd.read_csv(f"{folder}/daily.csv.gz", parse_dates=["date"])
    delivered = pd.read_csv(f"{folder}/delivered.csv.gz", parse_dates=["date"])
    summary = json.load(open(f"{folder}/summary.json"))
    return daily, delivered, summary


def add_variant_lines(ax, start_date):
    """Draw vertical lines marking variant transitions."""
    ymax = ax.get_ylim()[1]
    for name, date in [("Ancestral", start_date)] + [(n, pd.Timestamp(d)) for n, d in VARIANT_DATES.items()]:
        ax.axvline(date, color="black", linestyle=":", linewidth=0.7, alpha=0.5)
        ax.text(date, ymax * 0.95, name, rotation=90, va="top", fontsize=5, alpha=0.5)


def smart_format(x, pos):
    """Format numbers for display with an appropriate number of decimals."""
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    elif (abs(x) >= 1) or (abs(x) == 0):
        return f"{x:.0f}"
    else:
        return f"{x:.2f}"


def format_axes(ax, months=True):
    """Apply consistent formatting to matplotlib axes."""
    ax.figure.subplots_adjust(left=0.20, right=0.97, bottom=0.22, top=0.92)
    if months:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.tick_params(axis="both", labelsize=6)
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_horizontalalignment("right")
    ax.xaxis.label.set_size(7)
    ax.yaxis.label.set_size(7)
    ax.yaxis.set_major_formatter(FuncFormatter(smart_format))
    ax.title.set_size(8)
    ax.margins(x=0)


def show(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def with_ci(value, lo, hi, fmt=",.0f", unit=""):
    return f"{value:{fmt}}{unit} (95% CI {lo:{fmt}} to {hi:{fmt}}{unit})"
#endregion


if not os.path.exists(f"{APP_DIR}/impact.csv"):
    st.error(f"No results found in {APP_DIR}/. Run: py scripts/app_data.py")
    st.stop()
impact = load_impact()
means = load_means()

# ------------------------------------------------------
st.title("High-Risk Population CCP Prophylaxis Model")
st.caption("Agent-based model (Covasim) of Belgium, March 2020 - June 2023: intranasal convalescent plasma (CCP) as "
           "prophylaxis for people aged 65 or older. Results are precomputed: choose a scenario in the sidebar.")

## SIDEBAR - scenario choice
#region
st.sidebar.header("Scenario")
operational = st.sidebar.selectbox("Supply assumptions", list(OPERATIONAL_LABELS),
                                   index=1, format_func=OPERATIONAL_LABELS.get)
pct = lambda x: f"{x:.0%}"
infection = st.sidebar.selectbox("Protection against infection (Pinf)", PROTECTION_LEVELS,
                                 index=PROTECTION_LEVELS.index(HAMSTER_CASE[0]), format_func=pct)
severity = st.sidebar.selectbox("Protection against severe disease (Psev)", PROTECTION_LEVELS,
                                index=PROTECTION_LEVELS.index(HAMSTER_CASE[1]), format_func=pct)
st.sidebar.caption("Defaults: central case based on the hamster model (Pinf 40%, Psev 60%).")
if (infection, severity) == (0.0, 0.0):
    st.sidebar.error("Choose some protection: 0% / 0% is a programme without any effect.")
    st.stop()
sid = scenario_id(operational, infection, severity)
row = impact[(impact.supply == operational) & (impact.pinf == round(infection * 100))
             & (impact.psev == round(severity * 100))].iloc[0]
p = scenario_params(operational, infection, severity)

st.sidebar.subheader("Parameters of this scenario")
params_table = pd.DataFrame({
    "Parameter": ["Protection against infection", "Protection against severe disease",
                  "Donor participation rate", "Over-titre donor rate",
                  "Donations per donor", "Maximum donations/day", "Maximum storage age (days)",
                  "Dose volume per nostril (µL)", "Maximum adoption", "Programme start time (days)",
                  "Adoption rollout time (days)", "Minimum cross-neutralisation", "First donation (min. days after infection)",
                  "Donation window (days after recovery)",
                  "Minimum interval between donations (days)", "Donation volume (L)",
                  "Doses per patient per day", "Treatment duration (days)"],
    "Value": [f"{p['infection_protection']:.0%}", f"{p['severity_protection']:.0%}",
              f"{p['potential_donor_rate']:.2f}",
              f"{p['over_titre_donor_rate']:.2f}", p["donations_per_donor"], p["capacity_per_day"],
              p["max_storage_age"], OPERATIONAL[operational]["dose_volume_ul"], f"{p['A_max']:.2f}",
              p["t_start"], p["T_rollout"], p["minimum_cross_neutralization"], p["window_start"], f"0-{p['window_end']}",
              p["min_donation_interval"], p["donation_volume"], p["doses_per_patient_per_day"],
              p["treatment_duration"]],
})
params_table["Value"] = params_table["Value"].astype(str)
st.sidebar.dataframe(params_table, hide_index=True, width="stretch")
st.sidebar.caption("Target population: everyone aged 65 or older.")
#endregion

tab_model, tab_compare, tab_glossary = st.tabs(["Results", "Scenario comparison", "Glossary"])

## GLOSSARY
#region
with tab_glossary:
    supply_table = pd.DataFrame({
        "Parameter": ["Donor participation rate", "Donations per donor", "Maximum donations/day",
                      "Maximum storage age (days)", "Dose volume per nostril (µL)", "Maximum adoption",
                      "Programme start time (days)", "Adoption rollout time (days)"],
        **{OPERATIONAL_LABELS[o]: [str(OPERATIONAL[o][k]) for k in
                                   ["potential_donor_rate", "donations_per_donor", "capacity_per_day", "max_storage_age",
                                    "dose_volume_ul", "A_max", "t_start", "T_rollout"]] for o in OPERATIONAL_LABELS},
    })
    st.markdown("""
## How the model works

The model is an **agent-based simulation** built with [Covasim](https://covasim.org): every simulated person
(agent) has an age, contacts at home, school, work and in the community, and can be infected, become
symptomatic, be hospitalised (in Covasim: "severe"), recover or die. The population has Belgium's age
structure; 100,000 agents represent the 11.6 million Belgians (1 agent ≈ 116 people). All results in the
app are scaled back to real people.

To check that 100,000 agents are enough, one run of the epidemic without CCP with 500,000 agents was compared
with 200 runs with 100,000 agents: its totals of infections, hospitalisations and deaths were within the range of
those runs (0.95 to 1.06 times their mean), and so were its daily hospital admissions almost throughout.

The epidemic runs from **6 March 2020 to 27 June 2023** with the ancestral strain, Alpha, Delta and an
Omicron-like variant. It is calibrated to Belgian hospital admissions (Sciensano): it reproduces the timing of the
waves and the total, but not every wave's height, so absolute numbers are indicative; percentages are more reliable.

### How the effect of CCP is measured

Each scenario was run 50 times with different random seeds (different chance courses of the same epidemic).
Covasim has a single random stream, so a run with CCP follows a different chance course from the run without CCP
as soon as the first person is treated: comparing them seed by seed would mix the effect of CCP with chance.
The effect is therefore measured against **placebo runs**: the same programme (same donors, stock and
deliveries) with plasma that protects almost nothing (1% against infection, 0% against severe disease).
The 600 placebo runs (200 per supply scenario, pooled) give the expected number of hospitalisations without an
effect of CCP; each scenario's 50 runs are compared with them (difference of means, Welch 95% confidence interval).
When the interval includes zero, the effect cannot be told apart from chance.

The plots of the supply chain over time show **one representative run** of the scenario: the run whose number
of hospitalisations prevented among people aged 65 or older is closest to the mean of the 50 runs. A day-by-day
mean of several runs would give curves that no run followed.

---

## Scenarios

A scenario combines a supply level with a level of protection against infection (Pinf) and a level of protection
against severe disease (Psev).

### Supply assumptions
""")
    st.dataframe(supply_table, hide_index=True, width="stretch")
    st.markdown(f"""
### How CCP protects

The protective effect of intranasal CCP in humans is unknown, so both protections are varied from 0% to 80% in steps of
20%. In the hamster model, medium-titre CCP left about 40% of exposed animals uninfected and reduced the viral load
in another 40%, so the central case is 40% against infection and 60% against severe disease.

- **Protection against infection (Pinf):** a treated person exposed to the virus is less likely to be infected.
  At 0%, CCP only reduces severity.
- **Protection against severe disease (Psev):** an infected treated person is less likely to be hospitalised.
  At 0%, CCP only blocks infection.

Blocking infection can also protect other people, because a treated person who is not infected cannot
pass the virus on. This indirect effect is part of the results.

---

## Clinical / biological parameters

### Variant cross-neutralisation matrix
How well plasma from infection with one variant (rows) neutralises another variant (columns):

|                |   Ancestral  |     Alpha    |     Delta    |     Omicron    |
|----------------|--------------|--------------|--------------|----------------|
|   Ancestral    |     1        |     0.66     |     0.79     |     0.22       |
|     Alpha      |     x        |     1        |     0.67     |     0.14       |
|     Delta      |     x        |     x        |     1        |     0.30       |
|     Omicron    |     x        |     x        |     x        |     1          |

Sullivan, D. J., et al. *Nature Communications* 13.1 (2022): 6478.
Dupont, L., et al. *Nature Microbiology* 6.11 (2021): 1433-1442.

Each unit of plasma is used against the variant circulating that day. Its cross-neutralisation (1 = same
variant) scales the protection: protection of a treated person = chosen protection × cross-neutralisation of the
delivered plasma (for both infection and severe disease). A person is protected only during their treatment course.

### Minimum cross-neutralisation
Units whose cross-neutralisation against the circulating variant falls below this value are discarded.
Set to 0 in all scenarios: all plasma is used, however poorly it matches, because measuring neutralisation of every
unit against a new variant is not routine for a blood service. A threshold of 0.5 is tested in a sensitivity analysis.

### Maximum storage age
Units older than this are discarded, however well they match.

---

## Treatment design

- **Dose volume per nostril:** volume per administration, given in both nostrils.
- **Doses per patient per day:** {FIXED['doses_per_patient_per_day']}.
- **Treatment duration:** {FIXED['treatment_duration']} days. A course is started only when there is stock for the whole
  course.
- When a course ends, the person goes back to the waiting list and can start a new course when stock allows.
  People who have never been treated start first; the remaining courses go to people treated before.

---

## Donors

- **Donor participation rate:** fraction of people who had a symptomatic infection and are willing to donate.
- **Over-titre donor rate ({FIXED['over_titre_donor_rate']}):** fraction of those whose plasma has enough antibodies.
- A new donor can donate from {FIXED['window_start']} days after infection until {FIXED['window_end']} days after
  recovery.
- **Donations per donor:** planned donations within that window, at least {FIXED['min_donation_interval']} days apart.
- **Maximum donations/day:** collection capacity. When more donors are due than capacity allows, the most
  recently infected donate first; the others try again the next day, until their window ends.
- **Donation volume:** {FIXED['donation_volume']} L per donation.

---

## Adoption

- **Target population:** everyone aged 65 or older.
- **Maximum adoption:** fraction of the target population that enrols in the programme.
- **Programme start time / adoption rollout time:** enrolment starts at the programme start time and grows linearly
  to the maximum over the adoption rollout time.
- Enrolled people wait until there is stock for a full course. Only enrolled people who are alive
  and not currently infected can start.

---

## Key outputs

- **Hospitalisations prevented:** mean hospitalisations of the 600 placebo runs minus mean hospitalisations of the
  scenario's 50 runs, with a 95% confidence interval.
- **Population 65+ reached:** people aged 65 or older who started at least one course / all people aged 65 or older.
- **Treatment courses delivered:** courses started over the whole period.
- **Waiting list:** enrolled, alive and not on a course.
- **On prophylaxis:** people within their {FIXED['treatment_duration']}-day course.
- **Available / remaining inventory:** stock (in treatment courses) before / after the day's allocation.
- **Discarded:** stock removed because it was too old or too poorly matched to the circulating variant.
- **Cross-neutralisation of delivered CCP:** mean cross-neutralisation (1 = matched) of the plasma delivered.
- **Supply-limited day:** a day when stock could not cover everyone waiting.
""")
#endregion

## SCENARIO COMPARISON
#region
with tab_compare:
    st.subheader("All scenarios compared with placebo")
    outcome = st.radio("Outcome", ["Aged 65 or older", "All ages", "Younger than 65"], horizontal=True)
    col = {"Aged 65 or older": "pct_65", "All ages": "pct_all", "Younger than 65": "pct_u65"}[outcome]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
    for ax, sup in zip(axes, OPERATIONAL_LABELS):
        D = impact[impact.supply == sup]
        for k, sev in enumerate(PSEV_COLORS):
            d = D[D.psev == sev].sort_values("pinf")
            ax.errorbar(d.pinf / 100 + (k - 2) * 0.012, d[col], yerr=[d[col] - d[f"{col}_lo"], d[f"{col}_hi"] - d[col]],
                        color=PSEV_COLORS[sev], lw=1.2, marker="o", ms=2.6, elinewidth=0.7, label=f"{sev / 100:.1f}")
        ax.axhline(0, color="#999", lw=0.6)
        ax.set_title(f"{OPERATIONAL_LABELS[sup]} supply\n{D.courses.mean() / 1e6:.1f} million courses delivered",
                     fontsize=8, loc="left")
        ax.set_xticks([0, .2, .4, .6, .8], ["0", "0.2", "0.4", "0.6", "0.8"])
        ax.set_xlabel("Pinf", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(axis="y", color="#e5e5e5", lw=0.5)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel(f"Hospitalisations prevented,\n{outcome.lower()} (%)", fontsize=8)
    axes[-1].legend(title="Psev", fontsize=7, title_fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    show(fig)
    st.caption("Mean of 50 runs per scenario compared with the mean of 600 placebo runs; bars = 95% confidence "
               "intervals. Points are shifted slightly sideways so that the intervals do not overlap.")
    table = impact.assign(
        Supply=impact.supply.map(OPERATIONAL_LABELS), Pinf=impact.pinf / 100, Psev=impact.psev / 100,
        **{"Prevented, 65+": impact.prev_65.round(-1), "65+ (%)": impact.pct_65.round(1),
           "65+ 95% CI": impact.pct_65_lo.round(1).astype(str) + " to " + impact.pct_65_hi.round(1).astype(str),
           "Prevented, all ages": impact.prev_all.round(-1), "All ages (%)": impact.pct_all.round(1),
           "All ages 95% CI": impact.pct_all_lo.round(1).astype(str) + " to " + impact.pct_all_hi.round(1).astype(str),
           "Courses delivered (millions)": (impact.courses / 1e6).round(2),
           "65+ reached (%)": (100 * impact.reached65).round(1)})
    st.dataframe(table.iloc[:, -12:], hide_index=True, width="stretch")
#endregion

## RESULTS OF THE CHOSEN SCENARIO
#region
with tab_model:
    daily, delivered, s = load_run(sid)
    dates = daily["date"]
    start_date = dates.iloc[0]
    M = means[means.sid == sid].set_index("date")
    P = means[means.sid == "placebo"].set_index("date")

    st.subheader(f"{OPERATIONAL_LABELS[operational]} supply, Pinf {infection:.0%}, Psev {severity:.0%}")
    st.markdown("**Hospitalisations prevented** (compared with placebo)")
    if row.prev_65_lo <= 0:
        st.warning("Among people aged 65 or older, the effect of this scenario cannot be told apart from chance "
                   "(the 95% confidence interval includes zero).")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Prevented, aged 65+", f"{row.prev_65:,.0f}")
        st.caption(with_ci(row.pct_65, row.pct_65_lo, row.pct_65_hi, ".1f", "%"))
    with col2:
        st.metric("Prevented, all ages", f"{row.prev_all:,.0f}")
        st.caption(with_ci(row.pct_all, row.pct_all_lo, row.pct_all_hi, ".1f", "%"))
    with col3:
        st.metric("65+ reached", f"{100 * row.reached65:.1f}%")
        st.caption(f"{row.courses / 1e6:.2f} million treatment courses delivered")
    st.caption(f"Mean of {row.n:.0f} runs compared with the mean of 600 placebo runs "
               f"({row.placebo_65:,.0f} hospitalisations among people aged 65 or older, {row.placebo_all:,.0f} at all ages). "
               "Under 65: " + with_ci(row.pct_u65, row.pct_u65_lo, row.pct_u65_hi, ".1f", "%") + ".")

    # Cumulative hospitalisations, means of the runs
    for c, who in [("hosp65_ccp", "aged 65 or older")]:
        fig, ax = plt.subplots(figsize=(6, 3))
        cp, cc = P[c].cumsum(), M[c].cumsum()
        ax.plot(cp.index, cp, color="black", linewidth=1.5, label="Placebo (mean of 600 runs)")
        ax.plot(cc.index, cc, color=SUPPLY_COLORS[operational], linewidth=1.5, label="With CCP (mean of 50 runs)")
        ax.fill_between(cc.index, cc, cp, where=cp >= cc, color="green", alpha=0.2, label="Prevented")
        ax.set_ylabel("Cumulative hospitalisations")
        ax.set_title(f"Cumulative hospitalisations, {who}")
        ax.legend(fontsize=5, loc="upper left")
        ax.grid(alpha=0.3)
        format_axes(ax)
        show(fig)

    # Hospitalisations 65+ by variant period, means of the runs
    period_names = ["Ancestral"] + list(VARIANT_DATES)
    bounds = [start_date] + [pd.Timestamp(d) for d in VARIANT_DATES.values()] + [dates.iloc[-1] + pd.Timedelta(days=1)]
    placebo_p, ccp_p = [], []
    for i in range(len(period_names)):
        mask = (P.index >= bounds[i]) & (P.index < bounds[i + 1])
        placebo_p.append(P.hosp65_ccp[mask].sum())
        ccp_p.append(M.hosp65_ccp[mask].sum())
    fig, ax = plt.subplots(figsize=(6, 3))
    x = np.arange(len(period_names))
    ax.bar(x - 0.2, placebo_p, width=0.4, color="#888", label="Placebo (mean of 600 runs)")
    ax.bar(x + 0.2, ccp_p, width=0.4, color=SUPPLY_COLORS[operational], label="With CCP (mean of 50 runs)")
    for i in range(len(period_names)):
        ax.text(x[i] + 0.2, ccp_p[i], f"{100 * (placebo_p[i] - ccp_p[i]) / placebo_p[i]:.1f}%",
                ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(period_names)
    ax.tick_params(axis="both", labelsize=6)
    ax.set_ylabel("Hospitalisations, aged 65+", fontsize=8)
    ax.set_title("Hospitalisations among people aged 65 or older by variant period (% = reduction)", fontsize=8)
    ax.legend(fontsize=6)
    ax.grid(alpha=0.3, axis="y")
    ax.yaxis.set_major_formatter(FuncFormatter(smart_format))
    plt.tight_layout()
    show(fig)
    st.caption("Means are compared with means, so the differences within a period include chance; "
               "only the totals above have confidence intervals.")

    st.markdown("---")
    st.subheader(f"Supply chain: representative run (seed {int(row.rep_seed)})")
    st.caption("The run whose number of hospitalisations prevented among people aged 65 or older is closest to the "
               "mean of the 50 runs.")

    # Reach of the target population
    fig, ax = plt.subplots(figsize=(6, 3))
    population, treated = s["high_risk_population"], s["cumulative_high_risk_treated"]
    not_reached = population - treated
    x = np.arange(3)
    ax.bar(x[0], population, color="tab:gray")
    ax.bar(x[1], -treated, bottom=population, color="tab:green")
    ax.bar(x[2], not_reached, color="tab:orange")
    ax.plot([x[0], x[1]], [population, population], color="gray", linestyle="--")
    ax.plot([x[1], x[2]], [not_reached, not_reached], color="gray", linestyle="--")
    ax.text(x[0], population * 1.01, f"{population:,.0f}", ha="center", fontsize=7)
    ax.text(x[1], population - treated / 2, f"-{treated:,.0f}", ha="center", va="center", fontsize=7,
            color="white")
    ax.text(x[2], not_reached * 1.01, f"{not_reached:,.0f}", ha="center", fontsize=7)
    ax.text(0.98, 0.95, f"{100 * s['high_risk_population_reached']:.1f}% reached\n{treated:,.0f} treated",
            transform=ax.transAxes, ha="right", va="top", bbox=dict(facecolor="white", alpha=0.9), fontsize=7)
    ax.set_ylim(0, 1.25 * population)
    ax.set_xticks(x)
    ax.set_xticklabels(["Population 65+", "Started at least\none course", "Never treated"], fontsize=7)
    ax.set_ylabel("Individuals", fontsize=8)
    ax.tick_params(axis="both", labelsize=6)
    ax.set_title("Reach of CCP prophylaxis in the population aged 65 or older", fontsize=8)
    ax.yaxis.set_major_formatter(FuncFormatter(smart_format))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    show(fig)

    # Demand vs treatment
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(dates, daily["waiting_list"], color="tab:red", label="Waiting list", linewidth=1.5)
    ax.plot(dates, daily["active_patients"], color="tab:blue", label="On prophylaxis", linewidth=1.5)
    ax.set_ylabel("Individuals")
    ax.set_title("Demand for CCP prophylaxis and people on a course")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    add_variant_lines(ax, start_date)
    format_axes(ax)
    show(fig)
    st.caption(f"Being 'on prophylaxis' means the person started a course within the last {p['treatment_duration']} days.")

    # Donor variant composition of delivered CCP
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.stackplot(dates, *[daily[f"delivered_{v}"] for v in VARIANT_NAMES],
                 labels=list(VARIANT_NAMES.values()), colors=[VARIANT_COLORS[n] for n in VARIANT_NAMES.values()])
    add_variant_lines(ax, start_date)
    ax.set_ylabel("Treatment courses started/day")
    ax.set_title("Donor variant of the delivered CCP", pad=20)
    ax.legend(ncol=4, fontsize=5, loc="lower center", bbox_to_anchor=(0.5, 1.02))
    ax.grid(alpha=0.3)
    format_axes(ax)
    show(fig)

    # Delivered plasma age / cross-neutralisation (point colour = donor variant, background = circulating variant)
    age_cn = st.radio("Display age or cross-neutralisation of the delivered plasma",
                      ["Age", "Cross-neutralisation"], horizontal=True)
    show_cn = age_cn == "Cross-neutralisation"
    fig, ax = plt.subplots(figsize=(6, 3))
    for i, name in enumerate(period_names):
        ax.axvspan(bounds[i], bounds[i + 1], color=VARIANT_COLORS[name], alpha=0.10)
    if len(delivered):
        colors = delivered["donor_variant"].map(lambda v: VARIANT_COLORS[VARIANT_NAMES[v]])
        ax.scatter(delivered["date"], delivered["cn" if show_cn else "age"], c=colors, s=0.2, alpha=0.2)
    for name, color in VARIANT_COLORS.items():
        ax.scatter([], [], c=color, label=name)
    if show_cn:
        ax.set_ylabel("Cross-neutralisation vs circulating variant")
        if p["minimum_cross_neutralization"] > 0:
            ax.axhline(y=p["minimum_cross_neutralization"], color="red", linestyle="--", linewidth=0.5,
                       label="Minimum cross-neutralisation")
    else:
        ax.set_ylabel("CCP age at delivery (days)")
    ax.set_title(f"Delivered CCP {age_cn.lower()}\nPoint colour = donor variant, background = circulating variant")
    ax.grid(alpha=0.3)
    add_variant_lines(ax, start_date)
    ax.legend(fontsize=5, loc="lower right")
    format_axes(ax)
    show(fig)

    # Cross-neutralisation of the delivered CCP
    fig, ax = plt.subplots(figsize=(6, 3))
    cn = daily["delivered_cn"].where(daily["delivered_courses"] > 0)   # days without delivery have no value (stored as 0)
    ax.plot(dates, cn, linewidth=0.5)
    ax.set_ylabel("Cross-neutralisation (1 = matched)")
    ax.set_ylim(0, 1.1)
    ax.set_title("Match of the delivered CCP to the circulating variant", pad=20)
    ax.grid(alpha=0.3)
    add_variant_lines(ax, start_date)
    format_axes(ax)
    show(fig)

    # Supply-chain table of the representative run
    report = pd.DataFrame({
        "Metric": [
            "Population 65+", "Individuals enrolled", "Individuals treated at least once", "Population 65+ reached",
            "Peak waiting list", "Waiting list at the end",
            "Participating donors", "Total donations", "Average donations per donor",
            "Treatment courses produced", "Treatment courses delivered", "Treatment courses discarded",
            "Remaining treatment courses", "Peak inventory (courses)", "Supply-limited days", "No-stock days",
            "Mean cross-neutralisation of delivered CCP",
        ],
        "Value": [
            f"{s['high_risk_population']:,.0f}", f"{s['total_enrollment']:,.0f}",
            f"{s['cumulative_high_risk_treated']:,.0f}", f"{100 * s['high_risk_population_reached']:.1f}%",
            f"{s['peak_waiting_high_risk']:,.0f}", f"{s['remaining_waiting_high_risk']:,.0f}",
            f"{s['participating_donors']:,.0f}", f"{s['donations_collected']:,.0f}",
            f"{s['average_donations_per_participating_donor']:.2f}",
            f"{s['courses_produced']:,.0f}", f"{s['courses_allocated']:,.0f}", f"{s['courses_discarded']:,.0f}",
            f"{s['courses_remaining']:,.0f}", f"{daily['remaining_courses'].max():,.0f}",
            f"{s['supply_limited_days']:.0f}", f"{s['no_stock_days']:.0f}", f"{s['mean_delivered_cn']:.3f}",
        ],
    })
    st.dataframe(report, width="stretch", hide_index=True)

    # Excel export
    effect = pd.DataFrame({"Metric": ["Hospitalisations prevented, 65+", "95% CI low", "95% CI high", "Reduction 65+ (%)",
                                      "Hospitalisations prevented, all ages", "95% CI low", "95% CI high",
                                      "Reduction all ages (%)", "Runs", "Placebo runs"],
                           "Value": [row.prev_65, row.prev_65_lo, row.prev_65_hi, row.pct_65, row.prev_all,
                                     row.prev_all_lo, row.prev_all_hi, row.pct_all, row.n, 600]})
    means_export = pd.DataFrame({"Date": M.index, "Placebo hospitalisations": P.hosp_ccp.values,
                                 "Hospitalisations with CCP": M.hosp_ccp.values,
                                 "Placebo hospitalisations 65+": P.hosp65_ccp.values,
                                 "Hospitalisations 65+ with CCP": M.hosp65_ccp.values})
    excel_buffer = BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        params_table.to_excel(writer, sheet_name="Parameters", index=False)
        effect.to_excel(writer, sheet_name="Effect vs placebo", index=False)
        means_export.to_excel(writer, sheet_name="Daily means", index=False)
        daily.to_excel(writer, sheet_name="Representative run", index=False)
    excel_buffer.seek(0)
    st.download_button(label="Download results (Excel)", data=excel_buffer, file_name=f"ccp_results_{sid}.xlsx",
                       mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       key="download_results")
#endregion
