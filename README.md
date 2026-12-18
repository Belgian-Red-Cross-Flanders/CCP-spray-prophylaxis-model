# Intranasal CCP prophylaxis model (Belgium, 2020–2023)

Agent-based model of the Belgian COVID-19 epidemic (Covasim 3.1.8) coupled to a model of an intranasal
convalescent plasma (CCP) supply chain: donors, donations, storage, variant matching and prophylaxis for
people aged 65 years or older.

Used in: *Modelling Potential Hospitalisation Reduction With Intranasal Convalescent Plasma Prophylaxis
During the Belgian COVID-19 Pandemic* (reference to be added once published).

## Structure

```
data_raw/          open data used (Sciensano, Our World in Data). The files are not redistributed:
                   data_raw/README.md says where to download each one and under which terms.
data_processed/    cleaned data, written by scripts/clean_data.py
scripts/
  covasim_simulation.py       Belgian epidemic + the CCP intervention (donors, queue, batches,
                              inventory, allocation, enrolment, treatment, protection)
  covasim_model_methods.py    cross-neutralisation table and helper functions
  covasim_calibration.py      calibration per dominant-variant period (Optuna)
  covasim_validation.py       validation against serosurveys and vaccine effectiveness (Appendix A)
  covasim_deaths_check.py     deaths validation
  covasim_vaccine_check.py    vaccination validation
  covasim_seasonality_test.py seasonality test reported in the appendix (not used in the model)
  covasim_figure_calibration.py, covasim_figures_supplement.py   appendix figures
  covasim_scenarios.py        scenario definitions (supply levels, protection grid, placebo) and runs
  clean_data.py               data_raw -> data_processed
  app.py, app_data.py         Streamlit app and the script that builds its data (outputs/app/)
  paper_analysis/             run_scenarios.py (all runs) and the tables and figures of the paper
outputs/                      only the outputs the paper, the appendix and the app need; the ~6,000
                              simulation runs themselves are too large for GitHub
```

## Reproduce

```
pip install -r requirements-model.txt        # the app alone needs only requirements.txt
python scripts/clean_data.py                    # data_raw -> data_processed
python scripts/covasim_calibration.py           # writes outputs/covasim/calibration/
python scripts/paper_analysis/run_scenarios.py  # all simulations; days of computing
python scripts/app_data.py                      # data of the app
python scripts/paper_analysis/v10_fig2.py       # and the other paper_analysis scripts
```

`run_scenarios.py --check` lists the cases and how many runs are still missing, so the runs can be done in
several sessions. Every analysis script reads `outputs/covasim/scenarios/v10/round9/` and writes its tables
and figures to `outputs/covasim/scenarios/v10/`.

The paper's epidemic is calibration round 9 and its scenario set is v10. Both are the defaults in
`covasim_scenarios.py`.

## App

`python -m streamlit run scripts/app.py` shows the precomputed scenarios. It does not run the model and
does not need Covasim, only the files in `outputs/app/`.

## Licence and contact

To be completed.
