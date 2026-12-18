# Input data

The data files are not included in this repository. Download them into this folder (`data_raw/`) under the
file names below, then run `python scripts/clean_data.py`, which writes `data_processed/cases_clean.csv` and
`data_processed/hospitalizations_clean.csv`. The versions used for the paper were downloaded between July and
December 2026.

| File | What it is used for | Source |
|---|---|---|
| `COVID19BE_HOSP.csv` | Daily new hospital admissions (calibration target) | Sciensano, https://epistat.sciensano.be/Data/COVID19BE_HOSP.csv |
| `COVID19BE_CASES_AGESEX.csv` | Confirmed cases by age (calibration) | Sciensano, https://epistat.sciensano.be/Data/COVID19BE_CASES_AGESEX.csv |
| `COVID19BE_MORT.csv` | COVID-19 deaths (validation) | Sciensano, https://epistat.sciensano.be/Data/COVID19BE_MORT.csv |
| `COVID19BE_VACC.csv` | Vaccine doses given per day (vaccination in the model) | Sciensano, https://epistat.sciensano.be/Data/COVID19BE_VACC.csv |
| `COVID19BE_codebook.pdf` | Description of the Sciensano files | https://epistat.sciensano.be/docs/COVID19BE_codebook.pdf |
| `sciensano_data_covid_variants.xlsx` | Share of each variant among sequenced samples (variant periods, calibration) | Sciensano: the data behind the figure "Proportion of identified variants" on the Epistat Variants page (https://epidata.sciensano.be/epistat/dashboard/#covid_variants), obtained from Sciensano on request and not public. Data requests go through the Health Data Agency. |
| `OWID_COVID.csv` | Stringency index of government measures (columns `country`, `date`, `stringency_index`) | Our World in Data, https://catalog.ourworldindata.org/garden/covid/latest/compact/compact.csv (the older copy, https://github.com/owid/covid-19-data/blob/master/public/data/owid-covid-data.csv, is no longer updated). The index is from the Oxford COVID-19 Government Response Tracker. |

Terms of use: Sciensano data may be used provided the source is cited (Epistat dashboard, Sciensano,
https://doi.org/10.25608/vy3q-h247). Our World in Data and the Oxford tracker publish under CC BY 4.0.
