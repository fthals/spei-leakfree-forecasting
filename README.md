# Leakage-free, persistence-referenced SPEI forecasting

Code for the paper

> Alisinanoğlu, F.; Haznedar, B.; Deger, İ.H.; Esit, M. *Leakage-Free, Persistence-Referenced SPEI
> Forecasting at Seven Stations in Türkiye: Comparing TimeXer, ANFIS and Deep Learning Baselines.*
> Water (submitted).

The code forecasts SPEI-3, SPEI-6 and SPEI-12 at lead times of 1, 3 and 6 months at seven stations of
the Turkish State Meteorological Service (MGM), 1950–2024. The index is calibrated on the training
period only (1950–2004), models are selected on 2005–2014 and tested on 2015–2024. It compares:

- **reference forecasts:** persistence, an accumulation-aware climatology (Clim-Acc) and ridge regression;
- **learning models:** univariate LSTM and ANFIS trained with five algorithms (BP, HB, SA, GA, PSO) from
  the same initial rule base; multivariate LSTM, PatchTST, iTransformer, TimeXer and ANFIS (HB, GA).

## What is in this repository, and what is not

| Included | Not included |
|---|---|
| All code for index calculation, data splits, models, training, evaluation, statistics, robustness analyses and figures | **The MGM station data.** They were obtained from MGM and cannot be redistributed (see [`data/README.md`](data/README.md)). |
| Station metadata (`data/stations.csv`: code, latitude, longitude, name) | Monthly series derived from the data (SPEI series, model forecasts) |
| Aggregated results behind the tables of the paper (`results/*.csv`: skill scores, test statistics, event counts) | |
| A generator of synthetic data and a smoke test, to check the code without the MGM data | |

## Installation

Python ≥ 3.11. Tested with Python 3.13, NumPy 2.5, SciPy 1.18, pandas 3.0, statsmodels 0.15,
PyTorch 2.15 (CPU) and matplotlib 3.11.

```bash
pip install -r requirements.txt
```

## Quick check with synthetic data

```bash
python3 tools/make_synthetic_data.py                     # writes data_synthetic/ (random series)
SPEI_DATA=data_synthetic python3 tools/smoke_test.py     # about 1–2 minutes on a CPU
```

The synthetic series only have a plausible seasonal cycle; results obtained with them have no meaning.

## Data

Place one CSV file per station in `data/`, named `<station code>_<name>.csv` (for example
`17030_Samsun.csv`), with the columns

| Column | Content |
|---|---|
| `Year`, `Month` | January 1950 – December 2024, 900 rows, no gaps |
| `P` | monthly total precipitation (mm) |
| `T` | monthly mean air temperature (°C) |

Other columns are ignored. Another folder can be given with `SPEI_DATA=/path/to/folder`; it must also
contain `stations.csv`. The data preparation of the paper (Section 2.1) is applied **before** this step:
blank precipitation entries were set to 0 mm following MGM advice, and three missing precipitation values
were filled with the calendar-month mean (Antalya January 1992, İzmir December 2015, Iğdır February 1957).
No temperature values were filled.

## Code overview (`src/`)

All scripts are run from inside `src/`. Results are written to `src/results_*` folders, figures to `figures/`.
Most run scripts take the number of worker processes as their first argument.

| Module | Purpose |
|---|---|
| `spei.py` | Thornthwaite PET and SPEI as in the R `SPEI` package (log-logistic, unbiased PWM); calibration on a reference period (`ref_mask`); truncation at ±3 |
| `dataset.py`, `mv_dataset.py` | Leakage-free univariate and multivariate datasets; splits by target month; PACF lag selection |
| `anfis.py` | First-order Sugeno ANFIS (FCM initialisation) and its training algorithms (BP, HB, SA, GA, PSO) |
| `deep_models.py` | iTransformer and TimeXer (official THUML code in `third_party/`), PatchTST, LSTM-MV; training with early stopping |
| `extra_baselines.py` | Clim-Acc and ridge regression |
| `rev_load.py`, `stats_rev.py` | Loading of all forecasts; metrics, moving-block bootstrap, Diebold–Mariano (HAC, HLN), Holm/BH |
| `events_rev.py` | Transition-based verification of drought onsets and terminations |

### Reproducing the paper

| Step | Command (from `src/`) | Paper |
|---|---|---|
| Univariate models, direct and persistence-anchored target | `python3 run.py 8` and `MODE=delta python3 run.py 8` | Sections 2.3, 3.2 |
| Multivariate models (tuning on validation, 10 seeds) | `python3 run_all_mv.py 8` | Section 3.2 |
| Clim-Acc and ridge regression | `python3 extra_baselines.py` | Section 2.5 |
| Main evaluation | `python3 rev_main.py` | Tables 3–6, S4–S6, S8 |
| Leave-one-station-out, issue-time and tail checks | `python3 rev_checks_loso_tail.py`, `python3 rev_checks_issue_time.py` | Table 7, Sections 2.3, 3.9 |
| Anchoring on Clim-Acc (10 / 5 seeds) | `NSEED=10 python3 anchor.py`, `PERIOD=2 NSEED=5 python3 anchor.py`, then `python3 rev_anchor_sel.py` and `python3 rev_anchor_sel.py 2` | Section 3.4, Table 8 |
| Input ablation | `python3 run_abl.py 8`, `python3 rev_abl.py` | Section 3.5, Table 9 |
| ANFIS-GA-MV rule analysis | `python3 rules.py 8` | Section 3.6 |
| Earlier test decade (2005–2014) | `python3 run_p2.py 8`, `python3 p2_extra.py`, `python3 rev_p2.py` | Section 3.7, Table 10 |
| Expanding-window retraining | `python3 expanding.py 8`, `python3 rev_expanding.py` | Section 3.7, Table 11 |
| Alternative index definitions | see below | Section 3.7, Table 12 |
| Drought events | `python3 rev_events.py`, `python3 rev_events_extra.py` | Section 3.8, Tables 13–14, S13–S14 |
| DM bandwidth k + h − 1 and tail checks | `python3 rev_checks_dm_tail.py ../src_noclip` | Table S12, Section 3.9 |
| Index checks, homogeneity, distributions | `python3 data_index_checks.py`, `python3 data_homogeneity.py`, `python3 data_distributions.py` | Sections 2.1, 3.1, Tables S2, S9, S10 |
| Computational cost | `python3 cost.py` | Table S7 |
| Figures | `figs_*.py`, `fig12_rev.py`, `fig_flowchart.py`, `ga_rev.py`, `report_extra.py` | Figures 1–13, S1–S7 |

`build_metrics.py`, `build_extra.py`, `analysis*.py`, `events.py` and `report*.py` build intermediate
tables used by some of the figure scripts.

### Alternative index definitions

Each variant is run from its own copy of the code, which reuses the hyperparameters selected in the main
experiment (`src/results_mv/tune`) but none of its forecasts:

```bash
for v in hot pe3 gev noclip; do
  mkdir -p src_$v/results_mv && cp src/*.py src_$v/ && cp -r src/results_mv/tune src_$v/results_mv/
done
(cd src_hot    && SPEI_HOT=1    python3 sens.py 8)   # Thornthwaite, T >= 26.5 °C formula
(cd src_pe3    && SPEI_DIST=pe3 python3 sens.py 8)   # Pearson III
(cd src_gev    && SPEI_DIST=gev python3 sens.py 8)   # generalised extreme value
(cd src_noclip && SPEI_CLIP=0   python3 sens.py 8)   # no truncation at ±3
cd src && python3 rev_sens.py main=. hot=../src_hot pe3=../src_pe3 gev=../src_gev noclip=../src_noclip
```

The same environment variable must be set for every script run in a variant folder, because the index is
recomputed from the raw data when it is loaded. In these variants Clim-Acc uses the same PET formula and
distribution as the index it is evaluated against.

### Environment variables

| Variable | Default | Effect |
|---|---|---|
| `SPEI_DATA` | `data/` | folder with the station files and `stations.csv` |
| `PERIOD` | `1` | `2`: earlier split (train 1950–1994, validation 1995–2004, test 2005–2014) |
| `MODE` | `level` | `run.py` only; `delta`: persistence-anchored target |
| `SPEI_HOT` | `0` | `1`: Thornthwaite formula for T ≥ 26.5 °C |
| `SPEI_DIST` | `glo` | `pe3` or `gev`: alternative distribution |
| `SPEI_CLIP` | `3` | truncation limit; `0` = no truncation |
| `NSEED` | `3` | number of seeds in `anchor.py` |

## Selected configurations

`results/selected_configs/` holds the configurations chosen on the validation period: look-back window
and size of every multivariate deep model, number of ANFIS rules (`*_anfis.json`, `univariate/clusters.json`)
and the validation errors of all candidates. Copying them to `src/results_mv/tune/`,
`src/results_p2/tune/` and `src/results_delta/clusters.json` (persistence-anchored univariate ANFIS) skips
the tuning and reproduces the configurations of the paper (Table S3).

## Results

`results/` contains the aggregated outputs of the analysis scripts for the paper (one row per model, task,
station or test). They contain no monthly data. Model names follow the paper; "Multi-model mean" is the mean of the 12 learning models (called
"Ensemble" inside the code). `sens_*.csv` refer to Table 12.

## Third-party code

`third_party/` contains unmodified files from the official implementations of
[iTransformer](https://github.com/thuml/iTransformer) (commit `c2426e6`) and
[Time-Series-Library](https://github.com/thuml/Time-Series-Library) (commit `4e938a1`, TimeXer), both
under the MIT licence (`third_party/LICENSE_*`).

## Citation

See [`CITATION.cff`](CITATION.cff). The citation will be updated when the paper is published.

## Licence

MIT, see [`LICENSE`](LICENSE).
