# Forecasting antimicrobial use in animals to 2050

**WOAH International Datathon on Animal Health — Challenge 7 (ANIMUSE Global Database, 2014–2024)**

A reproducible Python pipeline that builds analysis tables from raw ANIMUSE exports, fits a Bayesian
hierarchical panel model of antimicrobial use (AMU) intensity (mg/kg), projects it to 2050 with explicit
reliability flags, clusters countries by level and trend, and cross-checks the trends with independent
time-series methods.

## What it does

| Stage | Output |
|---|---|
| Build T1 / T2 / T3 tables, ISO3 + WOAH-region join, QC | `t1_country_year_panel.csv`, `t2_…`, `t3_…` |
| Bayesian hierarchical model (PyMC) | `amu_bayesian_hierarchical_model.nc`, `figures/ppc.png` |
| Projections 2025–2050 (country, region, global) | `forecast_*.csv`, `figures/projection_*.png`, `figures/reliability_*.png` |
| Country clustering (level × partial-pooled trend) | `country_amu_clusters.csv`, `figures/elbow.png`, `figures/clusters.png` |
| ARIMA / Holt robustness check | `arima_ets_robustness_check.csv` |
| Global antimicrobial-class distribution | `global_class_*.csv`, `figures/class_*.png` |

## Methods in brief

- **Model:** `log(mg/kg) ~ year_c + (year_c || woah_region/country_name)`, Gaussian likelihood.
  Uncorrelated random intercepts and slopes for region and for country nested in region, so short or
  sparse country series borrow strength from their region (partial pooling). Weakly informative priors:
  slope ~ N(0, 1), intercept ~ N(0, 2), group SDs and residual SD ~ Exponential(1). Non-centred
  parameterisation for stable sampling.
- **Extrapolation reliability:** each projected row gets `extrapolation_ratio = years ahead of last
  observation / years observed`, flagged `reliable` (< 2×), `use with caution` (2–4×) or
  `unreliable - severe extrapolation` (> 4×). A capped forecast truncates each country at its last
  non-unreliable year.
- **Why not ML for the forecast:** tree-based models cannot extrapolate beyond the observed range and
  there are too few time points per country. ML (k-means) is used only for descriptive clustering.
- **Clustering labels** are derived from each cluster's own statistics, not from the arbitrary cluster
  number that k-means assigns on each run.
- **Robustness:** per-country ARIMA(1,1,0) with drift and Holt linear-trend smoothing (no pooling, no
  priors) on the same log scale; the share of countries whose trend direction agrees with the Bayesian
  slope is reported.

## Run it

```bash
pip install -r requirements.txt
python woah_amu_pipeline.py --raw-dir woah7_raw --out-dir woah7_processed
python woah_amu_pipeline.py --raw-dir woah7_raw --out-dir woah7_processed --skip-fit   # reuse saved posterior
```

Expected raw inputs in `--raw-dir`: `AMU_by_biomass_2014-2024.xlsx`, `Biomass_2014-2024.xlsx`,
`AMU_by_antibiotic_class.xlsx`, `country_code3.xlsx`. Useful flags: `--draws`, `--tune`, `--chains`,
`--target-accept`, `--k`, `--slope-definition`, `--check-country`.

## Data

The real inputs come from the WOAH ANIMUSE portal and are **not included** in this repository
(check the portal's terms of use before redistributing them). To try the pipeline without them,
generate synthetic files with the same structure:

```bash
python make_sample_data.py --out-dir sample_data
python woah_amu_pipeline.py --raw-dir sample_data --out-dir sample_output --k 3
```

The synthetic values are random and say nothing about any real country; they only exercise the code.

## Caveats worth stating up front

- The 2050 figures are a 26-year extrapolation from an 11-year window: read them as trajectories under a
  continuation-of-trend assumption, not point forecasts.
- The population-level trend is weak (its credible interval crosses zero); the signal is in the
  country and regional heterogeneity.
- Middle East has a single country, so its "regional" trend is that country's trend.
- Class-level data are global only; no country breakdown exists in the current export.
- Always check `max Rhat <= 1.01` and zero divergences (printed after fitting) before using results.
