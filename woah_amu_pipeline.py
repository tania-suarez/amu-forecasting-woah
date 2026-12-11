#!/usr/bin/env python3
"""
Forecasting antimicrobial use (AMU) in animals to 2050
WOAH International Datathon on Animal Health — Challenge 7 (ANIMUSE database)

Python port of the original R pipeline (WOAH.R). Stages:

  1. Build analysis tables from raw ANIMUSE exports
       T1  country-year AMU intensity (mg/kg)
       T2  country-year-species biomass
       T3  global year-class AMU
  2. QC checks
  3. Bayesian hierarchical panel model (PyMC), replacing brms:
       log(mg/kg) ~ year_c + (year_c || woah_region/country_name)
  4. Convergence diagnostics + posterior predictive check
  5. Projections to 2050 (country / region / global) with an
     extrapolation-ratio reliability flag
  6. Descriptive clustering of countries (level x partial-pooled trend)
  7. Independent robustness check (per-country ARIMA + Holt vs. Bayesian slope)
  8. Global antimicrobial-class distribution

Usage
-----
    python woah_amu_pipeline.py --raw-dir woah7_raw --out-dir woah7_processed
    python woah_amu_pipeline.py --skip-fit        # reuse a saved posterior
"""
from __future__ import annotations

import argparse
import re
import unicodedata
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are written to disk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent   # default data/output folders live next to this script
SEED = 2026
BASE_YEAR = 2019            # year_c = year - BASE_YEAR
FUTURE_YEARS = np.arange(2025, 2051)
NAME_ALIASES = {"VIET NAM": "VIETNAM"}  # add more if new unmatched names turn up
MODEL_FILE = "amu_bayesian_hierarchical_model.nc"

RELIABLE = "reliable"
CAUTION = "use with caution"
UNRELIABLE = "unreliable - severe extrapolation"


# ============================================================
# Helpers
# ============================================================
def clean_names(df: pd.DataFrame) -> pd.DataFrame:
    """snake_case column names (equivalent of janitor::clean_names)."""

    def _clean(col: str) -> str:
        s = unicodedata.normalize("NFKD", str(col)).encode("ascii", "ignore").decode()
        return re.sub(r"[^0-9a-zA-Z]+", "_", s.strip().lower()).strip("_")

    return df.rename(columns=_clean)


def normalize_country(s: pd.Series) -> pd.Series:
    """Trim + upper-case + apply known aliases."""
    return s.astype(str).str.strip().str.upper().replace(NAME_ALIASES)


def section(title: str) -> None:
    print(f"\n{'=' * 64}\n{title}\n{'=' * 64}")


def save_fig(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ============================================================
# 0-4. Table construction
# ============================================================
def load_iso3_lookup(raw_dir: Path) -> pd.DataFrame:
    """country_code3.xlsx, sheet 'Hoja1': country_iso3, country_name, woah_region.

    Note: Chinese Taipei and mainland China share iso3 'CHN' by design — harmless
    because joins use country_name, but beware if you ever join on country_iso3.
    """
    lookup = clean_names(pd.read_excel(raw_dir / "country_code3.xlsx", sheet_name="Hoja1"))
    lookup["country_name"] = (
        lookup["country_name"].astype(str).str.replace("_", " ", regex=False).str.upper().str.strip()
    )
    if lookup["country_name"].duplicated().any():
        warnings.warn("Duplicated country_name in ISO3 lookup: joins will duplicate rows.")
    return lookup


def build_t1(raw_dir: Path) -> pd.DataFrame:
    """T1 — country-year AMU intensity (mg/kg), footer rows removed."""
    raw = clean_names(pd.read_excel(raw_dir / "AMU_by_biomass_2014-2024.xlsx", sheet_name="Export"))
    raw["year"] = pd.to_numeric(raw["year"], errors="coerce")
    member = raw["woah_member"].astype("string")

    keep = (
        raw["year"].notna()
        & (member != "Total").fillna(False)
        & ~member.str.contains(r"^Filtros aplicados", regex=True).fillna(False)
    )
    raw = raw.loc[keep]

    t1 = pd.DataFrame(
        {
            "country_name": normalize_country(raw["woah_member"]),
            "year": raw["year"].astype(int),
            "mgkg_unadjusted": pd.to_numeric(raw["mg_kg_non_adjusted_by_reported_coverage"], errors="coerce"),
            "mgkg_adjusted": pd.to_numeric(raw["mg_kg_adjusted_by_reported_coverage"], errors="coerce"),
        }
    )
    # log of non-positive values -> NaN (R would give -Inf/NaN; both are excluded from the model)
    t1["log_mgkg_adjusted"] = np.log(t1["mgkg_adjusted"].where(t1["mgkg_adjusted"] > 0))

    years_reported = (
        t1.groupby("country_name")["year"].nunique().rename("n_years_reported").reset_index()
    )
    t1 = t1.merge(years_reported, on="country_name", how="left")
    t1["is_core_series"] = t1["n_years_reported"] >= 8   # diagnostic / sensitivity subset
    t1["year_c"] = t1["year"] - BASE_YEAR                # centered year for modelling
    return t1.reset_index(drop=True)


def build_t2(raw_dir: Path) -> pd.DataFrame:
    """T2 — country-year-species biomass (already long format)."""
    raw = clean_names(pd.read_excel(raw_dir / "Biomass_2014-2024.xlsx", sheet_name="Export"))
    raw["year"] = pd.to_numeric(raw["year"], errors="coerce")
    raw = raw.loc[raw["year"].notna()]
    return pd.DataFrame(
        {
            "country_name": normalize_country(raw["oie_region_en_hierarchy_country"]),
            "year": raw["year"].astype(int),
            "species": raw["animal_category"],
            "data_source": raw["data_source"],
            "species_biomass_kg": pd.to_numeric(raw["calculated_biomass_kg"], errors="coerce"),
        }
    ).reset_index(drop=True)


def biomass_totals(t2: pd.DataFrame) -> pd.DataFrame:
    """Country-year biomass totals + completeness (share of the known taxa reported)."""
    n_taxa_total = t2["species"].nunique()  # should be 14
    totals = (
        t2.groupby(["country_name", "year"])
        .agg(
            total_biomass_kg=("species_biomass_kg", lambda x: x.sum(skipna=True)),
            n_species_reported=("species", "nunique"),
        )
        .reset_index()
    )
    totals["biomass_completeness"] = totals["n_species_reported"] / n_taxa_total
    return totals


def build_t3(raw_dir: Path) -> pd.DataFrame:
    """T3 — GLOBAL year-class AMU (no country dimension). Header is on row 3."""
    raw = clean_names(
        pd.read_excel(raw_dir / "AMU_by_antibiotic_class.xlsx", sheet_name="Sheet1", skiprows=2)
    )
    raw["year"] = pd.to_numeric(raw["year"], errors="coerce")
    raw = raw.loc[raw["year"].notna()]
    t3 = pd.DataFrame(
        {
            "year": raw["year"].astype(int),
            "antimicrobial_class": raw["antimicrobial_classes"],
            "class_amu_kg": pd.to_numeric(raw["kilograms"], errors="coerce"),
        }
    )
    t3["class_share_global"] = t3["class_amu_kg"] / t3.groupby("year")["class_amu_kg"].transform(
        lambda x: x.sum(skipna=True)
    )
    return t3.reset_index(drop=True)


def build_tables(raw_dir: Path, out_dir: Path):
    iso3 = load_iso3_lookup(raw_dir)
    t1 = build_t1(raw_dir)
    t2 = build_t2(raw_dir)
    t3 = build_t3(raw_dir)

    t1_final = (
        t1.merge(biomass_totals(t2), on=["country_name", "year"], how="left")
        .merge(iso3, on="country_name", how="left")
    )
    t2 = t2.merge(iso3, on="country_name", how="left")

    unmatched = t1_final.loc[t1_final["country_iso3"].isna(), "country_name"].drop_duplicates()
    if len(unmatched):
        print("Unmatched country names after ISO3 join (add to NAME_ALIASES):")
        print(unmatched.to_string(index=False))
    else:
        print("All country names matched to ISO3/region successfully.")

    t1_final.to_csv(out_dir / "t1_country_year_panel.csv", index=False)
    t2.to_csv(out_dir / "t2_country_year_species_biomass.csv", index=False)
    t3.to_csv(out_dir / "t3_global_year_class_amu.csv", index=False)
    print(f"Done. T1 rows: {len(t1_final)} | T2 rows: {len(t2)} | T3 rows: {len(t3)}")
    return t1_final, t2, t3


def run_qc(t1_final: pd.DataFrame) -> None:
    section("QC checks")
    countries = t1_final.drop_duplicates("country_name")
    print("Core-series (>=8 yrs) countries:\n", countries["is_core_series"].value_counts(), sep="")
    print(
        "\nCore-series countries per WOAH region:\n",
        countries.loc[countries["is_core_series"], "woah_region"].value_counts(),
        sep="",
    )
    bad = t1_final.loc[(t1_final["mgkg_adjusted"] <= 0) | (t1_final["mgkg_adjusted"] > 1000)]
    print(f"\nNon-positive or implausible (>1000) mg/kg rows: {len(bad)}")
    if len(bad):
        print(bad[["country_name", "year", "mgkg_adjusted"]].to_string(index=False))
    comp = t1_final["biomass_completeness"]
    print(
        f"\nBiomass completeness — min: {comp.min():.2f}, median: {comp.median():.2f}"
        "  (low completeness = unreliable mg/kg denominator)"
    )
    print("\nAll countries per WOAH region:\n", countries["woah_region"].value_counts(), sep="")


# ============================================================
# 5. Bayesian hierarchical model
# ============================================================
def prepare_model_data(t1_final: pd.DataFrame) -> pd.DataFrame:
    """Full panel (NOT restricted to core series); drop rows the model cannot use."""
    df = t1_final.loc[
        np.isfinite(t1_final["log_mgkg_adjusted"]) & t1_final["woah_region"].notna()
    ].copy()
    return df.reset_index(drop=True)


def make_index(df: pd.DataFrame):
    """Explicit region/country integer indices (no string parsing of identifiers)."""
    regions = sorted(df["woah_region"].unique())
    groups = (
        df[["country_name", "woah_region"]]
        .drop_duplicates()
        .sort_values(["woah_region", "country_name"])
        .reset_index(drop=True)
    )
    countries = groups["country_name"].tolist()
    country_region_idx = pd.Categorical(groups["woah_region"], categories=regions).codes
    obs_region_idx = pd.Categorical(df["woah_region"], categories=regions).codes
    obs_country_idx = pd.Categorical(df["country_name"], categories=countries).codes
    return regions, countries, country_region_idx, obs_region_idx, obs_country_idx


def fit_model(df, draws, tune, chains, cores, target_accept, max_treedepth):
    """
    log_mgkg ~ year_c + (year_c || woah_region/country_name)  [uncorrelated slopes/intercepts]

    Non-centred parameterisation; weakly informative priors as in the brms version:
      slope ~ N(0,1), Intercept ~ N(0,2), group sds ~ Exponential(1), sigma ~ Exponential(1)
    """
    import pymc as pm

    regions, countries, c_reg, r_obs, c_obs = make_index(df)
    coords = {"region": regions, "country": countries, "obs": np.arange(len(df))}

    with pm.Model(coords=coords) as model:
        year_c = pm.Data("year_c", df["year_c"].to_numpy(float), dims="obs")

        intercept = pm.Normal("intercept", 0, 2)
        slope = pm.Normal("slope", 0, 1)

        sd_int_reg = pm.Exponential("sd_int_region", 1)
        sd_slp_reg = pm.Exponential("sd_slope_region", 1)
        sd_int_cty = pm.Exponential("sd_int_country", 1)
        sd_slp_cty = pm.Exponential("sd_slope_country", 1)

        u_reg = pm.Deterministic(
            "u_region", sd_int_reg * pm.Normal("z_u_region", 0, 1, dims="region"), dims="region"
        )
        v_reg = pm.Deterministic(
            "v_region", sd_slp_reg * pm.Normal("z_v_region", 0, 1, dims="region"), dims="region"
        )
        u_cty = pm.Deterministic(
            "u_country", sd_int_cty * pm.Normal("z_u_country", 0, 1, dims="country"), dims="country"
        )
        v_cty = pm.Deterministic(
            "v_country", sd_slp_cty * pm.Normal("z_v_country", 0, 1, dims="country"), dims="country"
        )

        mu = (
            intercept + u_reg[r_obs] + u_cty[c_obs]
            + (slope + v_reg[r_obs] + v_cty[c_obs]) * year_c
        )
        sigma = pm.Exponential("sigma", 1)
        pm.Normal("log_mgkg_obs", mu, sigma, observed=df["log_mgkg_adjusted"].to_numpy(float), dims="obs")

        step = pm.NUTS(target_accept=target_accept, max_treedepth=max_treedepth)
        idata = pm.sample(
            draws=draws, tune=tune, chains=chains, cores=cores,
            step=step, random_seed=SEED, progressbar=True,
        )
        pm.sample_posterior_predictive(idata, extend_inferencedata=True, random_seed=SEED)
    return idata


def convergence_checks(idata, df, fig_dir: Path) -> None:
    """Rhat / ESS / divergences + posterior predictive check."""
    import arviz as az

    section("Convergence diagnostics")
    params = ["intercept", "slope", "sd_int_region", "sd_slope_region",
              "sd_int_country", "sd_slope_country", "sigma"]
    summ = az.summary(idata, var_names=params)
    print(summ.to_string())
    rhat_max = float(summ["r_hat"].max())
    n_div = int(np.asarray(idata.sample_stats["diverging"]).sum())
    print(f"\nmax Rhat = {rhat_max:.3f} (want <= 1.01) | divergent transitions = {n_div}")
    if rhat_max > 1.01 or n_div > 0:
        print("WARNING: raise --target-accept (e.g. 0.999) or --draws and refit before trusting results.")

    # posterior predictive check: observed density vs. 100 replicated datasets
    try:
        yrep = _stack(idata.posterior_predictive["log_mgkg_obs"])  # (sample, obs)
    except (KeyError, AttributeError):
        print("No posterior predictive draws stored — skipping PPC plot.")
        return
    rng = np.random.default_rng(SEED)
    pick = rng.choice(yrep.shape[0], size=min(100, yrep.shape[0]), replace=False)
    y = df["log_mgkg_adjusted"].to_numpy(float)
    grid = np.linspace(min(y.min(), yrep.min()) - 0.5, max(y.max(), yrep.max()) + 0.5, 300)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i in pick:
        ax.plot(grid, gaussian_kde(yrep[i])(grid), color="steelblue", alpha=0.08)
    ax.plot(grid, gaussian_kde(y)(grid), color="black", lw=2, label="observed")
    ax.plot([], [], color="steelblue", label="posterior predictive")
    ax.set(title="Posterior predictive check", xlabel="log(mg/kg, adjusted)", ylabel="density")
    ax.legend(frameon=False)
    save_fig(fig, fig_dir / "ppc.png")


def _stack(da) -> np.ndarray:
    """(chain, draw, ...) -> (sample, ...) numpy array."""
    return da.stack(sample=("chain", "draw")).transpose("sample", ...).values


class Posterior:
    """Posterior draws as arrays, plus linear-predictor helpers for each pooling level."""

    def __init__(self, idata):
        p = idata.posterior
        self.a, self.b = _stack(p["intercept"]), _stack(p["slope"])
        self.ur, self.vr = _stack(p["u_region"]), _stack(p["v_region"])
        self.uc, self.vc = _stack(p["u_country"]), _stack(p["v_country"])
        self.regions = list(p["u_region"].coords["region"].values)
        self.countries = list(p["u_country"].coords["country"].values)

    def mu(self, year_c, region_idx=None, country_idx=None, level="country") -> np.ndarray:
        """
        Expected log(mg/kg), shape (sample, n_rows) — equivalent of posterior_epred():
          country : population + region + country effects     (re_formula = NULL)
          region  : population + region effects only          (re_formula = ~(year_c || region))
          global  : population-level only                     (re_formula = NA)
        """
        t = np.asarray(year_c, float)[None, :]
        a, b = self.a[:, None], self.b[:, None]
        if level == "global":
            return a + b * t
        r = np.asarray(region_idx)
        if level == "region":
            return a + self.ur[:, r] + (b + self.vr[:, r]) * t
        c = np.asarray(country_idx)
        return a + self.ur[:, r] + self.uc[:, c] + (b + self.vr[:, r] + self.vc[:, c]) * t


def summarize_draws(mu: np.ndarray) -> dict:
    lo, med, hi = np.quantile(mu, [0.025, 0.5, 0.975], axis=0)
    return {
        "median_log_mgkg": med, "lower_log_mgkg": lo, "upper_log_mgkg": hi,
        "median_mgkg": np.exp(med), "lower_mgkg": np.exp(lo), "upper_mgkg": np.exp(hi),
    }


# ============================================================
# 6. Projections to 2050
# ============================================================
def project_country(post: Posterior, df: pd.DataFrame) -> pd.DataFrame:
    """Each country's own trend (full random effects), 2025-2050, with reliability flag.

    Extrapolation ratio = years ahead of the last observed year / years observed:
      < 2x moderate | 2-4x use with caution | > 4x severe extrapolation.
    """
    grid = (
        df[["country_name", "country_iso3", "woah_region"]].drop_duplicates()
        .merge(pd.DataFrame({"year": FUTURE_YEARS}), how="cross")
        .reset_index(drop=True)
    )
    grid["year_c"] = grid["year"] - BASE_YEAR

    c_idx = pd.Categorical(grid["country_name"], categories=post.countries).codes
    r_idx = pd.Categorical(grid["woah_region"], categories=post.regions).codes
    mu = post.mu(grid["year_c"], r_idx, c_idx, level="country")
    fc = pd.concat([grid, pd.DataFrame(summarize_draws(mu))], axis=1)

    observed = (
        df.groupby("country_name")
        .agg(n_years_observed=("year", "size"), last_year_observed=("year", "max"))
        .reset_index()
    )
    fc = fc.merge(observed, on="country_name", how="left")
    fc["years_ahead"] = fc["year"] - fc["last_year_observed"]
    fc["extrapolation_ratio"] = fc["years_ahead"] / fc["n_years_observed"]
    fc["reliability_flag"] = np.select(
        [fc["extrapolation_ratio"] < 2, fc["extrapolation_ratio"] < 4],
        [RELIABLE, CAUTION],
        default=UNRELIABLE,
    )
    return fc


def cap_at_reliable_horizon(fc: pd.DataFrame) -> pd.DataFrame:
    """Truncate each country at its last year not flagged 'unreliable' (keeps reliable + caution)."""
    max_ok = (
        fc.loc[fc["reliability_flag"] != UNRELIABLE]
        .groupby("country_name")["year"].max().rename("max_reliable_year").reset_index()
    )
    capped = fc.merge(max_ok, on="country_name", how="left")
    return capped.loc[capped["year"] <= capped["max_reliable_year"]].reset_index(drop=True)


def project_region(post: Posterior, df: pd.DataFrame) -> pd.DataFrame:
    """'Typical country in the region' trend (country deviation marginalised out)."""
    grid = pd.DataFrame({"woah_region": post.regions}).merge(
        pd.DataFrame({"year": FUTURE_YEARS}), how="cross"
    )
    grid["year_c"] = grid["year"] - BASE_YEAR
    r_idx = pd.Categorical(grid["woah_region"], categories=post.regions).codes
    mu = post.mu(grid["year_c"], r_idx, level="region")
    fc = pd.concat([grid, pd.DataFrame(summarize_draws(mu))], axis=1)
    # caveat travels with the table: Middle East's "regional" trend is a single country
    counts = df.drop_duplicates("country_name")["woah_region"].value_counts()
    fc["n_countries_in_region"] = fc["woah_region"].map(counts).astype("Int64")
    return fc


def project_global(post: Posterior) -> pd.DataFrame:
    """Population-level trend only — weak summary: its 95% CI crossed zero in-sample."""
    grid = pd.DataFrame({"year": FUTURE_YEARS})
    grid["year_c"] = grid["year"] - BASE_YEAR
    mu = post.mu(grid["year_c"], level="global")
    return pd.concat([grid, pd.DataFrame(summarize_draws(mu))], axis=1)


def plot_country_projection(df, fc, country, path: Path) -> None:
    """Observed points + projected median and 95% interval."""
    obs = df.loc[df["country_name"] == country]
    proj = fc.loc[fc["country_name"] == country]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(proj["year"], proj["lower_mgkg"], proj["upper_mgkg"], color="steelblue", alpha=0.2)
    ax.plot(proj["year"], proj["median_mgkg"], color="steelblue")
    ax.scatter(obs["year"], obs["mgkg_adjusted"], color="black", zorder=3)
    ax.set(title=f"Observed vs projected mg/kg — {country}", xlabel="Year", ylabel="mg/kg")
    save_fig(fig, path)


def plot_reliability(fc, country, path: Path) -> None:
    """Full series, with ribbon opacity and line style fading as reliability drops."""
    d = fc.loc[fc["country_name"] == country].sort_values("year")
    alpha = {RELIABLE: 0.35, CAUTION: 0.18, UNRELIABLE: 0.06}
    style = {RELIABLE: "-", CAUTION: "--", UNRELIABLE: ":"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for flag in (RELIABLE, CAUTION, UNRELIABLE):
        # include the preceding year so adjacent segments join without a gap
        seg = d.loc[(d["reliability_flag"] == flag) | (d["reliability_flag"].shift(-1) == flag)]
        if seg.empty:
            continue
        ax.fill_between(seg["year"], seg["lower_mgkg"], seg["upper_mgkg"],
                        color="steelblue", alpha=alpha[flag], linewidth=0)
        ax.plot(seg["year"], seg["median_mgkg"], color="steelblue", ls=style[flag], lw=1.8, label=flag)
    ax.set(title=f"Projected mg/kg by reliability — {country}", xlabel="Year", ylabel="mg/kg")
    ax.legend(title="Reliability", frameon=False)
    save_fig(fig, path)


# ============================================================
# 7. Clustering (descriptive, NOT forecasting)
# ============================================================
def country_slopes_table(post: Posterior, df: pd.DataFrame, definition: str) -> pd.DataFrame:
    """
    Partial-pooled intercept/slope per country, built from known (country, region) pairs
    — no string parsing of identifiers.

      total        : population + region + country effects (consistent with the country forecasts)
      country_only : population + country effects (what brms::coef() returns for the
                     `woah_region:country_name` grouping factor)
    """
    pairs = df[["country_name", "woah_region"]].drop_duplicates().reset_index(drop=True)
    c = pd.Categorical(pairs["country_name"], categories=post.countries).codes
    r = pd.Categorical(pairs["woah_region"], categories=post.regions).codes
    slope_total = (post.b[:, None] + post.vr[:, r] + post.vc[:, c]).mean(axis=0)
    slope_cty = (post.b[:, None] + post.vc[:, c]).mean(axis=0)
    icpt_total = (post.a[:, None] + post.ur[:, r] + post.uc[:, c]).mean(axis=0)
    icpt_cty = (post.a[:, None] + post.uc[:, c]).mean(axis=0)
    use_total = definition == "total"
    out = pairs.assign(
        intercept_log_mgkg=icpt_total if use_total else icpt_cty,
        slope_log_mgkg=slope_total if use_total else slope_cty,
        slope_total=slope_total,
        slope_country_only=slope_cty,
    )
    return out


def cluster_countries(df, slopes, k_chosen, fig_dir: Path, out_dir: Path) -> pd.DataFrame:
    section("Clustering high/low AMU countries")
    level = (
        df.groupby("country_name")["mgkg_adjusted"]
        .agg(mean_mgkg="mean", sd_mgkg="std", n_years_observed="size").reset_index()
    )
    cluster_input = slopes.merge(level, on="country_name", how="left")
    cluster_input = cluster_input.loc[cluster_input["mean_mgkg"].notna()].reset_index(drop=True)
    print(f"Countries in clustering input: {len(cluster_input)}")

    feats = pd.DataFrame(
        {"mean_log_mgkg": np.log(cluster_input["mean_mgkg"]), "slope": cluster_input["slope_log_mgkg"]}
    )
    X = ((feats - feats.mean()) / feats.std(ddof=1)).to_numpy()   # z-scores, same as R scale()

    # elbow
    ks = np.arange(1, 9)
    wss = [KMeans(n_clusters=int(k), n_init=25, random_state=SEED).fit(X).inertia_ for k in ks]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, wss, "o-")
    ax.set(title="Elbow plot — pick k where the drop flattens", xlabel="Number of clusters (k)",
           ylabel="Total within-cluster sum of squares")
    save_fig(fig, fig_dir / "elbow.png")

    km = KMeans(n_clusters=k_chosen, n_init=25, random_state=SEED).fit(X)
    cluster_input["cluster"] = km.labels_ + 1

    # Labels derived from each cluster's own statistics — cluster numbers are arbitrary per run.
    summ = (
        cluster_input.assign(log_level=np.log(cluster_input["mean_mgkg"]))
        .groupby("cluster")
        .agg(n=("country_name", "size"), mean_level=("log_level", "mean"),
             mean_slope=("slope_log_mgkg", "mean"))
        .reset_index()
    )
    summ["cluster_label"] = np.select(
        [
            summ["n"] == 1,
            summ["mean_level"] == summ["mean_level"].max(),
            (summ["mean_level"] == summ["mean_level"].min()) & (summ["mean_slope"] < 0),
        ],
        ["Abrupt decline (outlier case)", "High and stable/rising", "Low and declining"],
        default="Mid-level, stable",
    )
    print(summ.to_string(index=False))
    cluster_input = cluster_input.merge(summ[["cluster", "cluster_label"]], on="cluster", how="left")

    cuba = cluster_input.loc[cluster_input["country_name"] == "CUBA",
                             ["country_name", "cluster", "cluster_label"]]
    if len(cuba):
        print("\nSanity check — Cuba:\n", cuba.to_string(index=False), sep="")

    # level vs trend scatter
    fig, ax = plt.subplots(figsize=(10, 7))
    for cl, g in cluster_input.groupby("cluster"):
        ax.scatter(np.log(g["mean_mgkg"]), g["slope_log_mgkg"], s=28, label=f"{cl}: {g['cluster_label'].iloc[0]}")
    ax.axhline(0, ls="--", color="grey", lw=1)
    texts = [ax.text(np.log(r.mean_mgkg), r.slope_log_mgkg, r.country_name, fontsize=7)
             for r in cluster_input.itertuples()]
    try:
        from adjustText import adjust_text
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="grey", lw=0.4))
    except ImportError:
        pass
    ax.set(title="Country AMU clusters — level vs. trend (2014-2024)",
           xlabel="Mean log(mg/kg), 2014-2024",
           ylabel="Partial-pooled trend (slope, log mg/kg per year)")
    ax.legend(title="Cluster", frameon=False)
    save_fig(fig, fig_dir / "clusters.png")

    cluster_input.to_csv(out_dir / "country_amu_clusters.csv", index=False)
    print(f"Clustering complete. {len(cluster_input)} countries assigned to {k_chosen} clusters.")
    return cluster_input


# ============================================================
# 8. ARIMA / Holt robustness check
# ============================================================
def _fit_one_country(series: pd.DataFrame, n_ahead: int = 5) -> pd.DataFrame:
    """
    Independent per-country models on log(mg/kg) — same scale as the Bayesian model.
      ARIMA(1,1,0) with a linear time index as exogenous regressor (the drift term):
      without it, differencing removes the linear trend before the model sees it.
      Holt (additive trend, no seasonality) for annual data.
    """
    from statsmodels.tsa.holtwinters import Holt
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    series = series.sort_values("year")
    y = series["log_mgkg_adjusted"].to_numpy(float)
    n = len(y)
    future_t = np.arange(n + 1, n + n_ahead + 1, dtype=float).reshape(-1, 1)
    future_years = np.arange(series["year"].max() + 1, series["year"].max() + n_ahead + 1)

    arima_fc = np.full(n_ahead, np.nan)
    ets_fc = np.full(n_ahead, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = SARIMAX(y, exog=np.arange(1, n + 1, dtype=float).reshape(-1, 1),
                          order=(1, 1, 0)).fit(disp=False)
            arima_fc = np.asarray(fit.get_forecast(steps=n_ahead, exog=future_t).predicted_mean)
        except Exception:
            pass
        try:
            ets_fc = np.asarray(Holt(y, initialization_method="estimated").fit().forecast(n_ahead))
        except Exception:
            pass

    cname = series["country_name"].iloc[0]
    return pd.DataFrame(
        {
            "country_name": cname,
            "year": np.tile(future_years, 2),
            "mean": np.concatenate([arima_fc, ets_fc]),
            "model": np.repeat(["arima", "ets"], n_ahead),
        }
    )


def robustness_check(df, slopes, out_dir: Path) -> pd.DataFrame:
    """Do simple, unpooled, prior-free methods agree with the Bayesian trend direction?"""
    section("ARIMA/ETS robustness check (core-series countries)")
    core = df.loc[df["is_core_series"], "country_name"].drop_duplicates()
    fcs = pd.concat(
        [_fit_one_country(df.loc[df["country_name"] == c]) for c in core], ignore_index=True
    )

    rows = []
    for (cname, model), g in fcs.dropna(subset=["mean"]).groupby(["country_name", "model"]):
        if len(g) >= 2:  # need >= 2 points to fit a line through the 5-year forecast
            rows.append((cname, model, np.polyfit(g["year"], g["mean"], 1)[0]))
    implied = pd.DataFrame(rows, columns=["country_name", "model", "implied_slope"])
    implied["classical_direction"] = np.where(implied["implied_slope"] > 0, "rising", "falling")

    comp = implied.merge(slopes[["country_name", "slope_log_mgkg"]], on="country_name", how="left")
    comp["bayesian_direction"] = np.where(comp["slope_log_mgkg"] > 0, "rising", "falling")
    comp.loc[comp["slope_log_mgkg"].isna(), "bayesian_direction"] = np.nan
    comp["agrees_with_bayesian"] = (comp["classical_direction"] == comp["bayesian_direction"]).astype(float)
    comp.loc[comp["bayesian_direction"].isna(), "agrees_with_bayesian"] = np.nan

    agree = comp.groupby("model").agg(
        pct_agree=("agrees_with_bayesian", lambda x: x.mean(skipna=True) * 100),
        n_countries=("country_name", "size"),
    )
    print("Agreement with Bayesian trend direction (headline robustness number):\n", agree, sep="")
    print("\nCountries where methods DISAGREE:")
    print(comp.loc[comp["agrees_with_bayesian"] == 0].sort_values("country_name")
          .to_string(index=False))

    weak = comp.assign(weak_bayesian_signal=comp["slope_log_mgkg"].abs() < 0.05)
    print("\nAgreement by strength of the Bayesian signal (|slope| < 0.05 = weak):")
    print(weak.groupby(["weak_bayesian_signal", "agrees_with_bayesian"]).size().rename("n").to_string())

    comp.to_csv(out_dir / "arima_ets_robustness_check.csv", index=False)
    print(f"Robustness check complete — {comp['country_name'].nunique()} core-series countries checked.")
    return comp


# ============================================================
# 9. Global antimicrobial-class distribution
# ============================================================
def class_distribution(t3: pd.DataFrame, fig_dir: Path, out_dir: Path) -> None:
    """GLOBAL level only — the class export has no country dimension."""
    section("Global antimicrobial class distribution")

    coverage = (
        t3.groupby("antimicrobial_class")["year"]
        .agg(min_year="min", max_year="max", n_years="size").reset_index().sort_values("min_year")
    )
    print("Year coverage by class (a later min_year may mean 'not yet reported', not zero use):")
    print(coverage.to_string(index=False))

    totals = (
        t3.groupby("antimicrobial_class")["class_amu_kg"].sum().rename("total_kg").reset_index()
    )
    totals["share_of_total"] = totals["total_kg"] / totals["total_kg"].sum()
    totals = totals.sort_values("share_of_total", ascending=False).reset_index(drop=True)
    print("\nOverall contribution by class:\n", totals.to_string(index=False), sep="")

    rows = []
    for cls, g in t3.dropna(subset=["class_share_global"]).groupby("antimicrobial_class"):
        if len(g) >= 3:
            rows.append((cls, np.polyfit(g["year"], g["class_share_global"], 1)[0]))
    trends = pd.DataFrame(rows, columns=["antimicrobial_class", "trend_share_per_year"])
    trends = trends.reindex(trends["trend_share_per_year"].abs().sort_values(ascending=False).index)
    print("\nTrend in relative share (per year):\n", trends.to_string(index=False), sep="")

    # stacked relative share
    wide = t3.pivot_table(index="year", columns="antimicrobial_class",
                          values="class_share_global", aggfunc="sum").fillna(0)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.stackplot(wide.index, wide.T.values, labels=wide.columns)
    ax.set(title="Global antimicrobial class distribution over time (relative share)",
           xlabel="Year", ylabel="Share of total reported AMU (kg)", xlim=(wide.index.min(), wide.index.max()))
    fig.suptitle("GLOBAL LEVEL ONLY — no country breakdown available in current export",
                 fontsize=8, y=0.02)
    ax.legend(title="Class", loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=7)
    save_fig(fig, fig_dir / "class_share_stacked.png")

    # absolute kg, top 6 classes
    top = totals.head(6)["antimicrobial_class"]
    fig, ax = plt.subplots(figsize=(9, 5))
    for cls, g in t3.loc[t3["antimicrobial_class"].isin(top)].groupby("antimicrobial_class"):
        g = g.sort_values("year")
        ax.plot(g["year"], g["class_amu_kg"], "o-", label=cls, lw=1.6, ms=4)
    ax.set(title="Absolute AMU by class over time — top 6 classes globally", xlabel="Year", ylabel="Kilograms")
    ax.legend(title="Class", frameon=False, fontsize=8)
    save_fig(fig, fig_dir / "class_absolute_top6.png")

    coverage.to_csv(out_dir / "global_class_year_coverage.csv", index=False)
    totals.to_csv(out_dir / "global_class_totals.csv", index=False)
    trends.to_csv(out_dir / "global_class_trends.csv", index=False)
    print(f"Global class distribution analysis complete — {t3['antimicrobial_class'].nunique()} classes covered.")


# ============================================================
# Orchestration
# ============================================================
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", type=Path, default=HERE / "woah7_raw",
                   help="folder with the 4 ANIMUSE .xlsx files (default: woah7_raw next to this script)")
    p.add_argument("--out-dir", type=Path, default=HERE / "woah7_processed",
                   help="where tables, figures and the model are written")
    p.add_argument("--skip-fit", action="store_true", help="load the saved posterior instead of refitting")
    p.add_argument("--draws", type=int, default=300, help="post-warmup draws per chain")
    p.add_argument("--tune", type=int, default=300)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--target-accept", type=float, default=0.99,
                   help="brms used 0.999; raise it if you see divergences")
    p.add_argument("--max-treedepth", type=int, default=15)
    p.add_argument("--k", type=int, default=4, help="number of clusters (check the elbow plot)")
    p.add_argument("--slope-definition", choices=["total", "country_only"], default="total",
                   help="slope used for clustering / robustness (see country_slopes_table)")
    p.add_argument("--check-country", default="SENEGAL")
    p.add_argument("--reliability-country", default="BOLIVIA")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    required = ["AMU_by_biomass_2014-2024.xlsx", "Biomass_2014-2024.xlsx",
                "AMU_by_antibiotic_class.xlsx", "country_code3.xlsx"]
    missing = [f for f in required if not (args.raw_dir / f).exists()]
    if missing:
        raise SystemExit(
            f"Input folder not found or incomplete: {args.raw_dir.resolve()}\n"
            f"Missing: {', '.join(missing)}\n"
            "Put the 4 ANIMUSE files there, or point to them with --raw-dir <folder>\n"
            "(to try the pipeline with synthetic data: python make_sample_data.py, "
            "then --raw-dir sample_data)."
        )
    out_dir, fig_dir = args.out_dir, args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    section("Building tables")
    t1_final, t2, t3 = build_tables(args.raw_dir, out_dir)
    run_qc(t1_final)

    df = prepare_model_data(t1_final)
    print("\nModel data — countries per region:\n",
          df.drop_duplicates("country_name")["woah_region"].value_counts(), sep="")

    # --- model ---
    model_path = out_dir / MODEL_FILE
    if args.skip_fit and model_path.exists():
        import arviz as az
        idata = az.from_netcdf(model_path)
        print(f"Loaded saved posterior from {model_path}")
    else:
        section("Fitting Bayesian hierarchical model")
        idata = fit_model(df, args.draws, args.tune, args.chains, args.cores,
                          args.target_accept, args.max_treedepth)
        try:
            idata.to_netcdf(model_path)
            print(f"Model fit complete and saved to {model_path}")
        except (ValueError, ImportError) as err:
            # Saving is optional: never lose a long fit because of a missing backend.
            print(f"WARNING: could not save the posterior ({err}).\n"
                  "Install the backend with `pip install h5netcdf h5py` to enable --skip-fit. "
                  "Continuing with the in-memory fit.")
    convergence_checks(idata, df, fig_dir)
    post = Posterior(idata)

    # --- projections ---
    section("Projections to 2050")
    country_fc = project_country(post, df)
    print("Rows per reliability category:\n", country_fc["reliability_flag"].value_counts(), sep="")
    unreliable_2050 = (country_fc.loc[(country_fc["year"] == 2050) & (country_fc["reliability_flag"] == UNRELIABLE),
                                      "country_name"].sort_values().tolist())
    print(f"\n{len(unreliable_2050)} countries are 'unreliable' by 2050: {unreliable_2050}")

    capped = cap_at_reliable_horizon(country_fc)
    region_fc = project_region(post, df)
    global_fc = project_global(post)

    country_fc.to_csv(out_dir / "forecast_country_2025_2050.csv", index=False)
    capped.to_csv(out_dir / "forecast_country_capped_reliable_horizon.csv", index=False)
    region_fc.to_csv(out_dir / "forecast_region_2025_2050.csv", index=False)
    global_fc.to_csv(out_dir / "forecast_global_2025_2050.csv", index=False)
    print(f"Projections saved: country ({len(country_fc)} rows), region ({len(region_fc)} rows), "
          f"global ({len(global_fc)} rows).")

    for c in (args.check_country, args.reliability_country):
        if c in set(df["country_name"]):
            plot_country_projection(df, country_fc, c, fig_dir / f"projection_{c.lower()}.png")
    if args.reliability_country in set(df["country_name"]):
        plot_reliability(country_fc, args.reliability_country,
                         fig_dir / f"reliability_{args.reliability_country.lower()}.png")
        print(capped.loc[capped["country_name"] == args.reliability_country,
                         ["year", "median_mgkg", "reliability_flag"]].tail(3).to_string(index=False))

    # --- clustering + robustness ---
    slopes = country_slopes_table(post, df, args.slope_definition)
    assert slopes["country_name"].notna().all() and slopes["woah_region"].notna().all()
    print(f"\nPartial-pooled slopes extracted for {len(slopes)} countries.")
    cluster_countries(df, slopes, args.k, fig_dir, out_dir)
    robustness_check(df, slopes, out_dir)

    # --- classes ---
    class_distribution(t3, fig_dir, out_dir)


if __name__ == "__main__":
    main()
