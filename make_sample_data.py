#!/usr/bin/env python3
"""
Generate SYNTHETIC data with the same structure as the four ANIMUSE exports,
so the pipeline can be run without the real (restricted) data.

    python make_sample_data.py --out-dir sample_data
    python woah_amu_pipeline.py --raw-dir sample_data --out-dir sample_output --k 3

The values are random and carry NO real information about any country.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = {
    "AFRICA": ["SENEGAL", "KENYA", "GHANA"],
    "AMERICAS": ["BOLIVIA", "CUBA", "CHILE", "PERU"],
    "ASIA_PACIFIC": ["NEW ZEALAND", "SRI LANKA", "JAPAN", "VIET NAM"],
    "EUROPE": ["FRANCE", "SPAIN", "ITALY", "GERMANY", "POLAND", "NORWAY"],
    "MIDDLE_EAST": ["ISRAEL"],
}
CLASSES = ["Tetracyclines", "Penicillins", "Macrolides", "Sulfonamides",
           "Polypeptides", "Quinolones", "Aminoglycosides"]


def main(out_dir: Path, seed: int = 1) -> None:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    taxa = [f"Taxon {i + 1}" for i in range(14)]
    iso, amu, bio = [], [], []

    for region, countries in REGIONS.items():
        for name in countries:
            # lookup uses underscores and "VIETNAM" (the pipeline aliases "VIET NAM" -> "VIETNAM")
            lookup_name = "VIETNAM" if name == "VIET NAM" else name
            iso.append((name[:3].upper(), lookup_name.replace(" ", "_"), region))
            n_years = 4 if name == "BOLIVIA" else int(rng.integers(6, 12))
            base, slope = rng.normal(3, 1), rng.normal(0, 0.05)
            for year in range(2025 - n_years, 2025):
                v = float(np.exp(base + slope * (year - 2019) + rng.normal(0, 0.15)))
                amu.append((name.title(), year, v * 0.9, v))
                for taxon in taxa[: int(rng.integers(8, 15))]:
                    bio.append((name, year, taxon, "synthetic", float(rng.uniform(1e5, 1e7))))

    # footer rows that ANIMUSE appends to its exports
    amu += [("Total", None, None, None), ("Filtros aplicados: synthetic", None, None, None)]

    pd.DataFrame(iso, columns=["country_iso3", "country_name", "woah_region"]).to_excel(
        out_dir / "country_code3.xlsx", sheet_name="Hoja1", index=False)
    pd.DataFrame(amu, columns=["WOAH Member", "Year", "mg/kg non adjusted by reported coverage",
                               "mg/kg adjusted by reported coverage"]).to_excel(
        out_dir / "AMU_by_biomass_2014-2024.xlsx", sheet_name="Export", index=False)
    pd.DataFrame(bio, columns=["OIE Region EN Hierarchy Country", "Year", "Animal Category",
                               "Data source", "Calculated biomass (kg)"]).to_excel(
        out_dir / "Biomass_2014-2024.xlsx", sheet_name="Export", index=False)

    rows = [(y, float(rng.uniform(1e3, 1e5)), c) for y in range(2014, 2025) for c in CLASSES
            if not (c == "Quinolones" and y < 2018)]   # one class reported later, like the real data
    with pd.ExcelWriter(out_dir / "AMU_by_antibiotic_class.xlsx") as w:
        pd.DataFrame([["Filtros aplicados: synthetic"], [None]]).to_excel(
            w, sheet_name="Sheet1", header=False, index=False, startrow=0)
        pd.DataFrame(rows, columns=["Year", "Kilograms", "Antimicrobial classes"]).to_excel(
            w, sheet_name="Sheet1", index=False, startrow=2)
    print(f"Synthetic sample data written to {out_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("sample_data"))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    main(a.out_dir, a.seed)
