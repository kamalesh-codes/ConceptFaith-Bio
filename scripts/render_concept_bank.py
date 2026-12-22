#!/usr/bin/env python3
"""Render experiments/concept-bank.md from experiments/concept-bank.csv."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
bank = pd.read_csv(ROOT / "experiments/concept-bank.csv")
feat = pd.read_csv(ROOT / "experiments/concept-features.csv")

header = """# Concept bank — 14 pre-registered concepts (frozen Day 2, 2026-12-21)

**Machine-readable bank:** `experiments/concept-bank.csv`
**Well-level concept features:** `experiments/concept-features.csv` (632 wells × 14 concepts + metadata)
**Builder:** `scripts/build_concept_features.py`
**Pre-registered in:** `experiments/protocol.md` §4; directions are predictions, not results.

## Conventions

- Concepts are deterministic functions of named CellProfiler features; no labels are used in definitions.
- 13/14 concepts come from the 516-feature per-well mean-profile CSV (`sources/downloads/data/bbbc021_per_well_mean.csv.gz`). `cell_density` comes from gallery `Image.csv` `Count_Cells` (mean over 4 fields; `sources/downloads/data/gallery_well_counts.csv`).
- Feature names follow the mean CSV channel suffixes `CorrDAPI`, `CorrTub`, `CorrActin` (gallery per-object CSVs use `DAPI`, `Tubulin`, `Actin`).
- Link notation in `expected_links`: `MoA:direction` with direction `up`, `down` (pre-registered directional, 22 links total) or `exploratory` (two-sided, 3 links). Any pair not listed is unlinked/exploratory and reported without directional claims.
- **Concentration units:** numeric values as in `BBBC021_v1_*.csv`; units are not stated in the retrieved files (no µM claim).
- **Example image wells:** well IDs are listed; TIFF example images/renders are a Day 3+ task (images not downloaded on Day 1–2). `example_well` may contain two wells separated by `;` (comparison case).

## Directional vs exploratory links

"""

rows = []
for _, r in bank.iterrows():
    for part in str(r["expected_links"]).split(";"):
        part = part.strip()
        if not part or ":" not in part:
            continue
        moa, d = part.split(":", 1)
        rows.append(
            {
                "concept": f"`{r.concept_id}`",
                "moa": moa.strip(),
                "direction": {"up": "↑ up", "down": "↓ down", "exploratory": "exploratory (two-sided)"}.get(
                    d.strip(), d.strip()
                ),
                "type": "directional" if d.strip() in ("up", "down") else "exploratory",
            }
        )
links = pd.DataFrame(rows)
n_dir = int((links.type == "directional").sum())
n_exp = int((links.type == "exploratory").sum())
assert n_dir == 22 and n_exp == 3, (n_dir, n_exp)

header += links.sort_values(["type", "moa", "concept"]).to_markdown(index=False)
header += f"\n\nTotals: {n_dir} pre-registered directional links, {n_exp} pre-registered exploratory links.\n"

header += """
## Concept definitions

| # | Concept ID | Name | Domain | Formula | Source columns | Example condition | Example well(s) | Example control | Literature keys | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
"""
lines = []
for i, (_, r) in enumerate(bank.iterrows(), 1):
    cells = [
        str(i),
        f"`{r.concept_id}`",
        str(r["name"]),
        str(r.domain),
        f"`{r.formula}`",
        "`" + str(r.source_columns).replace(";", "`; `") + "`",
        str(r.example_condition),
        f"`{r.example_plate}` / `{r.example_well}`",
        f"`{r.example_control_plate}` / `{r.example_control_well}`",
        str(r.literature_keys),
        str(r.notes),
    ]
    lines.append("| " + " | ".join(cells) + " |")
header += "\n".join(lines) + "\n"

header += """
## Source column availability check

All source columns used by the 13 mean-CSV concepts exist in the 516-feature mean-profile CSV; `Count_Cells` is not in the mean CSV and was fetched from gallery `Image.csv`. `scripts/build_concept_features.py` asserts column presence, formula finiteness and positive denominators, and writes 0 missing values. Ratio concepts are well-level ratios of means (`nuclear_to_cell_area_ratio`, `cortical_actin_index`); they are not means of per-cell ratios, and per-cell ratio distributions are deferred to per-object analysis.

## Deferred concepts (not in the frozen primary 14)

- **`mitotic_fraction`** (starting-bank N4) and **`tubulin_condensation_index`** (starting-bank T3) need per-object distributions across the 4 fields; they cannot be computed from the 516 per-well means. Candidate formulas and manual validation plan are pre-registered in `experiments/protocol.md` §4. Deferred concepts are dropped if not acquired and manually validated by end of Day 3; they are not part of any primary claim unless added with a dated deviations-log entry.
- **Spindle morphology, stress-fiber orientation coherence, per-cell/periphery actin ratio:** not computable from the 516 mean features; dropped from the frozen bank. The starting-bank A4 statin→cell-area link remains exploratory (Sokalska 2010 supports statin-induced morphology/F-actin changes in HES cells, not MCF-7 cell area; no direct MCF-7/cell-area citation).

## Example wells (verified present in the 632-well table)

| Concept | Example plate | Well | Condition | Control (same plate) |
|---|---|---|---|---|
"""
for _, r in bank.iterrows():
    header += f"| `{r.concept_id}` | `{r.example_plate}` | `{r.example_well}` | {r.example_condition} | `{r.example_control_well}` |\n"

header += """
## Rules

1. Keep a concept only if it has (a) a formula over named CellProfiler features, (b) an example image (well ID listed; render pending), (c) a literature-justified expected link to ≥1 MoA. Otherwise drop it.
2. Directional concept–MoA claims are restricted to the 22 pre-registered links on visually/literature-grounded classes; all other pairs are exploratory/descriptive.
3. No concept may be added, dropped, or redefined after Day 3 without a dated entry in the protocol deviations log (`experiments/protocol.md` §12).
4. Correlated concepts: several concepts share underlying columns (`nuclear_area`/`nuclear_to_cell_area_ratio`; `cell_area`/`nuclear_to_cell_area_ratio`; intensity/texture from the same channel). Single-concept ablations are marginal, not causal decompositions; report correlation structure alongside H1/H2.

## Feature distribution summary (raw, 632 wells; descriptive only)

"""
desc = feat[list(bank.concept_id)].describe().T[["mean", "std", "min", "50%", "max"]].round(4)
desc.columns = ["mean", "SD", "min", "median", "max"]
header += desc.to_markdown() + "\n"
header += "\nNo model metric, MoA association test, or dose–response statistic has been computed for these concepts yet (Day 3+ work).\n"

(ROOT / "experiments/concept-bank.md").write_text(header)
print("wrote experiments/concept-bank.md", len(header), "chars")
