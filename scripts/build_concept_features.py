#!/usr/bin/env python3
"""Build the pre-registered concept bank and well-level concept feature table.

Primary concepts are deterministic functions of named CellProfiler features from
the 632-well per-well mean-profile CSV, except cell_density which is aggregated
from per-well Image.csv Count_Cells (Cell Painting Gallery, CC0).

Outputs:
  experiments/concept-bank.csv      (human/machine-readable definitions)
  experiments/concept-features.csv  (632 wells x 14 concepts + metadata)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "sources/downloads/data"
OUT = ROOT / "experiments"
OUT.mkdir(exist_ok=True)

# Expected links are pre-registered directions, not results.
# "up"/"down" are directional predictions; "exploratory" = two-sided.
CONCEPTS = [
    dict(
        concept_id="nuclear_area",
        name="Nuclear area",
        domain="nuclear",
        formula="Nuclei_AreaShape_Area",
        source_columns="Nuclei_AreaShape_Area",
        example_condition="AZ-A conc 3 (Aurora kinase inhibitor); control: same-plate DMSO",
        example_plate="Week1_22123",
        example_well="G05",
        example_control_plate="Week1_22123",
        example_control_well="B02",
        expected_links=(
            "Aurora kinase inhibitors:up;"
            "Eg5 inhibitors:down;"
            "Microtubule stabilizers:down;"
            "Microtubule destabilizers:down"
        ),
        literature_keys="hauf2003hesperadin;tara2025aurora;mayer1999small;caie2010highcontent",
        notes=(
            "Mean nuclear area across nuclei in 4 fields. Up for polyploidy/enlarged nuclei; "
            "down for mitotic-arrest states with condensed nuclei. Other MoA links exploratory."
        ),
    ),
    dict(
        concept_id="nuclear_eccentricity",
        name="Nuclear elongation (eccentricity)",
        domain="nuclear",
        formula="Nuclei_AreaShape_Eccentricity",
        source_columns="Nuclei_AreaShape_Eccentricity",
        example_condition="cytochalasin D conc 0.3 (Actin disruptor); control: same-plate DMSO",
        example_plate="Week2_24121",
        example_well="B06",
        example_control_plate="Week2_24121",
        example_control_well="B02",
        expected_links="Actin disruptors:exploratory",
        literature_keys="khatau2010perinuclear;caie2010highcontent",
        notes=(
            "DAPI object eccentricity; perinuclear actin cap/cytoskeleton regulates nuclear shape "
            "(Khatau 2010). Direction for Actin disruptors pre-registered as two-sided/exploratory."
        ),
    ),
    dict(
        concept_id="chromatin_condensation",
        name="Chromatin condensation (DAPI texture contrast)",
        domain="nuclear",
        formula="Nuclei_Texture_Contrast_CorrDAPI_10_0",
        source_columns="Nuclei_Texture_Contrast_CorrDAPI_10_0",
        example_condition="taxol conc 3 (MT stabilizer) and nocodazole conc 1 (MT destabilizer); control: same-plate DMSO",
        example_plate="Week1_22123",
        example_well="D03;E04",
        example_control_plate="Week1_22123",
        example_control_well="B02",
        expected_links=(
            "Microtubule stabilizers:up;"
            "Microtubule destabilizers:up;"
            "Eg5 inhibitors:up"
        ),
        literature_keys="mayer1999small;caie2010highcontent",
        notes=(
            "DAPI Haralick contrast at 10-pixel scale (angle 0); higher contrast indexes condensed "
            "mitotic chromatin. Expected up under mitotic arrest (MT stabilizers/destabilizers, Eg5)."
        ),
    ),
    dict(
        concept_id="nuclear_dapi_content",
        name="Nuclear DAPI content (integrated DAPI)",
        domain="nuclear",
        formula="Nuclei_Intensity_IntegratedIntensity_CorrDAPI",
        source_columns="Nuclei_Intensity_IntegratedIntensity_CorrDAPI",
        example_condition="AZ258 conc 1 (Aurora kinase inhibitor); control: same-plate DMSO",
        example_plate="Week4_27801",
        example_well="C06",
        example_control_plate="Week4_27801",
        example_control_well="B02",
        expected_links="Aurora kinase inhibitors:up",
        literature_keys="hauf2003hesperadin;tara2025aurora",
        notes=(
            "Mean integrated DAPI per nucleus, proxy for DNA content. Expected up for Aurora kinase "
            "inhibitors (polyploidy/multinucleation, 8N/16N; Tara 2025; Hauf 2003)."
        ),
    ),
    dict(
        concept_id="nuclear_to_cell_area_ratio",
        name="Nuclear-to-cell area ratio",
        domain="nuclear_cell",
        formula="Nuclei_AreaShape_Area / Cells_AreaShape_Area",
        source_columns="Nuclei_AreaShape_Area;Cells_AreaShape_Area",
        example_condition="cytochalasin D conc 0.3 (Actin disruptor); control: same-plate DMSO",
        example_plate="Week2_24121",
        example_well="B06",
        example_control_plate="Week2_24121",
        example_control_well="B02",
        expected_links="Actin disruptors:up",
        literature_keys="caie2010highcontent",
        notes=(
            "Ratio of mean nuclear area to mean cell area (well-level ratio of means). Expected up "
            "when actin disruption causes cell rounding/cytoplasmic retraction."
        ),
    ),
    dict(
        concept_id="microtubule_intensity",
        name="Microtubule intensity",
        domain="microtubule",
        formula="Cells_Intensity_MeanIntensity_CorrTub",
        source_columns="Cells_Intensity_MeanIntensity_CorrTub",
        example_condition="taxol conc 3 (MT stabilizer) vs nocodazole conc 1 (MT destabilizer); control: same-plate DMSO",
        example_plate="Week1_22123",
        example_well="D03;E04",
        example_control_plate="Week1_22123",
        example_control_well="B02",
        expected_links="Microtubule stabilizers:up;Microtubule destabilizers:down",
        literature_keys="caie2010highcontent",
        notes=(
            "Mean beta-tubulin intensity per cell. Expected up with microtubule stabilization and "
            "down with depolymerization; measured on Cells (nucleus + cytoplasm)."
        ),
    ),
    dict(
        concept_id="microtubule_texture_contrast",
        name="Microtubule network texture contrast",
        domain="microtubule",
        formula="Cells_Texture_Contrast_CorrTub_10_0",
        source_columns="Cells_Texture_Contrast_CorrTub_10_0",
        example_condition="epothilone B conc 0.1 (MT stabilizer) vs nocodazole conc 1; control: same-plate DMSO",
        example_plate="Week1_22361",
        example_well="D06;E04",
        example_control_plate="Week1_22361",
        example_control_well="B02",
        expected_links="Microtubule stabilizers:up;Microtubule destabilizers:down",
        literature_keys="caie2010highcontent",
        notes=(
            "Tubulin Haralick contrast at 10-pixel scale (angle 0); higher contrast indexes a "
            "bundled/structured microtubule network vs a depolymerized network."
        ),
    ),
    dict(
        concept_id="actin_intensity",
        name="Actin intensity",
        domain="actin",
        formula="Cells_Intensity_MeanIntensity_CorrActin",
        source_columns="Cells_Intensity_MeanIntensity_CorrActin",
        example_condition="cytochalasin D conc 0.3 and latrunculin B conc 1 (Actin disruptors); control: same-plate DMSO",
        example_plate="Week2_24121",
        example_well="B06",
        example_control_plate="Week2_24121",
        example_control_well="B02",
        expected_links="Actin disruptors:down",
        literature_keys="caie2010highcontent",
        notes="Mean F-actin (phalloidin) intensity per cell; expected down on F-actin disruption.",
    ),
    dict(
        concept_id="actin_texture_contrast",
        name="Actin texture contrast (stress-fiber structure)",
        domain="actin",
        formula="Cells_Texture_Contrast_CorrActin_10_0",
        source_columns="Cells_Texture_Contrast_CorrActin_10_0",
        example_condition="cytochalasin D conc 0.3 (Actin disruptor); control: same-plate DMSO",
        example_plate="Week2_24121",
        example_well="B06",
        example_control_plate="Week2_24121",
        example_control_well="B02",
        expected_links="Actin disruptors:down",
        literature_keys="caie2010highcontent",
        notes=(
            "Actin Haralick contrast at 10-pixel scale (angle 0); expected down when filamentous "
            "stress-fiber organization is lost."
        ),
    ),
    dict(
        concept_id="cortical_actin_index",
        name="Cortical actin enrichment (edge/mean actin ratio)",
        domain="actin",
        formula="Cells_Intensity_MeanIntensityEdge_CorrActin / Cells_Intensity_MeanIntensity_CorrActin",
        source_columns="Cells_Intensity_MeanIntensityEdge_CorrActin;Cells_Intensity_MeanIntensity_CorrActin",
        example_condition="latrunculin B conc 1 (Actin disruptor); control: same-plate DMSO",
        example_plate="Week1_22361",
        example_well="B06",
        example_control_plate="Week1_22361",
        example_control_well="B02",
        expected_links="Actin disruptors:down",
        literature_keys="caie2010highcontent;khatau2010perinuclear",
        notes=(
            "Edge-to-whole-cell mean actin intensity ratio (well-level ratio of means); expected "
            "down with cortical actin disruption."
        ),
    ),
    dict(
        concept_id="cell_area",
        name="Cell area",
        domain="cell",
        formula="Cells_AreaShape_Area",
        source_columns="Cells_AreaShape_Area",
        example_condition="cytochalasin D conc 0.3 and simvastatin conc 6 (exploratory); control: same-plate DMSO",
        example_plate="Week2_24121",
        example_well="B06",
        example_control_plate="Week2_24121",
        example_control_well="B02",
        expected_links="Actin disruptors:down;Cholesterol-lowering:exploratory",
        literature_keys="caie2010highcontent;sokalska2010simvastatin",
        notes=(
            "Mean cell area. Down for actin disruption (cell rounding/retraction). Statin link is "
            "exploratory: simvastatin altered morphology/F-actin in HES cells (Sokalska 2010), not "
            "MCF-7 or cell area; treat as two-sided."
        ),
    ),
    dict(
        concept_id="cell_eccentricity",
        name="Cell elongation (eccentricity)",
        domain="cell",
        formula="Cells_AreaShape_Eccentricity",
        source_columns="Cells_AreaShape_Eccentricity",
        example_condition="cytochalasin D conc 0.3 (Actin disruptor); control: same-plate DMSO",
        example_plate="Week2_24121",
        example_well="B06",
        example_control_plate="Week2_24121",
        example_control_well="B02",
        expected_links="Actin disruptors:exploratory",
        literature_keys="caie2010highcontent;khatau2010perinuclear",
        notes=(
            "Mean cell eccentricity. Cytoskeletal disruption changes cell shape; direction for "
            "Actin disruptors pre-registered as two-sided/exploratory."
        ),
    ),
    dict(
        concept_id="cell_density",
        name="Cell density (cells per field)",
        domain="population",
        formula="mean(Count_Cells) over the 4 fields in gallery Image.csv",
        source_columns="Count_Cells",
        example_condition="cisplatin conc 10 (DNA damage, cytotoxic); control: same-plate DMSO",
        example_plate="Week3_25681",
        example_well="E04",
        example_control_plate="Week3_25681",
        example_control_well="B02",
        expected_links=(
            "DNA replication:down;"
            "DNA damage:down;"
            "Protein synthesis:down"
        ),
        literature_keys="caie2010highcontent;perlman2004multidimensional",
        notes=(
            "Not present in the 516-feature mean CSV; aggregated from gallery per-well Image.csv "
            "(Count_Cells per field; 4 fields/well). Expected down for cytostatic/cytotoxic MoA "
            "classes; other classes exploratory."
        ),
    ),
    dict(
        concept_id="cell_cell_contact",
        name="Cell-cell contact (percent touching neighbours)",
        domain="population",
        formula="Cells_Neighbors_PercentTouching_10",
        source_columns="Cells_Neighbors_PercentTouching_10",
        example_condition="cisplatin conc 10 (DNA damage, cytotoxic); control: same-plate DMSO",
        example_plate="Week3_25681",
        example_well="E04",
        example_control_plate="Week3_25681",
        example_control_well="B02",
        expected_links="DNA replication:down;DNA damage:down",
        literature_keys="caie2010highcontent",
        notes=(
            "Mean percent of 10-pixel neighbours touching each cell. Expected down when cell density "
            "falls after cytotoxic/cytostatic treatment; partly density-dependent."
        ),
    ),
]


def main() -> int:
    mean = pd.read_csv(DATA / "bbbc021_per_well_mean.csv.gz")
    counts = pd.read_csv(DATA / "gallery_well_counts.csv")
    meta = pd.read_csv(ROOT / "experiments/splits/wells_632_metadata.csv")

    missing_meta = set(zip(mean.Image_Metadata_Plate, mean.Image_Metadata_Well)) - set(
        zip(meta.Image_Metadata_Plate, meta.Image_Metadata_Well)
    )
    assert not missing_meta

    df = mean[["Image_Metadata_Plate", "Image_Metadata_Well"]].merge(
        meta[
            [
                "Image_Metadata_Plate",
                "Image_Metadata_Well",
                "compound",
                "concentration",
                "treatment_id",
                "moa",
                "label",
                "is_dmso",
                "Count_Cells_mean_per_field",
                "Count_Cells_sum",
            ]
        ],
        on=["Image_Metadata_Plate", "Image_Metadata_Well"],
        how="left",
        validate="1:1",
    )

    required_cols = set()
    for c in CONCEPTS:
        for col in c["source_columns"].split(";"):
            if col in mean.columns:
                required_cols.add(col)
            elif col.startswith("Count_Cells"):
                pass
            else:
                raise AssertionError(f"column not in mean profile: {col}")
    missing = required_cols - set(mean.columns)
    assert not missing, missing

    feat = pd.DataFrame(
        {
            "nuclear_area": mean["Nuclei_AreaShape_Area"],
            "nuclear_eccentricity": mean["Nuclei_AreaShape_Eccentricity"],
            "chromatin_condensation": mean["Nuclei_Texture_Contrast_CorrDAPI_10_0"],
            "nuclear_dapi_content": mean["Nuclei_Intensity_IntegratedIntensity_CorrDAPI"],
            "nuclear_to_cell_area_ratio": mean["Nuclei_AreaShape_Area"] / mean["Cells_AreaShape_Area"],
            "microtubule_intensity": mean["Cells_Intensity_MeanIntensity_CorrTub"],
            "microtubule_texture_contrast": mean["Cells_Texture_Contrast_CorrTub_10_0"],
            "actin_intensity": mean["Cells_Intensity_MeanIntensity_CorrActin"],
            "actin_texture_contrast": mean["Cells_Texture_Contrast_CorrActin_10_0"],
            "cortical_actin_index": mean["Cells_Intensity_MeanIntensityEdge_CorrActin"]
            / mean["Cells_Intensity_MeanIntensity_CorrActin"],
            "cell_area": mean["Cells_AreaShape_Area"],
            "cell_eccentricity": mean["Cells_AreaShape_Eccentricity"],
            "cell_density": df["Count_Cells_mean_per_field"].values,
            "cell_cell_contact": mean["Cells_Neighbors_PercentTouching_10"],
        }
    )
    assert list(feat.columns) == [c["concept_id"] for c in CONCEPTS]
    assert not feat.isna().any().any()
    assert np.isfinite(feat.to_numpy()).all()
    # denominators positive
    assert (mean["Cells_AreaShape_Area"] > 0).all()
    assert (mean["Cells_Intensity_MeanIntensity_CorrActin"] > 0).all()

    out_df = pd.concat(
        [
            df[
                [
                    "Image_Metadata_Plate",
                    "Image_Metadata_Well",
                    "compound",
                    "concentration",
                    "treatment_id",
                    "moa",
                    "label",
                    "is_dmso",
                ]
            ],
            feat,
        ],
        axis=1,
    )
    out_df.to_csv(OUT / "concept-features.csv", index=False)

    bank = pd.DataFrame(CONCEPTS)
    bank["n_source_columns"] = bank.source_columns.str.split(";").str.len()
    bank.to_csv(OUT / "concept-bank.csv", index=False)

    print("wrote", OUT / "concept-features.csv", out_df.shape)
    print("wrote", OUT / "concept-bank.csv", bank.shape)
    desc = feat.describe().T[["mean", "std", "min", "50%", "max"]]
    print(desc.to_string())
    print("missing values:", int(feat.isna().sum().sum()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
