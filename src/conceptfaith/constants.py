"""Frozen project constants.

The class order is copied verbatim from
``experiments/runs/primary/model_training_meta.json`` (``classes13``): the 12
MoA classes sorted alphabetically followed by ``DMSO`` as the 13th class. Every
new output file uses this order so existing evaluation code can consume it
unchanged.
"""
from __future__ import annotations

DMSO = "DMSO"

CLASSES12 = [
    "Actin disruptors",
    "Aurora kinase inhibitors",
    "Cholesterol-lowering",
    "DNA damage",
    "DNA replication",
    "Eg5 inhibitors",
    "Epithelial",
    "Kinase inhibitors",
    "Microtubule destabilizers",
    "Microtubule stabilizers",
    "Protein degradation",
    "Protein synthesis",
]
CLASSES13 = CLASSES12 + [DMSO]

DMSO_INDEX = 12
N_CLASSES = 13
N_CONCEPTS = 14

#: Concept order frozen in ``experiments/concept-bank.csv`` and
#: ``experiments/concept-features.csv``.
CONCEPTS = [
    "nuclear_area",
    "nuclear_eccentricity",
    "chromatin_condensation",
    "nuclear_dapi_content",
    "nuclear_to_cell_area_ratio",
    "microtubule_intensity",
    "microtubule_texture_contrast",
    "actin_intensity",
    "actin_texture_contrast",
    "cortical_actin_index",
    "cell_area",
    "cell_eccentricity",
    "cell_density",
    "cell_cell_contact",
]

#: Kill-criterion fallback bank from protocol section 8.
REDUCED8_CONCEPTS = [
    "nuclear_area",
    "chromatin_condensation",
    "nuclear_dapi_content",
    "microtubule_intensity",
    "microtubule_texture_contrast",
    "actin_intensity",
    "actin_texture_contrast",
    "cell_area",
]


def class_index(classes: list[str]) -> dict[str, int]:
    return {c: i for i, c in enumerate(classes)}
