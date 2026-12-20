from __future__ import annotations

SEV_MARKERS = ["ASGPR", "EpCAM", "GPC3"]

SERUM_MARKERS = ["AFP", "AFP_L3", "GP73", "PIVKAII"]

ALL_MARKERS = SEV_MARKERS + SERUM_MARKERS

OPTIMAL_PANEL = ["ASGPR", "EpCAM", "GPC3", "AFP", "AFP_L3", "PIVKAII"]

MARKER_DISPLAY = {
    "ASGPR": "ASGPR",
    "EpCAM": "EpCAM",
    "GPC3": "GPC3",
    "AFP": "AFP",
    "AFP_L3": "AFP-L3",
    "GP73": "GP73",
    "PIVKAII": "PIVKA-II",
}

MARKER_UNITS = {
    "ASGPR": "nm",
    "EpCAM": "nm",
    "GPC3": "nm",
    "AFP": "ng/mL",
    "AFP_L3": "%",
    "GP73": "ng/mL",
    "PIVKAII": "mAU/mL",
}


COLUMN_ALIASES = {
    "AFP-L3": "AFP_L3",
    "AFPL3": "AFP_L3",
    "AFP_L3%": "AFP_L3",
    "AFP-L3%": "AFP_L3",
    "PIVKA-II": "PIVKAII",
    "PIVKA_II": "PIVKAII",
    "DCP": "PIVKAII",
    "EpCAM ": "EpCAM",
}

RANDOM_STATE = 42
POSITIVE_CLASS = 1
BASE_MODEL_NAMES = ("SVM", "KNN", "RF")
TRAIN_FRACTION = 0.70
N_CV_SPLITS = 5
N_BOOTSTRAP = 2000

DEFAULT_THRESHOLD = 0.5
