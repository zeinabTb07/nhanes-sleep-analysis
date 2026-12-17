
from pathlib import Path

# =========================
# Project paths
# =========================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
FINAL_DATA = DATA_DIR / "final_dataset.csv"

DOCS_DIR = ROOT / "docs"
NOTEBOOK_DIR = ROOT / "notebook"
SRC_DIR = ROOT / "src"

OUTPUT_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"


# =========================
# Dataset columns
# =========================

ID_COL = "SEQN"

# Demographic variables
AGE_COL = "RIDAGEYR"
GENDER_COL = "RIAGENDR"
EDUCATION_COL = "DMDEDUC2"

# Socioeconomic variables
INCOME_COL = "INDFMPIR"
SAVINGS_COL = "INQ300"

# Survey weight
WEIGHT_COL = "WTINT2YR"
PSU_COL = "SDMVPSU"
STRATA_COL = "SDMVSTRA"

# Sleep variables
WORK_SLEEP_START = "SLQ300"
WORK_SLEEP_END = "SLQ310"

WEEKEND_SLEEP_START = "SLQ320"
WEEKEND_SLEEP_END = "SLQ330"

SLEEP_COLS = [
    WORK_SLEEP_START,
    WORK_SLEEP_END,
    WEEKEND_SLEEP_START,
    WEEKEND_SLEEP_END
]


# =========================
# Population settings
# =========================

AGE_MIN = 20
AGE_MAX = 35

GENDER_LABELS = {
    "Male": "Male",
    "Female": "Female"
}


# =========================
# Statistical settings
# =========================

CONFIDENCE_LEVEL = 0.95
SIGNIFICANCE_LEVEL = 0.05
BOOTSTRAP_ITERATIONS = 1000
RANDOM_STATE = 42
