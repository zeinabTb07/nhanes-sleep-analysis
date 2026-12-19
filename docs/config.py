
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

# =========================
# PHASE 3 ADDITIONS  (paste at the END of docs/config.py)
# =========================

FULL_DATA = DATA_DIR / "merged_dataset_full.csv"     # all participants (design rows kept)
SLEEP_RAW_FILE = RAW_DIR / "SLQ_L.xpt"               # raw HH:MM sleep times
RESULTS_DIR = OUTPUT_DIR / "results"

# clock handling (circular time -> linear scale)
ONSET_ORIGIN_HOUR = 12.0     # bedtimes live in [12, 36): 23:00 -> 23, 01:00 -> 25
WAKE_ORIGIN_HOUR = 0.0       # wake times live in [0, 24)
WEEKDAY_DAYS = 5
WEEKEND_DAYS = 2

# income groups from INDFMPIR
INCOME_CUTS = [1.3, 3.5]                  # <1.3 | 1.3 to <3.5 | >=3.5
INCOME_LABELS = ["Low", "Middle", "High"]
HIGH_INCOME_PIR = 3.5                     # "rich" = PIR >= 3.5

# education (DMDEDUC2)
EDU_LEVELS = [1, 2, 3, 4, 5]
EDU_LABELS = {1: "<9th", 2: "9-11th", 3: "HS/GED", 4: "Some college", 5: "College+"}

# refused / don't know -> missing
SPECIAL_CODES = {"INQ300": [7, 9], "DMDEDUC2": [7, 9]}

# test definitions
SHORT_SLEEP_QUANTILE = 0.25               # short sleeper = lowest 25% of weekday sleep
EARLY_RISER_QUANTILE = 0.25               # early riser  = earliest 25% of average wake time