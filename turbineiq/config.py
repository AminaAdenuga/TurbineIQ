"""Shared paths, column definitions and units for TurbineIQ.

Keeping these in one place means the training script, the database code,
the app and the tests all agree on which columns exist and what they mean.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLEANED_CSV = PROJECT_ROOT / "data" / "processed" / "gas_turbine_cleaned.csv"
DATABASE_PATH = PROJECT_ROOT / "data" / "turbineiq.db"
MODEL_PATH = PROJECT_ROOT / "models" / "nox_model.joblib"
REPORT_PATH = PROJECT_ROOT / "models" / "model_report.json"

TARGET = "nitrogen_oxides"
TARGET_LABEL = "NOx"
TARGET_UNIT = "mg/m³"

# The nine operating measurements used as model inputs.
# Excluded on purpose:
#   carbon_monoxide - a second exhaust measurement taken at the same time as NOx,
#                     not an operating input, so using it would be target leakage.
#   year            - a model cannot learn anything useful about a year it has
#                     never seen, so it would not help with future predictions.
FEATURES = {
    "ambient_temperature": ("Ambient temperature", "AT", "°C"),
    "ambient_pressure": ("Ambient pressure", "AP", "mbar"),
    "ambient_humidity": ("Ambient humidity", "AH", "%"),
    "air_filter_pressure_drop": ("Air filter pressure drop", "AFDP", "mbar"),
    "gas_turbine_exhaust_pressure": ("Exhaust pressure", "GTEP", "mbar"),
    "turbine_inlet_temperature": ("Turbine inlet temperature", "TIT", "°C"),
    "turbine_after_temperature": ("Turbine after temperature", "TAT", "°C"),
    "turbine_energy_yield": ("Turbine energy yield", "TEY", "MWh"),
    "compressor_discharge_pressure": ("Compressor discharge pressure", "CDP", "mbar"),
}
FEATURE_COLUMNS = list(FEATURES)

ALL_COLUMNS = FEATURE_COLUMNS + ["carbon_monoxide", TARGET, "year"]

# Chronological split (see README, "Machine learning methodology").
TRAIN_YEARS = (2014,)
TEST_YEAR = 2015

# The two emissions TurbineIQ can predict. Each has its own model.
# Training years differ because of each target's regime check (see README):
#   NOx shows a step change at the start of 2014, so only 2014 is used.
#   CO shows no such step change, so all years before the test year are used.
# Neither emission is used as an input for the other: both are exhaust
# measurements, not operating conditions.
TARGETS = {
    "nox": {
        "column": "nitrogen_oxides",
        "label": "NOx",
        "name": "Nitrogen oxides",
        "unit": "mg/m³",
        "train_years": (2014,),
        "accuracy_band": 10,  # mg/m³, used for "share of predictions within ±band"
        "model_path": PROJECT_ROOT / "models" / "nox_model.joblib",
        "report_path": PROJECT_ROOT / "models" / "model_report.json",
    },
    "co": {
        "column": "carbon_monoxide",
        "label": "CO",
        "name": "Carbon monoxide",
        "unit": "mg/m³",
        "train_years": (2011, 2012, 2013, 2014),
        "accuracy_band": 2,
        "model_path": PROJECT_ROOT / "models" / "co_model.joblib",
        "report_path": PROJECT_ROOT / "models" / "co_model_report.json",
    },
}
