"""Model evaluation, loading, input validation and prediction."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import joblib
import numpy as np
import pandas as pd

from turbineiq.config import FEATURE_COLUMNS, FEATURES, MODEL_PATH


# --------------------------------------------------------------------------
# Evaluation metrics
# --------------------------------------------------------------------------
def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Return MAE, RMSE, R² and mean bias for a set of predictions.

    MAE  - average size of the error, in mg/m³.
    RMSE - like MAE but squares errors first, so large misses count more.
    R²   - share of the variation in measured NOx that the model explains
           (1 = perfect, 0 = no better than always predicting the mean,
           below 0 = worse than that).
    Bias - mean of (predicted - measured); positive means over-prediction.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same length")
    if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        raise ValueError("y_true and y_pred must not contain NaN or infinite values")

    errors = y_pred - y_true
    ss_res = float(np.sum(errors**2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "bias": float(np.mean(errors)),
    }


# --------------------------------------------------------------------------
# Loading the saved model bundle
# --------------------------------------------------------------------------
def load_model_bundle(path: Path | str = MODEL_PATH) -> dict:
    """Load the saved bundle: the fitted pipeline plus its metadata."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model at {path}. Run `python train_model.py` first."
        )
    bundle = joblib.load(path)
    required = {"pipeline", "features", "input_ranges", "model_name"}
    missing = required - set(bundle)
    if missing:
        raise ValueError(f"Model file is missing keys: {sorted(missing)}")
    if list(bundle["features"]) != FEATURE_COLUMNS:
        raise ValueError("Model was trained on a different feature set")
    return bundle


# --------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------
@dataclass
class ValidatedInput:
    frame: pd.DataFrame  # one row, columns in model order
    warnings: list[str] = field(default_factory=list)


def validate_inputs(values: Mapping[str, object], input_ranges: Mapping) -> ValidatedInput:
    """Check one set of operating values before prediction.

    Errors (raise ValueError): a feature is missing, not a number, NaN or
    infinite, or an unknown column is supplied.
    Warnings (returned): a value lies outside the range seen in training,
    so the model would be extrapolating and is less trustworthy.
    """
    unknown = set(values) - set(FEATURE_COLUMNS)
    if unknown:
        raise ValueError(f"Unknown input(s): {sorted(unknown)}")

    row, warnings = {}, []
    for col in FEATURE_COLUMNS:
        label, _, unit = FEATURES[col]
        if col not in values or values[col] is None:
            raise ValueError(f"{label} is missing")
        raw = values[col]
        if isinstance(raw, bool):
            raise ValueError(f"{label} must be a number")
        try:
            number = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{label} must be a number, got {raw!r}") from None
        if not math.isfinite(number):
            raise ValueError(f"{label} must be a finite number")

        low, high = input_ranges[col]
        if not low <= number <= high:
            warnings.append(
                f"{label} = {number:g} {unit} is outside the training range "
                f"({low:g}–{high:g} {unit}); the prediction is an extrapolation."
            )
        row[col] = number

    return ValidatedInput(pd.DataFrame([row], columns=FEATURE_COLUMNS), warnings)


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
def predict_nox(bundle: dict, values: Mapping[str, object]) -> tuple[float, list[str]]:
    """Validate one set of inputs and return (predicted NOx in mg/m³, warnings)."""
    checked = validate_inputs(values, bundle["input_ranges"])
    prediction = float(bundle["pipeline"].predict(checked.frame)[0])
    return prediction, checked.warnings


def predict_frame(bundle: dict, frame: pd.DataFrame) -> np.ndarray:
    """Predict NOx for many observations (rows with all nine features)."""
    missing = [c for c in FEATURE_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    X = frame[FEATURE_COLUMNS]
    if X.isna().any().any():
        raise ValueError("Feature columns contain missing values")
    return bundle["pipeline"].predict(X)
