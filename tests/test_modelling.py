import math

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from turbineiq.config import CLEANED_CSV, FEATURE_COLUMNS, MODEL_PATH, TARGET
from turbineiq.modelling import (
    load_model_bundle,
    predict_frame,
    predict_nox,
    regression_metrics,
    validate_inputs,
)


# ------------------------------------------------------------ metrics
def test_metrics_hand_calculated():
    m = regression_metrics([1, 2, 3, 4], [2, 2, 3, 6])
    # errors: +1, 0, 0, +2
    assert m["mae"] == pytest.approx(0.75)
    assert m["rmse"] == pytest.approx(math.sqrt(5 / 4))
    assert m["bias"] == pytest.approx(0.75)
    assert m["r2"] == pytest.approx(1 - 5 / 5)  # SS_tot = 5


def test_metrics_match_sklearn():
    rng = np.random.default_rng(1)
    y = rng.normal(60, 10, 500)
    p = y + rng.normal(0, 5, 500)
    m = regression_metrics(y, p)
    assert m["mae"] == pytest.approx(mean_absolute_error(y, p))
    assert m["rmse"] == pytest.approx(root_mean_squared_error(y, p))
    assert m["r2"] == pytest.approx(r2_score(y, p))


def test_metrics_perfect_and_mean_predictions():
    y = np.array([50.0, 60.0, 70.0])
    assert regression_metrics(y, y)["r2"] == pytest.approx(1.0)
    assert regression_metrics(y, np.full(3, y.mean()))["r2"] == pytest.approx(0.0)


@pytest.mark.parametrize("y, p", [([1, 2], [1]), ([], []), ([1, np.nan], [1, 2]), ([1, 2], [1, np.inf])])
def test_metrics_reject_bad_input(y, p):
    with pytest.raises(ValueError):
        regression_metrics(y, p)


# ------------------------------------------------------------ loading
@pytest.fixture(scope="module")
def bundle():
    return load_model_bundle()


def test_bundle_contents(bundle):
    assert bundle["features"] == FEATURE_COLUMNS
    assert set(bundle["input_ranges"]) == set(FEATURE_COLUMNS)
    assert hasattr(bundle["pipeline"], "predict")


def test_missing_model_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model_bundle(tmp_path / "nope.joblib")


def test_model_with_wrong_features_rejected(tmp_path, bundle):
    bad = dict(bundle, features=FEATURE_COLUMNS[:-1])
    joblib.dump(bad, tmp_path / "bad.joblib")
    with pytest.raises(ValueError):
        load_model_bundle(tmp_path / "bad.joblib")


def test_saved_model_reproduces_reported_test_metrics(bundle):
    """The model on disk is the one that was evaluated."""
    df = pd.read_csv(CLEANED_CSV)
    test = df[df["year"] == bundle["test_year"]]
    m = regression_metrics(test[TARGET], predict_frame(bundle, test))
    for k in ("mae", "rmse", "r2"):
        assert m[k] == pytest.approx(bundle["test_metrics"][k], abs=1e-3)


# ------------------------------------------------------- validation
@pytest.fixture
def good_values(bundle):
    return {c: (lo + hi) / 2 for c, (lo, hi) in bundle["input_ranges"].items()}


def test_valid_input_has_no_warnings(bundle, good_values):
    v = validate_inputs(good_values, bundle["input_ranges"])
    assert v.warnings == []
    assert list(v.frame.columns) == FEATURE_COLUMNS


def test_numeric_strings_accepted(bundle, good_values):
    vals = {c: str(v) for c, v in good_values.items()}
    assert validate_inputs(vals, bundle["input_ranges"]).frame.shape == (1, 9)


@pytest.mark.parametrize("bad", [None, "abc", "", float("nan"), float("inf"), True, [1.0]])
def test_invalid_values_rejected(bundle, good_values, bad):
    good_values["ambient_temperature"] = bad
    with pytest.raises(ValueError):
        validate_inputs(good_values, bundle["input_ranges"])


def test_missing_feature_rejected(bundle, good_values):
    good_values.pop("compressor_discharge_pressure")
    with pytest.raises(ValueError, match="missing"):
        validate_inputs(good_values, bundle["input_ranges"])


def test_unknown_feature_rejected(bundle, good_values):
    good_values["carbon_monoxide"] = 2.0
    with pytest.raises(ValueError, match="Unknown"):
        validate_inputs(good_values, bundle["input_ranges"])


def test_out_of_range_gives_warning_not_error(bundle, good_values):
    hi = bundle["input_ranges"]["ambient_temperature"][1]
    good_values["ambient_temperature"] = hi + 5
    v = validate_inputs(good_values, bundle["input_ranges"])
    assert len(v.warnings) == 1 and "extrapolation" in v.warnings[0]


# ------------------------------------------------------- prediction
def test_predict_returns_plausible_float(bundle, good_values):
    pred, warnings = predict_nox(bundle, good_values)
    assert isinstance(pred, float) and math.isfinite(pred)
    assert 0 < pred < 200
    assert warnings == []


def test_predict_matches_pipeline_directly(bundle, good_values):
    pred, _ = predict_nox(bundle, good_values)
    direct = bundle["pipeline"].predict(pd.DataFrame([good_values])[FEATURE_COLUMNS])[0]
    assert pred == pytest.approx(direct)


def test_predict_is_deterministic(bundle, good_values):
    assert predict_nox(bundle, good_values)[0] == predict_nox(bundle, good_values)[0]


def test_predict_frame_rejects_missing_column_and_nan(bundle):
    df = pd.read_csv(CLEANED_CSV).head(5)
    with pytest.raises(ValueError):
        predict_frame(bundle, df.drop(columns=["ambient_pressure"]))
    df.loc[0, "ambient_pressure"] = np.nan
    with pytest.raises(ValueError):
        predict_frame(bundle, df)


def test_model_file_exists():
    assert MODEL_PATH.exists()


# ------------------------------------------------------- both targets
from turbineiq.config import TARGETS  # noqa: E402


@pytest.mark.parametrize("key", sorted(TARGETS))
def test_each_saved_model_reproduces_its_reported_metrics(key):
    spec = TARGETS[key]
    b = load_model_bundle(spec["model_path"])
    assert b["target"] == spec["column"]
    assert spec["column"] not in b["features"]
    assert not {t["column"] for t in TARGETS.values()} & set(b["features"])
    df = pd.read_csv(CLEANED_CSV)
    test = df[df["year"] == b["test_year"]]
    assert set(b["train_years"]).isdisjoint({b["test_year"]})
    m = regression_metrics(test[spec["column"]], predict_frame(b, test))
    for k in ("mae", "rmse", "r2"):
        assert m[k] == pytest.approx(b["test_metrics"][k], abs=1e-3)
