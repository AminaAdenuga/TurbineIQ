import numpy as np
import pandas as pd
import pytest

from turbineiq.monitoring import flag_high_co, flag_high_nox, flag_high_values, robust_z_scores


@pytest.fixture
def noisy():
    rng = np.random.default_rng(3)
    return pd.Series(60 + rng.normal(0, 2, 1000))


def test_spike_is_flagged(noisy):
    s = noisy.copy()
    s[500] = 100
    out = flag_high_nox(s, window=200, min_periods=50)
    assert out.loc[500, "flagged"]
    assert out["flagged"].sum() <= 5  # only the spike, plus at most rare noise


def test_low_values_not_flagged(noisy):
    s = noisy.copy()
    s[500] = 10
    assert not flag_high_nox(s, window=200, min_periods=50).loc[500, "flagged"]


def test_warm_up_period_not_flagged(noisy):
    s = noisy.copy()
    s[10] = 100
    out = flag_high_nox(s, window=200, min_periods=50)
    assert out.loc[:48, "robust_z"].isna().all()
    assert not out.loc[10, "flagged"]


def test_baseline_excludes_current_value(noisy):
    out = robust_z_scores(noisy, window=100, min_periods=100)
    expected = noisy.iloc[100:200].median()  # hours 100..199 form the baseline for hour 200
    assert out.loc[200, "baseline_median"] == pytest.approx(expected)


def test_robust_z_hand_calculated():
    s = pd.Series([1, 2, 3, 4, 5, 10.0])
    out = robust_z_scores(s, window=5, min_periods=5)
    # baseline [1..5]: median 3, MAD 1 -> z = (10 - 3) / 1.4826
    assert out.loc[5, "robust_z"] == pytest.approx(7 / 1.4826)


def test_baseline_adapts_to_step_change():
    rng = np.random.default_rng(4)
    s = pd.Series(np.r_[70 + rng.normal(0, 2, 800), 60 + rng.normal(0, 2, 800)])
    out = flag_high_nox(s, window=200, min_periods=50)
    assert out.loc[1200:, "flagged"].mean() < 0.01


@pytest.mark.parametrize("kw", [{"threshold": 0}, {"window": 1}, {"window": 10, "min_periods": 20}])
def test_invalid_parameters(noisy, kw):
    with pytest.raises(ValueError):
        flag_high_nox(noisy, **kw)


def test_missing_values_rejected(noisy):
    s = noisy.copy()
    s[5] = np.nan
    with pytest.raises(ValueError):
        flag_high_nox(s)


def test_log_scale_flags_spike_in_skewed_series():
    rng = np.random.default_rng(5)
    s = pd.Series(rng.lognormal(0.5, 0.4, 1000))
    s[600] = 40.0
    out = flag_high_co(s, window=200, min_periods=50)
    assert out.loc[600, "flagged"]
    # baseline is the median on the log scale, converted back to original units
    expected = np.expm1(np.log1p(s.iloc[400:600]).median())
    assert out.loc[600, "baseline_median"] == pytest.approx(expected, rel=1e-9)
    assert out.loc[600, "baseline_median"] == pytest.approx(s.iloc[400:600].median(), rel=1e-3)


def test_log_scale_flags_fewer_routine_spikes_than_raw_scale():
    rng = np.random.default_rng(6)
    s = pd.Series(rng.lognormal(0.5, 0.6, 3000))
    raw = flag_high_values(s, window=300, min_periods=100)["flagged"].sum()
    logged = flag_high_values(s, window=300, min_periods=100, log_scale=True)["flagged"].sum()
    assert logged < raw


def test_log_scale_rejects_negative_values():
    with pytest.raises(ValueError):
        flag_high_values(pd.Series([1.0, -2.0, 3.0]), log_scale=True)
