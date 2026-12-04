"""Transparent flagging of unusually high NOx readings.

Method: rolling robust z-score.
For each hour, compare the measured NOx with the median of the preceding
`window` hours. The spread is measured with the MAD (median absolute
deviation), which, unlike the standard deviation, is not inflated by the
very spikes we are trying to find. 1.4826 x MAD approximates one standard
deviation for normally distributed data.

    robust_z = (NOx - rolling median) / (1.4826 x rolling MAD)

Hours with robust_z above the threshold are flagged *for review*. A flag
means "unusual relative to the recent past", not a confirmed fault or a
regulatory exceedance: the dataset has no fault logs or permit limits.

Using only *preceding* hours mirrors how monitoring works in real time and
lets the baseline follow slow changes such as the 2014 step change in NOx.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MAD_TO_SD = 1.4826
DEFAULT_WINDOW = 720       # hours, about 30 days
DEFAULT_MIN_PERIODS = 168  # need at least a week of history before flagging
DEFAULT_THRESHOLD = 3.5


def robust_z_scores(
    values: pd.Series,
    window: int = DEFAULT_WINDOW,
    min_periods: int = DEFAULT_MIN_PERIODS,
) -> pd.DataFrame:
    """Return rolling median, MAD and robust z for each value (trailing window)."""
    if window < 2 or min_periods < 2 or min_periods > window:
        raise ValueError("Need 2 <= min_periods <= window")
    s = pd.Series(values, dtype=float).reset_index(drop=True)
    if s.isna().any():
        raise ValueError("values contain missing data")

    history = s.shift(1)  # exclude the current hour from its own baseline
    rolling = history.rolling(window, min_periods=min_periods)
    median = rolling.median()
    mad = rolling.apply(lambda w: np.median(np.abs(w - np.median(w))), raw=True)
    scale = MAD_TO_SD * mad
    z = (s - median) / scale.replace(0, np.nan)
    return pd.DataFrame({"baseline_median": median, "robust_scale": scale, "robust_z": z})


def flag_high_values(
    values: pd.Series,
    threshold: float = DEFAULT_THRESHOLD,
    window: int = DEFAULT_WINDOW,
    min_periods: int = DEFAULT_MIN_PERIODS,
    log_scale: bool = False,
) -> pd.DataFrame:
    """Add a boolean `flagged` column: robust z above threshold (high side only).

    log_scale=True scores log(1 + value) instead of the raw value. Use it for
    strongly right-skewed measurements such as CO, where ordinary spikes would
    otherwise look extreme against the median.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    s = pd.Series(values, dtype=float)
    if log_scale:
        if (s < 0).any():
            raise ValueError("log_scale needs non-negative values")
        s = np.log1p(s)
    out = robust_z_scores(s, window, min_periods)
    if log_scale:  # report the baseline in the original units
        out["baseline_median"] = np.expm1(out["baseline_median"])
    out["flagged"] = out["robust_z"] > threshold  # NaN (warm-up) compares False
    return out


def flag_high_nox(values: pd.Series, **kwargs) -> pd.DataFrame:
    """NOx flagging: robust z on the raw values."""
    return flag_high_values(values, **kwargs)


def flag_high_co(values: pd.Series, **kwargs) -> pd.DataFrame:
    """CO flagging: robust z on log(1 + CO), because CO is strongly skewed."""
    return flag_high_values(values, log_scale=True, **kwargs)
