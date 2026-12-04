"""Train and evaluate the TurbineIQ emission models (NOx and CO).

Run from the project root:
    python train_model.py            # both models
    python train_model.py --target co

Writes, for each target (paths in turbineiq/config.py):
    models/<target>_model.joblib   fitted pipeline + metadata used by the app
    models/<...>report.json        every number reported in the README and app

Methodology (explained in the README):
  * Chronological split: train on earlier years, test once on 2015. Rows are
    consecutive hourly readings, so a random split would put near-identical
    neighbours of each test row into training and inflate the scores.
  * Training window: decided by a regime check on training-period data only.
    NOx shows a step change at the start of 2014, so only 2014 is used;
    CO does not, so 2011-2014 is used.
  * The algorithm is chosen by time-ordered cross-validation inside the
    training window. The 2015 test set is not used for choosing.
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from turbineiq.config import CLEANED_CSV, FEATURE_COLUMNS, TARGETS, TEST_YEAR
from turbineiq.modelling import regression_metrics

RANDOM_STATE = 42
CV_SPLITS = 5
CV_GAP = 24  # hours left out between each CV train and validation block
STEP_CHANGE_RATIO = 0.5  # regime-check threshold, as a fraction of the target's std


def candidate_models() -> dict[str, Pipeline]:
    """The baseline and three algorithms compared. Each is a Pipeline so the
    preprocessing (scaling) is fitted only on training folds and saved with
    the model."""
    return {
        "Baseline (training mean)": Pipeline([("model", DummyRegressor(strategy="mean"))]),
        "Linear regression": Pipeline(
            [("scale", StandardScaler()), ("model", LinearRegression())]
        ),
        "Random forest": Pipeline(
            [("model", RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                             n_jobs=-1, random_state=RANDOM_STATE))]
        ),
        "Gradient boosting": Pipeline(
            [("model", HistGradientBoostingRegressor(random_state=RANDOM_STATE))]
        ),
    }


def rounded(d: dict, ndigits: int = 3) -> dict:
    return {k: round(v, ndigits) if isinstance(v, float) else v for k, v in d.items()}


def regime_check(df: pd.DataFrame, target: str) -> dict:
    """Fit on 2011-2013 and measure the mean error on each quarter of 2014.

    Uses training-period data only. A step change is declared when every
    quarter is off in the same direction by more than STEP_CHANGE_RATIO
    times the 2011-2013 standard deviation of the target.
    """
    early = df[df["year"] <= 2013]
    probe = HistGradientBoostingRegressor(random_state=RANDOM_STATE)
    probe.fit(early[FEATURE_COLUMNS], early[target])
    later = df[df["year"] == 2014]
    resid = later[target].to_numpy() - probe.predict(later[FEATURE_COLUMNS])
    quarters = [float(q.mean()) for q in np.array_split(resid, 4)]
    threshold = STEP_CHANGE_RATIO * float(early[target].std())
    same_sign = all(q > 0 for q in quarters) or all(q < 0 for q in quarters)
    step = same_sign and all(abs(q) > threshold for q in quarters)
    return {
        "description": "Model fitted on 2011-2013; mean (measured - predicted) on each "
                       "quarter of 2014, mg/m³",
        "mean_residual_by_quarter_2014": [round(q, 2) for q in quarters],
        "threshold": round(threshold, 2),
        "rule": f"step change if all quarters share a sign and exceed {STEP_CHANGE_RATIO} x "
                "the 2011-2013 standard deviation",
        "step_change_detected": step,
        "yearly_mean": {int(k): round(float(v), 2)
                        for k, v in df.groupby("year")[target].mean().items()},
    }


def train(key: str, df: pd.DataFrame) -> None:
    spec = TARGETS[key]
    target, label = spec["column"], spec["label"]
    other_emissions = [t["column"] for k, t in TARGETS.items() if k != key]
    train_years = spec["train_years"]
    print(f"\n{'=' * 70}\n{label} ({target})\n{'=' * 70}")
    report: dict = {"target": target, "label": label, "unit": spec["unit"]}

    # ------------------------------------------- 1. regime check, training data only
    regime = regime_check(df, target)
    expected = (2014,) if regime["step_change_detected"] else tuple(range(2011, TEST_YEAR))
    regime["training_years_implied"] = list(expected)
    assert tuple(train_years) == expected, (
        f"config train_years {train_years} disagree with the regime check {expected}")
    report["regime_check"] = regime
    print("Regime check, 2014 mean residual by quarter:",
          regime["mean_residual_by_quarter_2014"], "| threshold", regime["threshold"],
          "| step change:", regime["step_change_detected"])

    # --------------------------------------------------------------- 2. split
    train_df = df[df["year"].isin(train_years)]
    test_df = df[df["year"] == TEST_YEAR]
    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[target]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[target]

    # ------------------------------------------------------- leakage checks
    assert target not in FEATURE_COLUMNS
    assert not set(other_emissions) & set(FEATURE_COLUMNS) and "year" not in FEATURE_COLUMNS
    assert set(train_df["year"]).isdisjoint({TEST_YEAR}), "train/test years overlap"
    assert train_df.index.max() < test_df.index.min(), "test rows must come after training rows"
    shared_rows = len(pd.merge(X_train.round(6), X_test.round(6), how="inner"))
    report["leakage_checks"] = {
        "features": FEATURE_COLUMNS,
        "excluded": {
            **{c: "simultaneous exhaust measurement, not an operating input" for c in other_emissions},
            "year": "cannot generalise to unseen years",
        },
        "train_years": list(train_years),
        "test_year": TEST_YEAR,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "identical_feature_rows_in_both_sets": shared_rows,
    }
    print(f"Train {len(train_df)} rows {train_years} | test {len(test_df)} rows ({TEST_YEAR})"
          f" | shared feature rows: {shared_rows}")

    # -------------------- 3. time-ordered cross-validation (model selection)
    tscv = TimeSeriesSplit(n_splits=CV_SPLITS, gap=CV_GAP)
    cv_rows = []
    for name, pipe in candidate_models().items():
        val_scores, train_scores = [], []
        for tr_idx, va_idx in tscv.split(X_train):
            m = clone(pipe).fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            val_scores.append(regression_metrics(y_train.iloc[va_idx], m.predict(X_train.iloc[va_idx])))
            train_scores.append(regression_metrics(y_train.iloc[tr_idx], m.predict(X_train.iloc[tr_idx])))
        v, t = pd.DataFrame(val_scores), pd.DataFrame(train_scores)
        cv_rows.append({
            "model": name,
            "cv_mae": v["mae"].mean(), "cv_mae_std": v["mae"].std(),
            "cv_rmse": v["rmse"].mean(),
            "cv_r2": v["r2"].mean(), "cv_r2_std": v["r2"].std(),
            "cv_train_r2": t["r2"].mean(),
        })
    cv_table = pd.DataFrame(cv_rows)
    print("\nTime-ordered CV on training window:\n", cv_table.round(3).to_string(index=False))
    algorithms = cv_table[cv_table["model"] != "Baseline (training mean)"]
    selected = algorithms.sort_values("cv_mae").iloc[0]["model"]
    print(f"Selected by lowest CV MAE: {selected}")
    report["cross_validation"] = {
        "method": f"TimeSeriesSplit, {CV_SPLITS} folds, {CV_GAP}-hour gap, within training years",
        "selection_rule": "lowest mean CV MAE among the three algorithms",
        "note": "Validation blocks are short, so fold R² can be unstable or negative; "
                "MAE is the more reliable comparison.",
        "selected_model": selected,
        "results": [rounded(r) for r in cv_rows],
    }

    # --------------------------------- 4. fit on full training set, test once
    fitted, test_rows = {}, []
    for name, pipe in candidate_models().items():
        m = pipe.fit(X_train, y_train)
        fitted[name] = m
        test_m = regression_metrics(y_test, m.predict(X_test))
        train_m = regression_metrics(y_train, m.predict(X_train))
        test_rows.append({"model": name, **{f"test_{k}": v for k, v in test_m.items()},
                          "train_r2": train_m["r2"]})
    print(f"\nHold-out test ({TEST_YEAR}):\n", pd.DataFrame(test_rows).round(3).to_string(index=False))
    report["test"] = {"year": TEST_YEAR, "results": [rounded(r) for r in test_rows]}

    best = fitted[selected]
    test_pred = best.predict(X_test)
    errors = test_pred - y_test.to_numpy()
    abs_err = np.abs(errors)
    halves = np.array_split(errors, 2)
    band = spec["accuracy_band"]
    report["selected_model_test_detail"] = {
        "median_abs_error": round(float(np.median(abs_err)), 3),
        "p90_abs_error": round(float(np.percentile(abs_err, 90)), 3),
        "accuracy_band": band,
        "share_within_band": round(float(np.mean(abs_err <= band)), 3),
        "share_within_half_band": round(float(np.mean(abs_err <= band / 2)), 3),
        "bias_first_half": round(float(halves[0].mean()), 3),
        "bias_second_half": round(float(halves[1].mean()), 3),
        "test_mean": round(float(y_test.mean()), 3),
    }

    # -------------------------------------- 5. which inputs does it rely on?
    imp = permutation_importance(best, X_test, y_test, n_repeats=5,
                                 random_state=RANDOM_STATE, scoring="neg_mean_absolute_error")
    report["permutation_importance"] = {
        "description": f"Increase in test MAE (mg/m³) when each input is shuffled, {TEST_YEAR}",
        "values": {c: round(float(v), 3) for c, v in
                   sorted(zip(FEATURE_COLUMNS, imp.importances_mean), key=lambda x: -x[1])},
    }

    # ------------------- 6. context: other training window / random split
    alt_years = tuple(range(2011, TEST_YEAR)) if tuple(train_years) == (2014,) else (2014,)
    alt = df[df["year"].isin(alt_years)]
    alt_rows = []
    for name, pipe in candidate_models().items():
        m = pipe.fit(alt[FEATURE_COLUMNS], alt[target])
        alt_rows.append({"model": name, **rounded(regression_metrics(y_test, m.predict(X_test)))})
    a, b = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)
    random_split = []
    for name, pipe in candidate_models().items():
        m = pipe.fit(a[FEATURE_COLUMNS], a[target])
        random_split.append({"model": name, **rounded(regression_metrics(b[target], m.predict(b[FEATURE_COLUMNS])))})
    report["comparison_not_used_for_selection"] = {
        "alternative_training_years": list(alt_years),
        "alternative_window_tested_on_2015": alt_rows,
        "random_80_20_split_all_years": random_split,
        "note": "The random split mixes neighbouring hours into train and test, so its "
                "score is optimistic and is shown only to illustrate leakage.",
    }
    print(f"\nTrained on {alt_years}, tested on {TEST_YEAR}:\n", pd.DataFrame(alt_rows).to_string(index=False))
    print("Random 80/20 split (leaky, illustration only):\n", pd.DataFrame(random_split).to_string(index=False))

    # ------------------------------------------------------------- 7. save
    input_ranges = {c: (float(X_train[c].min()), float(X_train[c].max())) for c in FEATURE_COLUMNS}
    bundle = {
        "pipeline": best,
        "model_name": selected,
        "features": FEATURE_COLUMNS,
        "target": target,
        "label": label,
        "input_ranges": input_ranges,
        "train_years": list(train_years),
        "test_year": TEST_YEAR,
        "test_metrics": rounded(regression_metrics(y_test, test_pred)),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
    }
    model_path, report_path = spec["model_path"], spec["report_path"]
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path, compress=3)
    report["saved_model"] = {k: bundle[k] for k in
                             ("model_name", "train_years", "test_year", "test_metrics",
                              "trained_at", "sklearn_version", "python_version")}
    report["saved_model"]["input_ranges"] = input_ranges
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {model_path.name} ({model_path.stat().st_size / 1e6:.2f} MB) and {report_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", choices=sorted(TARGETS), help="train one model only")
    args = parser.parse_args()
    df = pd.read_csv(CLEANED_CSV)
    for key in ([args.target] if args.target else list(TARGETS)):
        train(key, df)


if __name__ == "__main__":
    main()
