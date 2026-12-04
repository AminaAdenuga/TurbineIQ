import sqlite3

import numpy as np
import pandas as pd
import pytest

from turbineiq import database as db
from turbineiq.config import ALL_COLUMNS, CLEANED_CSV, TARGET


@pytest.fixture
def small_df():
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame({c: rng.uniform(1, 100, n) for c in ALL_COLUMNS if c != "year"})
    df["year"] = np.repeat([2011, 2012], n // 2)
    df["turbine_energy_yield"] = np.linspace(110, 160, n)
    return df[ALL_COLUMNS]


@pytest.fixture
def conn(small_df):
    c = sqlite3.connect(":memory:")
    db.create_schema(c)
    db.insert_observations(c, small_df)
    yield c
    c.close()


def test_table_created_with_all_columns(conn):
    cols = [r[1] for r in conn.execute("PRAGMA table_info(observations)")]
    assert cols[0] == "hour_index"
    assert sorted(cols[1:]) == sorted(ALL_COLUMNS)


def test_insert_and_count(conn, small_df):
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == len(small_df)


def test_round_trip_values_preserved(conn, small_df):
    out = db.fetch_observations(conn)
    pd.testing.assert_frame_equal(out[ALL_COLUMNS], small_df.reset_index(drop=True), check_dtype=False)
    assert out["hour_index"].tolist() == list(range(len(small_df)))


def test_filter_by_year_and_range(conn, small_df):
    out = db.fetch_observations(conn, years=[2012], ranges={"turbine_energy_yield": (130, 150)})
    expected = small_df[(small_df.year == 2012) & small_df.turbine_energy_yield.between(130, 150)]
    assert len(out) == len(expected) > 0
    assert set(out["year"]) == {2012}


def test_filter_rejects_unknown_column(conn):
    with pytest.raises(ValueError):
        db.fetch_observations(conn, ranges={"year; DROP TABLE observations": (0, 1)})
    assert conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] > 0


def test_filter_rejects_inverted_range(conn):
    with pytest.raises(ValueError):
        db.fetch_observations(conn, ranges={"ambient_temperature": (10, 0)})


def test_insert_rejects_missing_values(small_df):
    c = sqlite3.connect(":memory:")
    db.create_schema(c)
    bad = small_df.copy()
    bad.loc[3, TARGET] = np.nan
    with pytest.raises(ValueError):
        db.insert_observations(c, bad)
    assert c.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 0


def test_check_constraint_rejects_bad_year(conn):
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO observations (hour_index, year) VALUES (999, 1999)")


def test_summary_by_year_matches_pandas(conn, small_df):
    out = db.summary_by_year(conn, TARGET).set_index("year")
    g = small_df.groupby("year")[TARGET]
    np.testing.assert_allclose(out["mean"], g.mean())
    np.testing.assert_allclose(out["std"], g.std(), rtol=1e-9)
    np.testing.assert_allclose(out["max"], g.max())
    assert out["count"].tolist() == g.size().tolist()


def test_load_bands_cover_all_rows(conn, small_df):
    bands = db.nox_by_load_band(conn)
    assert bands["count"].sum() == len(small_df)


def test_build_database_from_cleaned_csv(tmp_path):
    path = tmp_path / "t.db"
    n = db.build_database(path)
    csv = pd.read_csv(CLEANED_CSV)
    assert n == len(csv) == 36726
    c = db.connect(path)
    try:
        sql_means = db.summary_by_year(c).set_index("year")["mean"]
    finally:
        c.close()
    np.testing.assert_allclose(sql_means, csv.groupby("year")[TARGET].mean())
