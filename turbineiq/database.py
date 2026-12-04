"""SQLite storage and retrieval for the cleaned turbine observations.

One table, `observations`, holds the cleaned dataset. `hour_index` records
the original row order (the data is hourly and chronological, but exact
timestamps are not published), so time ordering survives the round trip.

Build the database from the command line:
    python -m turbineiq.database
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path

import pandas as pd

from turbineiq.config import ALL_COLUMNS, CLEANED_CSV, DATABASE_PATH, TARGET

NUMERIC_COLUMNS = [c for c in ALL_COLUMNS if c != "year"]

CREATE_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS observations (
    hour_index INTEGER PRIMARY KEY,
    year       INTEGER NOT NULL CHECK (year BETWEEN 2011 AND 2015),
    {", ".join(f"{c} REAL NOT NULL" for c in NUMERIC_COLUMNS)}
);
"""

CREATE_INDEXES_SQL = [
    "CREATE INDEX IF NOT EXISTS idx_obs_year ON observations (year);",
    "CREATE INDEX IF NOT EXISTS idx_obs_tey ON observations (turbine_energy_yield);",
]

# Columns a caller may filter or summarise on. Column names cannot be passed
# as SQL parameters, so anything inserted into SQL text is checked against
# this allow-list first. Values always go through `?` placeholders.
ALLOWED_COLUMNS = set(ALL_COLUMNS) | {"hour_index"}


def _check_column(name: str) -> str:
    if name not in ALLOWED_COLUMNS:
        raise ValueError(f"Unknown column: {name!r}")
    return name


def connect(db_path: Path | str = DATABASE_PATH) -> sqlite3.Connection:
    return sqlite3.connect(db_path)


# --------------------------------------------------------------------------
# Creation and insertion
# --------------------------------------------------------------------------
def create_schema(conn: sqlite3.Connection) -> None:
    conn.execute(CREATE_TABLE_SQL)
    for sql in CREATE_INDEXES_SQL:
        conn.execute(sql)
    conn.commit()


def insert_observations(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    """Insert rows with a parameterised INSERT. Returns rows inserted.

    The DataFrame index is used as hour_index, so pass the cleaned dataset
    with its original 0..n-1 index.
    """
    missing = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df[ALL_COLUMNS].isna().any().any():
        raise ValueError("Cannot insert rows with missing values")

    columns = ["hour_index"] + ALL_COLUMNS
    placeholders = ", ".join("?" for _ in columns)
    sql = f"INSERT INTO observations ({', '.join(columns)}) VALUES ({placeholders})"
    rows = [
        (int(idx), *(int(r.year) if c == "year" else float(getattr(r, c)) for c in ALL_COLUMNS))
        for idx, r in zip(df.index, df.itertuples(index=False))
    ]
    with conn:  # commits on success, rolls back on error
        conn.executemany(sql, rows)
    return len(rows)


def build_database(
    db_path: Path | str = DATABASE_PATH, csv_path: Path | str = CLEANED_CSV
) -> int:
    """(Re)create the database from the cleaned CSV. Returns the row count."""
    db_path = Path(db_path)
    if db_path.exists():
        db_path.unlink()
    df = pd.read_csv(csv_path)
    with connect(db_path) as conn:
        create_schema(conn)
        insert_observations(conn, df)
        count = conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
    conn.close()
    return count


def ensure_database(db_path: Path | str = DATABASE_PATH) -> Path:
    """Build the database if it does not exist yet."""
    db_path = Path(db_path)
    if not db_path.exists():
        build_database(db_path)
    return db_path


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------
def fetch_observations(
    conn: sqlite3.Connection,
    columns: list[str] | None = None,
    years: list[int] | None = None,
    ranges: dict[str, tuple[float, float]] | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Retrieve observations filtered by year and by operating-condition ranges.

    Example: ranges={"ambient_temperature": (0, 10)} returns cold-weather hours.
    """
    cols = ["hour_index"] + [_check_column(c) for c in (columns or ALL_COLUMNS) if c != "hour_index"]
    where, params = [], []
    if years:
        where.append(f"year IN ({', '.join('?' for _ in years)})")
        params.extend(int(y) for y in years)
    for col, (low, high) in (ranges or {}).items():
        if low > high:
            raise ValueError(f"Range for {col} has min > max")
        where.append(f"{_check_column(col)} BETWEEN ? AND ?")
        params.extend([float(low), float(high)])

    sql = f"SELECT {', '.join(cols)} FROM observations"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY hour_index"
    if limit is not None:
        sql += " LIMIT ?"
        params.append(int(limit))
    return pd.read_sql_query(sql, conn, params=params)


def column_bounds(conn: sqlite3.Connection, column: str) -> tuple[float, float]:
    col = _check_column(column)
    low, high = conn.execute(f"SELECT MIN({col}), MAX({col}) FROM observations").fetchone()
    return float(low), float(high)


# --------------------------------------------------------------------------
# Summary statistics in SQL
# --------------------------------------------------------------------------
def _with_std(df: pd.DataFrame) -> pd.DataFrame:
    # SQLite has no STDEV(); variance is computed in SQL, square root here.
    df["std"] = [math.sqrt(max(v, 0.0) * n / (n - 1)) if n > 1 else float("nan")
                 for v, n in zip(df.pop("variance"), df["count"])]
    return df


def summary_by_year(conn: sqlite3.Connection, column: str = TARGET) -> pd.DataFrame:
    """Count, mean, min, max and standard deviation of a column for each year."""
    col = _check_column(column)
    sql = f"""
        SELECT year,
               COUNT(*)                                AS count,
               AVG({col})                              AS mean,
               MIN({col})                              AS min,
               MAX({col})                              AS max,
               AVG({col} * {col}) - AVG({col}) * AVG({col}) AS variance
        FROM observations
        GROUP BY year
        ORDER BY year
    """
    return _with_std(pd.read_sql_query(sql, conn))


def summary_overall(conn: sqlite3.Connection, columns: list[str]) -> pd.DataFrame:
    """One row of summary statistics per requested column."""
    parts = []
    for c in columns:
        col = _check_column(c)
        parts.append(
            f"SELECT '{col}' AS variable, COUNT({col}) AS count, AVG({col}) AS mean, "
            f"MIN({col}) AS min, MAX({col}) AS max, "
            f"AVG({col}*{col}) - AVG({col})*AVG({col}) AS variance FROM observations"
        )
    return _with_std(pd.read_sql_query(" UNION ALL ".join(parts), conn))


def nox_by_load_band(conn: sqlite3.Connection) -> pd.DataFrame:
    """Mean NOx by turbine-energy-yield band, using CASE WHEN to group rows."""
    sql = """
        SELECT CASE
                 WHEN turbine_energy_yield < 120 THEN '1 · <120 MWh'
                 WHEN turbine_energy_yield < 135 THEN '2 · 120–135 MWh'
                 WHEN turbine_energy_yield < 150 THEN '3 · 135–150 MWh'
                 ELSE                                 '4 · ≥150 MWh'
               END                     AS load_band,
               COUNT(*)                AS count,
               ROUND(AVG(nitrogen_oxides), 2)       AS mean_nox,
               ROUND(AVG(ambient_temperature), 2)   AS mean_ambient_temp
        FROM observations
        GROUP BY load_band
        ORDER BY load_band
    """
    return pd.read_sql_query(sql, conn)


if __name__ == "__main__":
    n = build_database()
    print(f"Built {DATABASE_PATH} with {n} observations")
    with connect() as c:
        print(summary_by_year(c).round(2).to_string(index=False))
        print(nox_by_load_band(c).to_string(index=False))
