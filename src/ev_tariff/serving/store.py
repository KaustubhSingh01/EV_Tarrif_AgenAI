"""Tariffs, job history and monitoring results in one SQLite file.

The daily job writes and the API only reads. A day is stored in one transaction, so a reader sees
either the old tariff or the new one, never a mix.
"""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from ev_tariff.data.panel import FloatArray, IntArray

DATABASE = "remastered_tariffs.sqlite"
Mode = Literal["shadow", "publish"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    job_id INTEGER PRIMARY KEY AUTOINCREMENT,
    day TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('shadow', 'publish')),
    takeover TEXT NOT NULL,
    created_utc TEXT NOT NULL,
    model_run TEXT,
    solver_status TEXT NOT NULL,
    fallback_triggered INTEGER NOT NULL CHECK (fallback_triggered IN (0, 1)),
    fallback_reason TEXT,
    solve_seconds REAL NOT NULL CHECK (solve_seconds >= 0),
    monitoring TEXT
);
CREATE TABLE IF NOT EXISTS tariffs (
    day TEXT NOT NULL,
    mode TEXT NOT NULL CHECK (mode IN ('shadow', 'publish')),
    zone_id INTEGER NOT NULL,
    hour INTEGER NOT NULL CHECK (hour BETWEEN 0 AND 23),
    price REAL NOT NULL CHECK (price > 0),
    reference_price REAL NOT NULL,
    limit_kw REAL NOT NULL,
    forecast_kwh REAL,
    low_kwh REAL,
    high_kwh REAL,
    expected_kwh REAL,
    job_id INTEGER NOT NULL REFERENCES jobs (job_id),
    PRIMARY KEY (day, mode, zone_id, hour)
) WITHOUT ROWID;
"""
OPTIONAL = ("forecast_kwh", "low_kwh", "high_kwh", "expected_kwh")


@dataclass(frozen=True)
class Job:
    day: date
    mode: Mode
    takeover: date  # first day of the unbroken run of tariffs that this one continues
    created_utc: str
    model_run: str | None  # None when no model could be loaded
    solver_status: str
    fallback_triggered: bool
    fallback_reason: str | None
    solve_seconds: float


@dataclass(frozen=True)
class Previous:
    """The tariff that the next one has to continue."""

    price: FloatArray  # hours by zones
    takeover: date


class TariffStore:
    """Opens a connection per operation. With `read_only`, writing is impossible."""

    def __init__(self, path: Path, read_only: bool = False) -> None:
        self.path = path
        self.read_only = read_only
        if read_only:
            if not path.is_file():
                raise FileNotFoundError(path)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(SCHEMA)

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        mode = "ro" if self.read_only else "rwc"
        address = f"{self.path.resolve().as_uri()}?mode={mode}"
        with closing(sqlite3.connect(address, uri=True, timeout=10)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:  # commits, or rolls back after an error
                yield connection

    def save(self, job: Job, zone_ids: IntArray, columns: dict[str, FloatArray | None]) -> int:
        """Store one day. `columns` maps column names to hours-by-zones arrays, or to None."""
        hours, zones = np.indices((24, zone_ids.size))
        values: list[list[Any]] = [
            zone_ids[zones.ravel()].tolist(),
            hours.ravel().tolist(),
        ]
        names = ["zone_id", "hour", *columns]
        for name, array in columns.items():
            if array is None:
                if name not in OPTIONAL:
                    raise ValueError(f"{name} is required")
                values.append([None] * zones.size)
            elif array.shape != zones.shape or not np.isfinite(array).all():
                raise ValueError(f"{name} must hold one finite number per hour and zone")
            else:
                values.append(array.ravel().tolist())
        with self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO jobs (day, mode, takeover, created_utc, model_run, solver_status,"
                " fallback_triggered, fallback_reason, solve_seconds)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job.day.isoformat(),
                    job.mode,
                    job.takeover.isoformat(),
                    job.created_utc,
                    job.model_run,
                    job.solver_status,
                    int(job.fallback_triggered),
                    job.fallback_reason,
                    job.solve_seconds,
                ),
            )
            job_id = int(cursor.lastrowid or 0)
            key = (job.day.isoformat(), job.mode)
            connection.execute("DELETE FROM tariffs WHERE day = ? AND mode = ?", key)
            marks = ", ".join("?" * (len(names) + 3))
            connection.executemany(
                f"INSERT INTO tariffs (day, mode, job_id, {', '.join(names)}) VALUES ({marks})",
                ((*key, job_id, *row) for row in zip(*values, strict=True)),
            )
        return job_id

    def save_monitoring(self, job_id: int, report: dict[str, Any]) -> None:
        text = json.dumps(report, allow_nan=False, default=str)
        with self._connection() as connection:
            connection.execute("UPDATE jobs SET monitoring = ? WHERE job_id = ?", (text, job_id))

    def _rows(self, query: str, arguments: tuple[Any, ...]) -> list[dict[str, Any]]:
        with self._connection() as connection:
            return [dict(row) for row in connection.execute(query, arguments)]

    def day(self, day: date, mode: Mode) -> pd.DataFrame:
        """All stored rows of one day, ordered by hour and zone position in the job."""
        rows = self._rows(
            "SELECT * FROM tariffs WHERE day = ? AND mode = ? ORDER BY hour, zone_id",
            (day.isoformat(), mode),
        )
        return pd.DataFrame(rows)

    def zone_day(self, day: date, mode: Mode, zone_id: int) -> list[dict[str, Any]]:
        return self._rows(
            "SELECT * FROM tariffs WHERE day = ? AND mode = ? AND zone_id = ? ORDER BY hour",
            (day.isoformat(), mode, zone_id),
        )

    def latest_day(self, mode: Mode) -> date | None:
        rows = self._rows("SELECT MAX(day) AS day FROM tariffs WHERE mode = ?", (mode,))
        return date.fromisoformat(rows[0]["day"]) if rows[0]["day"] else None

    def job(self, job_id: int) -> dict[str, Any]:
        return self._rows("SELECT * FROM jobs WHERE job_id = ?", (job_id,))[0]

    def recent_jobs(self, count: int) -> list[dict[str, Any]]:
        """Newest first."""
        return self._rows("SELECT * FROM jobs ORDER BY job_id DESC LIMIT ?", (count,))

    def previous(self, day: date, mode: Mode, zone_ids: IntArray) -> Previous | None:
        """The tariff stored for `day`, zones in the order of `zone_ids`, or None."""
        frame = self.day(day, mode)
        if frame.empty:
            return None
        table = frame.pivot(index="hour", columns="zone_id", values="price")
        if set(table.columns) != set(zone_ids.tolist()) or len(table) != 24:
            raise ValueError(f"The tariff stored for {day} does not cover the same zones and hours")
        job = self.job(int(frame["job_id"].iloc[0]))
        return Previous(
            price=table[zone_ids.tolist()].to_numpy(dtype=np.float64),
            takeover=date.fromisoformat(job["takeover"]),
        )
