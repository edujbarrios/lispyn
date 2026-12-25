"""Opt-in local scalar tracking for experiments."""
from contextlib import contextmanager, closing
from datetime import datetime, timezone
import json
import math
import sqlite3


@contextmanager
def experiment(name, *, database="lispyn.sqlite", **parameters):
    """Yield a log(metric, value, step) function. Commit each observation."""
    with closing(sqlite3.connect(database, timeout=30)) as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS runs(id INTEGER PRIMARY KEY, name TEXT, started TEXT,
            parameters TEXT, status TEXT);
        CREATE TABLE IF NOT EXISTS metrics(run INTEGER, metric TEXT, value REAL, step INTEGER);
        """)
        key = db.execute("INSERT INTO runs VALUES(NULL,?,?,?,?)", (
            name, datetime.now(timezone.utc).isoformat(), json.dumps(parameters, allow_nan=False),
            "running")).lastrowid
        db.commit()

        def log(metric, value, step):
            if not math.isfinite(value) or not isinstance(step, int):
                raise ValueError("Expected finite metric and integer step")
            db.execute("INSERT INTO metrics VALUES(?,?,?,?)", (key, metric, float(value), step))
            db.commit()

        status = "failed"
        try:
            yield log
            status = "completed"
        finally:
            db.execute("UPDATE runs SET status=? WHERE id=?", (status, key))
            db.commit()


def runs(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row, metrics=[dict(m) for m in db.execute(
            "SELECT metric,value,step FROM metrics WHERE run=? ORDER BY step", (row["id"],))])
            for row in db.execute("SELECT * FROM runs ORDER BY id DESC")]
