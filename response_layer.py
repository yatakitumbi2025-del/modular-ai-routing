"""Response layer (port 7000).

Turns a finished job record into something a human reads, and persists it to
SQLite so history survives a restart. This is the only service allowed to decide
how numbers are phrased.

SQLite rather than a deque because a phone gets killed, rebooted and updated far
more often than a server does, and a throughput history is only useful if it
spans more than one session.
"""

import json
import sqlite3
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, request

import common

log = common.get_logger("response_layer")
app = Flask(__name__)

DB_PATH = Path(__file__).resolve().parent / "data" / "runs.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

_db = sqlite3.connect(DB_PATH, check_same_thread=False)
_db.row_factory = sqlite3.Row
_db_lock = threading.Lock()

with _db_lock:
    _db.executescript("""
        CREATE TABLE IF NOT EXISTS runs (
            job_id      TEXT PRIMARY KEY,
            state       TEXT,
            route       TEXT,
            op          TEXT,
            operations  REAL,
            throughput  REAL,
            duration    REAL,
            checksum    REAL,
            detail      TEXT,
            recorded_at REAL
        );
        CREATE INDEX IF NOT EXISTS runs_recorded ON runs(recorded_at DESC);
    """)
    _db.commit()

_UNITS = [(1e15, "P"), (1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "K")]


def _si(value: float, suffix: str = "") -> str:
    value = float(value or 0)
    for scale, prefix in _UNITS:
        if value >= scale:
            return f"{value / scale:.2f} {prefix}{suffix}".strip()
    return f"{value:.0f} {suffix}".strip()


def _duration(seconds: float) -> str:
    seconds = float(seconds or 0)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


HEADLINES = {"finished": "Run complete", "cancelled": "Run cancelled",
             "failed": "Run failed", "running": "Run in progress",
             "queued": "Run queued"}


def _summarise(job: dict) -> dict:
    state = job.get("state", "unknown")
    flops = job.get("flops_done", 0)
    return {
        "job_id": job.get("job_id"),
        "headline": HEADLINES.get(state, "Unknown state"),
        "state": state,
        "route": job.get("route"),
        "op": job.get("op"),
        "operations": flops,
        "operations_display": _si(flops, "FLOP"),
        "throughput": job.get("flops_per_second", 0),
        "throughput_display": _si(job.get("flops_per_second", 0), "FLOP/s"),
        "duration_display": _duration(job.get("elapsed_seconds", 0)),
        "completion_percent": round(100 * float(job.get("progress", 0)), 1),
        "checksum": job.get("checksum"),
        "detail": job.get("extra", {}),
        "error": job.get("error"),
        "note": job.get("note"),
        "recorded_at": time.time(),
    }


@app.post("/telemetry")
def telemetry():
    job = request.get_json(silent=True) or {}
    summary = _summarise(job)

    if summary["state"] in {"finished", "cancelled", "failed"}:
        with _db_lock:
            _db.execute(
                """INSERT OR REPLACE INTO runs
                   (job_id, state, route, op, operations, throughput, duration,
                    checksum, detail, recorded_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (summary["job_id"], summary["state"], summary["route"],
                 summary["op"], summary["operations"], summary["throughput"],
                 job.get("elapsed_seconds", 0), summary["checksum"],
                 json.dumps(summary["detail"]), summary["recorded_at"]))
            _db.commit()
        log.info("recorded %s: %s via %s", summary["job_id"],
                 summary["operations_display"], summary["route"])

    return jsonify({"telemetry": summary})


@app.get("/history")
def history():
    limit = min(int(request.args.get("limit", common.MAX_JOB_HISTORY)), 500)
    with _db_lock:
        rows = _db.execute(
            "SELECT * FROM runs ORDER BY recorded_at DESC LIMIT ?", (limit,)
        ).fetchall()
        totals = _db.execute(
            """SELECT COUNT(*) AS runs, COALESCE(SUM(operations), 0) AS total,
                      COALESCE(MAX(throughput), 0) AS peak
               FROM runs"""
        ).fetchone()

    runs = [{
        "job_id": r["job_id"], "state": r["state"], "route": r["route"],
        "op": r["op"], "operations": r["operations"],
        "operations_display": _si(r["operations"], "FLOP"),
        "throughput_display": _si(r["throughput"], "FLOP/s"),
        "duration_display": _duration(r["duration"]),
        "recorded_at": r["recorded_at"],
    } for r in rows]

    return jsonify({
        "runs": runs,
        "aggregate": {
            "run_count": totals["runs"],
            "total_operations": totals["total"],
            "total_operations_display": _si(totals["total"], "FLOP"),
            "peak_throughput_display": _si(totals["peak"], "FLOP/s"),
        },
    })


@app.post("/history/clear")
def clear():
    with _db_lock:
        _db.execute("DELETE FROM runs")
        _db.commit()
    return jsonify({"cleared": True})


@app.get("/healthz")
def healthz():
    with _db_lock:
        count = _db.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    return jsonify({"service": "response_layer", "ok": True,
                    "runs_recorded": count, "database": str(DB_PATH.name)})


if __name__ == "__main__":
    common.serve(app, common.TELEMETRY_PORT, "response_layer")
