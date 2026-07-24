"""Compute engine (port 9000).

Accepts a workload, returns a job id immediately, and runs it on a bounded pool
of worker threads. Kernels are blocked: memory stays at O(block^2) no matter how
large the nominal problem is.

Three extra things live here beyond the local kernels:

Checkpointing — every completed row-band of a matmul is written to SQLite. If
the process dies mid-run (OS reclaims memory, phone reboots, you fat-finger
stop_all.sh), /resumable lists what was left running and /resume/<job_id>
continues from the last saved band instead of starting over.

Cluster dispatch — cluster_matmul splits the same row-bands across peers
instead of running them all locally. A peer is just a worker_node.py instance;
whether it's on loopback (emulated) or a laptop on the LAN, the coordinator
talks to it the same way.

Everything else is exactly the single-node engine: same memory guard, same
bounded queue, same blocked kernels.
"""

import json
import math
import queue
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np
import requests
from flask import Flask, jsonify, request

import common
import matmul_kernel as mk

log = common.get_logger("compute_engine")
app = Flask(__name__)

_jobs: "OrderedDict[str, dict]" = OrderedDict()
_lock = threading.Lock()
_pending: "queue.Queue[dict]" = queue.Queue()
_submit_counter = 0

_peers: "dict[str, float]" = {}   # base_url -> last_seen
_peers_lock = threading.Lock()
for _host in common.PEER_HOSTS:
    _peers[_host if "://" in _host else f"http://{_host}"] = 0.0


# --- checkpoint store ---------------------------------------------------------
DB_PATH = Path(__file__).resolve().parent / "data" / "checkpoints.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
_db = sqlite3.connect(DB_PATH, check_same_thread=False)
_db.row_factory = sqlite3.Row
_db_lock = threading.Lock()

with _db_lock:
    _db.execute("""
        CREATE TABLE IF NOT EXISTS checkpoints (
            job_id TEXT PRIMARY KEY,
            spec TEXT,
            next_bi INTEGER,
            partial_checksum REAL,
            state TEXT,
            updated_at REAL
        )
    """)
    _db.commit()


def _checkpoint_save(job_id, spec, next_bi, checksum, state):
    with _db_lock:
        _db.execute(
            """INSERT OR REPLACE INTO checkpoints
               (job_id, spec, next_bi, partial_checksum, state, updated_at)
               VALUES (?,?,?,?,?,?)""",
            (job_id, json.dumps(spec), next_bi, checksum, state, time.time()))
        _db.commit()


def _checkpoint_drop(job_id):
    with _db_lock:
        _db.execute("DELETE FROM checkpoints WHERE job_id = ?", (job_id,))
        _db.commit()


def _checkpoint_load(job_id):
    with _db_lock:
        row = _db.execute("SELECT * FROM checkpoints WHERE job_id = ?",
                          (job_id,)).fetchone()
    return dict(row) if row else None


def _checkpoint_list(state=None):
    with _db_lock:
        if state:
            rows = _db.execute("SELECT * FROM checkpoints WHERE state = ?",
                               (state,)).fetchall()
        else:
            rows = _db.execute("SELECT * FROM checkpoints").fetchall()
    return [dict(r) for r in rows]


# On startup, anything still marked "running" was mid-flight when the process
# died. It is not corrupt — the checkpoint is exactly as of its last saved band.
for _row in _checkpoint_list("running"):
    _checkpoint_save(_row["job_id"], json.loads(_row["spec"]), _row["next_bi"],
                     _row["partial_checksum"], "interrupted")
    log.warning("job %s was interrupted at band %s/? — resumable",
               _row["job_id"], _row["next_bi"])


# --- memory accounting -------------------------------------------------------
PEAK_PER_UNIT = {"matmul": 20, "cluster_matmul": 20, "elementwise": 16,
                 "montecarlo": 24, "autotune": 20}


def estimated_peak_bytes(op: str, knob: int) -> int:
    factor = PEAK_PER_UNIT.get(op, 0)
    return factor * (knob * knob if op in ("matmul", "cluster_matmul", "autotune")
                     else knob)


def _fit_to_budget(op: str, knob: int, floor: int, budget: int):
    original = knob
    while knob > floor and estimated_peak_bytes(op, knob) > budget:
        knob //= 2
    if knob != original:
        return knob, (f"reduced from {original} to {knob} to stay within "
                      f"{budget // (1024 * 1024)} MB")
    return knob, None


# --- job bookkeeping ---------------------------------------------------------
def _new_job(spec: dict, job_id: str = None) -> dict:
    global _submit_counter
    with _lock:
        _submit_counter += 1
        order = _submit_counter
    job = {
        "job_id": job_id or uuid.uuid4().hex[:12],
        "order": order,
        "state": "queued",
        "spec": spec,
        "route": spec.get("route"),
        "op": spec.get("op"),
        "progress": 0.0,
        "units_done": 0,
        "units_total": spec.get("units_total", 0),
        "grid_side": spec.get("grid_side", 0),
        "flops_planned": spec.get("flops_planned", 0),
        "flops_done": 0,
        "checksum": None,
        "extra": {},
        "error": None,
        "note": spec.get("note"),
        "estimated_peak_bytes": spec.get("estimated_peak_bytes", 0),
        "started_at": None,
        "finished_at": None,
        "cancel": False,
    }
    with _lock:
        _jobs[job["job_id"]] = job
        while len(_jobs) > common.MAX_JOB_HISTORY:
            _jobs.popitem(last=False)
    return job


def _public(job: dict) -> dict:
    elapsed = 0.0
    if job["started_at"]:
        end = job["finished_at"] or time.time()
        elapsed = end - job["started_at"]
    rate = job["flops_done"] / elapsed if elapsed > 0 else 0.0
    # An autotune job deliberately runs slow candidates alongside fast ones, so
    # its average rate understates the result. Report the winner, which is what
    # a throughput figure is read as here.
    if job["op"] == "autotune" and job["extra"].get("best_gflops"):
        rate = job["extra"]["best_gflops"] * 1e9

    ahead = 0
    if job["state"] == "queued":
        with _lock:
            ahead = sum(1 for other in _jobs.values()
                        if other["state"] == "queued" and other["order"] < job["order"])

    return {
        "job_id": job["job_id"], "state": job["state"], "op": job["op"],
        "route": job["route"], "progress": round(job["progress"], 4),
        "units_done": job["units_done"], "units_total": job["units_total"],
        "grid_side": job["grid_side"], "flops_planned": job["flops_planned"],
        "flops_done": job["flops_done"], "flops_per_second": rate,
        "elapsed_seconds": elapsed, "checksum": job["checksum"],
        "extra": job["extra"], "error": job["error"], "note": job["note"],
        "estimated_peak_mb": round(job["estimated_peak_bytes"] / (1024 * 1024), 1),
        "queued_ahead": ahead,
    }


# --- local kernels -------------------------------------------------------------
def _run_matmul(job: dict) -> None:
    """Blocked matmul with checkpointing: every row-band's completion is saved,
    so a killed process resumes at the next band instead of from zero."""
    spec = job["spec"]
    n, blk, seed = spec["size"], spec["block"], spec["seed"]
    nb = math.ceil(n / blk)
    start_bi = spec.get("resume_from_bi", 0)
    checksum = spec.get("resume_checksum", 0.0)
    job["units_done"] = start_bi
    job["flops_done"] = sum(mk.band_flops(n, blk, i) for i in range(start_bi))

    for bi in range(start_bi, nb):
        if job["cancel"]:
            job["state"] = "cancelled"
            _checkpoint_drop(job["job_id"])
            return
        checksum += mk.row_band_checksum(n, blk, seed, bi, lambda: job["cancel"])
        job["units_done"] = bi + 1
        job["flops_done"] += mk.band_flops(n, blk, bi)
        job["progress"] = job["units_done"] / nb
        if (bi + 1) % common.CHECKPOINT_EVERY == 0:
            _checkpoint_save(job["job_id"], spec, bi + 1, checksum, "running")

    job["checksum"] = checksum
    job["extra"] = {"matrix_size": n, "block": blk, "blocks": nb,
                    "resumed_from_band": start_bi if start_bi else None}
    _checkpoint_drop(job["job_id"])


def _run_elementwise(job: dict) -> None:
    spec = job["spec"]
    total, chunk = spec["elements"], spec["chunk"]
    rng = np.random.default_rng(spec["seed"])
    acc, done = 0.0, 0
    while done < total:
        if job["cancel"]:
            job["state"] = "cancelled"
            return
        size = min(chunk, total - done)
        x = rng.random(size, dtype=np.float32)
        y = x * np.float32(1.0000001) + np.float32(0.5)
        acc += float(y.sum(dtype=np.float64))
        done += size
        job["units_done"] += 1
        job["flops_done"] += 3 * size
        job["progress"] = done / total
    job["checksum"] = acc
    job["extra"] = {"elements": total, "chunk": chunk, "mean": acc / total}


def _run_montecarlo(job: dict) -> None:
    spec = job["spec"]
    total, chunk = spec["trials"], spec["chunk"]
    rng = np.random.default_rng(spec["seed"])
    inside, done = 0, 0
    while done < total:
        if job["cancel"]:
            job["state"] = "cancelled"
            return
        size = min(chunk, total - done)
        x = rng.random(size, dtype=np.float32)
        y = rng.random(size, dtype=np.float32)
        inside += int(np.count_nonzero(x * x + y * y <= 1.0))
        done += size
        job["units_done"] += 1
        job["flops_done"] += 4 * size
        job["progress"] = done / total
    estimate = 4.0 * inside / done
    job["checksum"] = estimate
    job["extra"] = {"trials": total, "inside": inside, "pi_estimate": estimate,
                    "absolute_error": abs(estimate - math.pi)}


def _run_autotune(job: dict) -> None:
    spec = job["spec"]
    n, seed = spec["size"], spec["seed"]
    budget = common.per_job_budget_bytes()
    flops = 2 * n**3
    results = []
    for blk in spec["candidates"]:
        if job["cancel"]:
            job["state"] = "cancelled"
            return
        peak = estimated_peak_bytes("matmul", blk)
        peak_mb = round(peak / (1024 * 1024), 1)
        if peak > budget:
            results.append({"block": blk, "peak_mb": peak_mb,
                            "skipped": "over memory budget"})
        else:
            start = time.perf_counter()
            mk.full_pass(n, blk, seed, cancelled=lambda: job["cancel"])
            seconds = time.perf_counter() - start
            results.append({"block": blk, "peak_mb": peak_mb,
                            "seconds": round(seconds, 3),
                            "gflops": round(flops / seconds / 1e9, 2)})
            job["flops_done"] += flops
        job["units_done"] += 1
        job["progress"] = job["units_done"] / job["units_total"]
    timed = [r for r in results if "gflops" in r]
    if not timed:
        raise RuntimeError("every candidate block exceeded the memory budget")
    best = max(timed, key=lambda r: r["gflops"])
    job["checksum"] = best["gflops"]
    job["extra"] = {"best_block": best["block"], "best_gflops": best["gflops"],
                    "problem_size": n, "budget_mb": round(budget / (1024 * 1024)),
                    "results": results}


# --- cluster dispatch ----------------------------------------------------------
def _peer_alive(base_url: str) -> bool:
    try:
        res = requests.get(f"{base_url}/healthz", timeout=(1.5, 2))
        return res.status_code == 200
    except requests.exceptions.RequestException:
        return False


def _live_peers() -> list:
    with _peers_lock:
        candidates = list(_peers.keys())
    return [p for p in candidates if _peer_alive(p)]


def _dispatch_shard(base_url: str, n, blk, seed, rows, shard_id, timeout):
    res = requests.post(f"{base_url}/shard", timeout=timeout,
                        json={"n": n, "block": blk, "seed": seed,
                              "rows": rows, "shard_id": shard_id})
    res.raise_for_status()
    return res.json()


def _run_cluster_matmul(job: dict) -> None:
    """Same blocked matmul, row-bands divided across self + live peers.

    A peer that fails to answer, or errors mid-request, has its bands reassigned
    to the local kernel rather than failing the whole job — one dead device
    should degrade throughput, not correctness.
    """
    spec = job["spec"]
    n, blk, seed = spec["size"], spec["block"], spec["seed"]
    nb = math.ceil(n / blk)
    peers = _live_peers()
    workers = ["local"] + peers
    bands_by_worker = {w: [] for w in workers}
    for bi in range(nb):
        bands_by_worker[workers[bi % len(workers)]].append(bi)

    job["extra"] = {"matrix_size": n, "block": blk, "blocks": nb,
                    "workers": workers, "peer_results": {}}
    checksum = 0.0
    read_timeout = max(30.0, (blk / 512) ** 2 * 8)

    def do_local(rows):
        nonlocal checksum
        for bi in rows:
            if job["cancel"]:
                return
            checksum += mk.row_band_checksum(n, blk, seed, bi, lambda: job["cancel"])
            job["units_done"] += 1
            job["flops_done"] += mk.band_flops(n, blk, bi)
            job["progress"] = job["units_done"] / nb

    def do_peer(base_url, rows):
        nonlocal checksum
        try:
            result = _dispatch_shard(base_url, n, blk, seed, rows,
                                     f"{job['job_id']}:{base_url}",
                                     (3.05, read_timeout))
            with _lock:
                checksum += result["checksum"]
                job["units_done"] += result["bands_done"]
                job["flops_done"] += result["flops"]
                job["progress"] = job["units_done"] / nb
                job["extra"]["peer_results"][base_url] = {
                    "bands": result["bands_done"], "gflops": result["gflops"]}
        except requests.exceptions.RequestException as exc:
            log.warning("peer %s failed (%s), reassigning its bands locally",
                       base_url, exc)
            job["extra"]["peer_results"][base_url] = {"error": str(exc)}
            do_local(rows)

    threads = []
    for worker, rows in bands_by_worker.items():
        if not rows:
            continue
        target = (lambda r=rows: do_local(r)) if worker == "local" \
            else (lambda w=worker, r=rows: do_peer(w, r))
        t = threading.Thread(target=target, daemon=True)
        t.start()
        threads.append(t)
    for t in threads:
        t.join()

    if job["cancel"]:
        job["state"] = "cancelled"
        return
    job["checksum"] = checksum


KERNELS = {
    "matmul": _run_matmul,
    "cluster_matmul": _run_cluster_matmul,
    "elementwise": _run_elementwise,
    "montecarlo": _run_montecarlo,
    "autotune": _run_autotune,
    "noop": lambda job: job.update(units_done=job["units_total"], progress=1.0,
                                   checksum=0.0,
                                   extra={"note": "health probe, no arithmetic"}),
}


# --- worker pool ---------------------------------------------------------------
def _execute(job: dict) -> None:
    job["state"] = "running"
    job["started_at"] = time.time()
    if job["op"] == "matmul":
        _checkpoint_save(job["job_id"], job["spec"],
                         job["spec"].get("resume_from_bi", 0),
                         job["spec"].get("resume_checksum", 0.0), "running")
    try:
        KERNELS[job["op"]](job)
        if job["state"] == "running":
            job["state"] = "finished"
    except MemoryError:
        job["state"] = "failed"
        job["error"] = "Out of memory. Lower the block or chunk size."
        log.exception("job %s ran out of memory", job["job_id"])
    except Exception:  # noqa: BLE001
        job["state"] = "failed"
        job["error"] = f"error in {job['op']} kernel"
        log.exception("job %s failed", job["job_id"])
    finally:
        job["finished_at"] = time.time()
        log.info("job %s %s  %.3e FLOPs in %.1fs", job["job_id"], job["state"],
                 job["flops_done"],
                 (job["finished_at"] or 0) - (job["started_at"] or 0))


def _worker_loop() -> None:
    while True:
        job = _pending.get()
        try:
            if job["cancel"]:
                job["state"] = "cancelled"
                job["finished_at"] = time.time()
            else:
                _execute(job)
        finally:
            _pending.task_done()


for _ in range(common.WORKERS):
    threading.Thread(target=_worker_loop, daemon=True).start()


# --- request validation --------------------------------------------------------
def _clamp(value, low, high, default):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def _build_spec(payload: dict) -> dict:
    op = payload.get("op", "matmul")
    if op not in KERNELS:
        raise ValueError(f"unknown op '{op}'")

    params = payload.get("parameters") or {}
    budget = common.per_job_budget_bytes()
    seed = _clamp(params.get("seed", 42), 0, 2**31 - 1, 42)
    spec = {"op": op, "route": payload.get("route"), "seed": seed, "note": None}

    if op in ("matmul", "cluster_matmul"):
        n = _clamp(params.get("size", 2048), 16, common.MAX_MATRIX_SIZE, 2048)
        blk = _clamp(params.get("block", common.DEFAULT_BLOCK), 32, 4096,
                    common.DEFAULT_BLOCK)
        blk = min(blk, n)
        blk, note = _fit_to_budget(op, blk, 32, budget)
        nb = math.ceil(n / blk)
        spec.update(size=n, block=blk, units_total=nb, grid_side=nb,
                    flops_planned=2 * n**3, note=note,
                    estimated_peak_bytes=estimated_peak_bytes(op, blk))

    elif op == "elementwise":
        elements = _clamp(params.get("elements", 200_000_000), 1024,
                          common.MAX_ELEMENTS, 200_000_000)
        chunk = _clamp(params.get("chunk", 4_000_000), 4096, 50_000_000, 4_000_000)
        chunk = min(chunk, elements)
        chunk, note = _fit_to_budget("elementwise", chunk, 4096, budget)
        units = math.ceil(elements / chunk)
        spec.update(elements=elements, chunk=chunk, units_total=units,
                    grid_side=math.ceil(math.sqrt(units)),
                    flops_planned=3 * elements, note=note,
                    estimated_peak_bytes=estimated_peak_bytes("elementwise", chunk))

    elif op == "montecarlo":
        trials = _clamp(params.get("trials", 100_000_000), 1024,
                        common.MAX_ELEMENTS, 100_000_000)
        chunk = _clamp(params.get("chunk", 4_000_000), 4096, 50_000_000, 4_000_000)
        chunk = min(chunk, trials)
        chunk, note = _fit_to_budget("montecarlo", chunk, 4096, budget)
        units = math.ceil(trials / chunk)
        spec.update(trials=trials, chunk=chunk, units_total=units,
                    grid_side=math.ceil(math.sqrt(units)),
                    flops_planned=4 * trials, note=note,
                    estimated_peak_bytes=estimated_peak_bytes("montecarlo", chunk))

    elif op == "autotune":
        n = _clamp(params.get("size", 2048), 256, 8192, 2048)
        candidates = sorted({int(b) for b in
                             (params.get("candidates") or [256, 512, 1024, 2048])
                             if 32 <= int(b) <= min(n, 4096)})
        if not candidates:
            raise ValueError("no usable candidate block sizes")
        spec.update(size=n, candidates=candidates, units_total=len(candidates),
                    grid_side=1, flops_planned=len(candidates) * 2 * n**3,
                    estimated_peak_bytes=estimated_peak_bytes("matmul",
                                                              max(candidates)))
    else:  # noop
        spec.update(units_total=1, grid_side=1, flops_planned=0,
                    estimated_peak_bytes=0)

    return spec


# --- routes ---------------------------------------------------------------------
@app.post("/compute")
def compute_handler():
    payload = request.get_json(silent=True) or {}
    try:
        spec = _build_spec(payload)
    except ValueError as exc:
        return jsonify({"error": "bad_request", "detail": str(exc)}), 400
    job = _new_job(spec)
    _pending.put(job)
    return jsonify(_public(job)), 202


@app.get("/status/<job_id>")
def status(job_id):
    with _lock:
        job = _jobs.get(job_id)
    if job is None:
        return jsonify({"error": "not_found", "job_id": job_id}), 404
    return jsonify(_public(job))


@app.post("/cancel/<job_id>")
def cancel(job_id):
    with _lock:
        job = _jobs.get(job_id)
    if job is None:
        return jsonify({"error": "not_found", "job_id": job_id}), 404
    job["cancel"] = True
    return jsonify({"job_id": job_id, "cancel_requested": True})


@app.get("/jobs")
def jobs():
    with _lock:
        return jsonify({"jobs": [_public(j) for j in reversed(_jobs.values())]})


@app.get("/resumable")
def resumable():
    rows = _checkpoint_list()
    return jsonify({"jobs": [
        {"job_id": r["job_id"], "state": r["state"], "next_band": r["next_bi"],
         "spec": json.loads(r["spec"]), "updated_at": r["updated_at"]}
        for r in rows]})


@app.post("/resume/<job_id>")
def resume(job_id):
    row = _checkpoint_load(job_id)
    if row is None:
        return jsonify({"error": "not_found", "job_id": job_id}), 404
    spec = json.loads(row["spec"])
    spec["resume_from_bi"] = row["next_bi"]
    spec["resume_checksum"] = row["partial_checksum"]
    job = _new_job(spec, job_id=f"{job_id}-r{uuid.uuid4().hex[:6]}")
    _pending.put(job)
    return jsonify(_public(job)), 202


@app.post("/cluster/register")
def cluster_register():
    payload = request.get_json(silent=True) or {}
    url = (payload.get("url") or "").rstrip("/")
    if not url:
        return jsonify({"error": "bad_request", "detail": "url is required"}), 400
    with _peers_lock:
        _peers[url] = time.time()
    log.info("peer registered: %s", url)
    return jsonify({"registered": url, "peer_count": len(_peers)})


@app.get("/cluster/peers")
def cluster_peers():
    peers = _live_peers()
    return jsonify({"configured": list(_peers.keys()), "live": peers})


@app.get("/memory")
def memory():
    budget = common.memory_budget_bytes()
    per_job = common.per_job_budget_bytes()
    available = common.available_memory_bytes()
    swap_total, swap_used = common.swap_bytes()
    return jsonify({
        "budget_mb": round(budget / (1024 * 1024), 1),
        "per_job_budget_mb": round(per_job / (1024 * 1024), 1),
        "available_mb": round(available / (1024 * 1024), 1) if available else None,
        # Reported because "1 GB free" reads as healthy on a device that is
        # already paging heavily. Swap on a phone is flash, and a hot working
        # set that lands there falls off a cliff rather than degrading gently.
        "swap_total_mb": round(swap_total / (1024 * 1024), 1),
        "swap_used_mb": round(swap_used / (1024 * 1024), 1),
        "workers": common.WORKERS,
        "peak_formula": {"matmul": "20 * block^2", "elementwise": "16 * chunk",
                         "montecarlo": "24 * chunk"},
    })


@app.get("/healthz")
def healthz():
    with _lock:
        running = sum(1 for j in _jobs.values() if j["state"] == "running")
        waiting = sum(1 for j in _jobs.values() if j["state"] == "queued")
    interrupted = len(_checkpoint_list("interrupted"))
    return jsonify({"service": "compute_engine", "ok": True,
                    "numpy": np.__version__, "jobs_running": running,
                    "jobs_queued": waiting, "workers": common.WORKERS,
                    "budget_mb": round(common.memory_budget_bytes() / 1048576, 1),
                    "per_job_budget_mb": round(common.per_job_budget_bytes() / 1048576, 1),
                    "peers_configured": len(_peers), "resumable_jobs": interrupted})


if __name__ == "__main__":
    common.serve(app, common.COMPUTE_PORT, "compute_engine")
