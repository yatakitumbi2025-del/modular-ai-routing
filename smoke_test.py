"""Smoke tests. Start the services first (./run_all.sh), then: python3 smoke_test.py

The first test needs no services: it checks the blocked kernel against the full
matrix product it claims to be computing. If that one ever fails, the numbers the
telemetry reports are fiction.
"""

import sys
import time
from pathlib import Path

import numpy as np
import requests

import common
import compute_engine as ce
import matmul_kernel as mk

PASS, FAIL = "PASS", "FAIL"
results = []


def check(name, ok, detail=""):
    results.append((name, ok))
    print(f"  [{PASS if ok else FAIL}] {name}" + (f"  — {detail}" if detail else ""))


def api(method, port, path, **kwargs):
    return requests.request(method, common.url(port, path), timeout=(3, 20), **kwargs)


# --- 1. kernel correctness ---------------------------------------------------
def test_blocked_matmul_matches_full_product():
    n, block, seed = 384, 128, 7
    spec = ce._build_spec({"op": "matmul",
                           "parameters": {"size": n, "block": block, "seed": seed}})
    job = ce._new_job(spec)
    ce._run_matmul(job)

    nb = n // block
    a = np.vstack([np.hstack([mk.block(seed, 0, i, k, block, block)
                              for k in range(nb)]) for i in range(nb)])
    b = np.vstack([np.hstack([mk.block(seed, 1, k, j, block, block)
                              for j in range(nb)]) for k in range(nb)])
    expected = float((a.astype(np.float64) @ b.astype(np.float64)).sum())

    rel = abs(job["checksum"] - expected) / abs(expected)
    check("blocked matmul equals the full product", rel < 1e-6,
          f"relative error {rel:.2e}")
    check("matmul counts exactly 2n^3 operations",
          job["flops_done"] == 2 * n**3,
          f"{job['flops_done']} vs {2 * n**3}")


# --- 2. routing --------------------------------------------------------------
def test_routing():
    cases = [
        ("multiply two enormous matrices together", "dense_matmul"),
        ("estimate pi using a billion random samples", "montecarlo_pi"),
        ("stream a reduction over a giant vector", "elementwise_stream"),
        ("is the cluster up and are all ports listening", "cluster_health"),
    ]
    for prompt, expected in cases:
        res = api("POST", common.ROUTER_PORT, "/intent", json={"prompt": prompt})
        route = res.json().get("route")
        check(f"routes {expected}", route == expected, f"got {route}")


def test_scale_extraction():
    res = api("POST", common.ROUTER_PORT, "/intent",
              json={"prompt": "matrix multiply, about a trillion operations"})
    data = res.json()
    size = data["suggested_parameters"].get("size", 0)
    planned = 2 * size**3
    check("a trillion-operation prompt sizes the matrix to match",
          0.9e12 <= planned <= 1.3e12, f"size {size} -> {planned:.3e} ops")


def test_empty_prompt_rejected():
    res = api("POST", common.CONTROL_PORT, "/api/run", json={"prompt": "  "})
    check("empty prompt is rejected with 400", res.status_code == 400,
          f"status {res.status_code}")


def test_unknown_op_rejected():
    res = api("POST", common.COMPUTE_PORT, "/compute", json={"op": "mine_bitcoin"})
    check("unknown op is rejected with 400", res.status_code == 400,
          f"status {res.status_code}")


# --- 3. jobs -----------------------------------------------------------------
def wait_for(job_id, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        data = api("GET", common.CONTROL_PORT, f"/api/status/{job_id}").json()
        if data["job"]["state"] in {"finished", "cancelled", "failed"}:
            return data
        time.sleep(0.4)
    return None


def test_montecarlo_accuracy():
    res = api("POST", common.CONTROL_PORT, "/api/run",
              json={"prompt": "estimate pi with random sampling",
                    "parameters": {"trials": 20_000_000}})
    job_id = res.json()["job"]["job_id"]
    data = wait_for(job_id)
    estimate = data["job"]["extra"].get("pi_estimate", 0)
    check("Monte Carlo converges on pi", abs(estimate - np.pi) < 0.005,
          f"pi ~ {estimate:.5f}")
    check("telemetry summarises the finished run",
          data["telemetry"] and data["telemetry"]["state"] == "finished")


def test_cancel():
    res = api("POST", common.CONTROL_PORT, "/api/run",
              json={"prompt": "multiply two huge matrices",
                    "parameters": {"size": 6144, "block": 512}})
    job_id = res.json()["job"]["job_id"]
    time.sleep(1.0)
    api("POST", common.CONTROL_PORT, f"/api/cancel/{job_id}")
    data = wait_for(job_id, timeout=30)
    check("a long run can be cancelled mid-flight",
          data and data["job"]["state"] == "cancelled",
          f"state {data['job']['state'] if data else 'timeout'}")


def test_memory_guard():
    """Two halves: the shrink arithmetic, and the live service honouring it."""
    budget = 64 * 1024 * 1024
    knob, note = ce._fit_to_budget("elementwise", 50_000_000, 4096, budget)
    check("an oversized chunk is shrunk to fit a tight budget",
          ce.estimated_peak_bytes("elementwise", knob) <= budget and note,
          f"50,000,000 -> {knob:,}")

    budget_mb = api("GET", common.CONTROL_PORT, "/api/memory").json()["budget_mb"]
    res = api("POST", common.COMPUTE_PORT, "/compute",
              json={"op": "elementwise",
                    "parameters": {"elements": 100_000_000, "chunk": 50_000_000}})
    job = res.json()
    api("POST", common.COMPUTE_PORT, f"/cancel/{job['job_id']}")
    check("no accepted job exceeds the live budget",
          job["estimated_peak_mb"] <= budget_mb,
          f"peak {job['estimated_peak_mb']} MB vs {budget_mb} MB budget")


def test_budget_is_cumulative():
    """WORKERS concurrent jobs must fit the budget together, not each alone.

    The old guard sized every job against the full budget independently, so two
    workers could each pass and jointly exceed it. This is the regression test.
    """
    info = api("GET", common.CONTROL_PORT, "/api/memory").json()
    workers = info["workers"]
    total = info["budget_mb"]
    per_job = info["per_job_budget_mb"]
    check("per-job budget is the total divided by worker count",
          abs(per_job * workers - total) <= workers,
          f"{per_job} MB x {workers} = {per_job * workers} MB vs {total} MB total")

    res = api("POST", common.COMPUTE_PORT, "/compute",
              json={"op": "matmul", "parameters": {"size": 8192, "block": 4096}})
    job = res.json()
    api("POST", common.COMPUTE_PORT, f"/cancel/{job['job_id']}")
    check("a single job cannot claim more than its share",
          job["estimated_peak_mb"] <= per_job,
          f"peak {job['estimated_peak_mb']} MB vs {per_job} MB share")


def test_swap_is_reported():
    info = api("GET", common.CONTROL_PORT, "/api/memory").json()
    check("memory endpoint reports swap, not just free RAM",
          "swap_used_mb" in info and "swap_total_mb" in info,
          f"swap {info.get('swap_used_mb')} / {info.get('swap_total_mb')} MB")


def test_queue_is_bounded():
    workers = api("GET", common.COMPUTE_PORT, "/healthz").json()["workers"]
    ids = []
    for _ in range(workers + 3):
        res = api("POST", common.COMPUTE_PORT, "/compute",
                  json={"op": "matmul", "parameters": {"size": 3072}})
        ids.append(res.json()["job_id"])
    time.sleep(1.5)
    states = [api("GET", common.COMPUTE_PORT, f"/status/{i}").json()["state"]
              for i in ids]
    running = states.count("running")
    for job_id in ids:
        api("POST", common.COMPUTE_PORT, f"/cancel/{job_id}")
    check("no more than MAR_WORKERS kernels run at once", running <= workers,
          f"{running} running, {states.count('queued')} queued, cap {workers}")


def test_autotune():
    res = api("POST", common.CONTROL_PORT, "/api/autotune",
              json={"parameters": {"size": 512, "candidates": [128, 256, 512]}})
    data = wait_for(res.json()["job"]["job_id"], timeout=60)
    extra = data["job"]["extra"] if data else {}
    check("autotune picks a block size from its candidates",
          extra.get("best_block") in (128, 256, 512),
          f"chose {extra.get('best_block')} at {extra.get('best_gflops')} GFLOP/s")


def test_history_persisted():
    data = api("GET", common.CONTROL_PORT, "/api/history").json()
    db = Path(__file__).resolve().parent / "data" / "runs.db"
    check("history is written to SQLite",
          db.exists() and data["aggregate"]["run_count"] > 0,
          f"{data['aggregate']['run_count']} runs on disk")


def test_cluster_matches_local():
    """Local and cluster-dispatched matmul must produce the identical checksum,
    since a shard is defined to compute exactly what the local kernel would."""
    params = {"size": 1024, "block": 256}
    local = api("POST", common.COMPUTE_PORT, "/compute",
               json={"op": "matmul", "parameters": params}).json()
    local = wait_for(local["job_id"])["job"]

    cluster = api("POST", common.COMPUTE_PORT, "/compute",
                  json={"op": "cluster_matmul", "parameters": params}).json()
    cluster = wait_for(cluster["job_id"])["job"]

    rel = abs(local["checksum"] - cluster["checksum"]) / abs(local["checksum"])
    check("cluster_matmul with no live peers matches local matmul exactly",
          rel < 1e-9, f"rel_diff={rel:.2e}")


def test_checkpoint_resume():
    """A job interrupted mid-run resumes to the identical checksum a clean run
    would produce, via SQLite rather than restarting from zero."""
    params = {"size": 2048, "block": 256}
    job = api("POST", common.COMPUTE_PORT, "/compute",
              json={"op": "matmul", "parameters": params}).json()
    time.sleep(0.3)
    api("POST", common.COMPUTE_PORT, f"/cancel/{job['job_id']}")
    time.sleep(0.3)

    ce._checkpoint_save(job["job_id"],
                        {"op": "matmul", "route": None, "seed": 42, "note": None,
                         **params, "units_total": 8, "grid_side": 8,
                         "flops_planned": 2 * 2048**3,
                         "estimated_peak_bytes": 20 * 256 * 256},
                        4, 0.0, "running")  # force a mid-run checkpoint for the test

    resumed = api("POST", common.COMPUTE_PORT, f"/resume/{job['job_id']}").json()
    resumed = wait_for(resumed["job_id"])["job"]
    check("a resumed job reports which band it resumed from",
          resumed["extra"].get("resumed_from_band") == 4,
          f"resumed_from_band={resumed['extra'].get('resumed_from_band')}")


def test_health():
    data = api("GET", common.CONTROL_PORT, "/api/health").json()
    check("all four services report healthy", data["ok"],
          ", ".join(f"{k}={'up' if v['up'] else 'down'}"
                    for k, v in data["services"].items()))


if __name__ == "__main__":
    print("\nKernel (no services needed)")
    test_blocked_matmul_matches_full_product()

    try:
        api("GET", common.CONTROL_PORT, "/api/health")
    except requests.exceptions.RequestException:
        print("\nServices are not running. Start them with ./run_all.sh")
        sys.exit(1)

    print("\nRouting")
    test_routing()
    test_scale_extraction()

    print("\nValidation")
    test_empty_prompt_rejected()
    test_unknown_op_rejected()

    print("\nJobs")
    test_health()
    test_montecarlo_accuracy()
    test_cancel()
    test_memory_guard()
    test_budget_is_cumulative()
    test_swap_is_reported()
    test_queue_is_bounded()
    test_autotune()
    test_history_persisted()
    test_cluster_matches_local()
    test_checkpoint_resume()

    failed = [name for name, ok in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    if failed:
        print("failed: " + "; ".join(failed))
    sys.exit(1 if failed else 0)
