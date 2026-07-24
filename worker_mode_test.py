"""Does MAR_WORKERS capture the process-parallel gain?

sweep.py measured separate *processes*. The engine's worker pool is *threads*
inside one process, sharing a GIL. numpy releases the GIL around BLAS calls, so
threads should behave like processes here — but "should" is not "does", and the
answer decides the architecture:

  threads match processes  -> Phase 1 is a two-line config change
  threads fall short       -> the supervisor/multi-instance design is necessary

Method: start the real engine under each configuration, submit identical work,
measure wall time end to end. This exercises the actual code path — queue,
worker pool, memory guard, telemetry — not a synthetic stand-in.

Work per config is fixed at 24 matmul passes of n=1536, block=512, which is
exactly what `sweep.py --passes 24` ran. The GFLOP/s figures are directly
comparable to that table.

Usage:  python3 worker_mode_test.py
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
CONTROL = "http://127.0.0.1:5000"
COMPUTE = "http://127.0.0.1:9000"


def meminfo():
    values = {}
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                values[key] = int(rest.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return values


def rss_of(pid):
    try:
        with open(f"/proc/{pid}/status") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def mb(value):
    return value / (1024 * 1024)


def wait_healthy(timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if requests.get(f"{CONTROL}/api/health", timeout=2).ok:
                return True
        except requests.exceptions.RequestException:
            pass
        time.sleep(0.3)
    return False


def run_config(workers, blas_threads, n, block, jobs, python):
    """Start the engine with this configuration, run the work, tear it down."""
    env = os.environ.copy()
    env["MAR_WORKERS"] = str(workers)
    thread_vars = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                   "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    if blas_threads > 0:
        for var in thread_vars:
            env[var] = str(blas_threads)
    else:
        for var in thread_vars:
            env.pop(var, None)

    log = open(ROOT / "logs" / f"wmt_{workers}_{blas_threads}.log", "wb")
    engine = subprocess.Popen([python, "serve_all.py"], cwd=ROOT, env=env,
                              stdout=log, stderr=log)
    try:
        if not wait_healthy():
            return {"failed": "engine did not become healthy"}

        # Confirm the engine actually adopted the worker count we asked for.
        health = requests.get(f"{COMPUTE}/healthz", timeout=5).json()
        if health.get("workers") != workers:
            return {"failed": f"engine reports {health.get('workers')} workers, "
                              f"expected {workers}"}

        before = meminfo()
        swap_before = before.get("SwapTotal", 0) - before.get("SwapFree", 0)
        peak_rss, peak_swap = 0, swap_before
        sampling = True

        def sample():
            nonlocal peak_rss, peak_swap
            while sampling:
                peak_rss = max(peak_rss, rss_of(engine.pid))
                info = meminfo()
                if info:
                    peak_swap = max(peak_swap, info.get("SwapTotal", 0)
                                    - info.get("SwapFree", 0))
                time.sleep(0.1)

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()

        start = time.perf_counter()
        job_ids = []
        for i in range(jobs):
            res = requests.post(f"{COMPUTE}/compute", timeout=10, json={
                "op": "matmul",
                "parameters": {"size": n, "block": block, "seed": 42 + i}})
            res.raise_for_status()
            job_ids.append(res.json()["job_id"])

        total_flops, done = 0, set()
        deadline = time.time() + 300
        while len(done) < len(job_ids) and time.time() < deadline:
            for job_id in job_ids:
                if job_id in done:
                    continue
                state = requests.get(f"{COMPUTE}/status/{job_id}", timeout=5).json()
                if state["state"] in ("finished", "failed", "cancelled"):
                    done.add(job_id)
                    total_flops += state["flops_done"]
            time.sleep(0.2)
        elapsed = time.perf_counter() - start

        sampling = False
        sampler.join(timeout=1)

        if len(done) < len(job_ids):
            return {"failed": f"only {len(done)}/{len(job_ids)} jobs finished"}

        return {
            "workers": workers,
            "blas_threads": blas_threads or "auto",
            "wall_seconds": elapsed,
            "aggregate_gflops": total_flops / elapsed / 1e9,
            "peak_rss_mb": mb(peak_rss),
            "swap_delta_mb": mb(peak_swap - swap_before),
        }
    finally:
        engine.terminate()
        try:
            engine.wait(timeout=10)
        except subprocess.TimeoutExpired:
            engine.kill()
        log.close()
        time.sleep(1.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=1536)
    parser.add_argument("--block", type=int, default=512)
    parser.add_argument("--jobs", type=int, default=24)
    parser.add_argument("--out", default="worker_mode_results.json")
    args = parser.parse_args()

    python = sys.executable or "python3"
    (ROOT / "logs").mkdir(exist_ok=True)

    # Anything already listening would compete for cores and skew every row.
    try:
        requests.get(f"{CONTROL}/api/health", timeout=1)
        print("An engine is already running. Stop it first:  ./stop_all.sh")
        return 1
    except requests.exceptions.RequestException:
        pass

    info = meminfo()
    print("Worker-mode test — do engine threads match separate processes?")
    print(f"  cores reported   {os.cpu_count()}")
    print(f"  MemAvailable     {mb(info.get('MemAvailable', 0)):.0f} MB")
    print(f"  swap in use      {mb(info.get('SwapTotal', 0) - info.get('SwapFree', 0)):.0f} MB")
    print(f"  work per config  {args.jobs} jobs, n={args.size}, block={args.block}")
    print(f"  total per config {2 * args.size**3 * args.jobs / 1e9:.1f} GFLOP "
          f"(same as sweep.py --passes {args.jobs})")
    print()

    configs = [(1, 0), (1, 1), (2, 1), (2, 0)]
    header = (f"{'workers':>7} {'blas':>5} {'GFLOP/s':>9} {'wall s':>7} "
              f"{'peak MB':>8} {'swap Δ':>7}")
    print(header)
    print("-" * len(header))

    results = []
    for workers, blas in configs:
        label = f"{workers:>7} {blas or 'auto':>5}"
        result = run_config(workers, blas, args.size, args.block, args.jobs,
                            python)
        if "failed" in result:
            print(f"{label} {'FAILED':>9}  {result['failed'][:50]}")
            results.append({"workers": workers, "blas_threads": blas or "auto",
                            "failed": result["failed"]})
            continue
        flag = "  (too short to trust)" if result["wall_seconds"] < 2.0 else ""
        print(f"{label} {result['aggregate_gflops']:>9.2f} "
              f"{result['wall_seconds']:>7.1f} {result['peak_rss_mb']:>8.0f} "
              f"{result['swap_delta_mb']:>7.0f}{flag}")
        results.append(result)

    ok = [r for r in results if "aggregate_gflops" in r]
    if not ok:
        print("\nNo configuration completed.")
        return 1

    baseline = next((r for r in ok if r["workers"] == 1
                     and r["blas_threads"] == "auto"), None)
    best = max(ok, key=lambda r: r["aggregate_gflops"])

    print()
    if baseline:
        gain = (best["aggregate_gflops"] / baseline["aggregate_gflops"] - 1) * 100
        print(f"Current default (1 worker, auto BLAS): "
              f"{baseline['aggregate_gflops']:.2f} GFLOP/s")
        print(f"Fastest ({best['workers']} workers, BLAS {best['blas_threads']}): "
              f"{best['aggregate_gflops']:.2f} GFLOP/s")
        print(f"Gain: {gain:+.1f}%")

        # Whether pinning helps is device- and block-dependent, so report what
        # was measured rather than assuming the process-sweep answer carries.
        pinned = next((r for r in ok if r["workers"] == best["workers"]
                       and r["blas_threads"] == 1), None)
        auto = next((r for r in ok if r["workers"] == best["workers"]
                     and r["blas_threads"] == "auto"), None)
        if pinned and auto:
            diff = (auto["aggregate_gflops"] / pinned["aggregate_gflops"] - 1) * 100
            verdict = ("leave BLAS threading alone"
                       if diff > 5 else
                       "pin BLAS to 1 thread" if diff < -5 else
                       "pinning makes no measurable difference")
            print(f"At {best['workers']} workers, auto vs pinned: "
                  f"{diff:+.1f}% -> {verdict}")

        if gain < 15:
            print()
            print("Under 15% — not worth extra concurrency on a memory-tight "
                  "device.")
        else:
            print()
            print(f"Run it with:  MAR_WORKERS={best['workers']} "
                  f"MAR_BLOCK={args.block} ./run_all.sh")

    Path(args.out).write_text(json.dumps(
        {"cores": os.cpu_count(), "params": vars(args), "results": results},
        indent=2))
    print(f"\nFull results written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
