"""Phase 0 — does adding processes actually use this device better?

The question this answers: numpy with OpenBLAS already multithreads a single
matmul internally. If it saturates the cores, running N engine instances is
oversubscription — N x cores threads fighting over one cache — and makes things
slower, not faster. If it doesn't saturate them, process-parallelism with
single-threaded BLAS may win. Nobody can tell you which from first principles;
it depends on core count, cache, and memory bandwidth.

Method: hold total work constant, vary how it's distributed, measure.

  processes x BLAS threads -> aggregate GFLOP/s, peak RSS, swap delta

Swap delta matters as much as throughput here. A config that fits in physical
RAM but pushes 200 MB into swap isn't fitting, it's borrowing from flash, and
for a hot working set that's a cliff rather than a gentle slope. Peak RSS alone
would hide it.

Every config is checked against available memory before it runs and skipped if
it wouldn't fit. Nothing here should be able to OOM the device.

Usage:  python3 sweep.py            (defaults, ~2 minutes)
        python3 sweep.py --help
"""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

BASELINE_MB_PER_PROC = 55      # measured: python + numpy + openblas at rest
SAFETY_FRACTION = 0.60         # never plan to use more than this of MemAvailable


# --- system probes -----------------------------------------------------------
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


# --- one configuration -------------------------------------------------------
def run_config(procs, threads, n, block, total_passes, python):
    """Spawn `procs` workers splitting `total_passes` between them.

    threads=0 means "let OpenBLAS decide" (its default, all cores).
    """
    per_proc = total_passes // procs
    if per_proc == 0:
        return None

    env = os.environ.copy()
    if threads > 0:
        for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[var] = str(threads)
    else:
        for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env.pop(var, None)

    before = meminfo()
    swap_used_before = before.get("SwapTotal", 0) - before.get("SwapFree", 0)

    children = []
    start = time.perf_counter()
    for i in range(procs):
        children.append(subprocess.Popen(
            [python, "sweep_worker.py", str(n), str(block), str(per_proc),
             str(42 + i * 1000)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
            cwd=Path(__file__).resolve().parent))

    # Sample memory while they work. Peak total RSS is the number that decides
    # whether a config is survivable on a phone.
    peak_rss = 0
    min_available = before.get("MemAvailable", 0)
    peak_swap_used = swap_used_before
    sampling = True

    def sample():
        nonlocal peak_rss, min_available, peak_swap_used
        while sampling:
            total = sum(rss_of(c.pid) for c in children)
            peak_rss = max(peak_rss, total)
            info = meminfo()
            if info:
                min_available = min(min_available, info.get("MemAvailable", 0))
                used = info.get("SwapTotal", 0) - info.get("SwapFree", 0)
                peak_swap_used = max(peak_swap_used, used)
            time.sleep(0.1)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()

    results, failures = [], []
    for child in children:
        out, err = child.communicate()
        if child.returncode != 0:
            failures.append(err.decode()[-200:])
            continue
        try:
            results.append(json.loads(out.decode().strip()))
        except (json.JSONDecodeError, ValueError):
            failures.append(out.decode()[-200:])

    elapsed = time.perf_counter() - start
    sampling = False
    sampler.join(timeout=1)

    if failures:
        return {"failed": failures[0]}

    total_flops = sum(r["flops"] for r in results)
    return {
        "processes": procs,
        "blas_threads": threads or "auto",
        "wall_seconds": elapsed,
        "aggregate_gflops": total_flops / elapsed / 1e9,
        "per_process_gflops": [round(r["gflops"], 2) for r in results],
        "peak_rss_mb": mb(peak_rss),
        "swap_delta_mb": mb(peak_swap_used - swap_used_before),
        "min_available_mb": mb(min_available),
        "checksums_agree": len({round(r["checksum"], 6) for r in results}) <= procs,
    }


# --- main --------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--size", type=int, default=1536,
                        help="matrix edge for each pass (default 1536)")
    parser.add_argument("--block", type=int, default=512,
                        help="block size; kept modest so memory doesn't confound "
                             "the threading question (default 512)")
    parser.add_argument("--passes", type=int, default=12,
                        help="total matmul passes per config, split across "
                             "processes (default 12)")
    parser.add_argument("--procs", type=str, default="1,2,4,6",
                        help="process counts to test (default 1,2,4,6)")
    parser.add_argument("--out", default="sweep_results.json")
    args = parser.parse_args()

    python = sys.executable or "python3"

    # A running engine competes for the same cores and would quietly skew
    # every row in the table.
    try:
        import urllib.request
        urllib.request.urlopen("http://127.0.0.1:5000/api/health", timeout=1)
        print("The engine is running on :5000 and will compete for cores.")
        print("Stop it first:  ./stop_all.sh")
        return 1
    except Exception:
        pass

    cores = os.cpu_count() or 0
    info = meminfo()
    available = info.get("MemAvailable", 0)
    swap_used = info.get("SwapTotal", 0) - info.get("SwapFree", 0)

    print("Phase 0 sweep — process-parallelism vs BLAS threading")
    print(f"  cores reported     {cores}")
    print(f"  MemTotal           {mb(info.get('MemTotal', 0)):.0f} MB")
    print(f"  MemAvailable       {mb(available):.0f} MB")
    print(f"  swap in use        {mb(swap_used):.0f} MB "
          f"of {mb(info.get('SwapTotal', 0)):.0f} MB")
    print(f"  work per config    {args.passes} passes, n={args.size}, "
          f"block={args.block}")
    print(f"  total per config   {2 * args.size**3 * args.passes / 1e9:.1f} GFLOP")
    print()

    per_proc_mb = BASELINE_MB_PER_PROC + (20 * args.block**2) / (1024 * 1024)
    budget_mb = mb(available) * SAFETY_FRACTION
    print(f"  estimated per process {per_proc_mb:.0f} MB, "
          f"safe ceiling {budget_mb:.0f} MB")
    print()

    proc_counts = [int(p) for p in args.procs.split(",") if p.strip()]
    configs = [(p, t) for p in proc_counts for t in (1, 0)]

    header = (f"{'procs':>5} {'blas':>5} {'GFLOP/s':>9} {'wall s':>7} "
              f"{'peak MB':>8} {'swap Δ':>7} {'avail MB':>9}")
    print(header)
    print("-" * len(header))

    results = []
    for procs, threads in configs:
        planned = procs * per_proc_mb
        label = f"{procs:>5} {threads or 'auto':>5}"
        if planned > budget_mb:
            print(f"{label} {'skipped':>9}  would need {planned:.0f} MB")
            results.append({"processes": procs, "blas_threads": threads or "auto",
                            "skipped": f"would need {planned:.0f} MB"})
            continue

        result = run_config(procs, threads, args.size, args.block,
                            args.passes, python)
        if result is None:
            print(f"{label} {'skipped':>9}  fewer passes than processes")
            continue
        if "failed" in result:
            print(f"{label} {'FAILED':>9}  {result['failed'][:60]}")
            results.append({"processes": procs, "blas_threads": threads or "auto",
                            "failed": result["failed"]})
            continue

        flag = "  (too short to trust)" if result["wall_seconds"] < 2.0 else ""
        print(f"{label} {result['aggregate_gflops']:>9.2f} "
              f"{result['wall_seconds']:>7.1f} {result['peak_rss_mb']:>8.0f} "
              f"{result['swap_delta_mb']:>7.0f} "
              f"{result['min_available_mb']:>9.0f}{flag}")
        results.append(result)
        time.sleep(1.5)   # let the device settle between configs

    ok = [r for r in results if "aggregate_gflops" in r]
    if not ok:
        print("\nNo configuration completed.")
        return 1

    if any(r["wall_seconds"] < 2.0 for r in ok):
        print()
        print("Some configs ran under 2s — too short to measure reliably. "
              "Re-run with --passes 24 for firmer numbers.")

    best = max(ok, key=lambda r: r["aggregate_gflops"])
    baseline = next((r for r in ok if r["processes"] == 1
                     and r["blas_threads"] == "auto"), None)

    print()
    print(f"Fastest: {best['processes']} process(es), BLAS threads "
          f"{best['blas_threads']} — {best['aggregate_gflops']:.2f} GFLOP/s")
    if baseline and best is not baseline:
        delta = (best["aggregate_gflops"] / baseline["aggregate_gflops"] - 1) * 100
        print(f"Current config (1 process, auto threads): "
              f"{baseline['aggregate_gflops']:.2f} GFLOP/s")
        print(f"Difference: {delta:+.1f}%")
        if delta < 10:
            print("Under 10% — not worth the complexity of a supervisor.")
    elif baseline:
        print("The current single-process config is already the fastest here.")

    swappy = [r for r in ok if r["swap_delta_mb"] > 50]
    if swappy:
        print()
        print("Configs that pushed memory into swap (discount these regardless "
              "of throughput):")
        for r in swappy:
            print(f"  {r['processes']} proc / {r['blas_threads']} threads: "
                  f"+{r['swap_delta_mb']:.0f} MB swap")

    Path(args.out).write_text(json.dumps({
        "cores": cores, "meminfo_mb": {k: round(mb(v)) for k, v in info.items()
                                       if k in ("MemTotal", "MemAvailable",
                                                "SwapTotal", "SwapFree")},
        "params": vars(args), "results": results,
    }, indent=2))
    print(f"\nFull results written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
