"""One worker process in the Phase 0 sweep.

Runs `count` blocked matmul passes and reports FLOPs and wall time as JSON on
stdout. Thread count is inherited from the environment, which the parent sets
*before* spawning — OpenBLAS reads those variables at import time, so they
cannot be changed once numpy is loaded.

Uses matmul_kernel directly: the same code the engine runs, so the numbers mean
something for the engine rather than for a synthetic benchmark.
"""

import json
import sys
import time

import matmul_kernel as mk


def main():
    n = int(sys.argv[1])
    block = int(sys.argv[2])
    count = int(sys.argv[3])
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42

    flops_per_pass = 2 * n**3
    start = time.perf_counter()
    checksum = 0.0
    for i in range(count):
        checksum += mk.full_pass(n, block, seed + i) or 0.0
    elapsed = time.perf_counter() - start

    print(json.dumps({
        "passes": count,
        "flops": flops_per_pass * count,
        "seconds": elapsed,
        "gflops": flops_per_pass * count / elapsed / 1e9,
        "checksum": checksum,
    }))


if __name__ == "__main__":
    main()
