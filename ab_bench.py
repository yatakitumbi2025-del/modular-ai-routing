"""Old vs new matmul accumulator, measured back to back on one warm device.

The point is a trustworthy delta. Comparing numbers from two different sessions
is unreliable on a phone — the CPU throttles as it heats, so a run five minutes
later is not the same machine. This script defines both kernels inline and
interleaves them (old, new, old, new, ...) so thermal drift hits both equally
and cancels out of the comparison.

Both kernels are here in full, independent of what is installed, so the result
does not depend on which version happens to be in matmul_kernel.py.

Usage:  python3 ab_bench.py                 (n=1536, blocks 512 and 1536)
        python3 ab_bench.py --size 2048 --blocks 512,1024,2048 --rounds 5
"""

import argparse
import math
import time

import numpy as np


def blk(seed, tag, bi, bj, r, c):
    return np.random.default_rng([seed, tag, bi, bj]).random((r, c), dtype=np.float32)


def old_kernel(n, b, seed):
    """float64 accumulator array, summed at the end of each output block."""
    nb = math.ceil(n / b)
    cs = 0.0
    for bi in range(nb):
        rows = min(b, n - bi * b)
        for bj in range(nb):
            cols = min(b, n - bj * b)
            acc = np.zeros((rows, cols), dtype=np.float64)
            for bk in range(nb):
                inner = min(b, n - bk * b)
                acc += blk(seed, 0, bi, bk, rows, inner) @ blk(seed, 1, bk, bj, inner, cols)
            cs += float(acc.sum())
    return cs


def new_kernel(n, b, seed):
    """No accumulator array; each product summed straight into the scalar."""
    nb = math.ceil(n / b)
    cs = 0.0
    for bi in range(nb):
        rows = min(b, n - bi * b)
        for bj in range(nb):
            cols = min(b, n - bj * b)
            for bk in range(nb):
                inner = min(b, n - bk * b)
                cs += float((blk(seed, 0, bi, bk, rows, inner)
                             @ blk(seed, 1, bk, bj, inner, cols)).sum(dtype=np.float64))
    return cs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=1536)
    parser.add_argument("--blocks", default="512,1536")
    parser.add_argument("--rounds", type=int, default=4)
    args = parser.parse_args()

    blocks = [int(x) for x in args.blocks.split(",") if x.strip()]
    flops = 2 * args.size**3

    print(f"A/B accumulator benchmark  n={args.size}, {args.rounds} interleaved "
          f"rounds per block")
    print(f"{'block':>6} {'old GFLOP/s':>12} {'new GFLOP/s':>12} "
          f"{'change':>8} {'checksums':>18}")
    print("-" * 60)

    for b in blocks:
        if b > args.size:
            continue
        old_best = new_best = float("inf")
        old_cs = new_cs = None
        # Interleave so heat affects both equally; keep the best (least
        # throttled) sample of each.
        for _ in range(args.rounds):
            t = time.perf_counter(); old_cs = old_kernel(args.size, b, 42)
            old_best = min(old_best, time.perf_counter() - t)
            t = time.perf_counter(); new_cs = new_kernel(args.size, b, 42)
            new_best = min(new_best, time.perf_counter() - t)

        old_g = flops / old_best / 1e9
        new_g = flops / new_best / 1e9
        change = (new_g / old_g - 1) * 100
        match = "identical" if abs(old_cs - new_cs) / abs(old_cs) < 1e-9 \
            else f"DIFFER {abs(old_cs-new_cs)/abs(old_cs):.1e}"
        print(f"{b:>6} {old_g:>12.2f} {new_g:>12.2f} {change:>+7.1f}% {match:>18}")

    print()
    print("Interleaved and best-of-N, so thermal drift is cancelled and the")
    print("change column is the real per-block effect on this CPU.")


if __name__ == "__main__":
    main()
