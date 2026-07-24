"""Measure the matmul kernel's raw throughput on this device.

Not a service test — it calls matmul_kernel directly, so it isolates the kernel
from queue, HTTP and telemetry overhead. Use it to confirm on real hardware
whatever a change claimed in the sandbox: the absolute GFLOP/s here is your
CPU's actual matmul ceiling, and the number the engine achieves will sit a little
below it.

Usage:  python3 kernel_bench.py            (blocks 512 and 1536 at n=1536)
        python3 kernel_bench.py --size 2048 --blocks 512,1024,2048
"""

import argparse
import time

import matmul_kernel as mk


def bench(n, block, reps):
    flops = 2 * n**3
    best = float("inf")
    checksum = None
    for _ in range(reps):
        start = time.perf_counter()
        checksum = mk.full_pass(n, block, 42)
        best = min(best, time.perf_counter() - start)
    return flops / best / 1e9, best, checksum


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=1536)
    parser.add_argument("--blocks", default="512,1536")
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()

    blocks = [int(b) for b in args.blocks.split(",") if b.strip()]
    print(f"kernel throughput at n={args.size}, best of {args.reps}")
    print(f"{'block':>6} {'GFLOP/s':>9} {'seconds':>9}  checksum")
    print("-" * 44)
    for block in blocks:
        if block > args.size:
            continue
        gflops, seconds, checksum = bench(args.size, block, args.reps)
        print(f"{block:>6} {gflops:>9.2f} {seconds:>9.3f}  {checksum:.6e}")


if __name__ == "__main__":
    main()
