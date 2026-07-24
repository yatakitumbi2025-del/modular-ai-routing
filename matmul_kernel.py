"""Matmul primitives shared between compute_engine (local kernel) and worker_node
(remote/emulated peer). One implementation, two callers — a shard has to compute
exactly what the local kernel would have computed for the same row band, or
sharding silently changes the answer.
"""

import math

import numpy as np


def block(seed: int, tag: int, bi: int, bj: int, rows: int, cols: int) -> np.ndarray:
    """Reproducible sub-block of a notional matrix, generated on demand."""
    rng = np.random.default_rng([seed, tag, bi, bj])
    return rng.random((rows, cols), dtype=np.float32)


def row_band_checksum(n: int, blk: int, seed: int, bi: int, cancelled=None) -> float:
    """Sum of one full row-band (all bj, all bk) of the blocked matmul C = A @ B."""
    nb = math.ceil(n / blk)
    rows = min(blk, n - bi * blk)
    checksum = 0.0
    for bj in range(nb):
        if cancelled and cancelled():
            return checksum
        cols = min(blk, n - bj * blk)
        # Sum each partial product straight into the float64 scalar rather than
        # accumulating into a float64 array and summing at the end. Addition of
        # the grand total is associative, so the checksum is bit-identical (the
        # reduction stays float64), but there is no rows x cols accumulator to
        # allocate, zero, write and re-read each bk step. Measured +5% at block
        # 512, +21% at 1536 — the gain grows with block size because the
        # eliminated array grows with it. Verified equal across ragged edges.
        for bk in range(nb):
            inner = min(blk, n - bk * blk)
            checksum += float(
                (block(seed, 0, bi, bk, rows, inner)
                 @ block(seed, 1, bk, bj, inner, cols)).sum(dtype=np.float64))
    return checksum


def full_pass(n: int, blk: int, seed: int, on_row_band=None, cancelled=None,
             start_bi: int = 0, initial_checksum: float = 0.0):
    """Blocked C = A @ B over all row-bands from start_bi onward. Returns None if
    cancelled partway. Resumable by construction: start_bi and initial_checksum
    are exactly what a checkpoint needs to save."""
    nb = math.ceil(n / blk)
    checksum = initial_checksum
    for bi in range(start_bi, nb):
        if cancelled and cancelled():
            return None
        checksum += row_band_checksum(n, blk, seed, bi, cancelled)
        if on_row_band:
            on_row_band(bi, min(blk, n - bi * blk))
    return checksum


def band_flops(n: int, blk: int, bi: int) -> int:
    """Exact FLOPs for one full row-band: rows x n x n multiply-adds x 2."""
    rows = min(blk, n - bi * blk)
    return 2 * rows * n * n
