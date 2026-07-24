"""Worker node — a compute peer for cluster_matmul.

Deliberately small: a worker only knows how to compute row-bands of a blocked
matmul and report FLOPs. It has no routing, no job history, no UI. The
coordinator (compute_engine) decides what work exists; a worker just does
whatever band it's handed.

This is also the "emulated device": start two of these on loopback at different
ports and point MAR_PEERS at both. The coordinator cannot tell the difference
between that and a laptop on the LAN — same HTTP+JSON protocol either way, which
is the point. Test the cluster protocol solo, then repoint peers at real
hardware with no code change.
"""

import argparse
import threading
import time

from flask import Flask, jsonify, request

import common
import matmul_kernel as mk

app = Flask(__name__)
_active = {}          # shard_id -> {"cancel": bool}
_lock = threading.Lock()


@app.post("/shard")
def shard():
    """Compute one or more row-bands and return a partial checksum.

    Body: {n, block, seed, rows: [bi, bi, ...], shard_id}
    A worker never sees the whole problem, only which row indices to sum.
    """
    payload = request.get_json(silent=True) or {}
    try:
        n = int(payload["n"])
        blk = int(payload["block"])
        seed = int(payload["seed"])
        rows = [int(r) for r in payload["rows"]]
        shard_id = payload.get("shard_id", "unknown")
    except (KeyError, ValueError, TypeError) as exc:
        return jsonify({"error": "bad_request", "detail": str(exc)}), 400

    with _lock:
        _active[shard_id] = {"cancel": False}

    def cancelled():
        with _lock:
            return _active.get(shard_id, {}).get("cancel", False)

    start = time.perf_counter()
    checksum = 0.0
    flops = 0
    bands_done = 0
    for bi in rows:
        if cancelled():
            break
        checksum += mk.row_band_checksum(n, blk, seed, bi, cancelled)
        flops += mk.band_flops(n, blk, bi)
        bands_done += 1
    elapsed = time.perf_counter() - start

    with _lock:
        _active.pop(shard_id, None)

    return jsonify({
        "shard_id": shard_id,
        "checksum": checksum,
        "flops": flops,
        "bands_done": bands_done,
        "bands_requested": len(rows),
        "elapsed_seconds": elapsed,
        "gflops": round(flops / elapsed / 1e9, 2) if elapsed > 0 else 0,
    })


@app.post("/cancel/<shard_id>")
def cancel(shard_id):
    with _lock:
        if shard_id in _active:
            _active[shard_id]["cancel"] = True
    return jsonify({"shard_id": shard_id, "cancel_requested": True})


@app.get("/healthz")
def healthz():
    import numpy as np
    with _lock:
        working = len(_active)
    return jsonify({"service": "worker_node", "ok": True, "numpy": np.__version__,
                    "shards_in_flight": working})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--host", default=common.BIND_HOST)
    args = parser.parse_args()
    log = common.get_logger(f"worker_node:{args.port}")
    log.info("worker node listening on http://%s:%s", args.host, args.port)
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
