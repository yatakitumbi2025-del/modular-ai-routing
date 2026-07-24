"""Control center (port 5000).

The only service a browser talks to. It owns orchestration: ask the router what
this prompt means, submit the workload, poll for progress, and hand the finished
record to the response layer for formatting.

Orchestration lives here rather than in the router so that no single request
blocks on a long compute. The browser polls; nothing else waits.
"""

import threading
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

import common

log = common.get_logger("control_center")
ROOT = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=None)

_context = {}          # job_id -> routing decision, for stamping results
_summaries = {}        # job_id -> telemetry summary, posted exactly once
_lock = threading.Lock()


def _service_error(exc: common.ServiceDown):
    return jsonify(exc.as_response()), 503


def _upstream_error(exc: common.UpstreamError):
    return jsonify(exc.body), exc.status


# --- UI ----------------------------------------------------------------------
@app.get("/")
def index():
    return send_from_directory(ROOT / "static", "index.html")


@app.get("/static/<path:filename>")
def static_files(filename):
    return send_from_directory(ROOT / "static", filename)


# --- orchestration -----------------------------------------------------------
@app.post("/api/run")
def run():
    payload = request.get_json(silent=True) or {}
    prompt = (payload.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "bad_request",
                        "detail": "Describe the workload to run."}), 400

    overrides = payload.get("parameters") or {}

    try:
        decision = common.post_json(common.ROUTER_PORT, "/intent", {
            "prompt": prompt,
            "block": overrides.get("block", common.DEFAULT_BLOCK),
        })
    except common.UpstreamError as exc:
        return _upstream_error(exc)
    except common.ServiceDown as exc:
        return _service_error(exc)

    # Anything the operator set explicitly wins; the router only fills gaps.
    parameters = dict(decision.get("suggested_parameters") or {})
    parameters.update({k: v for k, v in overrides.items() if v not in (None, "")})

    try:
        job = common.post_json(common.COMPUTE_PORT, "/compute", {
            "op": decision["op"],
            "route": decision["route"],
            "parameters": parameters,
        })
    except common.UpstreamError as exc:
        return _upstream_error(exc)
    except common.ServiceDown as exc:
        return _service_error(exc)

    with _lock:
        _context[job["job_id"]] = {"prompt": prompt, "routing": decision,
                                   "parameters": parameters}

    log.info("job %s -> %s (%s, score %.3f)", job["job_id"], decision["route"],
             decision["mode"], decision["score"])
    return jsonify({"job": job, "routing": decision, "parameters": parameters}), 202


@app.post("/api/autotune")
def autotune():
    """Benchmark block sizes. Bypasses the router: this is not a prompt."""
    payload = request.get_json(silent=True) or {}
    try:
        job = common.post_json(common.COMPUTE_PORT, "/compute", {
            "op": "autotune", "route": "block_autotune",
            "parameters": payload.get("parameters") or {},
        })
    except common.UpstreamError as exc:
        return _upstream_error(exc)
    except common.ServiceDown as exc:
        return _service_error(exc)

    with _lock:
        _context[job["job_id"]] = {"prompt": "block size autotune",
                                   "routing": None, "parameters": {}}
    return jsonify({"job": job, "routing": None}), 202


@app.get("/api/cluster")
def cluster_status():
    try:
        return jsonify(common.get_json(common.COMPUTE_PORT, "/cluster/peers"))
    except common.ServiceDown as exc:
        return _service_error(exc)


@app.post("/api/cluster/register")
def cluster_register():
    payload = request.get_json(silent=True) or {}
    try:
        return jsonify(common.post_json(common.COMPUTE_PORT, "/cluster/register",
                                        payload))
    except common.UpstreamError as exc:
        return _upstream_error(exc)
    except common.ServiceDown as exc:
        return _service_error(exc)


@app.get("/api/resumable")
def resumable():
    try:
        return jsonify(common.get_json(common.COMPUTE_PORT, "/resumable"))
    except common.ServiceDown as exc:
        return _service_error(exc)


@app.post("/api/resume/<job_id>")
def resume(job_id):
    try:
        job = common.post_json(common.COMPUTE_PORT, f"/resume/{job_id}", {})
    except common.UpstreamError as exc:
        return _upstream_error(exc)
    except common.ServiceDown as exc:
        return _service_error(exc)
    with _lock:
        _context[job["job_id"]] = {"prompt": f"resumed from {job_id}",
                                   "routing": None, "parameters": {}}
    return jsonify({"job": job, "routing": None}), 202


@app.get("/api/memory")
def memory():
    try:
        return jsonify(common.get_json(common.COMPUTE_PORT, "/memory"))
    except common.ServiceDown as exc:
        return _service_error(exc)


@app.post("/api/route")
def route_only():
    """Routing decision without launching anything, so the UI can pick a preset."""
    payload = request.get_json(silent=True) or {}
    prompt = (payload.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "bad_request",
                        "detail": "Describe the workload to run."}), 400
    try:
        return jsonify(common.post_json(common.ROUTER_PORT, "/intent", {
            "prompt": prompt,
            "block": (payload.get("parameters") or {}).get("block",
                                                           common.DEFAULT_BLOCK),
        }))
    except common.UpstreamError as exc:
        return _upstream_error(exc)
    except common.ServiceDown as exc:
        return _service_error(exc)


@app.get("/api/status/<job_id>")
def status(job_id):
    try:
        job = common.get_json(common.COMPUTE_PORT, f"/status/{job_id}")
    except common.UpstreamError as exc:
        return _upstream_error(exc)
    except common.ServiceDown as exc:
        return _service_error(exc)

    with _lock:
        context = _context.get(job_id, {})
        summary = _summaries.get(job_id)

    if job.get("state") in {"finished", "cancelled", "failed"} and summary is None:
        try:
            summary = common.post_json(
                common.TELEMETRY_PORT, "/telemetry", job
            ).get("telemetry")
            with _lock:
                _summaries[job_id] = summary
        except common.ServiceDown as exc:
            log.warning("telemetry unavailable: %s", exc)
            summary = {"headline": "Run complete, telemetry offline",
                       "state": job.get("state")}

    return jsonify({"job": job, "routing": context.get("routing"),
                    "prompt": context.get("prompt"), "telemetry": summary})


@app.post("/api/cancel/<job_id>")
def cancel(job_id):
    try:
        return jsonify(common.post_json(common.COMPUTE_PORT, f"/cancel/{job_id}", {}))
    except common.UpstreamError as exc:
        return _upstream_error(exc)
    except common.ServiceDown as exc:
        return _service_error(exc)


@app.get("/api/history")
def history():
    try:
        return jsonify(common.get_json(common.TELEMETRY_PORT, "/history"))
    except common.ServiceDown as exc:
        return _service_error(exc)


@app.get("/api/routes")
def routes():
    try:
        return jsonify(common.get_json(common.ROUTER_PORT, "/routes"))
    except common.ServiceDown as exc:
        return _service_error(exc)


@app.get("/api/health")
def health():
    report = {}
    for port in (common.ROUTER_PORT, common.COMPUTE_PORT, common.TELEMETRY_PORT):
        name = common.SERVICE_NAMES[port]
        try:
            report[name] = {"port": port, "up": True,
                            "detail": common.get_json(port, "/healthz",
                                                      timeout=(2, 3))}
        except common.ServiceDown:
            report[name] = {"port": port, "up": False, "detail": None}
    report["control_center"] = {"port": common.CONTROL_PORT, "up": True,
                                "detail": {"service": "control_center", "ok": True}}
    report_ok = all(entry["up"] for entry in report.values())
    return jsonify({"ok": report_ok, "services": report})


if __name__ == "__main__":
    common.serve(app, common.CONTROL_PORT, "control_center")
