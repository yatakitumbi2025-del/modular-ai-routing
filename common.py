"""Shared configuration, logging and inter-service HTTP for all four services.

Every service imports this so ports, timeouts and bind host are declared once.
Nothing here talks to the network at import time.
"""

import logging
import os

import requests


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


# --- binding -----------------------------------------------------------------
# Default to loopback. Flask's dev server is not a hardened server; binding it to
# 0.0.0.0 puts it on every network the phone is joined to. Opt in explicitly.
BIND_HOST = os.environ.get("MAR_BIND_HOST", "127.0.0.1")

CONTROL_PORT = _int_env("MAR_CONTROL_PORT", 5000)
ROUTER_PORT = _int_env("MAR_ROUTER_PORT", 8080)
COMPUTE_PORT = _int_env("MAR_COMPUTE_PORT", 9000)
TELEMETRY_PORT = _int_env("MAR_TELEMETRY_PORT", 7000)

SERVICE_NAMES = {
    CONTROL_PORT: "control_center",
    ROUTER_PORT: "frontend",
    COMPUTE_PORT: "compute_engine",
    TELEMETRY_PORT: "response_layer",
}

# --- timeouts ----------------------------------------------------------------
# (connect, read). Never issue an inter-service call without one: a single hung
# socket otherwise wedges the whole chain until the client gives up.
CONNECT_TIMEOUT = _float_env("MAR_CONNECT_TIMEOUT", 3.05)
READ_TIMEOUT = _float_env("MAR_READ_TIMEOUT", 15.0)
TIMEOUT = (CONNECT_TIMEOUT, READ_TIMEOUT)

# --- compute limits ----------------------------------------------------------
MAX_MATRIX_SIZE = _int_env("MAR_MAX_MATRIX_SIZE", 32768)
MAX_ELEMENTS = _int_env("MAR_MAX_ELEMENTS", 200_000_000_000)
DEFAULT_BLOCK = _int_env("MAR_BLOCK", 512)
MAX_JOB_HISTORY = _int_env("MAR_MAX_JOB_HISTORY", 50)

# How many kernels may run at once. Each concurrent job holds its own working
# set, so this multiplies memory as well as competing for cores.
WORKERS = max(1, _int_env("MAR_WORKERS", 1))

# Explicit budget in MB, or 0 to derive one from the device at runtime.
MEM_BUDGET_MB = _int_env("MAR_MEM_BUDGET_MB", 0)
MEM_BUDGET_FRACTION = _float_env("MAR_MEM_BUDGET_FRACTION", 0.25)

# Cluster peers, "host:port,host:port". A registration endpoint exists too
# (POST /cluster/register) so a peer can announce itself instead of being
# hardcoded — either way ends up in the same list.
PEER_HOSTS = [p.strip() for p in os.environ.get("MAR_PEERS", "").split(",")
             if p.strip()]

# How many row-bands a checkpoint writes to disk between. Every band is
# overkill on a fast peer and cheap on a phone; this just bounds the write rate.
CHECKPOINT_EVERY = _int_env("MAR_CHECKPOINT_EVERY", 1)


def available_memory_bytes():
    """What the OS says is actually available right now, or None if it won't say."""
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def swap_bytes():
    """(total, used) swap in bytes. On a phone this is flash, not RAM."""
    total = free = 0
    try:
        with open("/proc/meminfo") as handle:
            for line in handle:
                if line.startswith("SwapTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("SwapFree:"):
                    free = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return total, total - free


def per_job_budget_bytes() -> int:
    """Budget for a SINGLE job, given that WORKERS of them may run at once.

    Dividing the budget by the worker count is what makes the guard cumulative:
    sizing each job against the full budget independently would let two workers
    each pass their own check and collectively blow through it. Dividing up
    front is race-free — no shared counter, no admission queue, and the answer
    doesn't depend on what happens to be running when a job is submitted.
    """
    return memory_budget_bytes() // max(1, WORKERS)


def memory_budget_bytes() -> int:
    """Ceiling for one job's working set.

    A fraction of what's free, not of total RAM: on a phone the difference is
    everything else the user has open.
    """
    if MEM_BUDGET_MB > 0:
        return MEM_BUDGET_MB * 1024 * 1024
    available = available_memory_bytes()
    if available:
        return max(32 * 1024 * 1024, int(available * MEM_BUDGET_FRACTION))
    return 128 * 1024 * 1024

_SESSION = requests.Session()
_SESSION.headers.update({"Content-Type": "application/json"})


class UpstreamError(Exception):
    """A downstream service answered, and said no. Carries its own reply through."""

    def __init__(self, port: int, status: int, body: dict):
        self.port = port
        self.service = SERVICE_NAMES.get(port, f"service:{port}")
        self.status = status
        self.body = body if isinstance(body, dict) else {"error": "upstream_error"}
        super().__init__(f"{self.service} returned {status}")


class ServiceDown(Exception):
    """A downstream service did not answer."""

    def __init__(self, port: int, detail: str = ""):
        self.port = port
        self.service = SERVICE_NAMES.get(port, f"service:{port}")
        self.detail = detail
        super().__init__(f"{self.service} (port {port}) is not answering")

    def as_response(self):
        return {
            "error": "service_unavailable",
            "service": self.service,
            "port": self.port,
            "hint": f"Start {self.service}.py, or run ./run_all.sh",
        }


def url(port: int, path: str) -> str:
    return f"http://127.0.0.1:{port}{path}"


def _handle(res, port: int) -> dict:
    """A rejected request and an unreachable service are different failures."""
    if 400 <= res.status_code < 500:
        try:
            body = res.json()
        except ValueError:
            body = {"error": "upstream_error", "detail": res.text[:200]}
        raise UpstreamError(port, res.status_code, body)
    res.raise_for_status()
    try:
        return res.json()
    except ValueError as exc:
        raise ServiceDown(port, f"non-JSON response: {exc}") from exc


def post_json(port: int, path: str, payload: dict, timeout=TIMEOUT) -> dict:
    """POST to a sibling service. Never leaks a stack trace to the caller."""
    try:
        res = _SESSION.post(url(port, path), json=payload, timeout=timeout)
    except requests.exceptions.RequestException as exc:
        raise ServiceDown(port, str(exc)) from exc
    return _handle(res, port)


def get_json(port: int, path: str, timeout=TIMEOUT) -> dict:
    try:
        res = _SESSION.get(url(port, path), timeout=timeout)
    except requests.exceptions.RequestException as exc:
        raise ServiceDown(port, str(exc)) from exc
    return _handle(res, port)


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=os.environ.get("MAR_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(name)-16s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)


def serve(app, port: int, name: str) -> None:
    """One place that starts a service, so debug mode can't be left on by accident."""
    log = get_logger(name)
    log.info("%s listening on http://%s:%s", name, BIND_HOST, port)
    app.run(host=BIND_HOST, port=port, debug=False, threaded=True)
