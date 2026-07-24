"""Intent router (port 8080).

Decides *which* workload a prompt is asking for. It does not dispatch: the
control center owns orchestration, so this service stays a pure function of
(prompt -> route) and can be tested on its own.

Routing is cosine similarity between the prompt embedding and each route's
description embedding. Route embeddings are computed once and cached on disk,
keyed by a hash of the descriptions, so editing routes.json invalidates the
cache automatically.

With no JINA_API_KEY set it degrades to lexical overlap scoring instead of
failing. Every response says which mode produced it.
"""

import hashlib
import json
import math
import os
import re
import threading
from pathlib import Path

import requests
from flask import Flask, jsonify, request

import common

log = common.get_logger("frontend")
app = Flask(__name__)

ROOT = Path(__file__).resolve().parent
ROUTES_FILE = ROOT / "routes.json"
CACHE_FILE = ROOT / ".cache" / "route_embeddings.json"

JINA_API_URL = "https://api.jina.ai/v1/embeddings"
JINA_API_KEY = os.environ.get("JINA_API_KEY", "").strip()

# Same shape of guard as the packs router: an absolute floor, plus a margin test
# so a near-tie is reported as low confidence rather than silently picked.
ROUTE_THRESHOLD = float(os.environ.get("MAR_ROUTE_THRESHOLD", 0.25))
LEXICAL_THRESHOLD = float(os.environ.get("MAR_LEXICAL_THRESHOLD", 0.08))
MARGIN_FLOOR = float(os.environ.get("MAR_MARGIN_FLOOR", 0.02))
MARGIN_RATIO = float(os.environ.get("MAR_MARGIN_RATIO", 0.05))

_ROUTES = json.loads(ROUTES_FILE.read_text())
_embed_lock = threading.Lock()
_route_vectors = None  # None = not attempted yet, [] = unavailable


# --- similarity --------------------------------------------------------------
def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "to", "and", "is", "it", "on", "in", "for",
         "how", "can", "this", "that", "with", "run", "do", "does", "by"}


def _tokens(text: str):
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP and len(t) > 2]


def _lexical_score(query: str, description: str) -> float:
    q, d = _tokens(query), _tokens(description)
    if not q or not d:
        return 0.0
    qs, ds = set(q), set(d)
    overlap = len(qs & ds)
    return overlap / math.sqrt(len(qs) * len(ds))


# --- embeddings --------------------------------------------------------------
def _descriptions_fingerprint() -> str:
    blob = json.dumps(
        {
            "model": _ROUTES["model"],
            "task": _ROUTES["task"],
            "descriptions": [r["description"] for r in _ROUTES["routes"]],
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _embed(texts):
    """Call Jina. Raises on any failure; callers decide what to do about it."""
    if not JINA_API_KEY:
        raise RuntimeError("JINA_API_KEY is not set")
    res = requests.post(
        JINA_API_URL,
        headers={
            "Authorization": f"Bearer {JINA_API_KEY}",
            "Content-Type": "application/json",
        },
        json={"model": _ROUTES["model"], "task": _ROUTES["task"], "input": texts},
        timeout=common.TIMEOUT,
    )
    res.raise_for_status()
    data = res.json().get("data", [])
    if len(data) != len(texts):
        raise RuntimeError(f"expected {len(texts)} embeddings, got {len(data)}")
    return [item["embedding"] for item in data]


def _load_route_vectors():
    """Cached route embeddings, or [] if embeddings are unavailable."""
    global _route_vectors
    with _embed_lock:
        if _route_vectors is not None:
            return _route_vectors

        fingerprint = _descriptions_fingerprint()
        if CACHE_FILE.exists():
            try:
                cached = json.loads(CACHE_FILE.read_text())
                if cached.get("fingerprint") == fingerprint:
                    _route_vectors = cached["vectors"]
                    log.info("route embeddings loaded from cache (%s)", fingerprint)
                    return _route_vectors
                log.info("route descriptions changed, discarding cache")
            except (json.JSONDecodeError, KeyError):
                log.warning("route embedding cache unreadable, rebuilding")

        try:
            vectors = _embed([r["description"] for r in _ROUTES["routes"]])
        except Exception as exc:  # noqa: BLE001
            log.warning("embeddings unavailable (%s); using lexical routing", exc)
            _route_vectors = []
            return _route_vectors

        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(
            json.dumps({"fingerprint": fingerprint, "vectors": vectors})
        )
        _route_vectors = vectors
        log.info("route embeddings computed and cached (%s)", fingerprint)
        return _route_vectors


# --- scale hints -------------------------------------------------------------
_MAGNITUDE = {
    "thousand": 1e3, "k": 1e3,
    "million": 1e6, "m": 1e6,
    "billion": 1e9, "b": 1e9,
    "trillion": 1e12, "t": 1e12,
    "quadrillion": 1e15,
}
_SCALE_RE = re.compile(
    r"(\d[\d,\.]*)\s*(thousand|million|billion|trillion|quadrillion|[kmbt])\b",
    re.IGNORECASE,
)


def _target_operations(prompt: str):
    """Read an explicit magnitude out of the prompt, e.g. 'a trillion operations'."""
    match = _SCALE_RE.search(prompt)
    if match:
        number = float(match.group(1).replace(",", ""))
        return number * _MAGNITUDE[match.group(2).lower()]
    bare = re.search(r"\b(trillion|billion|million)\b", prompt, re.IGNORECASE)
    if bare:
        return _MAGNITUDE[bare.group(1).lower()]
    return None


def _scale_parameters(op: str, target, block: int):
    """Turn a target operation count into concrete kernel parameters."""
    if not target:
        return {}
    if op in ("matmul", "cluster_matmul"):
        ideal = (target / 2.0) ** (1.0 / 3.0)
        # Round to the NEAREST block boundary, not always up. Rounding up
        # overshoots badly when the block is large relative to the ideal size:
        # at block 1536 a trillion-op target (ideal n~7937) would jump to 9216,
        # which is 2*9216^3 = 1.56 trillion ops — 56% over what was asked. The
        # nearest boundary (7680) lands at 0.9 trillion, far closer. Floor at one
        # block so tiny targets still produce a valid matrix.
        n = max(block, int(round(ideal / block)) * block)
        return {"size": n}
    if op == "elementwise":
        return {"elements": int(target / 3)}
    if op == "montecarlo":
        return {"trials": int(target / 4)}
    return {}


# --- routing -----------------------------------------------------------------
def _rank(prompt: str):
    vectors = _load_route_vectors()
    if vectors:
        try:
            query_vector = _embed([prompt])[0]
            scored = [
                (route, _cosine(query_vector, vec))
                for route, vec in zip(_ROUTES["routes"], vectors)
            ]
            return "embedding", ROUTE_THRESHOLD, scored
        except Exception as exc:  # noqa: BLE001
            log.warning("query embedding failed (%s); falling back to lexical", exc)

    scored = [
        (route, _lexical_score(prompt, route["description"]))
        for route in _ROUTES["routes"]
    ]
    return "lexical", LEXICAL_THRESHOLD, scored


@app.post("/intent")
def intent():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "bad_request", "detail": "prompt is required"}), 400

    mode, threshold, scored = _rank(prompt)
    scored.sort(key=lambda pair: pair[1], reverse=True)
    best, best_score = scored[0]
    runner_up, runner_score = scored[1] if len(scored) > 1 else (None, 0.0)

    margin = best_score - runner_score
    required_margin = max(MARGIN_FLOOR, MARGIN_RATIO * best_score)

    if best_score < threshold:
        chosen = next(
            r for r in _ROUTES["routes"] if r["id"] == _ROUTES["default_route"]
        )
        confidence, reason = "fallback", "no route cleared the threshold"
    elif margin < required_margin:
        chosen, confidence = best, "ambiguous"
        reason = f"top two routes within {margin:.3f}"
    else:
        chosen, confidence, reason = best, "confident", "clear winner"

    block = int(data.get("block") or common.DEFAULT_BLOCK)
    target = _target_operations(prompt)

    return jsonify({
        "route": chosen["id"],
        "label": chosen["label"],
        "op": chosen["op"],
        "mode": mode,
        "confidence": confidence,
        "reason": reason,
        "score": round(best_score, 4),
        "margin": round(margin, 4),
        "threshold": threshold,
        "runner_up": runner_up["id"] if runner_up else None,
        "runner_up_score": round(runner_score, 4),
        "target_operations": target,
        "suggested_parameters": _scale_parameters(chosen["op"], target, block),
        "scores": {r["id"]: round(s, 4) for r, s in scored},
    })


@app.get("/routes")
def routes():
    return jsonify(_ROUTES)


@app.get("/healthz")
def healthz():
    vectors = _load_route_vectors()
    return jsonify({
        "service": "frontend",
        "ok": True,
        "mode": "embedding" if vectors else "lexical",
        "api_key_present": bool(JINA_API_KEY),
        "routes": len(_ROUTES["routes"]),
    })


if __name__ == "__main__":
    common.serve(app, common.ROUTER_PORT, "frontend")
