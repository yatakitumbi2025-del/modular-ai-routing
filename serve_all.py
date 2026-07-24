"""Run all four services inside one interpreter.

Same ports, same URLs, same internal HTTP calls — the only thing that changes is
that there is one Python, one numpy and one OpenBLAS in memory instead of four.
On a phone that is the single largest memory saving available: the interpreter
and its libraries outweigh the arithmetic by a wide margin.

Use this by default. Fall back to run_all.sh with separate processes when you
want a service to be able to crash, be restarted, or be profiled on its own.
"""

import threading

from werkzeug.serving import make_server

import common
import compute_engine
import control_center
import frontend
import response_layer

log = common.get_logger("serve_all")

SERVICES = [
    ("response_layer", response_layer.app, common.TELEMETRY_PORT),
    ("compute_engine", compute_engine.app, common.COMPUTE_PORT),
    ("frontend", frontend.app, common.ROUTER_PORT),
    ("control_center", control_center.app, common.CONTROL_PORT),
]


def main() -> None:
    servers = []
    for name, app, port in SERVICES:
        server = make_server(common.BIND_HOST, port, app, threaded=True)
        thread = threading.Thread(target=server.serve_forever, daemon=True,
                                  name=name)
        thread.start()
        servers.append((name, server))
        log.info("%s listening on http://%s:%s", name, common.BIND_HOST, port)

    log.info("single-process mode, %d workers, %.0f MB budget",
             common.WORKERS, common.memory_budget_bytes() / (1024 * 1024))
    log.info("control center ready: http://localhost:%s", common.CONTROL_PORT)

    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        log.info("shutting down")
        for name, server in servers:
            server.shutdown()


if __name__ == "__main__":
    main()
