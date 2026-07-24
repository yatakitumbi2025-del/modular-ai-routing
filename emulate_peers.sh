#!/usr/bin/env bash
# Start N emulated peer devices on loopback, each an independent worker_node
# process. From the coordinator's point of view these are indistinguishable
# from real devices on the LAN: same HTTP+JSON protocol, same code path.
#
# Usage: ./emulate_peers.sh [count]   (default 2, ports 9100, 9101, ...)
set -u
cd "$(dirname "$0")"
mkdir -p .run logs

COUNT="${1:-2}"
PY="${PYTHON:-python3}"
BASE_PORT=9100

started=0
for i in $(seq 0 $((COUNT - 1))); do
  port=$((BASE_PORT + i))
  pidfile=".run/emulated_peer_${port}.pid"
  if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "  peer on :$port already running"
    continue
  fi
  nohup "$PY" worker_node.py --port "$port" >"logs/emulated_peer_${port}.log" 2>&1 &
  echo $! >"$pidfile"
  echo "  emulated peer started on :$port (pid $!)"
  started=$((started + 1))
done

echo "Waiting for peers to register with the coordinator..."
for i in $(seq 0 $((COUNT - 1))); do
  port=$((BASE_PORT + i))
  # Poll rather than assume a fixed startup time: a phone is slower than a
  # laptop, and numpy's import alone can take a second or two under Termux.
  ready=0
  for _ in $(seq 1 40); do
    if curl -fsS "http://127.0.0.1:${port}/healthz" >/dev/null 2>&1; then
      ready=1
      break
    fi
    sleep 0.25
  done
  if [ "$ready" = "1" ]; then
    curl -fsS -X POST "http://127.0.0.1:5000/api/cluster/register" \
      -H 'Content-Type: application/json' \
      -d "{\"url\":\"http://127.0.0.1:${port}\"}" >/dev/null 2>&1
    echo "  registered http://127.0.0.1:${port}"
  else
    echo "  :$port did not come up — check logs/emulated_peer_${port}.log"
  fi
done

echo
echo "$COUNT emulated peer(s) available."
echo "Point real hardware at the same protocol by registering its URL the same way:"
echo "  curl -X POST http://<coordinator-ip>:5000/api/cluster/register -d '{\"url\":\"http://<peer-ip>:9100\"}'"
