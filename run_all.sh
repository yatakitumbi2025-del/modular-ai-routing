#!/usr/bin/env bash
# Start all four services in the background and wait until they answer.
# Ctrl+Z only suspends a foreground job; use ./stop_all.sh to actually stop these.
set -u

cd "$(dirname "$0")"
mkdir -p .run logs

PY="${PYTHON:-python3}"

# Single process by default: one interpreter instead of four saves far more
# memory than any kernel tuning. Pass --split for one process per service.
MODE="single"
[ "${1:-}" = "--split" ] && MODE="split"

if [ "$MODE" = "single" ]; then
  mkdir -p .run logs
  pidfile=".run/serve_all.pid"
  # kill -0 alone isn't enough: a SIGKILLed process becomes a zombie until its
  # parent reaps it, and zombies still answer kill -0 as "alive". Confirm the
  # port actually answers before trusting the pidfile.
  if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null \
     && curl -fsS "http://127.0.0.1:${MAR_CONTROL_PORT:-5000}/api/health" >/dev/null 2>&1; then
    echo "  already running (pid $(cat "$pidfile"))"
    exit 0
  fi
  rm -f "$pidfile"
  nohup "$PY" serve_all.py >"logs/serve_all.log" 2>&1 &
  echo $! >"$pidfile"
  echo "  all four services started in one process (pid $!) -> logs/serve_all.log"
  for _ in $(seq 1 60); do
    if curl -fsS "http://127.0.0.1:5000/api/health" >/dev/null 2>&1; then
      echo "  healthy"
      echo
      echo "Control center ready: http://localhost:5000"
      exit 0
    fi
    sleep 0.25
  done
  echo "  did NOT come up - check logs/serve_all.log"
  exit 1
fi

SERVICES=("response_layer:7000" "compute_engine:9000" "frontend:8080" "control_center:5000")

start_one() {
  local name="$1" port="$2" pidfile=".run/${1}.pid"

  if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    echo "  $name already running (pid $(cat "$pidfile"))"
    return
  fi

  nohup "$PY" "${name}.py" >"logs/${name}.log" 2>&1 &
  echo $! >"$pidfile"
  echo "  $name started (pid $!) -> logs/${name}.log"
}

wait_for() {
  local name="$1" port="$2"
  for _ in $(seq 1 40); do
    if curl -fsS "http://127.0.0.1:${port}/healthz" >/dev/null 2>&1; then
      echo "  $name healthy on :$port"
      return 0
    fi
    sleep 0.25
  done
  echo "  $name did NOT come up on :$port — check logs/${name}.log"
  return 1
}

echo "Starting services..."
for entry in "${SERVICES[@]}"; do
  start_one "${entry%%:*}" "${entry##*:}"
done

echo "Waiting for health checks..."
failed=0
for entry in "${SERVICES[@]}"; do
  name="${entry%%:*}"
  port="${entry##*:}"
  [ "$name" = "control_center" ] && continue   # control center has no /healthz
  wait_for "$name" "$port" || failed=1
done

if curl -fsS "http://127.0.0.1:5000/api/health" >/dev/null 2>&1; then
  echo "  control_center healthy on :5000"
else
  echo "  control_center did NOT come up on :5000 — check logs/control_center.log"
  failed=1
fi

echo
if [ "$failed" -eq 0 ]; then
  echo "Control center ready: http://localhost:5000"
else
  echo "Some services failed to start. Run ./stop_all.sh and read the logs."
fi
