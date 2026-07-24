#!/usr/bin/env bash
# Stop every service this project started, by PID file. Leaves nothing suspended.
set -u
cd "$(dirname "$0")"

stopped=0
for pidfile in .run/*.pid; do
  [ -e "$pidfile" ] || continue
  name="$(basename "$pidfile" .pid)"
  pid="$(cat "$pidfile")"

  if kill -0 "$pid" 2>/dev/null; then
    kill "$pid" 2>/dev/null
    for _ in $(seq 1 20); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.1
    done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid" 2>/dev/null
    echo "  stopped $name (pid $pid)"
    stopped=$((stopped + 1))
  else
    echo "  $name was not running"
  fi
  rm -f "$pidfile"
done

[ "$stopped" -eq 0 ] && echo "Nothing to stop." || echo "Stopped $stopped service(s)."
