#!/bin/zsh
# One step of the 27B. Waits until oMLX holds no model, and goes on with the same step after a pause (code 75). Any other error stops.
cd "${0:A:h}"; PY=~/AI-Neurology-data/venv/bin/python
free() { [ "$(curl -s -m 5 http://127.0.0.1:8080/health | $PY -c 'import json,sys; print(json.load(sys.stdin)["engine_pool"]["loaded_count"])' 2>/dev/null || echo 0)" = 0 ] }
while true; do
  free || { echo "$(date +%H:%M:%S) waiting: oMLX holds a model"; until free; do sleep 60; done; echo "$(date +%H:%M:%S) free again"; sleep 20 }
  $PY -B ${STEP:-decisions_27b_run.py} "$@"; c=$?
  [ $c = 75 ] || exit $c
done
