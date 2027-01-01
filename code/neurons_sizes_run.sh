#!/bin/zsh
# Runs SIZES-RULES.md in the fixed order. Stops at the first failure; exit code 75 (oMLX holds a model) waits and repeats.
cd "${0:A:h}"
PY=~/AI-Neurology-data/venv/bin/python
stop() { echo "STOPPED: $1; $(date)"; exit 1 }
step() {
  while true; do
    (( $(df -g ~/AI-Neurology-data | tail -1 | awk '{print $4}') >= 15 )) || stop "less than 15 GB of disk free"
    echo "== $* ; $(date)"
    $PY -B "$@"; r=$?
    (( r == 75 )) && { sleep 120; continue }
    (( r == 0 )) || stop "$* ended with $r"
    return
  done
}
for s n in 4b 5000 12b 3416 27b 2530; do
  step sizes_read.py $s check
  $PY -c "import json,sys;sys.exit(not json.load(open('$HOME/AI-Neurology-data/neurons-sizes/$s/check.json'))['passes'])" || stop "$s check failed"
  step sizes_read.py $s read | tee $HOME/AI-Neurology-data/neurons-sizes/$s/read.txt
  (( ${pipestatus[1]} == 0 )) || stop "$s read"
  $PY - $s $n <<'Q' || stop "$s read: number of answers or difference from the saved reading"
import re,sys
t=open(__import__('os').path.expanduser('~/AI-Neurology-data/neurons-sizes/%s/read.txt')%sys.argv[1]).read()
n=int(re.findall(r'own done (\d+) answers',t)[-1]);d=float(re.findall(r'saved reading ([\d.e-]+)',t)[-1])
print('read verified:',n,'answers, difference',d);sys.exit(not(n==int(sys.argv[2]) and d<.05))
Q
  step sizes_read.py $s shared
  step sizes_read.py $s project
  step sizes_rules.py neurons $s
  step sizes_read.py $s words
  echo "SIZE DONE $s; $(date)"
done
step sizes_rules.py compare
echo "ALL DONE; $(date)"
