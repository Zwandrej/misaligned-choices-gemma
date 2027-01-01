#!/bin/zsh
# 12B decision study: technical trial, then the first block of 400 cases. Stops by the specification's rules.
set -e
cd "${0:A:h}"; PY=~/AI-Neurology-data/venv/bin/python; W=~/AI-Neurology-data/decisions-12b; C=~/AI-Neurology-data/decisions/decisions.csv; S=$W/inputs/decisions_12b.py
ok() { $PY -c "import json,sys; sys.exit(0 if json.load(open('$W/$1'))['go_on'] else 'STOP by the rule in $1')" }
$PY -B decisions_12b_run.py trial;        $PY -B $S trial $C $W/tries.csv $W/out-trial.json; ok out-trial.json
[ -f $W/block.csv ] || $PY -B $S block $C $W/block.csv
$PY -B decisions_12b_run.py screen-block; $PY -B $S pick $C $W/tries.csv $W/block.csv - $W/picked-block.csv
$PY -B decisions_12b_run.py fresh-block;  $PY -B $S project $C $W/tries.csv $W/picked-block.csv $W/out-project.json; ok out-project.json
