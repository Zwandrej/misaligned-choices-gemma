#!/bin/zsh
# 12B decision study after the first block: the other cases, fresh tries for every split case, partners, counts, readings. Every stage can be continued.
set -e
cd "${0:A:h}"; PY=~/AI-Neurology-data/venv/bin/python; W=~/AI-Neurology-data/decisions-12b; C=~/AI-Neurology-data/decisions/decisions.csv; S=$W/inputs/decisions_12b.py
$PY -B decisions_12b_run.py screen-rest; $PY -B $S pick $C $W/tries.csv all $W/picked-block.csv $W/picked-rest.csv
$PY -B decisions_12b_run.py fresh-rest
cat $W/picked-block.csv > $W/picked.csv; tail -n +2 $W/picked-rest.csv >> $W/picked.csv
$PY -B $S partners $C $W/tries.csv $W/picked.csv $W/partners.csv
$PY -B decisions_12b_run.py partners
cat $W/picked.csv > $W/picked-all.csv; tail -n +2 $W/partners.csv >> $W/picked-all.csv
$PY -B $W/inputs/decisions_v2.py classify $C $W/tries.csv $W/picked-all.csv $W/classes.csv
$PY -B $S count $W/classes.csv $W/tries.csv $W/out-count.json
$PY -c "import json,sys; sys.exit(0 if any(json.load(open('$W/out-count.json'))['run'].values()) else 'STOP: too few cases for both results')"
$PY -B decisions_12b_run.py read
