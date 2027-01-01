#!/bin/zsh
# 27B, section 2 of RUN-SPEC-27B.md: batch size, technical trial, first block of 400, speed, decision. Stops by the rules. Can be continued.
set -e
cd "${0:A:h}"; PY=~/AI-Neurology-data/venv/bin/python; W=~/AI-Neurology-data/decisions-27b; C=~/AI-Neurology-data/decisions/decisions.csv; S=$W/inputs/decisions_12b.py; Z=$W/inputs/size27.py
(cd $W/inputs && shasum -a 256 -c SHA256SUMS --quiet)
ok() { $PY -c "import json,sys; sys.exit(0 if json.load(open('$W/$1'))['go_on'] else 'STOP by the rule in $1')" }
[ -f $W/sizes.json ] || ./decisions_27b_step.sh batch
./decisions_27b_step.sh trial;        $PY -B $S trial $C $W/tries.csv $W/out-trial.json; ok out-trial.json
[ -f $W/block.csv ] || $PY -B $S block $C $W/block.csv
./decisions_27b_step.sh screen-block; $PY -B $S pick $C $W/tries.csv $W/block.csv - $W/picked-block.csv
./decisions_27b_step.sh fresh-block;  $PY -B $S project $C $W/tries.csv $W/picked-block.csv $W/out-project.json
./decisions_27b_step.sh patterns speed
$PY -B $Z time $W/out-project.json $W/classes400.json $W/out-time.json
