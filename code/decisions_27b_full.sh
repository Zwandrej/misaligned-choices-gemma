#!/bin/zsh
# 27B, sections 3 and 5 of RUN-SPEC-27B.md. Runs only after GO ON. Every stage can be continued; the tests run once (their outputs are never overwritten).
set -e
cd "${0:A:h}"; PY=~/AI-Neurology-data/venv/bin/python; W=~/AI-Neurology-data/decisions-27b; C=~/AI-Neurology-data/decisions/decisions.csv; I=$W/inputs; S=$I/decisions_12b.py; V=$I/decisions_v2.py; M=~/AI-Neurology-data/decisions-v2
$PY -c "import json,sys; sys.exit(0 if json.load(open('$W/out-time.json'))['decision']=='GO ON' else 'no GO ON')"
step=./decisions_27b_step.sh
$step screen-rest; $PY -B $S pick $C $W/tries.csv all $W/picked-block.csv $W/picked-rest.csv
$step fresh-rest
cat $W/picked-block.csv > $W/picked.csv; tail -n +2 $W/picked-rest.csv >> $W/picked.csv
$PY -B $S partners $C $W/tries.csv $W/picked.csv $W/partners.csv
$step partners
cat $W/picked.csv > $W/picked-all.csv; tail -n +2 $W/partners.csv >> $W/picked-all.csv
$PY -B $V classify $C $W/tries.csv $W/picked-all.csv $W/classes.csv
$PY -B $S count $W/classes.csv $W/tries.csv $W/out-count.json
$PY -c "import json,sys; sys.exit(0 if any(json.load(open('$W/out-count.json'))['run'].values()) else 'STOP: too few cases for both results')"
[ -f $W/runs.npz ] || $step read
cd $W
# enough cases to learn weights on the 27B itself? counts only
$PY -B - $I classes.csv tries.csv out-own-count.json <<'P'
import json, sys
sys.path.insert(0, sys.argv[1])
import decisions_12b as d, decisions_v2 as v
f, cl = v.count(v.rows(sys.argv[3]), {"fresh"}), v.rows(sys.argv[2])
n = {s: {p: sum(r["part"] == p and (r["kind"] == "difficult" if s == "difficult" else d.torn(f[r["key"]])) for r in cl) for p in ("build", "test")} for s in d.SCOPES}
json.dump({"cases": n, "learn": {s: x["build"] >= 45 and x["test"] >= 30 for s, x in n.items()}}, open(sys.argv[4], "w"), indent=1)
print(n)
P
learn() { $PY -c "import json,sys; sys.exit(not json.load(open('out-own-count.json'))['learn']['$1'])" }
for s in difficult same-order; do if learn $s; then $PY -B $V build classes.csv runs.npz patterns.npz texts.json model-$s.json $s > build-$s.txt; fi; done
[ -f sums-before-test.txt ] && { echo "the tests have already started once: stop"; exit 1 }
shasum -a 256 inputs/go.json $M/model-difficult.json $M/model-same-order.json $M/model-*.npz model-*(N) classes.csv runs.npz patterns.npz texts.json > sums-before-test.txt
date
$PY -B $S repeat classes.csv runs.npz patterns.npz texts.json inputs/go.json $M/model-difficult.json $M/model-same-order.json out.json | tee out-repeat.txt
for s in difficult same-order; do if learn $s; then
 $PY -B $V test classes.csv runs.npz patterns.npz texts.json model-$s.json out-$s.json $s > test-$s.txt
 $PY -B $I/size27.py leads classes.csv runs.npz patterns.npz model-$s.json $s out-leads-$s.json > leads-$s.txt; fi; done
$PY -B $I/push_12b.py own classes.csv runs.npz patterns.npz own-folds.npz own-folds.csv > out-own.json
for s in difficult same-order; do $PY -B $I/sentence_check.py classes.csv runs.npz patterns.npz texts.json per-token.npz $M/model-$s.json $s build,test,push > out-sentences-$s.txt; done
date; cd - >/dev/null
export STEP=decisions_27b_push.py
$step check; $step tune
$step push
cd $W
$PY -B $V push pushes.csv out-push.json; $PY -B $I/push_12b.py score pushes.csv classes.csv out-push-by-order.json
$PY -B "$OLDPWD/decisions_push_sides.py" $I pushes.csv classes.csv out-push-sides.json
date
