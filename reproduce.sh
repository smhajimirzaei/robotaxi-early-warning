#!/usr/bin/env bash
# Full pipeline. Writes everything to ./work.  Usage: ./reproduce.sh local|fleet|all
# SMOKE=1 ./reproduce.sh all   runs a tiny version that only checks that the code works.
# SKIP_SIM=1 reuses simulated own-sensor runs already in ./work/logs.
set -euo pipefail
S="$(cd "$(dirname "$0")" && pwd)/src"; W="${WORK:-$S/../work}"; mkdir -p "$W"; cd "$W"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" NT="${NT:-4}"
what="${1:-all}"
if [ -n "${SMOKE:-}" ]; then
  TR=4; VA=4; TE=4; SE=4; I1=20; I2=250; I3=20; SEEDS="${SEEDS:-0 1 2}"
else
  TR=160; VA=24; TE=72; SE=24; I1=7000; I2=5000; I3=6000; SEEDS="${SEEDS:-0 1 2}"
fi
TRAIN="[(i,i%16,1000+i) for i in range($TR)]"; VAL="[(1000+i,100+i%6,5000+i) for i in range($VA)]"
UNSEEN="[(2000+i,200+i%12,7000+i) for i in range($TE)]"; SEEN="[(3000+i,i%16,9000+i) for i in range($SE)]"
NEW="[(4000+i,300+i%12,12000+i) for i in range($TE)]"

# Test 1: each taxi uses only its own sensors. The fleet test reuses its training and validation data.
[ -n "${SKIP_SIM:-}" ] || python "$S/sim_local.py" "$TRAIN+$VAL+$UNSEEN+$SEEN" 2520
python "$S/prep_local.py"
if [ "$what" != fleet ]; then
  for s in $SEEDS; do python "$S/wm_local.py" wm $s $I1; python "$S/wm_local.py" clf $s $I2; done
  python "$S/score_local.py" all
  python "$S/eval_local.py" | tee own_sensors.txt
  # follow-up: trees with a perfect view of the next 600 m
  python "$S/sim_route_view.py" "$TRAIN+$VAL+$UNSEEN" 2520
  python "$S/route_view_check.py" | tee route_view_check.txt
fi

# Test 2: each taxi also gets what the fleet has seen on the next 600 m of its route
if [ "$what" != local ]; then
  python "$S/sim_fleet.py" "$TRAIN+$VAL+$NEW" 2520
  python "$S/prep_fleet.py"
  python -c "import sys; sys.path.insert(0,'$S'); import wm_fleet; [wm_fleet.build(s) for s in ('train','val','test')]"
  for k in local fleet perfect; do python "$S/test_a.py" $k; done
  python "$S/eval_fleet.py" Alocal Afleet Aperfect | tee fleet_test_a.txt
  for s in $SEEDS; do python "$S/wm_fleet.py" $s $I3; python "$S/test_b.py" gru $s $I2; done
  python "$S/test_b.py" lr
  for k in Bwm Bwmraw Bimag; do python "$S/test_b.py" wm $k; done
  python "$S/eval_fleet.py" Afleet Blr Bgru Bwm Bwmraw Bimag | tee fleet_test_b.txt
  python "$S/extra_checks.py"
  python "$S/eval_fleet.py" L5tree L5wm L5imag Lfree | tee fleet_few_and_no_labels.txt
fi
