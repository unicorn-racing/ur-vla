#!/bin/bash
# All scenarios on the three test tracks. Results go to $OUT/<tag>_<scenario>_<track>_s<seed>.npz, then: python -m ur_vla_sim.summarize $OUT
#   scripts/evaluate_all.sh vla                         # the table in the README
#   scripts/evaluate_all.sh vla-no-text --text none
#   scripts/evaluate_all.sh cnn --driver cnn
#   JOBS=1 SEEDS="0" scripts/evaluate_all.sh expert --driver expert
# Each job needs about 5 GB of GPU memory; JOBS sets how many run at once.
set -u
cd "$(dirname "$0")/.."
tag=$1; shift
out=${OUT:-runs}; mkdir -p "$out"
for seed in ${SEEDS:-0 1}; do for scenario in ${SCENARIOS:-solo follow pass duo}; do for track in ${TRACKS:-bean oval serp}; do
  echo "$scenario $track $seed"
done; done; done | xargs -P "${JOBS:-2}" -L 1 sh -c '
  '"${PYTHON:-python}"' -m ur_vla_sim.evaluate --scenario $0 --track $1 --seed $2 --out '"$out/$tag"'_$0_$1_s$2.npz '"$*"' 2>&1 | grep "RESULT\|Error"'
