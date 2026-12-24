#!/bin/bash
# The training data: 34,560 normal frames + 23,040 with wrong speeds on the 12 training tracks, and a validation set.
# About 1.6 GB on disk. Four processes at once, about 12 GB of GPU memory.
set -eu
cd "$(dirname "$0")/.."
py=${PYTHON:-python}; out=${DATA:-data}; mkdir -p "$out"
round() {  # name seed steps [extra options]
  name=$1 seed=$2 steps=$3; shift 3
  i=0
  for tracks in r00,r01,r02 r03,r04,r05 r06,r07,r08 r09,r10,r11; do
    i=$((i + 1))
    $py -m ur_vla_sim.collect "$out/${name}_$i.npz" --tracks $tracks --steps "$steps" --seed $((seed * 10 + i)) "$@" &
  done
  wait
}
round normal 1 60
round wrong_speed 5 40 --wrong-speed 0.5
$py -m ur_vla_sim.collect "$out/val.npz" --tracks v00,v01 --cars 64 --steps 20 --seed 99
