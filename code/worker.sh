#!/bin/bash
# usage: worker.sh W N secs_per_run nruns h,k ...
W=$1; N=$2; SECS=$3; NR=$4; shift 4
cd "$(dirname "$0")"
for i in $(seq 1 $NR); do
  sd=$((W*1000+i))
  python3 mkseed.py $N $sd runs/ms/seed${N}_$sd.npy "$@"
  BH_T=${BH_T:-0.03} BH_KA=150 python3 bh4.py $N $sd $SECS runs/ms/r${N}_$sd.npy runs/ms/seed${N}_$sd.npy | grep -E "^done|^start" | sed "s/^/$N $sd /"
done
