#!/bin/bash
# usage: worker5.sh W N secs nruns h,k ...   two-stage (T=0.03 then 0.006) bh5 runs from fresh seeds
W=$1; N=$2; SECS=$3; NR=$4; shift 4
cd "$(dirname "$0")"
for i in $(seq 1 $NR); do
  sd=$((W*1000+i))
  python3 mkseed.py $N $sd runs/ms/seed${N}_$sd.npy "$@" > /dev/null
  BH_T=${BH_T:-0.03} BH_T2=${BH_T2:-0.006} python3 bh5.py $N $sd $SECS runs/ms/v${N}_$sd.npy runs/ms/seed${N}_$sd.npy | grep --line-buffered -E "TARGET|^done|^switch" | sed -u "s/^/$N $sd /"
done
