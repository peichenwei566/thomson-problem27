#!/bin/bash
# usage: worker6.sh W N secs kind1 kind2 ...   one two-temperature bh5 run per seed kind
W=$1; N=$2; SECS=$3; shift 3
cd "$(dirname "$0")"
i=0
for kind in "$@"; do
  i=$((i+1)); sd=$((W*1000+i))
  python3 mkseed2.py $N $sd runs/ms/seed${N}_$sd.npy $kind > /dev/null
  BH_T=${BH_T:-0.03} BH_T2=${BH_T2:-0.004} python3 bh5.py $N $sd $SECS runs/ms/v${N}_$sd.npy runs/ms/seed${N}_$sd.npy | grep --line-buffered -E "TARGET|^done|^switch" | sed -u "s/^/$N $sd $kind /"
done
