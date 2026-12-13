#!/bin/bash
# usage: loopq.sh N secs T tag file1 file2 ...   (quench chains from several start configs)
N=$1; SECS=$2; T=$3; TAG=$4; shift 4
cd "$(dirname "$0")"
i=0
for f in "$@"; do
  i=$((i+1))
  BH_TARGET=${BH_TARGET:--1e99} BH_T=$T python3 bh5.py $N $((900+i)) $SECS runs/ms/q${N}_${TAG}_$i.npy $f | grep -E "TARGET|^done|^start" | sed "s|^|$N $TAG $i $f |"
done
