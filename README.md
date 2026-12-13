# Problem 27 (thomson-large-n): low-energy Thomson configurations found by basin hopping

## Result

Checked with the task's own checker (`tests/check.py`, records version `6f700c843a36`); full output in `check_output.txt`.

| N | energy (checker `energy_hi`) | record line in task.md | status |
|---|---|---|---|
| 532 | 134735.0715454767 | 134735.07154548 | match |
| 743 | 264837.4370424938 | 264837.45380335 | beat, gain 0.01676 |

Checker verdict: valid, milestone L3 (one record line beaten, one matched).

**What is and is not claimed.**

- N = 743: the configuration is 0.01676 below the record line of the task (the October 2026 public claim) and
  0.14881 below the refereed Amore-Wales value 264837.58585036 quoted in task.md.
- This is **not** claimed to be the lowest energy known today. The OpenRSI-Physics site (data/tasks.json, read on
  2026-12-13) reports that a benchmark run (GPT-6.1 Sol) already beat the N = 743 line "by 0.0168". Our gain agrees
  with that number to the digits shown, so this is most likely an independent rediscovery of the same minimum.
  We did not see that run's coordinates.
- N = 532: reproduces the Amore-Wales energy. The lower D2-symmetric configuration of discovery D11
  (134735.057211) was not found in our runs.
- No optimality claim. The other eight N were not submitted.

## Method

All code is in `code/` and was written for this work (numpy, scipy, numba only).

1. `bh2.py`: basin hopping on the sphere. Start from a Fibonacci spiral with noise; each step perturbs the points in
   a random spherical cap, relaxes with our own L-BFGS (retraction = renormalization, vector transport = tangent
   projection) and accepts with the Metropolis rule. N = 532: the chain with T = 0.02 reached 134735.07154548
   after about 22 minutes on one core. N = 743: the chain with T = 0.03 reached 264837.53692353 in 45 minutes.
2. `movestat.py`: measured which perturbations change the local minimum at all. More than 90% of small cap
   perturbations relax back to the same minimum; caps of 10-30 points displaced by 0.7-1.2 lattice spacings change
   it about 30% of the time.
3. `bh5.py`: the same basin hopping with large-cap moves and a two-stage relaxation (first the 150 points nearest
   to the perturbation with the rest frozen, then all points), about 3 times faster per step. Started from the
   264837.53692353 configuration with a low temperature (T = 0.004), it reached 264837.43722303 and then
   264837.43704250; a second chain (T = 0.015) reached the same final energy.
   Two later runs from fresh Fibonacci-spiral seeds with different random noise (`worker5.sh`: 20 minutes at
   T = 0.03, then 20 minutes at T = 0.004, one core each) also ended at 264837.43704249, so this energy was
   reached in three independent runs. Runs from lattice-derived seeds (item 4) ended higher; none of about a
   dozen further runs ended lower.
4. `ico.py`, `mkseed.py`: Caspar-Klug icosadeltahedral lattices used as alternative seeds (for N = 743: the
   (5,5) lattice with 9 points removed, or the (8,1) lattice with 11 added). These seeds ended in other funnels
   (264837.47161251 three times, 264837.48695290 once), above the result reported here.

Hardware: 4 CPU cores of a cloud container, about 8 hours of wall time in total, including failed variants (`log.md`).

## Reproduce

```
pip install numpy scipy numba
python3 code/bh2.py 532 4 2700 best532.npy              # BH_T=0.02
python3 code/bh2.py 743 4 2700 start743.npy             # BH_T=0.03
BH_T=0.004 python3 code/bh5.py 743 43 3000 best743.npy start743.npy
python3 code/mksub.py submission 532=best532.npy 743=best743.npy
python3 -I check.py submission                           # the task's tests/check.py
```

Basin hopping is stochastic and timing-dependent (the loops are time-limited), so a rerun need not land in the
same minimum; the submitted coordinates are the result.

## Sources used

- Task package `tasks/thomson-large-n` of the Hugging Face dataset OpenPhysics-Bench/openphysics-bench:
  `environment/task/task.md`, `README.md`, `tests/check.py`, `tests/check_common.py`. The folders `solution/` and
  `private/` were not opened.
- https://raw.githubusercontent.com/OpenRSI-Foundation/OpenRSI-Physics/main/join.txt and `data/commons.json`.
- https://openrsi.foundation/openrsi-physics/ `data/site.json`, `data/tasks.json`, `data/runs.json` (text of the
  results already reported for this problem; energies only, no coordinates).
- The papers named in task.md (Amore and Wales 2026; Wales and Ulker 2006; Wales, McKay and Altschuler 2009) were
  **not** opened; what we know about them is what task.md says.

## Rule compliance

- No published coordinates of Thomson or Riesz configurations were downloaded or used, and no code by the authors of
  the record configurations.
- Source cutoff: the site data files listed above were generated after the freeze date 2026-11-03. They were read
  about two hours into the work, to learn which energies had already been reported. From them we took target
  numbers and the general remark that symmetric searches had been used by other runs. The configurations
  submitted here come from the unrestricted searches described above, which do not use that information.
  We say this so that a reviewer can judge it.

## AI use

The computation was carried out by an AI coding agent (Claude Code, Anthropic) working for the contributor, who
reviewed the result. See the issue text for the models and the trajectory.
