#!/bin/sh
# Test 2: run both systems on one group of clips (rehearsal or test).  usage: run_group.sh GROUP
# System A = the round-5 system as delivered: a checkout of commit 6cadedb, its folder given in T2_SYSTEM_A.
# System B = the fixed system: the package this script is part of.
# The model must not share the processor with other work while it runs: its output is cached, so the order
# of the steps does not change any result, only how long they take.
set -e
G=$1
HERE=$(cd "$(dirname "$0")" && pwd)
: "${T2_SYSTEM_A:?set T2_SYSTEM_A to a checkout of commit 6cadedb}"
: "${T2_WORK:?set T2_WORK (see paths.py)}"
F='libmpg123\|Note:\|Warning\|^\[src'
cd "$HERE"
mkdir -p "$T2_WORK/store" "$T2_WORK/out/$G"
B="$(cd "$HERE/../.." && pwd)"
PYTHONPATH="$B" python run_test.py emit "$G" 2>&1 | grep -v "$F" | tail -1
PYTHONPATH="$T2_SYSTEM_A" python run_test.py measure "$G" "$T2_WORK/store/${G}_A.pkl" 4 2>&1 | grep -v "$F"
PYTHONPATH="$B" python run_test.py emit "$G" "$T2_WORK/store/${G}_A.pkl" 2>&1 | grep -v "$F" | tail -1
PYTHONPATH="$B" python run_test.py measure "$G" "$T2_WORK/store/${G}_B.pkl" 4 2>&1 | grep -v "$F"
PYTHONPATH="$T2_SYSTEM_A" python judge_test.py "$G" "$T2_WORK/store/${G}_A.pkl" 2>&1 | grep -v "$F" > "$T2_WORK/out/$G/judge_A.log"
PYTHONPATH="$B" python judge_test.py "$G" "$T2_WORK/store/${G}_B.pkl" 2>&1 | grep -v "$F" > "$T2_WORK/out/$G/judge_B.log"
PYTHONPATH="$B" python judge_test.py "$G" "$T2_WORK/store/${G}_B.pkl" noguard 2>&1 | grep -v "$F" > "$T2_WORK/out/$G/judge_B_noguard.log"
PYTHONPATH="$B" python compare_systems.py "$G" > "$T2_WORK/out/$G/compare.log" 2>&1
echo "done $G"
