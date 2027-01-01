#!/bin/bash
# bash all.sh OBJECT    Everything from captures to pictures. Locks the GPU only while it is used, in short pieces.
set -e; cd "$(dirname "$0")"; O=$1; LOCK=${GPU_LOCK:-$HOME/.cache/nn-diag/gpu.lock}; mkdir -p "$(dirname "$LOCK")"; export OPENBLAS_NUM_THREADS=4
gpu() { flock "$LOCK" timeout 175 node run.mjs "$O" "$@"; }
if [ "$2" != bake ]; then gpu unwrap; gpu test; gpu looks; gpu train 0 22; gpu train 22 43; gpu train 43 64; fi
nice -n 15 python3 bake.py "$O"
gpu render plain gain onelight mean robust relit grain raw_gain raw_robust
nice -n 15 python3 compare.py "$O"
