#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(
  cd recomputed
  python3 critical.py
  python3 crosscheck.py > validation.txt
  python3 refinement.py
  python3 subcritical.py
  python3 paired.py
)
python3 extra.py
python3 compare.py
