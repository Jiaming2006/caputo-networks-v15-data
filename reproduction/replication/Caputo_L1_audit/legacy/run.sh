#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
python3 -c 'import numpy,mpmath,platform;print("Python",platform.python_version(),"numpy",numpy.__version__,"mpmath",mpmath.__version__)'
mkdir -p recomputed
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
cp source/*.py "$d"
for task in half_order_certificate theorem4_checks positive_solution check_bounds adversarial counterexamples phase projection window verify validate
do
    echo "Test $task"
    python3 "$d/$task.py"
done
cp "$d"/*.csv recomputed/
python3 compare.py
python3 minimax.py
python3 cancellation_check.py
python3 replay_positive.py
python3 single8.py
python3 metrics.py
python3 manufactured.py
