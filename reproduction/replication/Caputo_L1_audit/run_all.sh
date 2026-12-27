#!/usr/bin/env bash
# Run on a COPY. Replaces generated CSVs inside the copy, never the original input tables.
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export NPROC="${NPROC:-2}" DISC_THREADS="${DISC_THREADS:-1}"
mkdir -p data logs
bash build.sh
task_origin() {
  bash legacy/run.sh >legacy/run.log 2>&1
  bash early/replay.sh >logs/early.log 2>&1
}
task_main() {
  python3 experiment.py >logs/paired.log 2>&1
  python3 extended.py >logs/extended.log 2>&1
  python3 matched.py >logs/matched.log 2>&1
  python3 extremes.py >logs/extremes.log 2>&1
  python3 defects.py >logs/defects.log 2>&1
}
task_discrete() {
  for case in check highprecision kernel long validate; do python3 "disc/$case.py" >"logs/disc_$case.log" 2>&1; done
}
task_alt() {
  bash alternative/run.sh >logs/alternative.log 2>&1
}
if [ "${PARALLEL:-0}" = 1 ]; then
  task_origin & t1=$!
  task_main & t2=$!
  task_discrete & t3=$!
  # Do not read the single-node table until the independent replay has finished.
  wait "$t1"
  task_alt & t4=$!
  wait "$t2"; wait "$t3"; wait "$t4"
else
  task_origin
  task_main
  task_discrete
  task_alt
fi
python3 disc/rounding.py
python3 single.py
python3 disc/crosscheck.py
python3 compare_report.py
python3 summarize.py
python3 diagnostics.py
python3 join_matched.py
python3 conditioning.py
python3 stress.py
python3 check_data.py
