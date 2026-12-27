#!/usr/bin/env bash
# Build root shared libraries first. legacy/single8.csv supplies discrete values only for the single-node comparison.
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
build() {
    g++ -std=c++17 -O3 -fno-math-errno -march=native "$@" quad.cpp -o "$tmp/quad"
}
build
"$tmp/quad" ABCD 20 32 64 128 > network.csv
build -DQUARTIC
"$tmp/quad" ABCD 20 12 24 48 96 > network4.csv
build -DQUARTIC -DLONGNEWTON
"$tmp/quad" ABCD 24 48 96 > network24.csv
build -DWIDESCALE
"$tmp/quad" U 0 32 64 128 > mono.csv
build -DWIDESCALE -DQUARTIC
"$tmp/quad" U 0 12 24 48 96 > mono4.csv
build -DWIDESCALE -DQUARTIC -DSTARTUP
"$tmp/quad" ABC 0 16 32 64 > startup4.csv
export OPENBLAS_NUM_THREADS=1
python3 compare.py
python3 small.py
