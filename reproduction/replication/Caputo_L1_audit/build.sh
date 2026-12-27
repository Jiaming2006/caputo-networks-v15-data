#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
for d in 6 7; do
  g++ -std=c++17 -fPIC -fno-math-errno -march=native -O3 -shared -DDEG=$d collocation.cpp -o colloc$d.so
done
(cd disc && bash build.sh)
