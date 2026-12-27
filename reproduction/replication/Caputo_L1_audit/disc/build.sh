#!/bin/sh
set -eu
cd "$(dirname "$0")"
case "$(uname -m)" in
    x86_64|amd64) arch="-march=native -mprefer-vector-width=512" ;;
    *) arch="" ;;
esac
${CXX:-g++} -std=c++17 -O3 $arch -ffp-contract=fast -fno-math-errno -shared -fPIC solve.cpp -o libcaputo.new.so
mv libcaputo.new.so libcaputo.so
