#!/usr/bin/env bash
# Usage: run.sh <case.cpp> <LLVMEnzyme-21.so> [extra clang++ flags...]
# Builds one reproducer with clang++-21 and static Enzyme, then runs it.
# `pocketfft_reverse.cpp` includes the pocketfft header RK vendors.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
f=${1%.cpp}; P=$2; shift 2; d=$(mktemp -d)
clang++-21 -std=c++17 -O2 -fno-exceptions "$@" -I"$here/../../packages/ReactiveKernelsCpp/src/pocketfft" -S -emit-llvm "$f.cpp" -o "$d/p.ll"
opt-21 -load-pass-plugin="$P" -passes='preserve-nvvm,enzyme' "$d/p.ll" -o "$d/e.bc"
opt-21 '-passes=default<O2>' "$d/e.bc" -o "$d/o.bc"
clang++-21 "$d/o.bc" -o "$d/a.out"
"$d/a.out"
rm -rf "$d"
