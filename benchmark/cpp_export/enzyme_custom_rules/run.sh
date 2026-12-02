#!/usr/bin/env bash
# Usage: run.sh <case.cpp> <LLVMEnzyme-21.so>
# Builds one reproducer with clang++-21 and static Enzyme, then runs it.
# Registrations are read only when `preserve-nvvm` runs before `enzyme`.
set -euo pipefail
f=${1%.cpp}; P=$2; d=$(mktemp -d)
clang++-21 -std=c++17 -O2 -fno-exceptions -S -emit-llvm "$f.cpp" -o "$d/p.ll"
opt-21 -load-pass-plugin="$P" -passes='preserve-nvvm,enzyme' "$d/p.ll" -o "$d/e.bc"
opt-21 '-passes=default<O2>' "$d/e.bc" -o "$d/o.bc"
clang++-21 "$d/o.bc" -o "$d/a.out"
"$d/a.out"
