#!/usr/bin/env bash
# Usage: tape_timing.sh <dir holding the export> <LLVMEnzyme-21.so> [l1pe|affl]
# The case (default l1pe) is one export of tape_timing.jl: <dir>/<case>.cpp.
# Builds the timing driver with the rule's registration and without it (static
# Enzyme then differentiates the rule's primal), and prints, for n in 10, 100
# and 1000, the mallocs and frees of one gradient and the median and quartiles
# of 21 rounds of 2000 gradients.
set -euo pipefail
src=$1; P=$2; case=${3:-l1pe}; here=$(cd "$(dirname "$0")" && pwd)
case $case in
  l1pe) call='l1pe(q, n)'; partial='1.0 / (1.0 + std::exp(-x))' ;;
  # lo = -1, hi = 2: d/du = (hi - lo) σ(u) σ(-u).
  affl) call='affl(q, n, -1.0, 2.0)'; partial='3.0 / ((1.0 + std::exp(-x)) * (1.0 + std::exp(x)))' ;;
  *) echo "unknown case $case" >&2; exit 2 ;;
esac
for v in reg noreg; do
  d=$(mktemp -d)
  cat "$src/$case.cpp" "$here/tape_timing_driver.cpp" > "$d/t.cpp"
  [ $v = noreg ] && sed -i '/^void\* __enzyme_register_gradient_/d' "$d/t.cpp"
  clang++-21 -std=c++17 -O2 -c "$here/malloc_counter.cpp" -o "$d/counter.o"
  clang++-21 -std=c++17 -O2 "-DRK_CASE_F=$call" "-DRK_CASE_DQ=$partial" -S -emit-llvm "$d/t.cpp" -o "$d/p.ll"
  opt-21 -load-pass-plugin="$P" -passes=preserve-nvvm,enzyme "$d/p.ll" -o "$d/e.bc" 2> "$d/enzyme.log"
  opt-21 '-passes=default<O2>' "$d/e.bc" -o "$d/o.bc"
  clang++-21 -O2 "$d/o.bc" "$d/counter.o" -o "$d/a.out"
  for n in 10 100 1000; do printf "%s " $v; "$d/a.out" $n; done
done
