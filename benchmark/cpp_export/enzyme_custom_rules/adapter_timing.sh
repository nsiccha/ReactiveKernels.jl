#!/usr/bin/env bash
# Usage: adapter_timing.sh <dir holding wss.cpp and plate.cpp> <LLVMEnzyme-21.so>
# wss.cpp and plate.cpp are `cpp_source` exports of `adapter_model` (name=:wss)
# and `adapter_plate_model` (name=:plate) from packages/ReactiveKernelsCpp/test/test_cpp_rule_adapters.jl.
# Builds the timing driver twice, with the rules' registrations and without
# them (static Enzyme then differentiates each rule's primal), and times one
# gradient for n in 16, 128, 1024, 8192.
set -euo pipefail
src=$1; P=$2; here=$(cd "$(dirname "$0")" && pwd)
for v in reg noreg; do
  d=$(mktemp -d)
  cat "$src/wss.cpp" "$src/plate.cpp" "$here/adapter_timing_driver.cpp" > "$d/t.cpp"
  [ $v = noreg ] && sed -i '/^void\* __enzyme_register_gradient_/d' "$d/t.cpp"
  clang++-21 -std=c++17 -O2 -S -emit-llvm "$d/t.cpp" -o "$d/p.ll"
  opt-21 -load-pass-plugin="$P" -passes=preserve-nvvm,enzyme "$d/p.ll" -o "$d/e.bc" 2> "$d/enzyme.log"
  opt-21 '-passes=default<O2>' "$d/e.bc" -o "$d/o.bc"
  clang++-21 -O2 "$d/o.bc" -o "$d/a.out"
  for n in 16 128 1024 8192; do for w in 0 1; do printf "%s " $v; "$d/a.out" $n $w; done; done
done
