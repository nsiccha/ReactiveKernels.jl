#!/usr/bin/env bash
# Static Enzyme reverse of one C++ source: run.sh SOURCE.cpp EIGEN_INCLUDE LLVMEnzyme-21.so
# Writes SOURCE.ll, SOURCE.enzyme.ll and SOURCE.enzyme.log beside SOURCE.cpp,
# then builds and runs the differentiated program if the Enzyme pass succeeds.
set -u
src=$1; eigen=$2; plugin=$3; out=${src%.cpp}
clang++-21 -std=c++17 -O2 -fno-exceptions -isystem "$eigen" -S -emit-llvm "$src" -o "$out.ll" || exit 2
opt-21 -load-pass-plugin="$plugin" -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S "$out.ll" \
  -o "$out.enzyme.ll" 2> "$out.enzyme.log"
status=$?
echo "static Enzyme pass exit=$status"
grep -m3 '^error' "$out.enzyme.log"
[ $status -eq 0 ] || exit 1
opt-21 -passes='default<O2>' -S "$out.enzyme.ll" -o "$out.opt.ll" &&
  clang++-21 -O2 "$out.opt.ll" -o "$out.bin" && "./$out.bin"
