#!/usr/bin/env python3
"""Check export.py's refusal of LLVM long double types.

usage: check_export_long_double.py [CLANG++]

The first part reads LLVM IR text written here. With a C++ compiler on an
x86_64 host, the second part compiles one function with `long double` and one
with `double` and requires the refusal to name exactly the first.
"""
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export import long_double_uses  # noqa: E402

IR = r'''
; a comment naming x86_fp80 is not a use
@note = private constant [9 x i8] c"x86_fp80\00"
@wide = global fp128 0xL00000000000000003FFF000000000000
define double @plain(double %fp128) {
  %x86_fp80 = fadd double %fp128, 1.0
  ret double %x86_fp80
}
define i1 @extended(double %x) {
  %e = fpext double %x to x86_fp80
  %a = call x86_fp80 @llvm.fabs.f80(x86_fp80 %e)
  %c = fcmp ueq x86_fp80 %a, 0xK7FFF8000000000000000
  ret i1 %c
}
declare x86_fp80 @llvm.fabs.f80(x86_fp80)
define void @"quoted name"(ppc_fp128 %v) {
  ret void
}
'''
expected = {"fp128": ["@wide"], "x86_fp80": ["@extended", "@llvm.fabs.f80"],
             "ppc_fp128": ['@"quoted name"']}
found = long_double_uses(IR)
assert found == expected, found
assert long_double_uses(IR.replace("x86_fp80", "double").replace("fp128", "double")) == {}
print("IR text: PASS")

clang = sys.argv[1] if len(sys.argv) > 1 else None
if clang is None or platform.machine() not in ("x86_64", "AMD64"):
    print("compiled IR: SKIP (needs a C++ compiler argument on an x86_64 host)")
    sys.exit(0)
SOURCE = r'''
#include <cmath>
extern "C" bool extended(double x) {
  const long double v = x;
  return std::trunc(v) == v;
}
extern "C" bool plain(double x) { return std::trunc(x) == x; }
'''
with tempfile.TemporaryDirectory() as directory:
    source = Path(directory) / "long_double.cpp"
    source.write_text(SOURCE)
    ir = Path(directory) / "long_double.ll"
    subprocess.run([clang, "-std=c++17", "-O2", "-S", "-emit-llvm", str(source), "-o", str(ir)],
                   check=True)
    found = long_double_uses(ir.read_text())
owners = {owner for owners in found.values() for owner in owners}
assert "x86_fp80" in found and "@extended" in owners and "@plain" not in owners, found
print("compiled IR: PASS", found)
