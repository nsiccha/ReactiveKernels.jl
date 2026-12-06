#!/usr/bin/env python3
"""Check export.py's wasm32 target.

usage: check_export_wasm32.py [--clang CLANG++ --opt OPT --enzyme PLUGIN
                               --sysroot WASI_SYSROOT --wasm-ld WASM_LD --node NODE]
                              [--refused-enzyme PLUGIN]

The first two parts need no compiler: the size_t check on LLVM IR text written
here, and the option combinations export.py refuses. Given an Enzyme plugin and
a wasi-sdk 34 sysroot, the third part exports a toy gradient whose loop grows
Enzyme's cache with realloc, links it with the sysroot's libc, and compares its
values and gradients in Node with a forward-mode reference. --refused-enzyme
names a plugin that declares realloc with a 64-bit size, such as libEnzyme
d446e665: the export must refuse it, naming the plugin.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from export import pointer_bits, size_type_mismatches  # noqa: E402

WASM32 = 'target datalayout = "e-m:e-p:32:32-p10:8:8-p20:8:8-i64:64-i128:128-n32:64-S128-ni:1:10:20"\n'
IR = r'''
; a comment calling @realloc(ptr %p, i64 %n) is not a use
@note = private constant [21 x i8] c"@malloc(i64 %n) text\00"
define ptr @grow(ptr %p, i64 %n) {
  %t = trunc i64 %n to i32
  %a = call ptr @realloc(ptr %p, i64 %n)
  %b = call noalias ptr @malloc(i32 noundef %t)
  %c = call ptr @calloc(i32 %t, i64 captures(none) %n)
  ret ptr %a
}
define ptr @fine(i32 %n) {
  %a = call ptr @aligned_alloc(i32 16, i32 %n)
  %b = call ptr @my_realloc(ptr %a, i64 0)
  ret ptr %b
}
declare noalias ptr @realloc(ptr allocptr captures(address, provenance), i64 noundef)
declare noalias ptr @malloc(i32)
declare noalias ptr @calloc(i32, i32)
declare ptr @aligned_alloc(i32, i32)
declare ptr @my_realloc(ptr, i64)
'''
assert pointer_bits(WASM32) == 32 and pointer_bits(IR) == 64
assert pointer_bits('target datalayout = "e-p0:32:32"') == 32
found = size_type_mismatches(WASM32 + IR)
assert found == {"@realloc": {"i64": ["@grow", "declaration"]},
                 "@calloc": {"i64": ["@grow"]}}, found
found = size_type_mismatches(IR)  # the default 64-bit pointers
assert found == {"@malloc": {"i32": ["@grow", "declaration"]},
                 "@calloc": {"i32": ["@grow", "declaration"]},
                 "@aligned_alloc": {"i32": ["@fine", "declaration"]}}, found
assert size_type_mismatches(WASM32 + IR.replace("i64", "i32")) == {}
print("IR text: PASS")

with tempfile.TemporaryDirectory() as directory:
    directory = Path(directory)
    source = directory / "unit.cpp"
    source.write_text("int x;\n")
    plugin = directory / "plugin.so"
    plugin.write_text("")
    refused = {
        "--target needs --sysroot": ["--target", "wasm32-wasip1"],
        "--cbe writes C": ["--target", "wasm32-wasip1", "--sysroot", ".", "--cbe", "cbe"],
        "need --link": ["--target", "wasm32-wasip1", "--sysroot", ".", "--export", "f"],
        "names a new file": ["--target", "wasm32-wasip1", "--sysroot", ".", "--link", "a/m.wasm"],
        "not 'kernel.o'": ["--target", "wasm32-wasip1", "--sysroot", ".", "--link", "kernel.o"],
        "--cbe is required": [],
        "need --target": ["--cbe", "cbe", "--link", "m.wasm"],
        "invalid choice": ["--target", "x86_64-linux-gnu", "--sysroot", "."],
    }
    for message, options in refused.items():
        result = subprocess.run(
            [sys.executable, str(HERE / "export.py"), str(source), str(directory / "out"),
             "--enzyme", str(plugin), *options], capture_output=True, text=True)
        assert result.returncode == 2 and message in result.stderr, (options, result)
    assert not (directory / "out").exists()
print("refused options: PASS")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--clang", default="clang++")
parser.add_argument("--opt", default="opt")
parser.add_argument("--enzyme", type=Path)
parser.add_argument("--sysroot", type=Path)
parser.add_argument("--wasm-ld", default="wasm-ld")
parser.add_argument("--node", default="node")
parser.add_argument("--refused-enzyme", type=Path)
args = parser.parse_args()
if args.enzyme is None or args.sysroot is None:
    print("toy module: SKIP (needs --enzyme and --sysroot)")
    sys.exit(0)

SOURCE = r'''
#include <cmath>
extern "C" {
extern int enzyme_out;
double __enzyme_autodiff(void *, ...);
}
// The trip count depends on the values, so Enzyme grows its cache of y.
static double orbit(double x) {
  double y = x, s = 0.0;
  while (s < 10.0) {
    y = std::sin(y) + 1.5;
    s += y;
  }
  return s * y;
}
extern "C" double toy_value(double x) { return orbit(x); }
extern "C" double toy_gradient(double x) {
  return __enzyme_autodiff((void *)orbit, enzyme_out, x);
}
'''
RUN = r'''
import { readFileSync } from "node:fs";
const module = await WebAssembly.compile(readFileSync(process.argv[2]));
const imports = {};
for (const { module: m, name } of WebAssembly.Module.imports(module))
  (imports[m] ??= {})[name] = () => { throw new Error(`import ${m}.${name} called`); };
const { exports } = await WebAssembly.instantiate(module, imports);
const points = process.argv.slice(3).map(Number);
console.log(JSON.stringify(points.map(x => [exports.toy_value(x), exports.toy_gradient(x)])));
'''


def reference(x):
    """orbit and its derivative in forward mode."""
    y, dy, s, ds = x, 1.0, 0.0, 0.0
    while s < 10.0:
        y, dy = math.sin(y) + 1.5, math.cos(y) * dy
        s, ds = s + y, ds + dy
    return s * y, ds * y + s * dy


with tempfile.TemporaryDirectory() as directory:
    directory = Path(directory)
    (directory / "toy.cpp").write_text(SOURCE)
    (directory / "run.mjs").write_text(RUN)
    libc = (args.sysroot / "lib" / "wasm32-wasip1" / "libc.a").resolve(strict=True)
    tools = ["--clang", args.clang, "--opt", args.opt, "--target", "wasm32-wasip1",
             "--sysroot", str(args.sysroot)]
    out = directory / "out"
    subprocess.run([sys.executable, str(HERE / "export.py"), str(directory / "toy.cpp"), str(out),
                    *tools, "--enzyme", str(args.enzyme), "--link", "toy.wasm",
                    "--wasm-ld", args.wasm_ld, "--link-input", str(libc),
                    "--export", "toy_value", "--export", "toy_gradient",
                    "--link-flag=-zstack-size=65536"], check=True)
    optimized = (out / "optimized.ll").read_text()
    assert "@realloc(ptr" in optimized and not size_type_mismatches(optimized)
    assert not (out / "kernel.c").exists()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["target"] == "wasm32-wasip1", manifest
    assert set(manifest["artifacts"]) == {"translation-unit.ii", "primal.ll", "enzyme.ll",
                                          "optimized.ll", "kernel.o", "toy.wasm"}, manifest
    link = manifest["link"]
    assert link["module"] == "toy.wasm" and link["inputs"][0]["path"] == str(libc), link
    assert link["exports"] == ["toy_value", "toy_gradient"], link
    assert link["flags"] == ["-zstack-size=65536"], link
    assert set(manifest["versions"]) == {"clang", "opt", "wasm-ld"}, manifest["versions"]
    assert manifest["commands"][-1][:2] == [args.wasm_ld, "--no-entry"], manifest["commands"]
    points = [0.3, -0.7, 2.0, 5.0]
    result = subprocess.run([args.node, str(directory / "run.mjs"), str(out / "toy.wasm"),
                             *map(str, points)], check=True, capture_output=True, text=True)
    for x, got in zip(points, json.loads(result.stdout)):
        for g, r in zip(got, reference(x)):
            assert abs(g - r) <= 1e-12 * max(1.0, abs(r)), (x, got, reference(x))
    print("toy module: PASS")

    if args.refused_enzyme is None:
        print("refused plugin: SKIP (needs --refused-enzyme)")
        sys.exit(0)
    plugin = args.refused_enzyme.resolve(strict=True)
    result = subprocess.run([sys.executable, str(HERE / "export.py"), str(directory / "toy.cpp"),
                             str(directory / "refused"), *tools, "--enzyme", str(plugin)],
                            capture_output=True, text=True)
    assert result.returncode == 1, result
    assert f"the Enzyme plugin {plugin}" in result.stderr, result.stderr
    assert "@realloc with i64" in result.stderr, result.stderr
    assert not (directory / "refused" / "kernel.o").exists()
    print("refused plugin: PASS")
