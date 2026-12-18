#!/usr/bin/env python3
"""Check export.py's wasm32 target.

usage: check_export_wasm32.py [--clang CLANG++ --opt OPT --enzyme PLUGIN
                               --sysroot WASI_SYSROOT --wasm-ld WASM_LD
                               --objdump LLVM_OBJDUMP --node NODE]
                              [--eigen EIGEN_INCLUDE] [--refused-enzyme PLUGIN]

The first three parts need no compiler: the size_t check on LLVM IR text written
here, the reader of a module's imports on binaries written here, and the
option combinations export.py refuses. Given an Enzyme plugin and
a wasi-sdk 34 sysroot, the fourth part exports two toy gradients, links them
with the sysroot's libc, and compares their values and gradients in Node with
references: one whose loop grows Enzyme's cache with realloc, and a 61 x 61
column-major matrix-vector product. It exports them twice: with SIMD, the
default, the module must contain fixed-width SIMD instructions; with --no-simd
it must contain none. Given --eigen, it exports Eigen's matrix-vector products
and links them with libc++abi and libc: the module must import nothing and
compute the products. Two controls must import WASI's fd_write: an export
that keeps Eigen's assertions, and the default's kernel.o linked with
libc++abi's operator new in place of the driver's. Each export's manifest
must list what Node reads as its module's imports. --refused-enzyme names a
plugin that declares realloc with a 64-bit size, such as libEnzyme d446e665:
the export must refuse it, naming the plugin.
"""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from export import pointer_bits, size_type_mismatches, wasm_imports  # noqa: E402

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


def section(kind, payload):
    """A WebAssembly section: its id, its size as unsigned LEB128, its payload."""
    size, encoded = len(payload), b""
    while True:
        byte, size = size & 0x7F, size >> 7
        encoded += bytes([byte | (0x80 if size else 0)])
        if not size:
            return bytes([kind]) + encoded + payload


def imported(module, name, descriptor):
    return bytes([len(module)]) + module + bytes([len(name)]) + name + descriptor


HEADER = b"\0asm\1\0\0\0"
# Before the imports, a custom section and a type section, whose 200-byte
# size takes two LEB128 bytes; then a function, a memory with a maximum, a
# mutable i32 global and a funcref table.
MODULE = HEADER + section(0, b"\4note" + bytes(195)) + section(1, bytes(200)) + section(2, bytes([4]) + (
    imported(b"wasi_snapshot_preview1", b"fd_write", b"\0\x81\1") +
    imported(b"env", b"memory", b"\2\1\1\2") +
    imported(b"env", b"__stack_pointer", b"\3\x7f\1") +
    imported(b"env", b"table", b"\1\x70\0\3"))) + section(3, b"\0")
assert wasm_imports(MODULE) == ["wasi_snapshot_preview1.fd_write", "env.memory",
                                "env.__stack_pointer", "env.table"], wasm_imports(MODULE)
assert wasm_imports(HEADER + section(1, b"\0") + section(3, b"\0")) == []
for bad, message in ((b"\0asm\2\0\0\0", "not a version 1"),
                     (HEADER + section(2, b"\1" + imported(b"m", b"g", b"\3\x63\0\1")), "m.g has a type"),
                     (HEADER + section(2, b"\1" + imported(b"m", b"x", b"\x09")), "unknown kind 9")):
    try:
        wasm_imports(bad)
    except ValueError as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"read {bad!r}")
print("module imports: PASS")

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
        "--no-simd and the link options need --target": ["--cbe", "cbe", "--no-simd"],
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
parser.add_argument("--objdump", default="llvm-objdump")
parser.add_argument("--node", default="node")
parser.add_argument("--refused-enzyme", type=Path)
parser.add_argument("--eigen", type=Path, help="Eigen's include directory (eigen3)")
args = parser.parse_args()
if args.enzyme is None or args.sysroot is None:
    print("toy module: SKIP (needs --enzyme and --sysroot)")
    sys.exit(0)

SOURCE = r'''
#include <cmath>
extern "C" {
extern int enzyme_out, enzyme_dup, enzyme_const;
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
// A column-major matrix-vector product, the shape of rk_cpp::matrix_vector,
// then an elementwise term: default<O2> vectorises both, the derivative too.
enum { N = 61 };
static double A[N * N], X[N], DX[N];
static double field(const double *x, const double *a) {
  double y[N];
  for (int i = 0; i < N; i++) y[i] = 0.0;
  for (int j = 0; j < N; j++)
    for (int i = 0; i < N; i++) y[i] += a[i + N * j] * x[j];
  double s = 0.0;
  for (int i = 0; i < N; i++) s += std::log1p(std::exp(y[i])) - 0.5 * y[i] * y[i];
  return s;
}
extern "C" double *field_a() { return A; }
extern "C" double *field_x() { return X; }
extern "C" double field_value() { return field(X, A); }
extern "C" double *field_gradient() {
  for (int j = 0; j < N; j++) DX[j] = 0.0;
  __enzyme_autodiff((void *)field, enzyme_dup, X, DX, enzyme_const, A);
  return DX;
}
'''
N = 61
EXPORTS = ["toy_value", "toy_gradient", "field_a", "field_x", "field_value", "field_gradient"]
RUN = r'''
import { readFileSync } from "node:fs";
const module = await WebAssembly.compile(readFileSync(process.argv[2]));
const imports = {};
for (const { module: m, name } of WebAssembly.Module.imports(module))
  (imports[m] ??= {})[name] = () => { throw new Error(`import ${m}.${name} called`); };
const { exports: e } = await WebAssembly.instantiate(module, imports);
const { points, fields } = JSON.parse(readFileSync(process.argv[3], "utf8"));
const view = (address, length) => new Float64Array(e.memory.buffer, address, length);
console.log(JSON.stringify({
  toy: points.map(x => [e.toy_value(x), e.toy_gradient(x)]),
  field: fields.map(({ a, x }) => {
    view(e.field_a(), a.length).set(a);
    view(e.field_x(), x.length).set(x);
    const value = e.field_value();
    return [value, Array.from(view(e.field_gradient(), x.length))];
  }),
}));
'''


# Eigen's matrix-vector products over maps of column-major storage, the shape
# of rk_cpp::linalg_matvec. TOY_EIGEN_ASSERTIONS keeps Eigen's assertions.
EIGEN_SOURCE = r'''
#ifdef TOY_EIGEN_ASSERTIONS
#undef EIGEN_NO_DEBUG
#endif
#include <Eigen/Core>
enum { M = 7, K = 5 };
static double A[M * K], X[K], W[M], Y[M], Z[K];
extern "C" double *product_a() { return A; }
extern "C" double *product_x() { return X; }
extern "C" double *product_w() { return W; }
extern "C" double *product() {
  Eigen::Map<Eigen::VectorXd> y(Y, M);
  y.noalias() = Eigen::Map<const Eigen::MatrixXd>(A, M, K) * Eigen::Map<const Eigen::VectorXd>(X, K);
  return Y;
}
extern "C" double *product_transposed() {
  Eigen::Map<Eigen::VectorXd> z(Z, K);
  z.noalias() = Eigen::Map<const Eigen::MatrixXd>(A, M, K).transpose() *
                Eigen::Map<const Eigen::VectorXd>(W, M);
  return Z;
}
'''
M, K = 7, 5
EIGEN_EXPORTS = ["product_a", "product_x", "product_w", "product", "product_transposed"]
RUN_EIGEN = r'''
import { readFileSync } from "node:fs";
const module = await WebAssembly.compile(readFileSync(process.argv[2]));
const listed = WebAssembly.Module.imports(module);
const imports = {};
for (const { module: m, name } of listed)
  (imports[m] ??= {})[name] = () => { throw new Error(`import ${m}.${name} called`); };
const { exports: e } = await WebAssembly.instantiate(module, imports);
const { a, x, w } = JSON.parse(readFileSync(process.argv[3], "utf8"));
const view = (address, length) => new Float64Array(e.memory.buffer, address, length);
view(e.product_a(), a.length).set(a);
view(e.product_x(), x.length).set(x);
view(e.product_w(), w.length).set(w);
console.log(JSON.stringify({
  imports: listed.map(({ module: m, name }) => `${m}.${name}`),
  y: Array.from(view(e.product(), w.length)),
  z: Array.from(view(e.product_transposed(), x.length)),
}));
'''


def reference(x):
    """orbit and its derivative in forward mode."""
    y, dy, s, ds = x, 1.0, 0.0, 0.0
    while s < 10.0:
        y, dy = math.sin(y) + 1.5, math.cos(y) * dy
        s, ds = s + y, ds + dy
    return s * y, ds * y + s * dy


def field_reference(a, x):
    """field and its gradient in x: A^T (sigmoid(y) - y) for y = A x."""
    y = [0.0] * N
    for j in range(N):
        for i in range(N):
            y[i] += a[i + N * j] * x[j]
    value = sum(math.log1p(math.exp(v)) - 0.5 * v * v for v in y)
    dy = [1.0 / (1.0 + math.exp(-v)) - v for v in y]
    return value, [sum(a[i + N * j] * dy[i] for i in range(N)) for j in range(N)]


def close(got, want):
    return abs(got - want) <= 1e-12 * max(1.0, abs(want))


# A wasm SIMD instruction: v128.* or a lane shape such as f64x2.*.
SIMD_INSTRUCTION = re.compile(r"\b(?:v128|[if](?:8x16|16x8|32x4|64x2))\.")


def simd_instructions(path):
    """Count the SIMD instructions and the f64x2 ones in a wasm module's code."""
    code = subprocess.run([args.objdump, "-d", str(path)], check=True,
                          capture_output=True, text=True).stdout
    return len(SIMD_INSTRUCTION.findall(code)), code.count("f64x2.")


def function_ir(ir, name):
    """The body of the function @name in LLVM IR text."""
    start = re.search(r"^define\b[^@\n]*@" + name + r"\(", ir, re.MULTILINE)
    return ir[start.start():ir.index("\n}\n", start.start())]


with tempfile.TemporaryDirectory() as directory:
    directory = Path(directory)
    (directory / "toy.cpp").write_text(SOURCE)
    (directory / "run.mjs").write_text(RUN)
    points = [0.3, -0.7, 2.0, 5.0]
    fields = [{"a": [0.3 * math.sin(seed * (k + 1)) for k in range(N * N)],
               "x": [math.cos(seed + j) for j in range(N)]} for seed in (0.37, 2.9)]
    (directory / "inputs.json").write_text(json.dumps({"points": points, "fields": fields}))
    libc = (args.sysroot / "lib" / "wasm32-wasip1" / "libc.a").resolve(strict=True)
    tools = ["--clang", args.clang, "--opt", args.opt, "--target", "wasm32-wasip1",
             "--sysroot", str(args.sysroot)]
    for simd in (True, False):
        out = directory / ("simd" if simd else "no-simd")
        subprocess.run([sys.executable, str(HERE / "export.py"), str(directory / "toy.cpp"),
                        str(out), *tools, *([] if simd else ["--no-simd"]),
                        "--enzyme", str(args.enzyme), "--link", "toy.wasm",
                        "--wasm-ld", args.wasm_ld, "--link-input", str(libc),
                        *[f"--export={name}" for name in EXPORTS],
                        "--link-flag=-zstack-size=65536"], check=True)
        optimized = (out / "optimized.ll").read_text()
        assert "@realloc(ptr" in optimized and not size_type_mismatches(optimized)
        assert not (out / "kernel.c").exists()
        manifest = json.loads((out / "manifest.json").read_text())
        assert manifest["target"] == "wasm32-wasip1", manifest
        assert manifest["simd128"] is simd, manifest
        assert set(manifest["artifacts"]) == {"translation-unit.ii", "primal.ll", "enzyme.ll",
                                              "optimized.ll", "kernel.o", "operator-new.cpp",
                                              "operator-new.o", "toy.wasm"}, manifest
        link = manifest["link"]
        assert link["module"] == "toy.wasm" and link["inputs"][0]["path"] == str(libc), link
        assert link["exports"] == EXPORTS, link
        assert link["flags"] == ["-zstack-size=65536"], link
        assert set(manifest["versions"]) == {"clang", "opt", "wasm-ld"}, manifest["versions"]
        commands = manifest["commands"]
        assert commands[-1][:2] == [args.wasm_ld, "--no-entry"], commands
        # The driver's operator new follows kernel.o, before the caller's inputs.
        assert commands[-1][-3:] == ["kernel.o", "operator-new.o", str(libc)], commands[-1]
        # Preprocessing, LLVM IR, code generation and the operator new all
        # name the setting.
        flag = "-msimd128" if simd else "-mno-simd128"
        clang = [command for command in commands if command[0] == args.clang]
        assert len(clang) == 4 and all(flag in command for command in clang), commands
        assert not any(other in command for command in commands
                       for other in {"-msimd128", "-mno-simd128"} - {flag}), commands
        # The Enzyme pass receives scalar IR; only default<O2> vectorises.
        for stage in ("primal.ll", "enzyme.ll"):
            assert "<2 x double>" not in (out / stage).read_text(), stage
        vectors = function_ir(optimized, "field_gradient").count("<2 x double>")
        any_simd, f64x2 = simd_instructions(out / "toy.wasm")
        if simd:
            assert vectors > 0 and f64x2 > 0, (vectors, any_simd, f64x2)
        else:
            assert any_simd == 0, any_simd
        result = subprocess.run([args.node, str(directory / "run.mjs"), str(out / "toy.wasm"),
                                 str(directory / "inputs.json")],
                                check=True, capture_output=True, text=True)
        got = json.loads(result.stdout)
        for x, values in zip(points, got["toy"]):
            for g, r in zip(values, reference(x)):
                assert close(g, r), (simd, x, values, reference(x))
        for field, (value, gradient) in zip(fields, got["field"]):
            want, want_gradient = field_reference(field["a"], field["x"])
            assert close(value, want), (simd, value, want)
            assert len(gradient) == N and all(map(close, gradient, want_gradient)), simd
        print(f"toy module, {'SIMD' if simd else '--no-simd'}: PASS ({any_simd} SIMD "
              f"instructions, {f64x2} f64x2; {vectors} <2 x double> lines in field_gradient)")

    if args.eigen is None:
        print("Eigen module: SKIP (needs --eigen)")
    else:
        # The default target keeps Eigen's assertions out and links the
        # driver's operator new, so a module of Eigen's matrix-vector products,
        # libc++abi and libc imports nothing. Each control takes one back:
        # Eigen's assertions, whose handler prints with libc's stdio, or
        # libc++abi's operator new, which prints before it aborts.
        (directory / "eigen.cpp").write_text(EIGEN_SOURCE)
        (directory / "run_eigen.mjs").write_text(RUN_EIGEN)
        a = [math.sin(0.37 * (k + 1)) for k in range(M * K)]
        x, w = [math.cos(j + 0.5) for j in range(K)], [math.cos(0.3 * i) for i in range(M)]
        (directory / "eigen.json").write_text(json.dumps({"a": a, "x": x, "w": w}))
        want_y = [sum(a[i + M * j] * x[j] for j in range(K)) for i in range(M)]
        want_z = [sum(a[i + M * j] * w[i] for i in range(M)) for j in range(K)]
        abi = (args.sysroot / "lib" / "wasm32-wasip1" / "noeh" / "libc++abi.a").resolve(strict=True)
        for control in (False, True):
            out = directory / ("eigen-assertions" if control else "eigen")
            subprocess.run([sys.executable, str(HERE / "export.py"), str(directory / "eigen.cpp"),
                            str(out), *tools, "--enzyme", str(args.enzyme),
                            "--isystem", str(args.eigen),
                            *(["--define", "TOY_EIGEN_ASSERTIONS"] if control else []),
                            "--link", "eigen.wasm", "--wasm-ld", args.wasm_ld,
                            "--link-input", str(abi), "--link-input", str(libc),
                            *[f"--export={name}" for name in EIGEN_EXPORTS]], check=True)
            manifest = json.loads((out / "manifest.json").read_text())
            assert "-DEIGEN_NO_DEBUG" in manifest["commands"][0], manifest["commands"][0]
            result = subprocess.run([args.node, str(directory / "run_eigen.mjs"),
                                     str(out / "eigen.wasm"), str(directory / "eigen.json")],
                                    check=True, capture_output=True, text=True)
            got = json.loads(result.stdout)
            imports = manifest["link"]["imports"]
            assert imports == got["imports"], (imports, got["imports"])
            if control:
                assert "wasi_snapshot_preview1.fd_write" in imports, imports
            else:
                assert imports == [], imports
            assert len(got["y"]) == M and all(map(close, got["y"], want_y)), got["y"]
            assert len(got["z"]) == K and all(map(close, got["z"], want_z)), got["z"]
            print(f"Eigen module{', assertions kept (control)' if control else ''}: PASS "
                  f"(imports {imports or 'nothing'})")
        # The default's kernel.o refers to operator new; linked without the
        # driver's, libc++abi's provides it, and the module imports stdio.
        out = directory / "eigen"
        subprocess.run([args.wasm_ld, "--no-entry", "-o", str(directory / "eigen-abi.wasm"),
                        *[f"--export={name}" for name in EIGEN_EXPORTS], str(out / "kernel.o"),
                        str(abi), str(libc)], check=True)
        imports = wasm_imports((directory / "eigen-abi.wasm").read_bytes())
        assert "wasi_snapshot_preview1.fd_write" in imports, imports
        print(f"Eigen module, libc++abi's operator new (control): PASS (imports {imports})")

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
