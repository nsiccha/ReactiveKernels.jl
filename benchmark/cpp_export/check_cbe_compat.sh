#!/usr/bin/env bash
set -euo pipefail
if (( $# < 2 )); then
  echo 'usage: check_cbe_compat.sh LLVM_CBE NEW_OUTPUT_DIRECTORY [C_COMPILER ...]' >&2
  exit 64
fi
cbe=$(realpath -- "$1")
output=$(realpath -m -- "$2")
shift 2
compilers=("$@")
if (( ${#compilers[@]} == 0 )); then compilers=(gcc clang-21 clang-22); fi
source_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
[[ -x "$cbe" ]] || { echo "missing exporter: $cbe" >&2; exit 66; }
[[ ! -e "$output" ]] || { echo "refusing existing output: $output" >&2; exit 64; }
for cc in "${compilers[@]}"; do command -v "$cc" >/dev/null; done
# A Clang whose LLVM compiles cbe_freeze.ll itself: the reference for freeze.
reference_clang=${LLVM_REFERENCE_CLANG:-clang-22}
command -v "$reference_clang" >/dev/null || { echo "missing reference compiler: $reference_clang (set LLVM_REFERENCE_CLANG)" >&2; exit 66; }
mkdir -p "$output"
"$cbe" "$source_root/cbe_compat.ll" -o "$output/compat.c"
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    name="$(basename -- "$cc")-$standard"
    "$cc" "-std=$standard" -O2 -Werror=attributes "$output/compat.c" \
      "$source_root/cbe_compat_driver.c" -o "$output/$name" > "$output/$name-build.log" 2>&1
    "$output/$name" > "$output/$name-run.log" 2>&1
    printf '%s: PASS\n' "$name"
  done
done
# freeze. The generated C must print what LLVM's own code for the same module
# prints: a defined operand unchanged, one value for every use of an undef one.
"$cbe" "$source_root/cbe_freeze.ll" -o "$output/freeze.c"
"$cbe" -cbe-declare-locals-late "$source_root/cbe_freeze.ll" -o "$output/freeze-late.c"
"$reference_clang" -O2 -c "$source_root/cbe_freeze.ll" -o "$output/freeze-reference.o" \
  > "$output/freeze-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 -DCBE_FREEZE_REFERENCE "$source_root/cbe_freeze_driver.c" \
  "$output/freeze-reference.o" -o "$output/freeze-reference" >> "$output/freeze-reference-build.log" 2>&1
"$output/freeze-reference" > "$output/freeze-reference.out"
plain_copy_rejected=0
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    for variant in freeze freeze-late; do
      name="$(basename -- "$cc")-$standard-$variant"
      "$cc" "-std=$standard" -O2 -Werror=attributes "$output/$variant.c" \
        "$source_root/cbe_freeze_driver.c" -o "$output/$name" > "$output/$name-build.log" 2>&1
      "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
      cmp "$output/freeze-reference.out" "$output/$name.out" || {
        echo "$name: output differs from the LLVM reference" >&2; exit 1; }
      printf '%s: PASS, output equals the LLVM reference\n' "$name"
    done
    # Control: the same generated C with its volatile barrier compiled away is a
    # plain copy. A compiler that tracks the undef value must then get the
    # stable_* results wrong, or the checks above could not fail at all.
    name="$(basename -- "$cc")-$standard-freeze-plain-copy"
    "$cc" "-std=$standard" -O2 -Dvolatile= "$output/freeze.c" \
      "$source_root/cbe_freeze_driver.c" -o "$output/$name" > "$output/$name-build.log" 2>&1
    if "$output/$name" > "$output/$name.out" 2> "$output/$name.err"; then
      printf '%s: control passes, this compiler did not use the undef value\n' "$name"
    else
      plain_copy_rejected=$((plain_copy_rejected + 1))
      printf '%s: control fails as it must without the barrier\n' "$name"
    fi
  done
done
(( plain_copy_rejected > 0 )) || {
  echo 'no tested compiler gets the plain-copy control wrong, so the stable_* checks prove nothing here; include a Clang' >&2
  exit 1; }
# Bit counts. llvm.ctpop, llvm.ctlz and llvm.cttz must print what LLVM's own
# code for the module prints, in the form that uses compiler builtins and in
# the ISO C form, and neither form may count with a loop.
"$cbe" "$source_root/cbe_bit_counts.ll" -o "$output/bit-counts.c"
"$reference_clang" -O2 -c "$source_root/cbe_bit_counts.ll" -o "$output/bit-counts-reference.o" \
  > "$output/bit-counts-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$source_root/cbe_bit_counts_driver.c" \
  "$output/bit-counts-reference.o" -o "$output/bit-counts-reference" \
  >> "$output/bit-counts-reference-build.log" 2>&1
"$output/bit-counts-reference" > "$output/bit-counts-reference.out"
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    for form in builtin iso-c; do
      name="$(basename -- "$cc")-$standard-bit-counts-$form"
      # -U leaves the builtins on; -D selects the ISO C form for every count.
      if [[ $form == builtin ]]; then choice=-U; else choice=-D; fi
      "$cc" "-std=$standard" -O2 -Werror=attributes "${choice}LLVM_CBE_NO_BUILTIN_BIT_COUNTS" \
        "$output/bit-counts.c" "$source_root/cbe_bit_counts_driver.c" \
        -o "$output/$name" > "$output/$name-build.log" 2>&1
      "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
      cmp "$output/bit-counts-reference.out" "$output/$name.out" || {
        echo "$name: output differs from the LLVM reference" >&2; exit 1; }
      printf '%s: PASS, output equals the LLVM reference\n' "$name"
    done
  done
  # Clang's optimized LLVM IR for the generated C shows what the C compiled to.
  if "$cc" --version | grep -qi clang; then
    "$cc" -std=c17 -O2 -S -emit-llvm "$output/bit-counts.c" \
      -o "$output/$(basename -- "$cc")-bit-counts-optimized.ll" \
      > "$output/$(basename -- "$cc")-bit-counts-optimized.log" 2>&1
  fi
done
python3 - "$output" <<'PYCODE'
from pathlib import Path
import re
import sys
output = Path(sys.argv[1])
operations, widths = ("ctpop", "ctlz", "cttz"), (8, 16, 32, 64)
# The exporter's helpers: twelve scalar ones, and for each of the six vector
# intrinsics the per-element helper and its wrapper.
helpers = dict(re.findall(
    r"^static __forceinline [^\n(]*\b(llvm_OC_(?:ctpop|ctlz|cttz)_OC_\w+)\((.*?)^\}",
    (output / "bit-counts.c").read_text(), re.M | re.S))
expected = {f"llvm_OC_{op}_OC_i{w}" for op in operations for w in widths}
expected |= {f"llvm_OC_{op}_OC_{v}{s}" for op in operations
             for v in ("v4i32", "v2i64") for s in ("", "_devec")}
assert set(helpers) == expected, sorted(set(helpers) ^ expected)
for name, body in helpers.items():
    assert not re.search(r"\b(for|while|goto)\b", body), f"{name} counts with a loop:\n{body}"
print("bit counts: none of the %d generated helpers has a loop" % len(helpers))
optimized = sorted(output.glob("*-bit-counts-optimized.ll"))
assert optimized, "no Clang among the compilers, so no optimized LLVM IR to inspect; include one"
for path in optimized:
    functions = dict(re.findall(r"^define [^@]*@(\w+)\((.*?)^\}", path.read_text(), re.M | re.S))
    for op in operations:
        for w in widths:
            for name in [f"{op}_i{w}"] + ([f"{op}_nonzero_i{w}"] if op != "ctpop" else []):
                body = functions[name]
                calls = re.findall(r"@llvm\.[\w.]+", body)
                assert calls == [f"@llvm.{op}.i{w}"], (path.name, name, calls, body)
                assert not re.search(r"\b(br|phi|switch)\b", body), (path.name, name, body)
    print("bit counts: %s compiles each of the 20 scalar functions to one call of its LLVM intrinsic"
          % path.name.removesuffix("-bit-counts-optimized.ll"))
PYCODE
# Vectors of i1. llvm.experimental.cttz.elts, the bitcasts between such a
# vector and an integer or bytes, and the vector sext and trunc of i1 must
# print what LLVM's own code for the module prints. The driver also checks
# every result against the language reference and exits 1 on a difference.
"$cbe" "$source_root/cbe_bool_vectors.ll" -o "$output/bool-vectors.c"
"$reference_clang" -O2 -c "$source_root/cbe_bool_vectors.ll" -o "$output/bool-vectors-reference.o" \
  > "$output/bool-vectors-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$source_root/cbe_bool_vectors_driver.c" \
  "$output/bool-vectors-reference.o" -o "$output/bool-vectors-reference" \
  >> "$output/bool-vectors-reference-build.log" 2>&1
"$output/bool-vectors-reference" > "$output/bool-vectors-reference.out"
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    name="$(basename -- "$cc")-$standard-bool-vectors"
    "$cc" "-std=$standard" -O2 -Werror=attributes "$output/bool-vectors.c" \
      "$source_root/cbe_bool_vectors_driver.c" -o "$output/$name" > "$output/$name-build.log" 2>&1
    "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
    cmp "$output/bool-vectors-reference.out" "$output/$name.out" || {
      echo "$name: output differs from the LLVM reference" >&2; exit 1; }
    printf '%s: PASS, output equals the LLVM reference\n' "$name"
  done
done
# Scalable vectors of i1 must be diagnosed, not exported.
python3 - "$cbe" "$source_root" "$output" <<'PYCODE'
from pathlib import Path
import subprocess
import sys
cbe, source_root, output = sys.argv[1:]
for module, details in (
    ("cbe_unsupported_cttz_elts.ll",
     (b"llvm.experimental.cttz.elts of a scalable vector is not supported",
      b"in function unsupported_cttz_elts")),
    ("cbe_unsupported_bool_bitcast.ll",
     (b"a bitcast of a scalable vector is not supported",
      b"in function unsupported_bool_bitcast"))):
    stem = Path(module).stem
    result = subprocess.run([cbe, str(Path(source_root) / module), "-o", str(Path(output) / (stem + ".c"))],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (Path(output) / (stem + ".log")).write_bytes(result.stdout)
    assert result.returncode > 0, (module, result.returncode, result.stdout.decode())
    for detail in details:
        assert detail in result.stdout, (module, result.stdout.decode())
    print("%s: diagnosed export failure (exit %d)" % (stem, result.returncode))
PYCODE
# insertvalue chains. The generated C must print what LLVM's own code for the
# module prints, with locals declared early and late, and a chain that fills a
# structure must not keep a copy of the structure per insertvalue: GCC gives
# each such copy its own stack slot.
"$cbe" "$source_root/cbe_aggregate_chains.ll" -o "$output/aggregate-chains.c"
"$cbe" -cbe-declare-locals-late "$source_root/cbe_aggregate_chains.ll" \
  -o "$output/aggregate-chains-late.c"
"$reference_clang" -O2 -c "$source_root/cbe_aggregate_chains.ll" \
  -o "$output/aggregate-chains-reference.o" > "$output/aggregate-chains-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$source_root/cbe_aggregate_chains_driver.c" \
  "$output/aggregate-chains-reference.o" -o "$output/aggregate-chains-reference" \
  >> "$output/aggregate-chains-reference-build.log" 2>&1
"$output/aggregate-chains-reference" > "$output/aggregate-chains-reference.out"
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    for variant in aggregate-chains aggregate-chains-late; do
      name="$(basename -- "$cc")-$standard-$variant"
      "$cc" "-std=$standard" -O2 -Werror=attributes -fstack-usage -c "$output/$variant.c" \
        -o "$output/$name.o" > "$output/$name-build.log" 2>&1
      "$cc" "-std=$standard" -O2 "$output/$name.o" "$source_root/cbe_aggregate_chains_driver.c" \
        -o "$output/$name" >> "$output/$name-build.log" 2>&1
      "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
      cmp "$output/aggregate-chains-reference.out" "$output/$name.out" || {
        echo "$name: output differs from the LLVM reference" >&2; exit 1; }
      printf '%s: PASS, output equals the LLVM reference\n' "$name"
    done
  done
done
python3 - "$output" "$(( ${#compilers[@]} * 4 ))" <<'PYCODE'
from pathlib import Path
import sys
output, builds = Path(sys.argv[1]), int(sys.argv[2])
size = 64 * 8 + 8 + 16  # %wide in cbe_aggregate_chains.ll
frames = {}
for usage in sorted(output.glob("*-aggregate-chains*.su")):
    for line in usage.read_text().splitlines():
        location, frame, _ = line.split("\t")
        if location.endswith(":wide_chain"):
            frames[usage.stem] = int(frame)
assert len(frames) == builds, (builds, frames)
for name, frame in sorted(frames.items()):
    assert frame < 2 * size, f"{name}: wide_chain needs a {frame}-byte frame for its {size}-byte structure"
    print(f"{name}: wide_chain frame {frame} bytes, less than two copies of its {size}-byte structure")
PYCODE
# A freeze the exporter cannot lower must be diagnosed, in release builds too,
# without an unexplained trap.
python3 - "$cbe" "$source_root/cbe_unsupported_freeze.ll" "$output" <<'PYCODE'
from pathlib import Path
import subprocess
import sys
cbe, source, output = sys.argv[1:]
result = subprocess.run([cbe, source, "-o", str(Path(output) / "unsupported.c")],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
log = Path(output) / "unsupported-freeze.log"
log.write_bytes(result.stdout)
assert result.returncode > 0, (result.returncode, result.stdout.decode())
for detail in (b"freeze of a scalable vector is not supported",
               b"freeze <vscale x 2 x i32>", b"in function unsupported_freeze"):
    assert detail in result.stdout, result.stdout.decode()
print("unsupported freeze: diagnosed export failure (exit %d)" % result.returncode)
PYCODE
# llvm.is.fpclass. The generated C must print what LLVM's own code for the
# module prints, and the driver checks every result, LLVM's included, against
# the class the language reference defines. The class is read from the
# encoding, so the generated C must give the same results when compiled with
# -ffast-math, which lets a compiler assume there is no NaN or infinity.
"$cbe" "$source_root/cbe_fpclass.ll" -o "$output/fpclass.c"
"$reference_clang" -O2 -c "$source_root/cbe_fpclass.ll" -o "$output/fpclass-reference.o" \
  > "$output/fpclass-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$source_root/cbe_fpclass_driver.c" \
  "$output/fpclass-reference.o" -o "$output/fpclass-reference" -lm \
  >> "$output/fpclass-reference-build.log" 2>&1
"$output/fpclass-reference" > "$output/fpclass-reference.out"
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    name="$(basename -- "$cc")-$standard-fpclass"
    "$cc" "-std=$standard" -O2 -Werror=attributes "$output/fpclass.c" \
      "$source_root/cbe_fpclass_driver.c" -o "$output/$name" -lm > "$output/$name-build.log" 2>&1
    "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
    cmp "$output/fpclass-reference.out" "$output/$name.out" || {
      echo "$name: output differs from the LLVM reference" >&2; exit 1; }
    printf '%s: PASS, output equals the LLVM reference\n' "$name"
  done
  # Only the generated C is built with -ffast-math: the driver's own check
  # needs NaN and subnormal values.
  name="$(basename -- "$cc")-c17-fpclass-fast-math"
  "$cc" -std=c17 -O2 -ffast-math -Werror=attributes -c "$output/fpclass.c" \
    -o "$output/$name.o" > "$output/$name-build.log" 2>&1
  "$cc" -std=c17 -O2 "$output/$name.o" "$source_root/cbe_fpclass_driver.c" \
    -o "$output/$name" -lm >> "$output/$name-build.log" 2>&1
  "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
  cmp "$output/fpclass-reference.out" "$output/$name.out" || {
    echo "$name: output differs from the LLVM reference" >&2; exit 1; }
  printf '%s: PASS, output equals the LLVM reference\n' "$name"
done
# llvm.is.fpclass of a scalable vector or of a type other than float and
# double must be diagnosed, not exported.
python3 - "$cbe" "$source_root" "$output" <<'PYCODE'
from pathlib import Path
import subprocess
import sys
cbe, source_root, output = sys.argv[1:]
for module, details in (
    ("cbe_unsupported_fpclass_scalable.ll",
     (b"llvm.is.fpclass of a scalable vector is not supported",
      b"in function unsupported_fpclass_scalable")),
    ("cbe_unsupported_fpclass_fp80.ll",
     (b"llvm.is.fpclass is only supported for float and double and fixed vectors of them",
      b"@llvm.is.fpclass.f80", b"in function unsupported_fpclass_fp80"))):
    stem = Path(module).stem
    result = subprocess.run([cbe, str(Path(source_root) / module), "-o", str(Path(output) / (stem + ".c"))],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (Path(output) / (stem + ".log")).write_bytes(result.stdout)
    assert result.returncode > 0, (module, result.returncode, result.stdout.decode())
    for detail in details:
        assert detail in result.stdout, (module, result.stdout.decode())
    print("%s: diagnosed export failure (exit %d)" % (stem, result.returncode))
PYCODE
# Prototypes for lowered intrinsics. An erased intrinsic (llvm.lifetime.start)
# directly before a call to an internal function must not give that function a
# prototype without its static, which every C compiler rejects. The generated
# C must build and print what LLVM's own code for the module prints.
"$cbe" "$source_root/cbe_lowered_prototypes.ll" -o "$output/lowered-prototypes.c"
"$reference_clang" -O2 -c "$source_root/cbe_lowered_prototypes.ll" \
  -o "$output/lowered-prototypes-reference.o" > "$output/lowered-prototypes-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$source_root/cbe_lowered_prototypes_driver.c" \
  "$output/lowered-prototypes-reference.o" -o "$output/lowered-prototypes-reference" \
  >> "$output/lowered-prototypes-reference-build.log" 2>&1
"$output/lowered-prototypes-reference" > "$output/lowered-prototypes-reference.out"
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    name="$(basename -- "$cc")-$standard-lowered-prototypes"
    "$cc" "-std=$standard" -O2 -Werror=attributes "$output/lowered-prototypes.c" \
      "$source_root/cbe_lowered_prototypes_driver.c" -o "$output/$name" > "$output/$name-build.log" 2>&1 || {
      cat "$output/$name-build.log" >&2; echo "$name: the generated C does not build" >&2; exit 1; }
    "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
    cmp "$output/lowered-prototypes-reference.out" "$output/$name.out" || {
      echo "$name: output differs from the LLVM reference" >&2; exit 1; }
    printf '%s: PASS, output equals the LLVM reference\n' "$name"
  done
done
# Structs passed through a pointer. A struct-return call or a by-value argument
# whose pointer is not a local variable of exactly the struct's type (an array
# element, a field, a byte buffer, a parameter) must be written through the
# type the call names. The generated C must build and print what LLVM's own
# code for the module prints.
"$cbe" "$source_root/cbe_struct_pointers.ll" -o "$output/struct-pointers.c"
"$reference_clang" -O2 -c "$source_root/cbe_struct_pointers.ll" \
  -o "$output/struct-pointers-reference.o" > "$output/struct-pointers-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$source_root/cbe_struct_pointers_driver.c" \
  "$output/struct-pointers-reference.o" -o "$output/struct-pointers-reference" \
  >> "$output/struct-pointers-reference-build.log" 2>&1
"$output/struct-pointers-reference" > "$output/struct-pointers-reference.out"
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    name="$(basename -- "$cc")-$standard-struct-pointers"
    "$cc" "-std=$standard" -O2 -Werror=attributes "$output/struct-pointers.c" \
      "$source_root/cbe_struct_pointers_driver.c" -o "$output/$name" > "$output/$name-build.log" 2>&1 || {
      cat "$output/$name-build.log" >&2; echo "$name: the generated C does not build" >&2; exit 1; }
    "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
    cmp "$output/struct-pointers-reference.out" "$output/$name.out" || {
      echo "$name: output differs from the LLVM reference" >&2; exit 1; }
    printf '%s: PASS, output equals the LLVM reference\n' "$name"
  done
done
# One condition choosing between two whole vectors. The generated C must build
# and print what LLVM's own code for the module prints.
"$cbe" "$source_root/cbe_vector_select.ll" -o "$output/vector-select.c"
"$reference_clang" -O2 -c "$source_root/cbe_vector_select.ll" \
  -o "$output/vector-select-reference.o" > "$output/vector-select-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$source_root/cbe_vector_select_driver.c" \
  "$output/vector-select-reference.o" -o "$output/vector-select-reference" \
  >> "$output/vector-select-reference-build.log" 2>&1
"$output/vector-select-reference" > "$output/vector-select-reference.out"
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    name="$(basename -- "$cc")-$standard-vector-select"
    "$cc" "-std=$standard" -O2 -Werror=attributes "$output/vector-select.c" \
      "$source_root/cbe_vector_select_driver.c" -o "$output/$name" > "$output/$name-build.log" 2>&1 || {
      cat "$output/$name-build.log" >&2; echo "$name: the generated C does not build" >&2; exit 1; }
    "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
    cmp "$output/vector-select-reference.out" "$output/$name.out" || {
      echo "$name: output differs from the LLVM reference" >&2; exit 1; }
    printf '%s: PASS, output equals the LLVM reference\n' "$name"
  done
done
# getelementptr over vectors of pointers and vector indices. The generated C
# must build and print what LLVM's own code for the module prints; a GEP over
# a scalable vector must be diagnosed, not exported.
"$cbe" "$source_root/cbe_vector_gep.ll" -o "$output/vector-gep.c"
"$reference_clang" -O2 -c "$source_root/cbe_vector_gep.ll" \
  -o "$output/vector-gep-reference.o" > "$output/vector-gep-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$source_root/cbe_vector_gep_driver.c" \
  "$output/vector-gep-reference.o" -o "$output/vector-gep-reference" \
  >> "$output/vector-gep-reference-build.log" 2>&1
"$output/vector-gep-reference" > "$output/vector-gep-reference.out"
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    name="$(basename -- "$cc")-$standard-vector-gep"
    "$cc" "-std=$standard" -O2 -Werror=attributes "$output/vector-gep.c" \
      "$source_root/cbe_vector_gep_driver.c" -o "$output/$name" > "$output/$name-build.log" 2>&1 || {
      cat "$output/$name-build.log" >&2; echo "$name: the generated C does not build" >&2; exit 1; }
    "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
    cmp "$output/vector-gep-reference.out" "$output/$name.out" || {
      echo "$name: output differs from the LLVM reference" >&2; exit 1; }
    printf '%s: PASS, output equals the LLVM reference\n' "$name"
  done
done
python3 - "$cbe" "$source_root/cbe_unsupported_gep_scalable.ll" "$output" <<'PYCODE'
from pathlib import Path
import subprocess
import sys
cbe, module, output = sys.argv[1:]
stem = Path(module).stem
result = subprocess.run([cbe, module, "-o", str(Path(output) / (stem + ".c"))],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
(Path(output) / (stem + ".log")).write_bytes(result.stdout)
assert result.returncode > 0, (module, result.returncode, result.stdout.decode())
for detail in (b"a getelementptr of a scalable vector is not supported",
               b"in function unsupported_gep_scalable"):
    assert detail in result.stdout, (module, result.stdout.decode())
print("%s: diagnosed export failure (exit %d)" % (stem, result.returncode))
PYCODE
# Thread-local variables and linkonce_odr variables. Each thread-local
# variable must be defined once in the generated C, which GCC 15.2 in C23 mode
# needs, and accesses through llvm.threadlocal.address must reach the calling
# thread's variable. The C of the two modules, linked into one program, must
# define each shared variable once, and print what LLVM's own code for the
# modules prints from the main thread and from four more.
"$cbe" "$source_root/cbe_thread_locals.ll" -o "$output/thread-locals.c"
"$cbe" "$source_root/cbe_thread_locals_other.ll" -o "$output/thread-locals-other.c"
"$reference_clang" -O2 -c "$source_root/cbe_thread_locals.ll" \
  -o "$output/thread-locals-reference.o" > "$output/thread-locals-reference-build.log" 2>&1
"$reference_clang" -O2 -c "$source_root/cbe_thread_locals_other.ll" \
  -o "$output/thread-locals-other-reference.o" >> "$output/thread-locals-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 -pthread "$source_root/cbe_thread_locals_driver.c" \
  "$output/thread-locals-reference.o" "$output/thread-locals-other-reference.o" \
  -o "$output/thread-locals-reference" >> "$output/thread-locals-reference-build.log" 2>&1
"$output/thread-locals-reference" > "$output/thread-locals-reference.out"
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    name="$(basename -- "$cc")-$standard-thread-locals"
    "$cc" "-std=$standard" -O2 -pthread -Werror=attributes "$output/thread-locals.c" \
      "$output/thread-locals-other.c" "$source_root/cbe_thread_locals_driver.c" \
      -o "$output/$name" > "$output/$name-build.log" 2>&1 || {
      cat "$output/$name-build.log" >&2; echo "$name: the generated C does not build" >&2; exit 1; }
    "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
    cmp "$output/thread-locals-reference.out" "$output/$name.out" || {
      echo "$name: output differs from the LLVM reference" >&2; exit 1; }
    printf '%s: PASS, output equals the LLVM reference\n' "$name"
  done
done
# 128-bit integers. LLVM's loop optimisations compute trip counts in i128. The
# generated C must print what LLVM's own code for the module prints, also with
# __LP64__ undefined, as for 64-bit Windows, where long has 32 bits (LLP64).
# Clang must compile it for 64-bit Windows, with MinGW's and with MSVC's
# conventions, and for 64-bit Arm, with 128-bit types of 16 bytes and 16-byte
# alignment, and a compiler without 128-bit integers must refuse it with its
# message instead of failing on helpers that do not exist.
"$cbe" "$source_root/cbe_int128.ll" -o "$output/int128.c"
"$reference_clang" -O2 -c "$source_root/cbe_int128.ll" \
  -o "$output/int128-reference.o" > "$output/int128-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$source_root/cbe_int128_driver.c" \
  "$output/int128-reference.o" -o "$output/int128-reference" \
  >> "$output/int128-reference-build.log" 2>&1
"$output/int128-reference" > "$output/int128-reference.out"
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    for model in lp64 llp64; do
      name="$(basename -- "$cc")-$standard-int128-$model"
      if [[ $model == llp64 ]]; then choice=(-U__LP64__); else choice=(); fi
      "$cc" "-std=$standard" -O2 -Werror=attributes "${choice[@]}" "$output/int128.c" \
        "$source_root/cbe_int128_driver.c" -o "$output/$name" > "$output/$name-build.log" 2>&1 || {
        cat "$output/$name-build.log" >&2; echo "$name: the generated C does not build" >&2; exit 1; }
      "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
      cmp "$output/int128-reference.out" "$output/$name.out" || {
        echo "$name: output differs from the LLVM reference" >&2; exit 1; }
      printf '%s: PASS, output equals the LLVM reference\n' "$name"
    done
  done
  name="$(basename -- "$cc")-int128-refused"
  if "$cc" -std=c17 -U__SIZEOF_INT128__ -c "$output/int128.c" -o "$output/$name.o" \
      > "$output/$name.log" 2>&1; then
    echo "$name: compiled without 128-bit integers" >&2; exit 1
  fi
  grep -q 'This C uses 128-bit integers' "$output/$name.log" || {
    cat "$output/$name.log" >&2; echo "$name: refused without the 128-bit message" >&2; exit 1; }
  printf '%s: refused with the 128-bit message\n' "$name"
done
printf '#include "int128.c"\n_Static_assert(sizeof(uint128_t) == 16 && sizeof(int128_t) == 16 && _Alignof(uint128_t) == 16 && (int128_t)-1 < 0 && (uint128_t)-1 > 0, "native 128-bit integers");\n' \
  > "$output/int128-layout.c"
for target in x86_64-w64-windows-gnu x86_64-pc-windows-msvc aarch64-linux-gnu; do
  name="$(basename -- "$reference_clang")-int128-$target"
  "$reference_clang" "--target=$target" -std=c17 -O2 -ffreestanding -Werror -c \
    "$output/int128-layout.c" -o "$output/$name.o" > "$output/$name.log" 2>&1 || {
    cat "$output/$name.log" >&2; echo "$name: the generated C does not compile" >&2; exit 1; }
  printf '%s: compiles with native 128-bit integers\n' "$name"
done
name="$(basename -- "$reference_clang")-int128-i686-linux-gnu-refused"
if "$reference_clang" --target=i686-linux-gnu -std=c17 -ffreestanding -c "$output/int128.c" \
    -o "$output/$name.o" > "$output/$name.log" 2>&1; then
  echo "$name: compiled for a target without 128-bit integers" >&2; exit 1
fi
grep -q 'This C uses 128-bit integers' "$output/$name.log" || {
  cat "$output/$name.log" >&2; echo "$name: refused without the 128-bit message" >&2; exit 1; }
printf '%s: refused with the 128-bit message\n' "$name"

# Warnings. CRAN compiles a package's C with -Wall -pedantic, and R CMD check
# reports some of the warnings as significant. The C of a module holding each
# form upstream wrote warned-about C for must compile without a warning, and
# print what LLVM's own code for the module prints.
"$cbe" "$source_root/cbe_warnings.ll" -o "$output/warnings.c"
for dead in cs0 cb0; do
  if grep -q "llvm_cbe_${dead}\b" "$output/warnings.c"; then
    echo "warnings: dead phi cycle variable llvm_cbe_${dead} was emitted" >&2; exit 1
  fi
done
"$reference_clang" -O2 -c "$source_root/cbe_warnings.ll" \
  -o "$output/warnings-reference.o" > "$output/warnings-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$source_root/cbe_warnings_driver.c" \
  "$output/warnings-reference.o" -o "$output/warnings-reference" \
  >> "$output/warnings-reference-build.log" 2>&1
"$output/warnings-reference" > "$output/warnings-reference.out"
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    name="$(basename -- "$cc")-$standard-warnings"
    "$cc" "-std=$standard" -O2 -Wall -pedantic -Werror -c "$output/warnings.c" \
      -o "$output/$name.o" > "$output/$name-build.log" 2>&1 || {
      cat "$output/$name-build.log" >&2; echo "$name: the generated C warns under -Wall -pedantic" >&2; exit 1; }
    "$cc" "-std=$standard" -O2 "$output/$name.o" "$source_root/cbe_warnings_driver.c" \
      -o "$output/$name" >> "$output/$name-build.log" 2>&1 || {
      cat "$output/$name-build.log" >&2; echo "$name: the generated C does not link" >&2; exit 1; }
    "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
    cmp "$output/warnings-reference.out" "$output/$name.out" || {
      echo "$name: output differs from the LLVM reference" >&2; exit 1; }
    printf '%s: PASS, no warning, output equals the LLVM reference\n' "$name"
  done
done
# Cross-target warnings: Darwin (where uint64_t is unsigned long long while
# size_t is unsigned long), 64-bit Windows MinGW (where <stdlib.h> marks
# library functions dllimport and UCRT omits aligned_alloc), and Linux aarch64.
# Minimal standard headers derive every typedef from Clang's target macros so
# Clang's own library-builtin checks run against that target's real ABI types.
mkdir -p "$output/target-headers"
cat > "$output/target-headers/stddef.h" <<'EOF'
typedef __SIZE_TYPE__ size_t;
typedef __PTRDIFF_TYPE__ ptrdiff_t;
#define NULL ((void *)0)
EOF
cat > "$output/target-headers/stdint.h" <<'EOF'
typedef __INT8_TYPE__ int8_t;
typedef __UINT8_TYPE__ uint8_t;
typedef __INT16_TYPE__ int16_t;
typedef __UINT16_TYPE__ uint16_t;
typedef __INT32_TYPE__ int32_t;
typedef __UINT32_TYPE__ uint32_t;
typedef __INT64_TYPE__ int64_t;
typedef __UINT64_TYPE__ uint64_t;
typedef __INTPTR_TYPE__ intptr_t;
typedef __UINTPTR_TYPE__ uintptr_t;
#define __CBE_JOIN2(a, b) a##b
#define __CBE_JOIN(a, b) __CBE_JOIN2(a, b)
#define INT8_C(x) __CBE_JOIN(x, __INT8_C_SUFFIX__)
#define UINT8_C(x) __CBE_JOIN(x, __UINT8_C_SUFFIX__)
#define INT16_C(x) __CBE_JOIN(x, __INT16_C_SUFFIX__)
#define UINT16_C(x) __CBE_JOIN(x, __UINT16_C_SUFFIX__)
#define INT32_C(x) __CBE_JOIN(x, __INT32_C_SUFFIX__)
#define UINT32_C(x) __CBE_JOIN(x, __UINT32_C_SUFFIX__)
#define INT64_C(x) __CBE_JOIN(x, __INT64_C_SUFFIX__)
#define UINT64_C(x) __CBE_JOIN(x, __UINT64_C_SUFFIX__)
EOF
cat > "$output/target-headers/stdlib.h" <<'EOF'
#include <stddef.h>
#ifdef _WIN32
#define __CBE_CRTIMP __declspec(dllimport)
#else
#define __CBE_CRTIMP
#endif
#ifdef __APPLE__
#define __CBE_WUR __attribute__((__warn_unused_result__))
#else
#define __CBE_WUR
#endif
__CBE_CRTIMP void *malloc(size_t) __CBE_WUR;
__CBE_CRTIMP void *calloc(size_t, size_t) __CBE_WUR;
__CBE_CRTIMP void *realloc(void *, size_t) __CBE_WUR;
#ifndef _WIN32
__CBE_CRTIMP void *aligned_alloc(size_t, size_t) __CBE_WUR;
#endif
__CBE_CRTIMP void free(void *);
__CBE_CRTIMP void abort(void);
__CBE_CRTIMP void exit(int);
__CBE_CRTIMP void _Exit(int);
EOF
cat > "$output/target-headers/string.h" <<'EOF'
#include <stddef.h>
void *memcpy(void *restrict, const void *restrict, size_t);
void *memmove(void *, const void *, size_t);
void *memset(void *, int, size_t);
int memcmp(const void *, const void *, size_t);
EOF
for target in arm64-apple-darwin x86_64-apple-darwin x86_64-w64-windows-gnu aarch64-linux-gnu; do
  for standard in c17 c23; do
    name="$(basename -- "$reference_clang")-$standard-warnings-$target"
    "$reference_clang" "--target=$target" "-std=$standard" -O2 -Wall -pedantic -Werror \
      -nostdinc -isystem "$output/target-headers" -c "$output/warnings.c" \
      -o "$output/$name.o" > "$output/$name-build.log" 2>&1 || {
      cat "$output/$name-build.log" >&2; echo "$name: the generated C warns on $target" >&2; exit 1; }
    printf '%s: PASS, no warning\n' "$name"
  done
done

# Signed vector operations. sdiv, srem and ashr, the signed comparisons, and
# sext, sitofp and fptosi between vectors must read or write their integer
# elements as signed, as the scalar forms do, although the vector struct holds
# the unsigned C integer of their width. The C must compile without a
# warning and print what LLVM's own code for the module prints; the driver
# also checks every result against the language reference. Built with an
# undefined-behaviour sanitizer, it must print the same: upstream's fptosi
# helper converted a negative floating-point value to an unsigned integer,
# which C leaves undefined, and gave the right bits on x86-64 only by chance.
"$cbe" "$source_root/cbe_signed_vectors.ll" -o "$output/signed-vectors.c"
"$reference_clang" -O2 -c "$source_root/cbe_signed_vectors.ll" \
  -o "$output/signed-vectors-reference.o" > "$output/signed-vectors-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$source_root/cbe_signed_vectors_driver.c" \
  "$output/signed-vectors-reference.o" -o "$output/signed-vectors-reference" \
  >> "$output/signed-vectors-reference-build.log" 2>&1
"$output/signed-vectors-reference" > "$output/signed-vectors-reference.out"
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    name="$(basename -- "$cc")-$standard-signed-vectors"
    "$cc" "-std=$standard" -O2 -Wall -pedantic -Werror -c "$output/signed-vectors.c" \
      -o "$output/$name.o" > "$output/$name-build.log" 2>&1 || {
      cat "$output/$name-build.log" >&2; echo "$name: the generated C warns under -Wall -pedantic" >&2; exit 1; }
    "$cc" "-std=$standard" -O2 "$output/$name.o" "$source_root/cbe_signed_vectors_driver.c" \
      -o "$output/$name" >> "$output/$name-build.log" 2>&1 || {
      cat "$output/$name-build.log" >&2; echo "$name: the generated C does not link" >&2; exit 1; }
    "$output/$name" > "$output/$name.out" 2> "$output/$name.err" || {
      head -n 20 "$output/$name.err" >&2; echo "$name: wrong results" >&2; exit 1; }
    cmp "$output/signed-vectors-reference.out" "$output/$name.out" || {
      echo "$name: output differs from the LLVM reference" >&2; exit 1; }
    printf '%s: PASS, no warning, output equals the LLVM reference\n' "$name"
  done
done
sanitized=0
for cc in "${compilers[@]}"; do
  sanitize=(-fsanitize=undefined,float-cast-overflow -fno-sanitize-recover=all)
  name="$(basename -- "$cc")-c17-signed-vectors-sanitized"
  # A compiler whose installation lacks the sanitizer's runtime library is
  # skipped; at least one must have it.
  printf 'int main(void) { return 0; }\n' > "$output/$name-probe.c"
  if ! "$cc" "${sanitize[@]}" "$output/$name-probe.c" -o "$output/$name-probe" \
      > "$output/$name-probe.log" 2>&1; then
    printf '%s: skipped, this compiler cannot link a sanitized program\n' "$name"
    continue
  fi
  "$cc" -std=c17 -O1 "${sanitize[@]}" "$output/signed-vectors.c" \
    "$source_root/cbe_signed_vectors_driver.c" -o "$output/$name" > "$output/$name-build.log" 2>&1 || {
    cat "$output/$name-build.log" >&2; echo "$name: the generated C does not build" >&2; exit 1; }
  "$output/$name" > "$output/$name.out" 2> "$output/$name.err" || {
    head -n 20 "$output/$name.err" >&2; echo "$name: undefined behaviour or wrong results" >&2; exit 1; }
  cmp "$output/signed-vectors-reference.out" "$output/$name.out" || {
    echo "$name: output differs from the LLVM reference" >&2; exit 1; }
  sanitized=$((sanitized + 1))
  printf '%s: PASS, no undefined behaviour, output equals the LLVM reference\n' "$name"
done
(( sanitized > 0 )) || {
  echo 'no tested compiler links a program with -fsanitize=undefined; include one that does (GCC with libubsan)' >&2
  exit 1; }

# Floating-point constants. The text of a float or double constant must be a
# C floating constant of its type that C reads as exactly the constant: -0.0
# must stay negative where it is returned, added, multiplied, selected,
# stored, a global's initializer and an element of a vector constant; a
# double passed to a variadic function must be a double, also when it has no
# fraction; and a float compared with a float constant must be compared with
# that float, not with the double nearest to its shortest decimal. The C must
# compile without a warning and print what LLVM's own code for the module
# prints, as bits.
"$cbe" "$source_root/cbe_fp_constants.ll" -o "$output/fp-constants.c"
"$reference_clang" -O2 -c "$source_root/cbe_fp_constants.ll" \
  -o "$output/fp-constants-reference.o" > "$output/fp-constants-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$source_root/cbe_fp_constants_driver.c" \
  "$output/fp-constants-reference.o" -o "$output/fp-constants-reference" \
  >> "$output/fp-constants-reference-build.log" 2>&1
"$output/fp-constants-reference" > "$output/fp-constants-reference.out"
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    name="$(basename -- "$cc")-$standard-fp-constants"
    "$cc" "-std=$standard" -O2 -Wall -pedantic -Werror -c "$output/fp-constants.c" \
      -o "$output/$name.o" > "$output/$name-build.log" 2>&1 || {
      cat "$output/$name-build.log" >&2; echo "$name: the generated C warns under -Wall -pedantic" >&2; exit 1; }
    "$cc" "-std=$standard" -O2 "$output/$name.o" "$source_root/cbe_fp_constants_driver.c" \
      -o "$output/$name" >> "$output/$name-build.log" 2>&1 || {
      cat "$output/$name-build.log" >&2; echo "$name: the generated C does not link" >&2; exit 1; }
    "$output/$name" > "$output/$name.out" 2> "$output/$name.err" || {
      head -n 20 "$output/$name.err" >&2; echo "$name: wrong results" >&2; exit 1; }
    cmp "$output/fp-constants-reference.out" "$output/$name.out" || {
      echo "$name: output differs from the LLVM reference" >&2; exit 1; }
    printf '%s: PASS, no warning, output equals the LLVM reference\n' "$name"
  done
done

# Phis. A phi whose defined incoming values are all one value reads it at the
# start of its block, and a phi shares one variable with its incoming
# instructions when none of their values is needed while another is set, so
# neither prints a copy on each edge. The C, with variables declared at the
# start of each function and with -cbe-declare-locals-late, must compile
# without a warning and print what LLVM's own code for the module prints,
# also where sharing would be wrong. The phis that read their value or share
# a variable must have no temporary, and the ones that cannot must keep one.
"$cbe" "$source_root/cbe_phi_coalescing.ll" -o "$output/phi.c"
"$cbe" -cbe-declare-locals-late "$source_root/cbe_phi_coalescing.ll" -o "$output/phi-late.c"
for phi in pc1 pc2 pv2 pn pk st r q acc prev last ps pv k len vu su eu pu; do
  if grep -q "llvm_cbe_${phi}__PHI_TEMPORARY" "$output/phi.c"; then
    echo "phi $phi: printed with a temporary" >&2; exit 1
  fi
done
for phi in z psq pa cv cs; do
  grep -q "llvm_cbe_${phi}__PHI_TEMPORARY" "$output/phi.c" || {
    echo "phi $phi: printed without its temporary" >&2; exit 1; }
done
for var in vu su eu pu; do
  if grep -q "llvm_cbe_${var} = llvm_cbe_${var};" "$output/phi.c"; then
    echo "phi $var: printed a self-assignment" >&2; exit 1
  fi
done
printf 'phi: no temporary for the phis read or sharing a variable\n'
"$reference_clang" -O2 -c "$source_root/cbe_phi_coalescing.ll" \
  -o "$output/phi-reference.o" > "$output/phi-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$source_root/cbe_phi_coalescing_driver.c" \
  "$output/phi-reference.o" -o "$output/phi-reference" \
  >> "$output/phi-reference-build.log" 2>&1
"$output/phi-reference" > "$output/phi-reference.out"
for form in phi phi-late; do
  for cc in "${compilers[@]}"; do
    for standard in c17 c23; do
      name="$(basename -- "$cc")-$standard-$form"
      "$cc" "-std=$standard" -O2 -Wall -pedantic -Werror -c "$output/$form.c" \
        -o "$output/$name.o" > "$output/$name-build.log" 2>&1 || {
        cat "$output/$name-build.log" >&2; echo "$name: the generated C warns under -Wall -pedantic" >&2; exit 1; }
      "$cc" "-std=$standard" -O2 "$output/$name.o" "$source_root/cbe_phi_coalescing_driver.c" \
        -o "$output/$name" >> "$output/$name-build.log" 2>&1 || {
        cat "$output/$name-build.log" >&2; echo "$name: the generated C does not link" >&2; exit 1; }
      "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
      cmp "$output/phi-reference.out" "$output/$name.out" || {
        echo "$name: output differs from the LLVM reference" >&2; exit 1; }
      printf '%s: PASS, no warning, output equals the LLVM reference\n' "$name"
    done
  done
done

# Declaration order. llvm-cbe writes the functions first and prints what they
# use before them: a typedef for each call through a pointer, the structs and
# vectors, and a helper for each vector operation. Each must come in the order
# in which the functions first use it, not in the hash or address order of
# the exporter's calls and types, which follows its heap: the same module
# must give the same C byte for byte with the heap laid out differently. The
# C must compile without a warning under -Wall -pedantic and print what
# LLVM's own code prints, including all eight calls through a pointer.
"$cbe" "$source_root/cbe_print_order.ll" -o "$output/print-order.c"
fptrs=$(sed -n -E 's/^typedef .* l_fptr_([0-9]+)\(.*/\1/p' "$output/print-order.c" | tr '\n' ' ')
[[ $fptrs == '1 2 3 4 5 6 7 8 ' ]] || {
  echo "print order: function-pointer typedefs l_fptr_ in the order $fptrs" >&2; exit 1; }
first_line() { grep -n -m 1 -E -- "$1" "$output/print-order.c" | cut -d: -f1; }
for pair in 'struct declarations|^struct l_struct_b;$|^struct l_struct_a;$' \
    'struct definitions|^struct l_struct_b \{$|^struct l_struct_a \{$' \
    'vector declarations|^struct l_vector_4_uint32_t;$|^struct l_vector_2_uint64_t;$' \
    'vector definitions|^struct l_vector_4_uint32_t \{$|^struct l_vector_2_uint64_t \{$' \
    'vector helpers| llvm_add_u32x4\(| llvm_add_u64x2\('; do
  IFS='|' read -r what used_first used_second <<< "$pair"
  first=$(first_line "$used_first"); second=$(first_line "$used_second")
  [[ -n $first && -n $second ]] && (( first < second )) || {
    echo "print order: $what not in the order the functions first use them" >&2; exit 1; }
done
for layout in '' '' '' glibc.malloc.mmap_threshold=4096 glibc.malloc.tcache_count=0 \
    glibc.malloc.top_pad=1048576; do
  GLIBC_TUNABLES=$layout "$cbe" "$source_root/cbe_print_order.ll" -o "$output/print-order-again.c"
  cmp -s "$output/print-order.c" "$output/print-order-again.c" || {
    echo "print order: the C differs in another run (GLIBC_TUNABLES=$layout)" >&2; exit 1; }
done
printf 'print-order: declarations in the order of first use, the same C in every run\n'
"$reference_clang" -O2 -c "$source_root/cbe_print_order.ll" \
  -o "$output/print-order-reference.o" > "$output/print-order-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$source_root/cbe_print_order_driver.c" \
  "$output/print-order-reference.o" -o "$output/print-order-reference" \
  >> "$output/print-order-reference-build.log" 2>&1
"$output/print-order-reference" > "$output/print-order-reference.out"
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    name="$(basename -- "$cc")-$standard-print-order"
    "$cc" "-std=$standard" -O2 -Wall -pedantic -Werror -c "$output/print-order.c" \
      -o "$output/$name.o" > "$output/$name-build.log" 2>&1 || {
      cat "$output/$name-build.log" >&2; echo "$name: the generated C warns under -Wall -pedantic" >&2; exit 1; }
    "$cc" "-std=$standard" -O2 "$output/$name.o" "$source_root/cbe_print_order_driver.c" \
      -o "$output/$name" >> "$output/$name-build.log" 2>&1 || {
      cat "$output/$name-build.log" >&2; echo "$name: the generated C does not link" >&2; exit 1; }
    "$output/$name" > "$output/$name.out" 2> "$output/$name.err" || {
      head -n 20 "$output/$name.err" >&2; echo "$name: wrong results" >&2; exit 1; }
    cmp "$output/print-order-reference.out" "$output/$name.out" || {
      echo "$name: output differs from the LLVM reference" >&2; exit 1; }
    printf '%s: PASS, no warning, output equals the LLVM reference\n' "$name"
  done
done

# Indirect calls: opaque callback slots, changed while a loop runs, guarded
# cleanup, scalar results, floating-point arguments and a variadic function.
# The callee is copied at the call, including with late local declarations.
# The address of a function used as a value (stored, passed, in a constant
# table, aliased, selected, compared, converted to an integer, or absent and
# weak) converts through an integer, the only way ISO C defines.
"$cbe" "$source_root/cbe_indirect_calls.ll" -o "$output/indirect.c"
"$cbe" -cbe-declare-locals-late "$source_root/cbe_indirect_calls.ll" -o "$output/indirect-late.c"
"$reference_clang" -O2 -c "$source_root/cbe_indirect_calls.ll" \
  -o "$output/indirect-reference.o" > "$output/indirect-reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$source_root/cbe_indirect_calls_driver.c" \
  "$output/indirect-reference.o" -o "$output/indirect-reference" \
  >> "$output/indirect-reference-build.log" 2>&1
"$output/indirect-reference" > "$output/indirect-reference.out"
for form in indirect indirect-late; do
  for cc in "${compilers[@]}"; do
    for standard in c11 c17 c23; do
      for optimization in O0 O2; do
        name="$(basename -- "$cc")-$standard-$optimization-$form"
        "$cc" "-std=$standard" "-$optimization" -Wall -pedantic -Werror \
          "$output/$form.c" "$source_root/cbe_indirect_calls_driver.c" \
          -o "$output/$name" > "$output/$name-build.log" 2>&1 || {
          cat "$output/$name-build.log" >&2; echo "$name: the generated C warns" >&2; exit 1; }
        "$output/$name" > "$output/$name.out"
        cmp "$output/indirect-reference.out" "$output/$name.out" || {
          echo "$name: output differs from the LLVM reference" >&2; exit 1; }
        printf '%s: PASS, no warning, output equals the LLVM reference\n' "$name"
      done
    done
  done
  for target in arm64-apple-darwin x86_64-apple-darwin x86_64-w64-windows-gnu aarch64-linux-gnu; do
    for standard in c11 c17 c23; do
      name="$standard-$form-$target"
      "$reference_clang" "--target=$target" "-std=$standard" -O2 -Wall -pedantic -Werror \
        -nostdinc -isystem "$output/target-headers" -c "$output/$form.c" \
        -o "$output/$name.o" > "$output/$name-build.log" 2>&1 || {
        cat "$output/$name-build.log" >&2; echo "$name: cross-target compilation failed" >&2; exit 1; }
      printf '%s: PASS, no warning\n' "$name"
    done
  done
done
