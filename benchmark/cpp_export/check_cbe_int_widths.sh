#!/usr/bin/env bash
# Integer widths: the exported C must compute what LLVM's own code computes.
set -euo pipefail
if (( $# < 2 )); then
  echo 'usage: check_cbe_int_widths.sh LLVM_CBE NEW_OUTPUT_DIRECTORY [C_COMPILER ...]' >&2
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
# A Clang whose LLVM compiles the generated module itself: the reference.
reference_clang=${LLVM_REFERENCE_CLANG:-clang-22}
command -v "$reference_clang" >/dev/null || { echo "missing reference compiler: $reference_clang (set LLVM_REFERENCE_CLANG)" >&2; exit 66; }
mkdir -p "$output"
# freeze is exported only by an exporter that lowers it (llvm-cbe-freeze.patch).
printf 'define i32 @probe(i32 %%x) {\n  %%f = freeze i32 %%x\n  ret i32 %%f\n}\n' > "$output/freeze-probe.ll"
without=()
if ! "$cbe" "$output/freeze-probe.ll" -o "$output/freeze-probe.c" > "$output/freeze-probe.log" 2>&1; then
  without=(-freeze)
  echo 'freeze: SKIPPED, this exporter has no freeze lowering'
fi
python3 "$source_root/cbe_int_widths.py" "$output" ${without[@]+"${without[@]}"} > "$output/generate.log"
cat "$output/generate.log"

"$reference_clang" -O2 -c "$output/int_widths.ll" -o "$output/reference.o" > "$output/reference-build.log" 2>&1
"$reference_clang" -std=c17 -O2 "$output/int_widths_driver.c" "$output/reference.o" \
  -o "$output/reference" >> "$output/reference-build.log" 2>&1
"$output/reference" > "$output/reference.out"
functions=$(wc -l < "$output/reference.out")

"$cbe" "$output/int_widths.ll" -o "$output/int_widths.c" > "$output/export.log" 2>&1 || {
  echo 'the exporter refused the module:' >&2; head -n 3 "$output/export.log" >&2; exit 1; }
"$cbe" -cbe-declare-locals-late "$output/int_widths.ll" -o "$output/int_widths-late.c" > "$output/export-late.log" 2>&1

# One build is compared with the reference; `differing` lists what differs.
compare() {
  local name=$1
  if ! cmp -s "$output/reference.out" "$output/$name.out"; then
    diff "$output/reference.out" "$output/$name.out" | sed -n 's/^< \([^ ]*\) .*/\1/p' > "$output/$name-differing.txt" || true
    echo "$name: $(wc -l < "$output/$name-differing.txt") of $functions functions differ from the LLVM reference, first:" >&2
    head -n 10 "$output/$name-differing.txt" >&2
    exit 1
  fi
}
for cc in "${compilers[@]}"; do
  for standard in c17 c23; do
    for variant in int_widths int_widths-late; do
      name="$(basename -- "$cc")-$standard-$variant"
      "$cc" "-std=$standard" -O2 -Werror=attributes "$output/$variant.c" \
        "$output/int_widths_driver.c" -o "$output/$name" > "$output/$name-build.log" 2>&1 || {
        echo "$name: the exported C does not compile:" >&2; grep -m 5 'error' "$output/$name-build.log" >&2; exit 1; }
      "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
      compare "$name"
      printf '%s: PASS, %s functions equal the LLVM reference\n' "$name" "$functions"
    done
  done
  # Unoptimized, where nothing is folded away before it runs.
  name="$(basename -- "$cc")-c17-O0"
  "$cc" -std=c17 -O0 "$output/int_widths.c" "$output/int_widths_driver.c" \
    -o "$output/$name" > "$output/$name-build.log" 2>&1
  "$output/$name" > "$output/$name.out" 2> "$output/$name.err"
  compare "$name"
  printf '%s: PASS, %s functions equal the LLVM reference\n' "$name" "$functions"
done

# The exported C must not depend on undefined behaviour or touch foreign bytes.
# Sanitizer runtimes are optional parts of a compiler; use the first that links.
sanitized=0
for cc in "${compilers[@]}"; do
  name="$(basename -- "$cc")-sanitized"
  if "$cc" -std=c17 -O1 -g -fsanitize=undefined,address -fno-sanitize-recover=undefined \
       "$output/int_widths.c" "$output/int_widths_driver.c" -o "$output/$name" > "$output/$name-build.log" 2>&1; then
    "$output/$name" > "$output/$name.out" 2> "$output/$name.err" || {
      echo "$name: sanitizer finding:" >&2; head -n 5 "$output/$name.err" >&2; exit 1; }
    compare "$name"
    printf '%s: PASS, no undefined behaviour or invalid access reported\n' "$name"
    sanitized=1
    break
  fi
done
(( sanitized )) || echo 'sanitizers: SKIPPED, no tested compiler links -fsanitize=undefined,address' >&2

# Constructs the exporter cannot export must be diagnosed, with a nonzero exit
# rather than a signal, and must name what it refuses.
python3 - "$cbe" "$output" <<'PYCODE'
from pathlib import Path
import subprocess
import sys
cbe, output = sys.argv[1], Path(sys.argv[2])
sources = sorted(output.glob("int_widths_refused_*.ll"))
assert sources, "no refusal modules were generated"
for source in sources:
    expected = source.read_text().splitlines()[0].removeprefix("; expect: ")
    result = subprocess.run([cbe, str(source), "-o", str(source.with_suffix(".c"))],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    source.with_suffix(".log").write_bytes(result.stdout)
    text = result.stdout.decode()
    assert result.returncode > 0, (source.name, result.returncode, text)
    for detail in (expected, "llvm-cbe: ", "refused"):
        assert detail in text, (source.name, detail, text)
    print("%s: diagnosed export failure (exit %d)" % (source.stem, result.returncode))
PYCODE
