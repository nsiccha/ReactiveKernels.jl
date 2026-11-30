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
# Unsupported freeze must be diagnosed without an unexplained release-build trap.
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
for detail in (b"unsupported LLVM instruction", b"freeze i32", b"in function unsupported_freeze"):
    assert detail in result.stdout, result.stdout.decode()
print("unsupported freeze: diagnosed export failure (exit %d)" % result.returncode)
PYCODE
