#!/usr/bin/env bash
# Run all requested files in one Julia process. Keep the full test log beside the recordings.
set -euo pipefail
if (( $# < 4 )); then
    echo "usage: record.sh ENV TESTDIR OUT FILE..." >&2
    exit 2
fi
project=$1 tests=$2 out=${3%/}
shift 3
if [[ ! -f "$project/Project.toml" || ! -d "$tests" || -z "$out" ]]; then
    echo "Expected a Julia project directory, a test directory and an output path" >&2
    exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p -- "$(dirname -- "$out")"
# A repeated command must leave the previous log and its shaders together.
if [[ -e "$out.txt" ]]; then
    echo "Log already exists at $out.txt" >&2
    exit 2
fi
set -C
rc=0
JULIA_PKG_OFFLINE=true "${JULIA:-julia}" --startup-file=no -t1 --project="$project" \
    "$here/record.jl" "$out" "$tests" "$@" > "$out.txt" 2>&1 || rc=$?
grep '^RECORD ' -- "$out.txt" || true
echo "EXIT $rc (log in $out.txt)"
exit "$rc"
