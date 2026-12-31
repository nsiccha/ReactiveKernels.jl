#!/usr/bin/env python3
"""Compare the recordings of the same WebGPU tests in two projects."""

import argparse
from pathlib import Path
import re
import sys


def shift_pair(value):
    line, count = map(int, value.split(":"))
    if line < 0:
        raise ValueError("LINE must be nonnegative")
    return line, count


def old_name(name, shift):
    """Map new line numbers to the old ones, keeping inserted calls distinct."""
    if not shift:
        return name
    match = re.fullmatch(r"(.+)_(\d{4,})(_\d+\.\w+)", name)
    if not match:
        raise ValueError(f"Unrecognized recording name {name}")
    prefix, number, suffix = match.groups()
    line, count = shift
    if int(number) <= line:
        return name
    if int(number) <= line + count:
        return f"{prefix}_added_{number}{suffix}"
    return f"{prefix}_{int(number) - count:04d}{suffix}"


def recordings(directory, shift=None):
    files = {}
    for path in directory.iterdir():
        if path.suffix in (".wgsl", ".refused"):
            key = old_name(path.name, shift)
            if key in files:
                raise ValueError(f"Two recordings map to {key}")
            files[key] = path
    return files


def lines(data, simplify):
    text = data.decode("utf-8").splitlines(keepends=True)
    if not simplify:
        return text
    # A reading aid only. Equality always compares the original bytes.
    return [re.sub(r"\b([vp])_\d+\b", r"\1", line) for line in text
            if not re.fullmatch(r"\s*var [vp]_\d+: \w+;\s*", line)]


def difference(out, a, b, old_path, new_path, simplify=False):
    """One hunk between the common ends, linear even for repetitive shaders."""
    left, right = lines(a, simplify), lines(b, simplify)
    if left == right:
        return
    start = 0
    while start < min(len(left), len(right)) and left[start] == right[start]:
        start += 1
    tail = 0
    while tail < min(len(left), len(right)) - start and left[-tail - 1] == right[-tail - 1]:
        tail += 1
    # Include two unchanged lines on each side where available.
    first, last = max(start - 2, 0), max(tail - 2, 0)
    n, m = len(left) - last - first, len(right) - last - first
    out.write(f"--- main/{old_path.name}\n+++ new/{new_path.name}\n")
    out.write(f"@@ -{first + bool(n)},{n} +{first + bool(m)},{m} @@\n")
    for sign, block in ((" ", left[first:start]), ("-", left[start:len(left) - tail]),
                        ("+", right[start:len(right) - tail]), (" ", left[len(left) - tail:len(left) - last])):
        for line in block:
            out.write(sign + line)
            if not line.endswith("\n"):
                out.write("\n\\ No newline at end of file\n")


def compare(main, new, shift):
    before, after = recordings(main), recordings(new, shift)
    if shift and len({p.name.rsplit("_", 2)[0] for p in (*before.values(), *after.values())}) > 1:
        raise ValueError("--shift applies to a single test file")
    changed = False
    with open(f"{new}.raw.diff", "w", encoding="utf-8") as raw, \
            open(f"{new}.diff", "w", encoding="utf-8") as short:
        for suffix, label in ((".wgsl", "shaders"), (".refused", "refusals")):
            left = {key for key in before if key.endswith(suffix)}
            right = {key for key in after if key.endswith(suffix)}
            both = left & right
            other = 0
            for key in sorted(both):
                a, b = before[key].read_bytes(), after[key].read_bytes()
                if a != b:
                    other += 1
                    print("changed", before[key].name, "->", after[key].name)
                    difference(raw, a, b, before[key], after[key])
                    difference(short, a, b, before[key], after[key], simplify=suffix == ".wgsl")
            for key in sorted(left - right):
                print("only in", before[key])
            for key in sorted(right - left):
                print("only in", after[key])
            print(f"{label}: {len(left)} and {len(right)}, same place {len(both)}, "
                  f"same text {len(both) - other}, other text {other}")
            if other or left != right or (suffix == ".wgsl" and not both):
                changed = True
    return int(changed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("main", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--shift", type=shift_pair, metavar="LINE:N",
                        help="for a single test file, N lines inserted after LINE")
    args = parser.parse_args()
    try:
        return compare(args.main, args.new, args.shift)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
