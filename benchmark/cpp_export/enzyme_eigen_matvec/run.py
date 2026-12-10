"""Standalone ordinary-Enzyme allocation reproducer; no RK dependency."""
import argparse
import json
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
parser.add_argument("--enzyme", required=True, type=Path)
parser.add_argument("--eigen", required=True, type=Path)
parser.add_argument("--clang", default="clang++-21")
parser.add_argument("--opt", default="opt-21")
args = parser.parse_args()
root, out = Path(__file__).resolve().parent, args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
commands = [
    [args.clang, "-std=c++17", "-O2", "-fno-vectorize", "-fno-slp-vectorize",
     "-fno-unroll-loops", "-isystem", str(args.eigen.resolve()), "-S", "-emit-llvm",
     str(root / "eigen_min.cpp"), "-o", "primal.ll"],
    [args.opt, "-load-pass-plugin=" + str(args.enzyme.resolve()), "-enzyme-print-perf",
     "-passes=preserve-nvvm,enzyme,preserve-nvvm-end", "-S", "primal.ll", "-o", "enzyme.ll"],
    [args.opt, "-passes=default<O2>", "-S", "enzyme.ll", "-o", "optimized.ll"],
    [args.clang, "-O2", "optimized.ll", str(root / "eigen_min_driver.cpp"),
     "-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free", "-o", "eigen_min"],
    [str(out / "eigen_min")],
]
(out / "commands.json").write_text(json.dumps(commands, indent=2))
for i, command in enumerate(commands):
    print("COMMAND", json.dumps(command), flush=True)
    log = out / f"step{i}.log"
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=out, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode or i == len(commands) - 1:
        print(log.read_text(), flush=True)
    result.check_returncode()
