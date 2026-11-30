#!/usr/bin/env python3
"""Generate domain-free RK kernels, differentiate with Enzyme, and rebuild C.

Run this maintainer check under the site's ordinary compute-token policy.
The selected Julia project must contain ReactiveKernels from this checkout.
"""
import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tomllib


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--julia", default="julia")
    parser.add_argument("--clang", default="clang++")
    parser.add_argument("--opt", default="opt")
    parser.add_argument("--enzyme", required=True, type=Path)
    parser.add_argument("--cbe", required=True)
    parser.add_argument("--cc", action="append", default=[], help="C compiler; repeat for independent builds")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    commands = []

    def run(command, log):
        commands.append([str(x) for x in command])
        (output / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        with (output / log).open("w") as stream:
            subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)

    generated = output / "generated"
    run([args.julia, "--startup-file=no", "--project=" + str(args.project.resolve()),
         str(here / "generic_recurrence.jl"), str(generated)], "generation.log")
    exported = output / "export"
    # Exercise the shared export driver, including its captured source digest.
    run([sys.executable, str(here / "export.py"), str(generated / "generic_enzyme.cpp"),
         str(exported), "--clang", args.clang, "--opt", args.opt,
         "--enzyme", str(args.enzyme.resolve()), "--cbe", args.cbe], "export.log")
    libraries = []
    native = output / "native.so"
    run([args.clang, "-O2", "-fPIC", "-shared", str(exported / "optimized.ll"),
         "-o", str(native)], "native-build.log")
    libraries.append(("native_llvm", native))
    for i, compiler in enumerate(args.cc or ["cc"]):
        library = output / f"rebuilt-c-{i}.so"
        run([compiler, "-std=c11", "-O2", "-fPIC", "-shared", str(exported / "kernel.c"),
             "-lm", "-o", str(library)], f"c-build-{i}.log")
        libraries.append((compiler, library))

    cases = tomllib.loads((generated / "cases.toml").read_text())["cases"]
    generation = tomllib.loads((generated / "generation.toml").read_text())
    manifest = json.loads((exported / "manifest.json").read_text())
    assert manifest["input_sha256"] == digest(generated / "generic_enzyme.cpp")
    results = []
    for label, library in libraries:
        lib = ctypes.CDLL(str(library))
        for kernel in ("recurrence", "scan"):
            value = getattr(lib, f"rk_{kernel}_value")
            gradient = getattr(lib, f"rk_{kernel}_gradient")
            for function in (value, gradient):
                function.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64, ctypes.c_double]
                function.restype = ctypes.c_double
            for case in cases:
                data = (ctypes.c_double * case["n"])(*case["x"])
                before = bytes(data)
                first = None
                for repeat in range(3):
                    primal = value(data, case["n"], case["a"])
                    assert bytes(data) == before, (label, kernel, case, "input mutated during primal")
                    derivative = gradient(data, case["n"], case["a"])
                    assert bytes(data) == before, (label, kernel, case, "input mutated during reverse")
                    repeated = value(data, case["n"], case["a"])
                    assert bytes(data) == before and repeated == primal, (label, kernel, case, "value changed after reverse")
                    bits = bytes(ctypes.c_double(primal)) + bytes(ctypes.c_double(derivative))
                    if first is None:
                        first = bits
                    assert bits == first, (label, kernel, case, "repeated gradient changed")
                assert math.isclose(primal, case["native_" + kernel], rel_tol=1e-12, abs_tol=1e-12)
                assert math.isclose(derivative, case["reference_gradient"], rel_tol=1e-10, abs_tol=1e-11)
                assert math.isclose(derivative, case["native_finite_difference"], rel_tol=2e-7, abs_tol=2e-8)
                results.append({"backend": label, "kernel": kernel, "n": case["n"], "a": case["a"],
                                "value_error": abs(primal - case["native_" + kernel]),
                                "gradient_error": abs(derivative - case["reference_gradient"])})
    report = {
        "passed": True, "checks": len(results), "lengths": sorted({c["n"] for c in cases}),
        "activity": "ordinary static activity; only coefficient a is active",
        "gradient_reference": "independent geometric expansion, checked against native Julia finite differences",
        "input_bytes_unchanged": True, "repeated_primal_unchanged": True,
        "repeated_gradient_unchanged": True, "repeats_per_case": 3,
        "maximum_value_error": max(r["value_error"] for r in results),
        "maximum_gradient_error": max(r["gradient_error"] for r in results),
        "generation": generation, "export_manifest_sha256": digest(exported / "manifest.json"),
        "tool_versions": manifest["versions"], "enzyme_plugin_sha256": manifest["enzyme_plugin_sha256"],
        "libraries_sha256": {label: digest(path) for label, path in libraries}, "cases": results,
    }
    (output / "acceptance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("passed", "checks", "lengths", "maximum_value_error", "maximum_gradient_error")}))


if __name__ == "__main__":
    main()
