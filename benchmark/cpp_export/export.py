#!/usr/bin/env python3
"""Maintainer-side C++ / ordinary Enzyme / C source experiment.

The input translation unit supplies its own __enzyme_autodiff entry point.
No derivative, model, or runtime-error policy is added by this driver.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="new artifact directory")
    parser.add_argument("--clang", default="clang++")
    parser.add_argument("--opt", default="opt")
    parser.add_argument("--enzyme", required=True, type=Path)
    parser.add_argument("--cbe", required=True)
    parser.add_argument("--define", action="append", default=[])
    parser.add_argument("--isystem", action="append", default=[], type=Path,
                        help="system include directory of the translation unit, such as "
                             "the Boost headers an emitted ODE solve includes")
    args = parser.parse_args()
    source = args.input.resolve(strict=True)
    enzyme = args.enzyme.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    commands = []

    def run(command, log):
        commands.append(command)
        (output / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        with (output / log).open("w") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)

    def digest(path):
        state = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                state.update(block)
        return state.hexdigest()

    input_digest = digest(source)
    flags = ["-std=c++17", "-O2", "-fno-vectorize", "-fno-slp-vectorize",
             "-fno-unroll-loops", "-fno-builtin-fmax", "-fno-builtin-fmin"]
    # Retain the actual translation unit, including generated-source includes.
    # Compile that snapshot so later edits cannot change this run's input.
    includes = [flag for directory in args.isystem
                for flag in ("-isystem", str(directory.resolve(strict=True)))]
    run([args.clang, *flags, *["-D" + define for define in args.define], *includes,
         "-E", "-C", str(source), "-o", str(output / "translation-unit.ii")],
        "preprocess.log")
    if digest(source) != input_digest:
        raise RuntimeError("input source changed during preprocessing; retained translation-unit.ii records the actual compiler input")
    # Current llvm-cbe cannot lower llvm.{min,max}num. The flags above preserve
    # standard library calls with their NaN/signed-zero semantics.
    run([args.clang, *flags, "-S", "-emit-llvm", str(output / "translation-unit.ii"),
         "-o", str(output / "primal.ll")],
        "clang.log")
    run([args.opt, "-load-pass-plugin=" + str(enzyme), "-passes=preserve-nvvm,enzyme", "-S",
         str(output / "primal.ll"), "-o", str(output / "enzyme.ll")], "enzyme.log")
    run([args.opt, "-passes=default<O2>", "-S", str(output / "enzyme.ll"),
         "-o", str(output / "optimized.ll")], "optimize.log")
    run([args.cbe, str(output / "optimized.ll"), "-o", str(output / "kernel.c")],
        "cbe.log")
    # LLVM IR does not carry source comments. Preserve the emitter's complete
    # third-party notices in the C source too, once per distinct notice even
    # when the translation unit includes several emitted kernels.
    notices = dict.fromkeys(re.findall(
        r"/\* RK_CPP_THIRD_PARTY_NOTICE\b.*?\*/",
        (output / "translation-unit.ii").read_text(), flags=re.DOTALL))
    if notices:
        kernel = output / "kernel.c"
        kernel.write_text("\n\n".join(notices) + "\n\n" + kernel.read_text())
    # Kept in comments through preprocessing, from the very layout that emits
    # the entry point. Consumers include this header in a separate C unit;
    # llvm-cbe's internal type names are not part of the public interface.
    headers = dict.fromkeys(re.findall(
        r"/\* RK_CPP_C_HEADER\n(.*?)\*/",
        (output / "translation-unit.ii").read_text(), flags=re.DOTALL))
    artifacts = ["translation-unit.ii", "primal.ll", "enzyme.ll", "optimized.ll", "kernel.c"]
    if headers:
        (output / "kernel.h").write_text("\n".join(headers))
        artifacts.append("kernel.h")
    versions = {}
    tool_binaries = {}
    for name, tool in (("clang", args.clang), ("opt", args.opt), ("cbe", args.cbe)):
        versions[name] = subprocess.check_output([tool, "--version"], text=True,
                                                  stderr=subprocess.STDOUT)
        binary = Path(shutil.which(tool)).resolve(strict=True)
        tool_binaries[name] = {"path": str(binary), "sha256": digest(binary)}
    manifest = {
        "input": str(source), "input_sha256": input_digest,
        "enzyme_plugin": str(enzyme), "enzyme_plugin_sha256": digest(enzyme),
        "versions": versions, "tool_binaries": tool_binaries, "commands": commands,
        "artifacts": {name: digest(output / name)
                      for name in artifacts},
        "acceptance": "Source export only; numerical, error, ABI and platform checks are separate.",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(output / "kernel.c")


if __name__ == "__main__":
    main()
