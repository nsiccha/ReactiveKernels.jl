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

# LLVM's long double types. C has no type with one of these formats on every
# platform: `long double` is binary64 on Apple Silicon and with MSVC, x87
# extended precision on x86 Linux and binary128 on Linux aarch64. llvm-cbe
# writes such a value as `long double` and its constants in the producer's
# byte layout, so the C computes something else where the formats differ.
_LONG_DOUBLE = re.compile(r"(?<![\w%@$.!#])(x86_fp80|ppc_fp128|fp128)(?![\w.])")
_IR_STRING_OR_COMMENT = re.compile(r'"[^"]*"|;.*')
_IR_NAME = r'(@(?:"[^"]*"|[\w.$-]+))'
_IR_FUNCTION = re.compile(r"define\b[^@]*" + _IR_NAME)
_IR_DECLARATION = re.compile(r"declare\b[^@]*" + _IR_NAME + r"|" + _IR_NAME + r"\s*=")


def long_double_uses(ir):
    """Map each long double type in LLVM IR text to the functions and globals using it."""
    uses = {}
    function = None
    for line in ir.splitlines():
        if match := _IR_FUNCTION.match(line):
            function = match.group(1)
        declaration = _IR_DECLARATION.match(line)
        owner = (declaration.group(1) or declaration.group(2)) if declaration else function
        for kind in _LONG_DOUBLE.findall(_IR_STRING_OR_COMMENT.sub("", line)):
            uses.setdefault(kind, {})[owner or "(module)"] = None
        if line.startswith("}"):
            function = None
    return {kind: list(owners) for kind, owners in uses.items()}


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
    uses = long_double_uses((output / "optimized.ll").read_text())
    if uses:
        raise SystemExit(
            "refusing to export optimized.ll: it uses long double types, whose C "
            "representation differs between platforms (compute in double or float):\n" +
            "\n".join(f"  {kind}: {', '.join(owners)}" for kind, owners in uses.items()))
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
