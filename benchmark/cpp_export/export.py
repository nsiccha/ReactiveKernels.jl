#!/usr/bin/env python3
"""Maintainer-side C++ / ordinary Enzyme / C source experiment.

The input translation unit contains its __enzyme_autodiff entry point:
cpp_source(...; gradient=...) emits one, or the unit supplies its own.
No derivative, model, or runtime-error policy is added by this driver.

The artifacts name no directory this driver is given, so an export of the
same input with the same tools has the same digests wherever the input, the
output, an --isystem directory or the --sysroot is. Preprocessing runs in the
input's directory and names the input by its file name; every later command
runs in the output directory and names its files there. The include
directories are reached through a clang overlay (include-overlay.json) as
rk-isystem-1, rk-isystem-2, ... and rk-sysroot. The manifest records each
command's working directory and each directory's own path. The toolchain's
own headers (the C and C++ libraries', clang's resource directory) are part
of its installation, and translation-unit.ii names their paths.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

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


# The C library's allocation functions. Every integer parameter of these is a
# size_t, which has the width of the target's pointers.
_SIZE_FUNCTIONS = ("malloc", "calloc", "realloc", "aligned_alloc")
_IR_SIZE_CALL = re.compile(r"@(" + "|".join(_SIZE_FUNCTIONS) + r")\(")
_IR_DATALAYOUT = re.compile(r'^target datalayout = "([^"]*)"', re.MULTILINE)


def pointer_bits(ir):
    """The width of address space 0's pointers in LLVM IR text's data layout."""
    layout = _IR_DATALAYOUT.search(ir)
    for spec in (layout.group(1).split("-") if layout else ()):
        if spec.startswith(("p:", "p0:")):
            return int(spec.split(":")[1])
    return 64  # LLVM's default when the layout names no pointer size


def _arguments(text, start):
    """Split the parenthesised list opening before text[start] at its top-level commas."""
    depth, items, item = 1, [], ""
    for char in text[start:]:
        depth += {"(": 1, ")": -1}.get(char, 0)
        if depth == 0:
            break
        if char == "," and depth == 1:
            items.append(item)
            item = ""
        else:
            item += char
    return [item.strip() for item in items + [item] if item.strip()]


def size_type_mismatches(ir):
    """Map each C allocation function that LLVM IR text declares or calls with an
    integer type of another width than the target's size_t to that type and to
    where it occurs: the declaration, or the functions calling it so."""
    size_type = f"i{pointer_bits(ir)}"
    found = {}
    function = None
    for line in ir.splitlines():
        if match := _IR_FUNCTION.match(line):
            function = match.group(1)
        code = _IR_STRING_OR_COMMENT.sub("", line)
        for call in _IR_SIZE_CALL.finditer(code):
            for argument in _arguments(code, call.end()):
                kind = argument.split()[0]
                if re.fullmatch(r"i\d+", kind) and kind != size_type:
                    owner = "declaration" if code.startswith("declare") else function
                    found.setdefault("@" + call.group(1), {}).setdefault(kind, {})[owner] = None
        if line.startswith("}"):
            function = None
    return {name: {kind: list(owners) for kind, owners in kinds.items()}
            for name, kinds in found.items()}


def _describe_size_mismatches(mismatches):
    return "\n".join(f"  {name} with {kind}: {', '.join(owners)}"
                     for name, kinds in mismatches.items() for kind, owners in kinds.items())


def wasm_imports(data):
    """Each import of a WebAssembly binary, as `module.name`, in its order."""
    if data[:8] != b"\0asm\1\0\0\0":
        raise ValueError("not a version 1 WebAssembly binary")
    position = 8

    def number():
        nonlocal position
        value = shift = 0
        while True:
            byte = data[position]
            position += 1
            value |= (byte & 0x7F) << shift
            shift += 7
            if byte < 0x80:
                return value

    def name():
        nonlocal position
        size = number()
        position += size
        return data[position - size:position].decode()

    def limits():
        flags = number()
        number()
        if flags & 1:
            number()

    def value_type(imported):
        # The one-byte types: numbers, v128, funcref and externref.
        nonlocal position
        if not 0x6F <= data[position] <= 0x7F or 0x71 <= data[position] <= 0x7A:
            raise ValueError(f"import {imported} has a type this reader does not know")
        position += 1

    while position < len(data):
        section = data[position]
        position += 1
        end = number() + position
        if section != 2:
            position = end
            continue
        imports = []
        for _ in range(number()):
            imports.append(name() + "." + name())
            kind = data[position]
            position += 1
            if kind == 0:  # a function: its type
                number()
            elif kind == 1:  # a table: its element type and limits
                value_type(imports[-1])
                limits()
            elif kind == 2:  # a memory: its limits
                limits()
            elif kind == 3:  # a global: its value type and mutability
                value_type(imports[-1])
                position += 1
            elif kind == 4:  # a tag: its attribute and type
                position += 1
                number()
            else:
                raise ValueError(f"import {imports[-1]} has the unknown kind {kind}")
        return imports
    return []


OVERLAY = "include-overlay.json"

# The target's global operator new, written beside kernel.o as
# operator-new.cpp and compiled to operator-new.o, which --link links after
# kernel.o. Without exceptions, Eigen calls it only where an allocation failed
# (`throw_std_bad_alloc`), for a size no allocation can have. wasi-sdk 34's
# libc++abi.a (noeh) prints a message to standard error there, through libc's
# stdio, so a module that links its operator new imports WASI's fd_write,
# fd_seek, fd_close and clock_time_get; this one traps without a message.
OPERATOR_NEW = """\
// export.py: the global operator new of a WebAssembly module. It allocates
// with malloc, as libc++abi's does, and traps where no memory is left, where
// libc++abi's writes a message to stderr first. Weak: an object of the link
// that defines operator new replaces it.
extern "C" void *malloc(decltype(sizeof 0) size);

__attribute__((weak)) void *operator new(decltype(sizeof 0) size) {
  if (void *p = malloc(size ? size : 1))
    return p;
  __builtin_trap();
}
"""


def program(tool):
    """A tool as given, absolute when it names a path, so that it runs from any directory.

    A link keeps its own name: `tool_binaries` records it as `program`."""
    separators = {os.sep, os.altsep} - {None}
    return os.path.abspath(tool) if any(s in tool for s in separators) else tool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="new artifact directory")
    parser.add_argument("--clang", default="clang++")
    parser.add_argument("--opt", default="opt")
    parser.add_argument("--enzyme", required=True, type=Path)
    parser.add_argument("--enzyme-option", action="append", default=[], metavar="OPTION",
                        help="option of the Enzyme plugin, given to the opt run that loads it, "
                             "in the order given, such as "
                             "--enzyme-option=-enzyme-pool-allocations")
    parser.add_argument("--cbe", help="llvm-cbe, which writes kernel.c; required without --target")
    parser.add_argument("--define", action="append", default=[])
    parser.add_argument("--matvec", choices=["loop", "eigen", "blas"],
                        help="matrix-vector backend: loop by default for C export, Eigen for Wasm; "
                             "native BLAS requires CBLAS headers and linking a BLAS library")
    parser.add_argument("--isystem", action="append", default=[], type=Path,
                        help="system include directory of the translation unit, such as "
                             "the Boost headers an emitted ODE solve includes")
    target = parser.add_argument_group(
        "target", "Compile for another target and write its object kernel.o instead of C.")
    target.add_argument("--target", choices=["wasm32-wasip1"],
                        help="target triple; needs --sysroot")
    target.add_argument("--sysroot", type=Path,
                        help="the target's wasi-sdk sysroot (layout of wasi-sdk 34)")
    target.add_argument("--no-simd", action="store_true",
                        help="compile without WebAssembly's fixed-width SIMD (-msimd128), for an "
                             "engine without it, such as Safari before 16.4")
    target.add_argument("--link", metavar="NAME",
                        help="also link kernel.o and the --link-input files into the module "
                             "NAME in the output directory, without an entry point")
    target.add_argument("--wasm-ld", default="wasm-ld", help="the linker of --link")
    target.add_argument("--link-input", action="append", default=[], type=Path, metavar="FILE",
                        help="object or library linked after kernel.o and operator-new.o, "
                             "in the order given")
    target.add_argument("--export", action="append", default=[], metavar="SYMBOL",
                        help="symbol the module exports")
    target.add_argument("--link-flag", action="append", default=[], metavar="FLAG",
                        help="further linker argument, such as --link-flag=-zstack-size=8388608")
    args = parser.parse_args()
    if args.target and args.matvec == "blas":
        parser.error("--matvec blas requires a native CBLAS library")
    if args.target:
        if args.sysroot is None:
            parser.error("--target needs --sysroot")
        if args.cbe is not None:
            parser.error("--cbe writes C, which --target does not: leave it out")
        if args.link is None and (args.link_input or args.export or args.link_flag):
            parser.error("--link-input, --export and --link-flag need --link")
        if args.link is not None and (Path(args.link).name != args.link or args.link in (
                "translation-unit.ii", "primal.ll", "enzyme.ll", "optimized.ll", "kernel.o",
                "operator-new.cpp", "operator-new.o", "kernel.h", "commands.json",
                "manifest.json", OVERLAY) or args.link.endswith(".log")):
            parser.error(f"--link names a new file in the output directory, not {args.link!r}")
    else:
        if args.cbe is None:
            parser.error("--cbe is required without --target")
        if (args.sysroot or args.no_simd or args.link or args.link_input or args.export
                or args.link_flag or args.wasm_ld != "wasm-ld"):
            parser.error("--sysroot, --no-simd and the link options need --target")
    # The commands run in other directories than this one.
    args.clang, args.opt, args.wasm_ld = map(program, (args.clang, args.opt, args.wasm_ld))
    if args.cbe is not None:
        args.cbe = program(args.cbe)
    source = args.input.resolve(strict=True)
    enzyme = args.enzyme.resolve(strict=True)
    # Each include directory by its name in the overlay, in the order given.
    overlay = {}
    # The target's C++ library: wasi-sdk 34 keeps one libc++ per exception
    # model below include/<triple>, where clang 21 does not find either.
    # Kernels throw nothing, so they take the build without exceptions.
    # -msimd128 gives every function the simd128 target feature, so that the
    # default<O2> after the Enzyme pass vectorises the code, the derivative
    # included. The first two calls still pass -fno-vectorize and
    # -fno-slp-vectorize, so the Enzyme pass receives scalar IR. --no-simd
    # says -mno-simd128 rather than relying on Clang's default CPU.
    target_flags, cxx_target_flags = [], []
    if args.target:
        sysroot = args.sysroot.resolve(strict=True)
        libcxx = sysroot / "include" / args.target / "noeh" / "c++" / "v1"
        if not libcxx.is_dir():
            raise SystemExit(f"--sysroot {sysroot} has no {libcxx.relative_to(sysroot)}: "
                             "expected a wasi-sdk 34 sysroot for " + args.target)
        overlay["rk-sysroot"] = sysroot
        target_flags = ["--target=" + args.target, "--sysroot=rk-sysroot",
                        "-mno-simd128" if args.no_simd else "-msimd128"]
        cxx_target_flags = [*target_flags, "-nostdinc++", "-isystem",
                            str(Path("rk-sysroot", libcxx.relative_to(sysroot))), "-fno-exceptions"]
    link_inputs = [path.resolve(strict=True) for path in args.link_input]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    commands, directories = [], []

    def run(command, log, directory=output):
        commands.append(command)
        directories.append(str(directory))
        (output / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        with (output / log).open("w") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True,
                           cwd=directory)

    def digest(path):
        state = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                state.update(block)
        return state.hexdigest()

    input_digest = digest(source)
    # RK's gradient entries hand Enzyme their workspace's pool where the plugin
    # takes the caller's (packages/ReactiveKernelsCpp/src/cpp_gradient.jl, `RK_CPP_ENZYME_POOL`).
    defines = list(args.define)
    matvec_defines = {d.split("=", 1)[0] for d in defines} & {"RK_CPP_MATVEC_LOOP", "RK_CPP_MATVEC_BLAS"}
    if len(matvec_defines) > 1 or (args.matvec is not None and matvec_defines):
        parser.error("choose the matrix-vector backend once, with --matvec or --define")
    matvec = args.matvec or ("blas" if "RK_CPP_MATVEC_BLAS" in matvec_defines else
                            "loop" if "RK_CPP_MATVEC_LOOP" in matvec_defines or not args.target else "eigen")
    if args.target and matvec == "blas":
        parser.error("the BLAS matrix-vector backend requires a native CBLAS library")
    if not matvec_defines and matvec != "eigen":
        defines.append("RK_CPP_MATVEC_" + matvec.upper())
    if "-enzyme-pool-allocations=caller" in args.enzyme_option and "RK_CPP_ENZYME_POOL" not in defines:
        defines.append("RK_CPP_ENZYME_POOL")
    # Eigen's assertions (`eigen_assert`) call the C library's assert handler,
    # which wasi-libc writes to stderr with, so a module that keeps one
    # imports WASI functions. RK's runtime checks the sizes it passes Eigen
    # and returns their status, so the target compiles without them.
    if args.target and "EIGEN_NO_DEBUG" not in {d.split("=", 1)[0] for d in defines}:
        defines.append("EIGEN_NO_DEBUG")
    flags = ["-std=c++17", "-O2", "-fno-vectorize", "-fno-slp-vectorize",
             "-fno-unroll-loops", "-fno-builtin-fmax", "-fno-builtin-fmin"]
    # Retain the actual translation unit, including generated-source includes.
    # Compile that snapshot so later edits cannot change this run's input.
    isystem = [directory.resolve(strict=True) for directory in args.isystem]
    includes = []
    for index, directory in enumerate(isystem, 1):
        overlay[f"rk-isystem-{index}"] = directory
        includes += ["-isystem", f"rk-isystem-{index}"]
    # Clang names a header by the path it was found at: in line markers, in
    # __FILE__ and, for the input, in the IR's module name. A relative name in
    # the overlay is one below the working directory, and with
    # use-external-names off, clang names the header by it.
    overlay_flags = []
    if overlay:
        (output / OVERLAY).write_text(json.dumps({
            "version": 0, "case-sensitive": True, "use-external-names": False,
            "roots": [{"name": name, "type": "directory-remap", "external-contents": str(path)}
                      for name, path in overlay.items()]}, indent=2) + "\n")
        overlay_flags = ["-ivfsoverlay", str(output / OVERLAY)]
    run([args.clang, *cxx_target_flags, *flags, *["-D" + define for define in defines],
         *overlay_flags, *includes, "-E", "-C", source.name,
         "-o", str(output / "translation-unit.ii")], "preprocess.log", source.parent)
    if digest(source) != input_digest:
        raise RuntimeError("input source changed during preprocessing; retained translation-unit.ii records the actual compiler input")
    # Current llvm-cbe cannot lower llvm.{min,max}num. The flags above preserve
    # standard library calls with their NaN/signed-zero semantics.
    run([args.clang, *cxx_target_flags, *flags, "-S", "-emit-llvm",
         "translation-unit.ii", "-o", "primal.ll"], "clang.log")
    # `preserve-nvvm` makes the functions an Enzyme registration names
    # external while Enzyme reads them; `preserve-nvvm-end` gives them back
    # their own linkage. Without it, every exported file defines the runtime's
    # registered functions (rk_cpp::workspace_take, workspace_give) as strong
    # symbols, and two such files do not link together.
    run([args.opt, "-load-pass-plugin=" + str(enzyme), *args.enzyme_option,
         "-passes=preserve-nvvm,enzyme,preserve-nvvm-end", "-S",
         "primal.ll", "-o", "enzyme.ll"], "enzyme.log")
    if args.target:
        # A call through a declaration whose size_t is wider than the target's
        # passes a value the library function does not take; wasm-ld turns
        # every such call into a trap.
        for stage, culprit in (("primal.ll", "the translation unit"),
                               ("enzyme.ll", f"the Enzyme plugin {enzyme}")):
            ir = (output / stage).read_text()
            if mismatches := size_type_mismatches(ir):
                raise SystemExit(
                    f"refusing to compile {stage} for {args.target}: its size_t is "
                    f"i{pointer_bits(ir)}, but {culprit} uses C allocation functions with "
                    "another size type, and a link turns those calls into traps:\n" +
                    _describe_size_mismatches(mismatches))
    run([args.opt, "-passes=default<O2>", "-S", "enzyme.ll", "-o", "optimized.ll"],
        "optimize.log")
    if args.target:
        # The target's own code generator, in place of the C backend.
        run([args.clang, *target_flags, "-O2", "-c", "optimized.ll", "-o", "kernel.o"],
            "codegen.log")
        (output / "operator-new.cpp").write_text(OPERATOR_NEW)
        run([args.clang, *cxx_target_flags, *overlay_flags, "-std=c++17", "-O2", "-c",
             "operator-new.cpp", "-o", "operator-new.o"], "operator-new.log")
        product = "kernel.o"
    else:
        uses = long_double_uses((output / "optimized.ll").read_text())
        if uses:
            raise SystemExit(
                "refusing to export optimized.ll: it uses long double types, whose C "
                "representation differs between platforms (compute in double or float):\n" +
                "\n".join(f"  {kind}: {', '.join(owners)}" for kind, owners in uses.items()))
        run([args.cbe, "optimized.ll", "-o", "kernel.c"], "cbe.log")
        # LLVM IR does not carry source comments. Preserve the emitter's complete
        # third-party notices in the C source too, once per distinct notice even
        # when the translation unit includes several emitted kernels.
        notices = dict.fromkeys(re.findall(
            r"/\* RK_CPP_THIRD_PARTY_NOTICE\b.*?\*/",
            (output / "translation-unit.ii").read_text(), flags=re.DOTALL))
        if notices:
            kernel = output / "kernel.c"
            kernel.write_text("\n\n".join(notices) + "\n\n" + kernel.read_text())
        product = "kernel.c"
    # Kept in comments through preprocessing, from the very layout that emits
    # the entry point. Consumers include this header in a separate C unit;
    # llvm-cbe's internal type names are not part of the public interface.
    headers = dict.fromkeys(re.findall(
        r"/\* RK_CPP_C_HEADER\n(.*?)\*/",
        (output / "translation-unit.ii").read_text(), flags=re.DOTALL))
    artifacts = ["translation-unit.ii", "primal.ll", "enzyme.ll", "optimized.ll", product]
    if args.target:
        artifacts += ["operator-new.cpp", "operator-new.o"]
    if headers:
        (output / "kernel.h").write_text("\n".join(headers))
        artifacts.append("kernel.h")
    tools = [("clang", args.clang), ("opt", args.opt)]
    if args.link:
        # Recorded before the link and checked after it, so that the digests
        # name what was linked.
        link = {"module": args.link,
                "inputs": [{"path": str(path), "sha256": digest(path)} for path in link_inputs],
                "exports": args.export, "flags": args.link_flag}
        run([args.wasm_ld, "--no-entry", *["--export=" + name for name in args.export],
             *args.link_flag, "-o", args.link, "kernel.o", "operator-new.o",
             *map(str, link_inputs)], "link.log")
        if [{"path": str(path), "sha256": digest(path)} for path in link_inputs] != link["inputs"]:
            raise RuntimeError("a --link-input file changed during the link")
        # wasm-ld prints nothing on a clean link; show what it warned about.
        if warnings := (output / "link.log").read_text():
            print(warnings, end="", file=sys.stderr)
        # What a host passes to WebAssembly.instantiate: nothing when empty.
        link["imports"] = wasm_imports((output / args.link).read_bytes())
        artifacts.append(args.link)
        product = args.link
        tools.append(("wasm-ld", args.wasm_ld))
    if not args.target:
        tools.append(("cbe", args.cbe))
    versions = {}
    tool_binaries = {}
    for name, tool in tools:
        versions[name] = subprocess.check_output([tool, "--version"], text=True,
                                                  stderr=subprocess.STDOUT)
        binary = Path(shutil.which(tool)).resolve(strict=True)
        # `program` is the tool as the commands name it, which can be a link
        # (`/usr/bin/clang++-21`) to the binary whose bytes `path` digests.
        tool_binaries[name] = {"program": tool, "path": str(binary), "sha256": digest(binary)}
    manifest = {
        "input": str(source), "input_sha256": input_digest,
        "enzyme_plugin": str(enzyme), "enzyme_plugin_sha256": digest(enzyme),
        "enzyme_options": args.enzyme_option,
        "matvec_backend": matvec,
        "isystem": [str(directory) for directory in isystem],
    }
    if args.target:
        manifest |= {"target": args.target, "sysroot": str(sysroot),
                     "simd128": not args.no_simd}
        if args.link:
            manifest["link"] = link
    manifest |= {
        "versions": versions, "tool_binaries": tool_binaries, "commands": commands,
        "working_directories": directories,
        "artifacts": {name: digest(output / name)
                      for name in artifacts},
        "acceptance": ("Object and module export only; numerical, error and ABI checks are "
                       "separate." if args.target else
                       "Source export only; numerical, error, ABI and platform checks are separate."),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(output / product)


if __name__ == "__main__":
    main()
