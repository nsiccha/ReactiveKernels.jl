#!/usr/bin/env python3
"""Vendor an exported kernel and its generated bindings into an R package.

Usage: vendor.py EXPORT_DIR PACKAGE_DIR --package NAME [--name rk]
           [--source FILE ...] [--licence NAME=PATH ...] [--root NAME=PATH ...]
           [--provenance JSON]
           [--tool-inventory TOML] [--verify-against PROVENANCE_JSON]

EXPORT_DIR is an `export.py` output directory with `kernel.h` (the input
included `cpp_source`'s header blocks). Its `kernel.c` and `kernel.h` are
checked against the export manifest and copied verbatim to
`src/<name>_kernel.c` and `src/<name>_kernel.h`; each `--source` (generated R
bindings and their registration, `cpp_r_bindings`, `cpp_r_registration`) is
copied to `src/` under its own file name. `inst/<name>/` receives the export
`manifest.json`, the third-party notices the exporter kept in `kernel.c`
(`NOTICE`), the licence texts (`licences/`: ReactiveKernels' own and each
`--licence`), and `provenance.json`.

The provenance records the ReactiveKernels version and commit (or, with
`--tool-inventory`, the inventory that `tool_inventory.py` wrote, after
checking that this script and `export.py` are its recorded bytes), the export's
input, plugin, tool and artifact digests and tool versions, the digest of every
vendored file and `--provenance`, a JSON object of the caller's own records
(for example the model commit).

Neither file ships a host path. In the vendored manifest and the provenance,
each path under a named root is written `${NAME}/rest`. The roots are:
- `export`, EXPORT_DIR;
- `input_dir` and `enzyme_plugin_dir`, the directories of the manifest's input
  and plugin;
- `<tool>_dir`, the directory of each tool as the commands name it (its
  `program`), and `<tool>_binary_dir`, that of the binary it resolves to;
- one for each `--root NAME=PATH`, such as an `export.py --isystem` directory.
Of roots naming the same directory, the first in that order is used. Any other
absolute path is refused, with each such path listed. The provenance keeps the
digest of the export's own manifest.

`--verify-against` compares a regeneration with an installed provenance and
writes nothing: payload digests, the export's input, plugin, tool and artifact
digests, tool versions and ReactiveKernels' identity must match. The vendored
manifest is compared by those fields, so relocated tools are allowed. The
artifacts name no directory `export.py` is given, so the regeneration may also
put the input, the export and an `--isystem` directory elsewhere.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tomllib

HERE = Path(__file__).resolve().parent
RK_ROOT = HERE.parents[1]
NOTICE = re.compile(rb"/\* RK_CPP_THIRD_PARTY_NOTICE\b.*?\*/", re.DOTALL)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


# An absolute path in a string: after a delimiter or at the start (`/usr/...`,
# `-flag=/x`, `InstalledDir: /x`), a short flag's argument (`-I/x`), or a
# drive (`C:\\x`). A URL's `//` is not one.
ABSOLUTE = re.compile(r"(?<![^\s=:,;(\[\"'])/[^\s/]|^-[A-Za-z]/|(?<![\w])[A-Za-z]:[\\/]")
ROOT_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def path_roots(manifest, export, named):
    """The (name, directory) roots of the export's host paths, in precedence order."""
    roots = list(named)
    roots.append(("export", str(export)))
    for field in ("input", "enzyme_plugin"):
        if field in manifest:
            roots.append((f"{field}_dir", str(Path(manifest[field]).parent)))
    tools = manifest.get("tool_binaries", {})
    for name, tool in tools.items():
        program = Path(tool.get("program", tool["path"]))
        if program.is_absolute():
            roots.append((f"{name}_dir", str(program.parent)))
    for name, tool in tools.items():
        roots.append((f"{name}_binary_dir", str(Path(tool["path"]).parent)))
    unique = {}
    for name, directory in roots:
        # The filesystem root names no directory of its own: a path there is
        # refused rather than written as ${NAME}.
        if Path(directory).parent != Path(directory):
            unique.setdefault(directory, name)
    return sorted(unique.items(), key=lambda root: -len(root[0]))


def portable(value, roots):
    """`value` (JSON) with each path under a root written `${NAME}/rest`."""
    if isinstance(value, dict):
        return {key: portable(item, roots) for key, item in value.items()}
    if isinstance(value, list):
        return [portable(item, roots) for item in value]
    if not isinstance(value, str):
        return value
    for directory, name in roots:
        # The root itself or a path below it, not a longer sibling name.
        value = re.sub(re.escape(directory) + r"(?=/|$|[^\w.+@-])",
                       lambda _: "${" + name + "}", value)
    return value


def host_paths(value):
    """The strings in `value` (JSON) that hold an absolute path."""
    if isinstance(value, dict):
        return [s for key, item in value.items() for s in host_paths(key) + host_paths(item)]
    if isinstance(value, list):
        return [s for item in value for s in host_paths(item)]
    if isinstance(value, str):
        return [line for line in value.splitlines() if ABSOLUTE.search(line)]
    return []


def reactivekernels_identity(inventory_path):
    version = tomllib.loads((RK_ROOT / "packages" / "ReactiveKernels" / "Project.toml").read_text())["version"]
    tools = {name: file_sha(HERE / name) for name in ("export.py", "vendor.py")}
    identity = {"version": version, "tools": tools}
    if inventory_path is not None:
        inventory_bytes = Path(inventory_path).read_bytes()
        inventory = tomllib.loads(inventory_bytes.decode())
        package = inventory["packages"]["ReactiveKernels"]
        if package["version"] != version:
            raise SystemExit(f"tool inventory records ReactiveKernels {package['version']}, this is {version}")
        for name, digest in tools.items():
            recorded = package["files"].get(f"benchmark/cpp_export/{name}")
            if recorded != digest:
                raise SystemExit(f"benchmark/cpp_export/{name} differs from the tool inventory")
        identity.update(commit=inventory["commit"], tool_inventory_sha256=sha(inventory_bytes))
        return identity
    try:
        commit = subprocess.check_output(["git", "-C", str(RK_ROOT), "rev-parse", "HEAD"],
                                         text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "-C", str(RK_ROOT), "status", "--porcelain"],
                                             text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    identity.update(commit=commit, dirty=dirty)
    return identity


def plan(args):
    """Return {package-relative path: bytes} and the provenance, without writing."""
    export = args.export.resolve(strict=True)
    manifest_bytes = (export / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    named = []
    for spec in args.root:
        name, sep, path = spec.partition("=")
        if (not sep or not ROOT_NAME.fullmatch(name) or not Path(path).is_absolute()
                or name in dict(named)):
            raise SystemExit(f"--root takes a new NAME=ABSOLUTE_PATH, got {spec!r}")
        named.append((name, str(Path(path))))
    roots = path_roots(manifest, export, named)
    manifest = portable(manifest, roots)
    files = {}
    for artifact in ("kernel.c", "kernel.h"):
        path = export / artifact
        if not path.is_file():
            raise SystemExit(f"{path} is missing: export a unit that includes cpp_source's header blocks")
        data = path.read_bytes()
        if manifest["artifacts"].get(artifact) != sha(data):
            raise SystemExit(f"{artifact} differs from the export manifest")
        files[f"src/{args.name}_{artifact}"] = data
    for source in args.source:
        source = Path(source)
        destination = f"src/{source.name}"
        if destination in files:
            raise SystemExit(f"two vendored sources are named {source.name}")
        files[destination] = source.read_bytes()
    inst = f"inst/{args.name}"
    files[f"{inst}/manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    notices = list(dict.fromkeys(NOTICE.findall(files[f"src/{args.name}_kernel.c"])))
    if notices:
        files[f"{inst}/NOTICE"] = b"\n\n".join(notices) + b"\n"
    licences = {"ReactiveKernels": RK_ROOT / "LICENSE"}
    for spec in args.licence:
        name, sep, path = spec.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z0-9._-]+", name) or name in licences:
            raise SystemExit(f"--licence takes a new NAME=PATH, got {spec!r}")
        licences[name] = Path(path)
    for name, path in licences.items():
        files[f"{inst}/licences/{name}-LICENSE.txt"] = Path(path).read_bytes()
    consumer = json.loads(Path(args.provenance).read_text()) if args.provenance else None
    provenance = {
        "generator": "ReactiveKernels benchmark/cpp_export/vendor.py",
        "package": args.package,
        "name": args.name,
        "reactivekernels": reactivekernels_identity(args.tool_inventory),
        "export": {
            "manifest_sha256": sha(manifest_bytes),
            "input_sha256": manifest["input_sha256"],
            "enzyme_plugin_sha256": manifest["enzyme_plugin_sha256"],
            "versions": manifest["versions"],
            "tool_sha256": {name: tool["sha256"] for name, tool in manifest["tool_binaries"].items()},
            "artifacts": manifest["artifacts"],
        },
        "files": {path: sha(data) for path, data in sorted(files.items())},
        "consumer": consumer,
    }
    unrooted = list(dict.fromkeys(host_paths(manifest) + host_paths(provenance)))
    if unrooted:
        raise SystemExit("the vendored manifest or provenance would ship host paths that no root "
                         "covers; name each one's directory with --root NAME=PATH:\n" +
                         "\n".join(f"  {line}" for line in unrooted))
    files[f"{inst}/provenance.json"] = (json.dumps(provenance, indent=2) + "\n").encode()
    return files, provenance


def verify(provenance, expected):
    differences = []
    # The vendored manifest records the export's commands, whose roots can
    # differ between hosts. Compare its semantic fields below, while still
    # recording its exact digest above.
    payload = lambda record: {p: d for p, d in record["files"].items()
                              if p != f"inst/{record.get('name', 'rk')}/manifest.json"}
    if payload(provenance) != payload(expected):
        differences.append("files")
    for key in ("package", "name", "consumer"):
        if provenance[key] != expected.get(key):
            differences.append(key)
    for key in ("input_sha256", "enzyme_plugin_sha256", "versions", "tool_sha256", "artifacts"):
        if provenance["export"][key] != expected["export"].get(key):
            differences.append(f"export.{key}")
    for key in ("version", "commit", "tools"):
        if provenance["reactivekernels"].get(key) != expected["reactivekernels"].get(key):
            differences.append(f"reactivekernels.{key}")
    if differences:
        raise SystemExit("regeneration differs in " + ", ".join(differences))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", type=Path, help="export.py output directory")
    parser.add_argument("package_dir", type=Path, help="R package root (holds DESCRIPTION)")
    parser.add_argument("--package", required=True, help="the R package's name")
    parser.add_argument("--name", default="rk", help="file prefix in src/ and directory in inst/")
    parser.add_argument("--source", action="append", default=[], help="generated source for src/")
    parser.add_argument("--licence", action="append", default=[], help="NAME=PATH licence text")
    parser.add_argument("--root", action="append", default=[],
                        help="NAME=PATH: write host paths below PATH as ${NAME}/...")
    parser.add_argument("--provenance", help="JSON file of the caller's own provenance records")
    parser.add_argument("--tool-inventory", help="tool_inventory.py record of this checkout")
    parser.add_argument("--verify-against", type=Path,
                        help="compare with an installed provenance.json; write nothing")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", args.name):
        raise SystemExit(f"invalid --name {args.name!r}")
    package_dir = args.package_dir.resolve(strict=True)
    description = (package_dir / "DESCRIPTION").read_text()
    if not re.search(rf"^Package:\s*{re.escape(args.package)}\s*$", description, re.MULTILINE):
        raise SystemExit(f"{package_dir}/DESCRIPTION does not name the package {args.package}")
    files, provenance = plan(args)
    if args.verify_against is not None:
        verify(provenance, json.loads(args.verify_against.read_text()))
        print("VENDOR_VERIFY_PASS", len(provenance["files"]), "files")
        return
    for relative, data in files.items():
        destination = package_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    print("vendored", len(files), "files into", package_dir)
    for relative in files:
        print(" ", relative)


if __name__ == "__main__":
    main()
