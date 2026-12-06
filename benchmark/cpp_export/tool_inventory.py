#!/usr/bin/env python3
"""Record a clean ReactiveKernels checkout, for generation on hosts without Git.

Usage: tool_inventory.py RK_ROOT OUTPUT_TOML [--package NAME=SUBDIRECTORY ...]

The inventory names the checkout's commit and, for the root package and each
nested package (by default every `packages/*` with a Project.toml), its version
and the SHA-256 of every tracked file below it, keyed by its path relative to
that package's root. A generation step reads the inventory to check that the
emitting packages, `export.py` and `vendor.py` are the recorded bytes before
and after it runs (`vendor.py --tool-inventory`).
"""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tomllib


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--package", action="append", default=[],
                        help="NAME=SUBDIRECTORY of a package to record; may be repeated "
                             "(default: the root package and every nested packages/* one)")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)

    def git(*command):
        return subprocess.check_output(["git", "-C", str(root), *command])

    if git("status", "--porcelain").strip():
        raise SystemExit("tool checkout must be clean")
    commit = git("rev-parse", "HEAD").decode().strip()
    files = git("ls-files", "-z").decode().split("\0")[:-1]
    if args.package:
        packages = [tuple(spec.split("=", 1)) for spec in args.package]
        if any(len(p) != 2 for p in packages):
            raise SystemExit("--package takes NAME=SUBDIRECTORY")
    else:
        packages = [(tomllib.loads((root / "Project.toml").read_text())["name"], "")]
        for project in sorted(root.glob("packages/*/Project.toml")):
            if str(project.relative_to(root)) in files:
                packages.append((tomllib.loads(project.read_text())["name"],
                                 str(project.parent.relative_to(root))))
    lines = [f'commit = "{commit}"']
    for name, subdirectory in packages:
        prefix = subdirectory.strip("/") + "/" if subdirectory.strip("/") else ""
        project = tomllib.loads((root / prefix / "Project.toml").read_text())
        if project.get("name") != name:
            raise SystemExit(f"{prefix or '.'}/Project.toml names {project.get('name')}, not {name}")
        lines += [f"\n[packages.{name}]", f'version = "{project["version"]}"',
                  f"\n[packages.{name}.files]"]
        for file in files:
            if not file.startswith(prefix):
                continue
            relative = file[len(prefix):]
            # TOML literal strings keep the tracked path exactly.
            if "'" in relative or "\n" in relative:
                raise SystemExit(f"unsupported tracked path: {relative!r}")
            digest = hashlib.sha256((root / file).read_bytes()).hexdigest()
            lines.append(f"'{relative}' = '{digest}'")
    args.output.write_text("\n".join(lines) + "\n")
    print("recorded ReactiveKernels source inventory", commit, len(files), "files,",
          ", ".join(name for name, _ in packages))


if __name__ == "__main__":
    main()
