#!/usr/bin/env python3
"""Install and check a built R package with network and compilers blocked.

Usage: check_binary.py ARCHIVE INSTALLED_PACKAGE OUTPUT --package NAME
           --check SCRIPT [--input FILE ...] [--block PATH ...] [--timeout SECS]

ARCHIVE is a binary package (`R CMD INSTALL --build`) and INSTALLED_PACKAGE the
installation it was built from; their `libs/NAME.so` must be identical. Inside
a bubblewrap sandbox with its own network namespace, where every C, C++ and
Fortran compiler, `make`, CMake, Julia, LLVM and llvm-cbe on PATH (and each
`--block` path, such as the Enzyme plugin) is replaced by a program that
fails, the archive is installed into a new library and `Rscript --vanilla
SCRIPT INPUT...` runs against it. The existing R libraries supply the
package's dependencies read-only; only the new library may supply NAME.

The sandbox first checks its controls: each blocked program fails, the
network namespace is not the host's, and a local server the host started is
unreachable. `strace` records every program the install and check execute,
and none may be a blocked one. OUTPUT (a new directory) keeps the logs, the
execution trace and `receipt.json`; the last line printed is
`BINARY_ISOLATION_PASS <libs/NAME.so sha256>`. After a failure the ends of the
logs are printed instead.
"""
import argparse
import hashlib
import http.server
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socketserver
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request

COMMANDS = {
    "gcc", "cc", "g++", "c++", "clang", "clang++", "gfortran", "make", "gmake",
    "cmake", "ninja", "julia", "opt", "llc", "llvm-cbe", "stanc", "stanc3",
}
COMMANDS.update(f"{name}-{version}" for name in ("clang", "clang++", "opt", "llc", "gcc", "g++")
                for version in (13, 14, 15, 18, 19, 20, 21, 22))


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def show_logs(out, lines=30):
    for name in ("isolation.log", "blocked-tools.log", "binary-install.log",
                 "library-selection.log", "check.log"):
        path = out / name
        if path.is_file() and (text := path.read_text(errors="replace").splitlines()):
            print(f"--- the end of {name}", *text[-lines:], sep="\n", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive", type=Path)
    parser.add_argument("installed_package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--package", required=True)
    parser.add_argument("--check", type=Path, required=True, help="R script run after install")
    parser.add_argument("--input", type=Path, action="append", default=[],
                        help="file passed to the check script, in order")
    parser.add_argument("--block", type=Path, action="append", default=[],
                        help="additional generator or plugin path to hide")
    parser.add_argument("--timeout", type=float, default=600)
    options = parser.parse_args()
    package = options.package
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9.]*", package):
        raise SystemExit(f"invalid R package name {package!r}")
    archive = options.archive.resolve(strict=True)
    installed = options.installed_package.resolve(strict=True)
    out = options.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "library").mkdir()
    (out / "inputs").mkdir()
    library = f"libs/{package}.so"
    with tarfile.open(archive) as source:
        description = source.extractfile(f"{package}/DESCRIPTION").read().decode()
        if "\nBuilt:" not in description:
            raise SystemExit("ARCHIVE is not a binary package")
        built = source.extractfile(f"{package}/{library}").read()
    if hashlib.sha256(built).hexdigest() != sha(installed / library):
        raise SystemExit(f"the archive's {library} differs from the installed package's")
    work_archive = f"{package}-binary.tar.gz"
    shutil.copyfile(archive, out / work_archive)
    shutil.copyfile(options.check, out / "check.R")
    inputs = []
    for path in options.input:
        name = Path(path).name
        if name in inputs:
            raise SystemExit(f"two inputs are named {name}")
        shutil.copyfile(path, out / "inputs" / name)
        inputs.append(name)
    block = out / "blocked-tool"
    block.write_text('#!/bin/sh\nprintf "blocked %s\\n" "$0" >> /tmp/work/blocked-tools.log\nexit 97\n')
    block.chmod(0o755)
    blocked = {str(Path(path).resolve()) for name in COMMANDS if (path := shutil.which(name))}
    blocked.update(str(p.resolve(strict=True)) for p in options.block)
    (out / "blocked-paths.json").write_text(json.dumps(sorted(blocked)))
    (out / "compiler-disabled.Makevars").write_text("".join(
        f"{name} = /tmp/work/blocked-tool\n" for name in
        ("CC", "CC17", "CC23", "CXX", "CXX11", "CXX14", "CXX17", "CXX20", "CXX23", "FC", "F77")))
    (out / "controls.py").write_text('''from pathlib import Path
import json, os, socket, subprocess
paths = json.loads(Path('/tmp/work/blocked-paths.json').read_text())
for path in paths:
    result = subprocess.run([path, '--version'], capture_output=True)
    assert result.returncode == 97, (path, result.returncode)
namespace = os.readlink('/proc/self/ns/net')
assert namespace != os.environ['RK_HOST_NETNS']
try:
    s = socket.create_connection(('127.0.0.1', int(os.environ['RK_HOST_PORT'])), timeout=2)
except OSError:
    pass
else:
    s.close()
    raise AssertionError('isolated process reached the host network control')
Path('/tmp/work/controls.json').write_text(json.dumps({
    'status': 'PASS', 'blocked_paths': paths, 'network_namespace': namespace,
    'host_namespace': os.environ['RK_HOST_NETNS']}))
''')
    quoted_inputs = " ".join(shlex.quote(f"/tmp/work/inputs/{name}") for name in inputs)
    (out / "install_and_check.sh").write_text(f'''#!/bin/sh
set -eu
R CMD INSTALL --library=/tmp/work/library /tmp/work/{work_archive} > /tmp/work/binary-install.log 2>&1
Rscript --vanilla -e 'stopifnot(find.package("{package}") == "/tmp/work/library/{package}")' \\
  > /tmp/work/library-selection.log 2>&1
Rscript --vanilla /tmp/work/check.R {quoted_inputs} > /tmp/work/check.log 2>&1
''')
    (out / "isolation.sh").write_text('''#!/bin/sh
set -eu
python3 /tmp/work/controls.py
strace -f -qq -s 512 -e trace=execve -o /tmp/work/package-exec.log /bin/sh /tmp/work/install_and_check.sh
''')

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"binary isolation network control")

        def log_message(self, *_):
            pass

    server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    assert urllib.request.urlopen(f"http://127.0.0.1:{port}", timeout=2).read()
    dependencies = subprocess.check_output(
        ["Rscript", "--vanilla", "-e", 'cat(.libPaths(), sep="\\n")'], text=True).splitlines()
    command = ["bwrap", "--die-with-parent", "--unshare-net", "--ro-bind", "/", "/",
               "--proc", "/proc", "--dev-bind", "/dev", "/dev", "--tmpfs", "/tmp",
               "--bind", str(out), "/tmp/work", "--chdir", "/tmp/work"]
    for path in sorted(blocked):
        command += ["--ro-bind", str(block), path]
    env = {
        "R_LIBS_USER": ":".join(["/tmp/work/library", *dependencies]),
        "R_LIBS_SITE": "/nonexistent", "R_PROFILE_USER": "/dev/null",
        "R_ENVIRON_USER": "/dev/null",
        "R_MAKEVARS_USER": "/tmp/work/compiler-disabled.Makevars",
        "R_MAKEVARS_SITE": "/tmp/work/compiler-disabled.Makevars",
        "CC": "/tmp/work/blocked-tool", "CXX": "/tmp/work/blocked-tool",
        "MAKE": "/tmp/work/blocked-tool", "PATH": "/usr/bin:/bin",
        "RK_HOST_NETNS": os.readlink("/proc/self/ns/net"), "RK_HOST_PORT": str(port),
    }
    for key, value in env.items():
        command += ["--setenv", key, value]
    command += ["/bin/sh", "/tmp/work/isolation.sh"]
    receipt = {"status": "RUNNING", "package": package, "command": command,
               "archive_sha256": sha(archive), "check_sha256": sha(options.check),
               "inputs": {name: sha(out / "inputs" / name) for name in inputs},
               "dependency_libraries": dependencies}
    started = time.monotonic()
    try:
        with (out / "isolation.log").open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=options.timeout)
        receipt["exit_code"] = result.returncode
        result.check_returncode()
        receipt["controls"] = json.loads((out / "controls.json").read_text())
        executions = re.findall(r'execve\("([^"]+)"', (out / "package-exec.log").read_text())
        forbidden_names = COMMANDS | {"blocked-tool", "cc1", "cc1plus"}
        forbidden = [p for p in executions if p in blocked or Path(p).name in forbidden_names]
        if forbidden:
            raise AssertionError(f"blocked programs ran: {forbidden}")
        receipt["executed_programs"] = sorted(set(executions))
        receipt["shared_library_sha256"] = sha(out / "library" / package / library)
        if receipt["shared_library_sha256"] != sha(installed / library):
            raise AssertionError("the isolated installation's library differs from the installed one")
        receipt["status"] = "PASS"
    except BaseException as error:
        receipt.update(status="FAIL", error=repr(error))
        show_logs(out)
        raise
    finally:
        server.shutdown()
        server.server_close()
        receipt["seconds"] = time.monotonic() - started
        (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("BINARY_ISOLATION_PASS", receipt["shared_library_sha256"])


if __name__ == "__main__":
    main()
