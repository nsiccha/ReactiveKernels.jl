# Does PINNED in plan.py name every package of this repository that a package pinned in a repository of its own needs? plan.py works without the network and cannot
# look. This reads [deps] at the commit that packages/Project.toml pins. kb-fleet.toml runs it before a landing, so that whoever moves the pin learns of a gap.
#   python3 -B .github/ci-test/check_pinned.py
import os, subprocess, sys, tempfile, tomllib
from plan import CORE, HERE, PINNED

def pinned_project(url, rev):
    "The Project.toml of the repository `url` at the commit `rev`."
    with tempfile.TemporaryDirectory() as d:
        git = lambda *a: subprocess.run(["git", "-C", d, *a], check=True, capture_output=True, text=True, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}).stdout
        git("init", "-q"); git("fetch", "-q", "--depth=1", url, rev)
        return tomllib.loads(git("show", "FETCH_HEAD:Project.toml"))

root = os.path.normpath(f"{HERE}/../../packages"); failed = False
with open(f"{root}/Project.toml", "rb") as f: sources = tomllib.load(f).get("sources", {})
for name, source in sources.items():
    if "url" not in source or not name.startswith(CORE): continue
    at = f"{name} at {source['rev']}"
    try: deps = pinned_project(source["url"], source["rev"]).get("deps", {})
    except subprocess.CalledProcessError as e:
        failed = True; print(f"UNKNOWN: cannot read the Project.toml of {at} from {source['url']}, so this says nothing about PINNED:\n{e.stderr.strip()}"); continue
    here = sorted(d for d in deps if os.path.exists(f"{root}/{d}/Project.toml")); missing = [d for d in here if d not in PINNED.get(name, ())]
    if missing: failed = True; print(f"MISSING: {at} needs {', '.join(missing)} of this repository. Add it to PINNED[\"{name}\"] in .github/ci-test/plan.py")
    else: print(f"ok: PINNED names what {at} needs of this repository: {', '.join(here)}")
sys.exit(failed)
