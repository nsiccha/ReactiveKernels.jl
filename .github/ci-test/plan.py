# plan.py [--fetch]: reads request.toml and prints the jobs that it asks for as lines of $GITHUB_OUTPUT. A request that cannot run ends here, within seconds
# and before any package is compiled, with a line for each thing that is wrong with it.
#   --fetch takes the commits from GitHub. Without it they have to be in the local repository: so a request can be checked before it is sent.
import fnmatch, json, os, re, subprocess, sys, tomllib
HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = {"commit": "", "compare_with": "", "compare": "red", "julia": ["1.10"], "files": [], "alone": [], "jobs": 1, "at_once": 2, "minutes": 160, "packages": [], "extra": []}
MEASURES = re.compile(r"@elapsed|@belapsed|@benchmark|@timed|\btime_ns\(\)")
CORE = "ReactiveKernels"
# The packages that packages/Project.toml pins in a repository of their own, with the packages of this repository that they need. The plan cannot read
# their Project.toml: a pin whose [deps] name another package of this repository needs it here too.
PINNED = {"ReactiveKernelsPPL": {CORE, "ReactiveKernelsDistributionKernels"}}

class Refused(Exception): pass
def git(*args, check=True):
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    if check and r.returncode: raise Refused(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout if r.returncode == 0 else None

def fetched(name, fetch):
    "The full SHA of the commit that `name` stands for."
    if not name: return git("rev-parse", "HEAD").strip()
    if not re.fullmatch(r"[\w./-]+", name) or name.startswith("-"): raise Refused(f"`{name}` is no name of a commit")
    if fetch:
        r = subprocess.run(["git", "fetch", "--quiet", "--depth", "1", "origin", name], capture_output=True, text=True)
        if r.returncode: raise Refused(f"GitHub has no commit `{name}`. Name a branch, or the full SHA of a commit that some branch there holds. ({r.stderr.strip().splitlines()[-1]})")
        return git("rev-parse", "FETCH_HEAD").strip()
    sha = git("rev-parse", "--verify", "--quiet", f"{name}^{{commit}}", check=False)
    if sha is None: raise Refused(f"the local repository has no commit `{name}`")
    return sha.strip()

class Commit:
    "The files of a commit, read from git."
    def __init__(self, sha):
        self.sha, self.texts = sha, {}
        self.paths = set(git("ls-tree", "-r", "--name-only", sha, "--", "packages", "deps").split("\n"))
    def text(self, path):
        if path not in self.texts: self.texts[path] = git("show", f"{self.sha}:{path}") if path in self.paths else ""
        return self.texts[path]
    def packages(self): return {p.split("/")[1] for p in self.paths if re.fullmatch(r"packages/[^/]+/Project\.toml", p)}
class Folder(Commit):
    "The same of a checkout."
    def __init__(self, root): self.root = root; self.texts = {}
    def text(self, path):
        p = os.path.join(self.root, path); return open(p).read() if os.path.exists(p) else ""
    def packages(self): return {p for p in os.listdir(f"{self.root}/packages") if os.path.exists(f"{self.root}/packages/{p}/Project.toml")}

def runner(commit, name):
    "The runner that knows a test file: one that takes names, `plain` for a package whose runner takes none, or nothing."
    package, file = name.split("/"); tests = f"packages/{package}/test"
    runners = [r for r in (f"{tests}/runtests.jl", f"{tests}/run_nonallocating_integration.jl") if commit.text(r)]
    if not runners: return None
    if "run_files.jl" not in commit.text(runners[0]): return "plain"
    # The runner of another package names a file with its folder, as that of the PPL examples does the files that need the ODE solvers.
    return next((r for r in runners if re.search(rf'["/]{re.escape(file)}\.jl"', commit.text(r))), None) or \
        next((r for r in (f"packages/{p}/test/runtests.jl" for p in sorted(commit.packages() - {package})) if f'"../../{package}/test/{file}.jl"' in commit.text(r) and "run_files.jl" in commit.text(r)), None)

# Match character literals such as '#' and '"', leaving the adjoint in A' alone.
CHAR = r"""(?<![\w)\]}'"])'(?:\\.|[^'\\\n])'"""
CODE = re.compile(r'''#=|#[^\n]*|"""|"|```|`|[()]|''' + CHAR)
BLOCK = re.compile(r"#=|=#")

def without_comments(text):
    """Keep strings and commands, since a test can run the Julia code in them."""
    parts, stack = [], [CODE]
    start = pos = 0
    while match := stack[-1].search(text, pos):
        token, pos = match[0], match.end()
        if stack[-1] is not CODE:
            # Inside a literal, only escapes, interpolation and its delimiter matter.
            if token == "$(": stack.append(CODE)
            elif token[0] != "\\": stack.pop()
        elif token.startswith("#"):
            parts.append(text[start:match.start()])
            if token == "#=":
                depth = 1
                for mark in BLOCK.finditer(text, pos):
                    depth += 1 if mark[0] == "#=" else -1
                    if not depth:
                        pos = mark.end()
                        break
                else:
                    return text  # In doubt, keep all possible dependencies.
            start = pos
        elif token[0] in '"`':
            # Only ordinary Julia strings interpolate expressions.
            prefix = match.start() and re.match(r"\w", text[match.start() - 1])
            interpolate = r"|\$\(" if token[0] == '"' and not prefix else ""
            stack.append(re.compile(r"\\.|" + token + interpolate))
        elif len(stack) > 1:  # Parentheses within $(...).
            if token == "(": stack.append(CODE)
            if token == ")": stack.pop()
    parts.append(text[start:])
    return " ".join(parts) if len(stack) == 1 else text

def test_path(name):
    package, file = name.split("/")
    return f"packages/{package}/test/{file}.jl"

def texts_of(commit, name, *, comments=True):
    "The text of a test file and of every file of its folder that it names."
    path = test_path(name); tests = os.path.dirname(path); todo, seen, found = [path], set(), ""
    while todo:
        path = todo.pop()
        if path in seen: continue
        seen.add(path)
        text = commit.text(path)
        if not comments: text = without_comments(text) + "\n"
        found += text
        todo += [p for n in re.findall(r'"([\w./-]+\.jl)"', text) if (p := os.path.normpath(f"{tests}/{n}")) in commit.paths and os.path.basename(p) != "runtests.jl"]
    return found

# The core runner's _loads looks at using/import lists, including continued
# lines. A package name in a path or after a colon does not trigger its setup.
CORE_IMPORT = re.compile(r"^[ \t]*(?:using|import)\s(?:[^\n#:]*,[ \t]*\n)*[^\n#:]*\bReactiveKernels\w+", re.M)

def needed(commit, names, more):
    "The packages of the repository that these test files load, with those that they need themselves."
    here = commit.packages(); known = here | PINNED.keys(); todo = set(more) | {CORE}; found = set()
    tested = {n.split("/")[0] for n in names}
    for name in names:
        # A package whose runner runs one of the files brings what its own tests load.
        run = runner(commit, name) or ""
        if "/" in run: tested.add(run.split("/")[1])
        text = texts_of(commit, name, comments=False)
        loads = set(re.findall(r"\bReactiveKernels[A-Z]\w*", text))
        # Prepare what runtests.jl would otherwise develop while other files run.
        if run == f"packages/{CORE}/test/runtests.jl" and CORE_IMPORT.search(text):
            loads.add("ReactiveKernelsDistributionKernels")
        todo |= loads & known
    todo |= tested
    while todo:
        p = todo.pop(); found.add(p)
        project = tomllib.loads(commit.text(f"packages/{p}/Project.toml"))
        loads = set(project.get("deps", {})) | (set(project.get("targets", {}).get("test", [])) if p in tested else set())
        if p not in here: loads |= PINNED.get(p, set())
        todo |= loads & known - found
    return sorted(found)

def declared(commit, path):
    "A Project.toml without what a new version changes: its own number and the versions it asks of this repository's packages."
    project = tomllib.loads(commit.text(path)); project.pop("version", None)
    project["compat"] = {k: v for k, v in project.get("compat", {}).items() if not k.startswith("ReactiveKernels")}
    return project

def read_request(path):
    try: request = tomllib.load(open(path, "rb"))
    except tomllib.TOMLDecodeError as e: raise Refused(f"request.toml cannot be read: {e}")
    wrong = [f"`{k}` is no key of a request: {', '.join(KEYS)}" for k in request if k not in KEYS]
    wrong += [f"`{k}` has to be {'a whole number' if type(d) is int else 'a list' if type(d) is list else 'a text'}" for k, d in KEYS.items() if k in request and type(request[k]) is not type(d)]
    if wrong: raise Refused("\n".join(wrong))
    return {**KEYS, **request}

def plan(request, fetch=False):
    wrong = []; left = []; r = request
    def no(text): wrong.append(text)
    if r["compare"] not in ("red", "all"): no(f"compare = \"{r['compare']}\": it is \"red\" or \"all\"")
    for v in r["julia"]:
        if not (type(v) is str and re.fullmatch(r"1|pre|1\.\d+(\.\d+)?", v)): no(f"julia: {v!r} is no version; write \"1.10\", \"1.12\", \"1\" or \"pre\"")
    if not r["julia"] or len(set(map(str, r["julia"]))) != len(r["julia"]): no("julia: name each version once, and at least one")
    for key, most in (("jobs", 20), ("at_once", 4), ("minutes", 340)):
        if not 1 <= r[key] <= most: no(f"{key} = {r[key]}: from 1 to {most}")
    for e in r["extra"]:
        if not (type(e) is dict and set(e) == {"name", "run"} and all(type(x) is str and x.strip() for x in e.values())): no("extra: each step has a `name` and a `run`, and nothing else")
    for key in ("files", "alone", "packages"):
        for n in r[key]:
            if type(n) is not str: no(f"{key}: {n!r} is no text")
    if wrong: raise Refused("\n".join(wrong))
    change = Commit(fetched(r["commit"], fetch)); main = Commit(fetched(r["compare_with"], fetch)) if r["compare_with"] else None
    if main and all(git("rev-parse", f"{change.sha}:{d}") == git("rev-parse", f"{main.sha}:{d}") for d in ("packages", "deps")):
        no(f"nothing to compare: {change.sha[:12]} and {main.sha[:12]} have the same packages/ and deps/")
    def chosen(key):
        out = []
        for given in r[key]:
            name = given.removesuffix(".jl"); package, _, file = name.partition("/")
            if not file or "/" in file: no(f"{key}: `{given}` is not PACKAGE/test_file"); continue
            if package not in change.packages(): no(f"{key}: `{given}`: there is no package {package}"); continue
            tests = f"packages/{package}/test/"
            if "*" in file:
                found = sorted(p[len(tests):-3] for p in change.paths if fnmatch.fnmatchcase(p, f"{tests}{file}.jl") and "/" not in p[len(tests):] and os.path.basename(p).startswith("test_"))
                without = [f for f in found if not runner(change, f"{package}/{f}")]; found = [f for f in found if f not in without]
                texts = "".join(change.text(p) for p in change.paths if p.startswith(tests))
                inside = [f for f in without if f'{f}.jl"' in texts]; unknown = [f for f in without if f not in inside]
                if inside: left.append(f"`{given}`: {len(inside)} files are not named here, since other test files include them")
                if unknown: left.append(f"`{given}` leaves out what no runner and no test file names: {', '.join(unknown)}")
                if not found: no(f"{key}: no test file fits `{given}`")
                out += [f"{package}/{f}" for f in found if f"{package}/{f}" not in out]; continue
            if test_path(name) not in change.paths:
                near = [p[len(tests):-3] for p in sorted(change.paths) if p.startswith(tests + "test_") and file.removeprefix("test_")[:12] in p][:5]
                no(f"{key}: {change.sha[:12]} has no {tests}{file}.jl" + (f"; it has {', '.join(near)}" if near else "")); continue
            if not runner(change, name): no(f"{key}: no runner of {package} knows {file}.jl; add it to its list"); continue
            if name in out: no(f"{key}: `{name}` is named twice"); continue
            out.append(name)
        return out
    files, alone = chosen("files"), chosen("alone")
    alone += [f for f in files if f not in alone and MEASURES.search(texts_of(change, f))]; together = [f for f in files if f not in alone]
    if not files and not alone and not r["extra"] and not wrong: no("no file and no extra step is asked for")
    if (files or alone) and r["jobs"] > len(together) + len(alone): no(f"jobs = {r['jobs']} for {len(together) + len(alone)} files")
    for p in r["packages"]:
        if p not in change.packages(): no(f"packages: there is no package {p}")
    if wrong: raise Refused("\n".join(wrong))
    selected = together + alone
    packages = needed(change, selected, r["packages"])
    new = set()
    if main:
        # Even in red mode any file with a runner on both sides may run on both.
        shared = [f for f in selected if test_path(f) in main.paths and runner(main, f)]
        new = set(selected).difference(shared)
        packages = sorted(set(packages).union(needed(main, shared, [])))
        local = change.packages() | main.packages()
        for path in ["packages/Project.toml"] + [f"packages/{p}/Project.toml" for p in packages if p in local]:
            if path not in change.paths: no(f"{path} is missing on the change. One environment serves both commits, so test this one without compare_with")
            elif path not in main.paths: no(f"{path} is new. One environment serves both commits, so test this one without compare_with")
            elif (a := declared(change, path)) != (b := declared(main, path)):
                no(f"{path} declares other packages on the two commits ({', '.join(sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k)))}). One environment serves both, so test this one without compare_with")
    if wrong: raise Refused("\n".join(wrong))
    tests = []
    for julia in r["julia"]:
        for k in range(r["jobs"] if files or alone else 0):
            a, b = together[k::r["jobs"]], alone[(k - len(together)) % r["jobs"]::r["jobs"]]
            both = a + b; what = f"{len(both)} files" if len(both) > 1 else both[0]
            tests.append(dict(name=f"{what}{f', part {k + 1} of ' + str(r['jobs']) if r['jobs'] > 1 else ''}, Julia {julia}", id=f"{julia}-{k + 1}", julia=julia, files=a, alone=b, extra=-1,
                new=[f for f in both if f in new], jax=any("RK_JAX_PYTHON" in texts_of(change, f) or f.startswith("ReactiveKernelsJAX/") for f in both)))
    tests += [dict(name=f"{e['name']}, Julia {r['julia'][0]}", id=f"extra-{i + 1}", julia=r["julia"][0], files=[], alone=[], extra=i, new=[], jax="ReactiveKernelsJAX" in packages) for i, e in enumerate(r["extra"])]
    return dict(change=change.sha, main=main.sha if main else "", packages=" ".join(packages), environments=[dict(julia=v) for v in r["julia"]],
        tests=[t | dict(at_once=r["at_once"], minutes=r["minutes"]) for t in tests], compare=r["compare"] if main else ""), left

if __name__ == "__main__":
    try: found, left = plan(read_request(f"{HERE}/request.toml"), "--fetch" in sys.argv[1:])
    except Refused as e:
        for l in str(e).split("\n"): print(f"::error::{l}" if os.environ.get("GITHUB_ACTIONS") else f"WRONG REQUEST: {l}")
        sys.exit(1)
    print(f"TEST {found['change']}" + (f" beside {found['main']}, {'every file' if found['compare'] == 'all' else 'the files that fail'}" if found["main"] else ""))
    for t in found["tests"]: print(f"JOB {t['name']}: {' '.join(t['files'])}" + (f" | alone: {' '.join(t['alone'])}" if t["alone"] else "") + (f" | not on the other commit: {' '.join(t['new'])}" if t["new"] else ""))
    print(f"PACKAGES {found['packages']}")
    for l in left: print(f"NOTE: {l}")
    if "--fetch" not in sys.argv[1:]:
        for sha in filter(None, (found["change"], found["main"])):
            if git("merge-base", "--is-ancestor", sha, "HEAD", check=False) is None: print(f"NOTE: {sha} is no ancestor of this commit. The run only finds it if a branch on GitHub already holds it.")
    if out := os.environ.get("GITHUB_OUTPUT"):
        with open(out, "a") as f:
            for k, v in found.items(): f.write(f"{k}={v if type(v) in (str, int) else json.dumps(v)}\n")
