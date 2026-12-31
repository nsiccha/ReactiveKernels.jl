# plan.py, run.py and check_pinned.py on a small repository made here, with a stand-in for Julia that prints what one_side.jl prints.
#   python3 -B .github/ci-test/test_request.py
import json, os, shutil, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); failed = 0; done = 0
def check(what, good, seen=""):
    global failed, done
    done += 1; failed += not good; print(("ok  " if good else "BAD ") + what + ("" if good else f"\n{seen}"))
JULIA = r'''#!/usr/bin/env python3
import os, sys, time
file = sys.argv[-1][:-3]; side = os.path.basename(os.getcwd()); name = f"packages/ReactiveKernels/test/{file}.jl"; text = open(name).read(); log = os.environ["CALLS"]
open(log, "a").write(f"start {side} {file} {time.time()}\n"); open(log + ".args", "a").write(" ".join(sys.argv) + "\n"); time.sleep(0.4)
bad = "FAILS" in text; print(f"TEST_FILE queued {name}\nTEST_FILE start {name}")
if bad: print(f"toy: Test Failed at /x/{file}.jl:7\n  Expression: f(1) == 2\n   Evaluated: {3} == 2\n\nStacktrace:")
print(f"TEST_FILE {'failed' if bad else 'passed'} {name} 0.4 s")
print(f"LOADED {file}.jl: Enzyme v0.13.239 from /depot/Enzyme/a, EnzymeCore v0.8.31 from /depot/EnzymeCore/b, ReactiveKernels v0.2.1 from {os.getcwd()}/packages/ReactiveKernels")
open(os.environ["SETS"], "w").write(f" | passed 0 failed 0 error 0 broken 0\ntoy | passed 5 failed {int(bad)} error 0 broken 0\n")
print(f"SETS end: 2 test sets, {int(bad)} checks failed; environment unchanged"); open(log, "a").write(f"end {side} {file} {time.time()}\n"); sys.exit(bad)
'''
with tempfile.TemporaryDirectory() as d:
    repo, tests = f"{d}/repo", f"{d}/repo/packages/ReactiveKernels/test"
    git = lambda *a: subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True, text=True).stdout.strip()
    def put(path, text): os.makedirs(os.path.dirname(f"{repo}/{path}"), exist_ok=True); open(f"{repo}/{path}", "w").write(text)
    def commit(what): git("add", "-A"); git("commit", "-qm", what); return git("rev-parse", "HEAD")
    def request(text): shutil.copytree(HERE, f"{repo}/.github/ci-test", dirs_exist_ok=True); put(".github/ci-test/request.toml", text)
    def planned(text, *args):
        request(text); out = f"{d}/out"; open(out, "w").close()
        r = subprocess.run([sys.executable, "-B", ".github/ci-test/plan.py", *args], cwd=repo, env={**os.environ, "GITHUB_OUTPUT": out}, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr, dict(l.split("=", 1) for l in open(out).read().splitlines())
    os.makedirs(repo); git("init", "-q", "-b", "main"); core = "packages/ReactiveKernels"
    put(f"{core}/Project.toml", 'name = "ReactiveKernels"\nversion = "0.2.1"\n[deps]\nA = "1"\n'); put("packages/Project.toml", ""); put("deps/x.jl", "")
    names = ["test_a", "test_b", "test_both_red", "test_time"]
    listed = lambda names: "include(\"run_files.jl\")\n" + "\n".join(f'"{n}.jl",' for n in names)
    put(f"{core}/test/runtests.jl", listed(names)); put(f"{core}/test/test_unlisted.jl", "")
    for n in names: put(f"{core}/test/{n}.jl", {"test_both_red": "FAILS", "test_time": "@elapsed f()"}.get(n, ""))
    old = commit("main"); put(f"{core}/Project.toml", 'name = "ReactiveKernels"\nversion = "0.2.2"\n[deps]\nA = "1"\n[compat]\nReactiveKernelsJAX = "0.2"\n')
    put(f"{core}/test/runtests.jl", listed([*names, "test_new"])); put(f"{core}/test/test_new.jl", ""); put(f"{core}/test/test_b.jl", "FAILS"); new = commit("change")
    put(f"{core}/Project.toml", 'name = "ReactiveKernels"\nversion = "0.2.2"\n[deps]\nA = "1"\nB = "2"\n'); other = commit("another dependency")
    F = lambda *n: "files = " + json.dumps([f"ReactiveKernels/{x}" for x in n]) + "\n"; C = f'commit = "{new}"\ncompare_with = "{old}"\n'
    for what, text, says in (
        ("no such commit", 'commit = "' + "1" * 40 + '"\n' + F("test_a"), "no commit"), ("a commit that is an option", 'commit = "--all"\n' + F("test_a"), "no name of a commit"),
        ("no such file", F("test_ab"), "has no packages/ReactiveKernels/test/test_ab.jl"), ("a file no runner lists", F("test_unlisted"), "no runner"), ("a pattern without a file", F("test_z*"), "no test file fits"),
        ("no such package", 'files = ["Nope/test_a"]', "there is no package Nope"), ("no package named", 'files = ["test_a"]', "is not PACKAGE/test_file"), ("a file named twice", F("test_a", "test_a"), "named twice"),
        ("nothing asked for", "", "no file and no extra step"), ("the same commit twice", f'commit = "{old}"\ncompare_with = "{old}"\n' + F("test_a"), "nothing to compare"),
        ("other dependencies", f'commit = "{other}"\ncompare_with = "{old}"\n' + F("test_a"), "declares other packages on the two commits (deps)"), ("an unknown key", "file = []", "`file` is no key"),
        ("another type", 'files = "x"', "has to be a list"), ("no TOML", "files = [", "cannot be read"), ("no such Julia", 'julia = ["1.x"]\n' + F("test_a"), "is no version"), ("more jobs than files", "jobs = 2\n" + F("test_a"), "jobs = 2 for 1 files"),
        ("an empty step", '[[extra]]\nname = "x"\nrun = ""', "each step has")):
        code, text, out = planned(text); check(f"refused: {what}", code == 1 and says in text and not out and "Traceback" not in text, text)
    code, text, out = planned(C + 'julia = ["1.10", "1"]\njobs = 2\n' + F("test_*"))
    jobs = json.loads(out["tests"]); check("a pattern, two jobs, two versions", code == 0 and [j["files"] + j["alone"] for j in jobs[:2]] == [["ReactiveKernels/test_a", "ReactiveKernels/test_both_red", "ReactiveKernels/test_time"], ["ReactiveKernels/test_b", "ReactiveKernels/test_new"]] and len(jobs) == 4, text)
    check("a file that measures times has the machine to itself", jobs[0]["alone"] == ["ReactiveKernels/test_time"], jobs[0]); check("a new file is known as one", jobs[1]["new"] == ["ReactiveKernels/test_new"], jobs[1])
    check("each job and version has its own name", len({j["id"] for j in jobs}) == 4 and not any("/" in j["id"] for j in jobs), jobs); check("one environment for each version", [e["julia"] for e in json.loads(out["environments"])] == ["1.10", "1"], out)
    code, text, out = planned('[[extra]]\nname = "x"\nrun = "echo A STEP $ENV_CHANGE; false; echo NOT HERE"'); check("only a step of its own", code == 0 and len(json.loads(out["tests"])) == 1, text); step = json.loads(out["tests"])[0]
    git("remote", "add", "origin", repo); git("branch", "there", old); code, text, out = planned('commit = "there"\n' + F("test_a"), "--fetch"); check("a branch of the remote", code == 0 and out["change"] == old, text)
    code, text, out = planned('commit = "nowhere"\n' + F("test_a"), "--fetch"); check("refused: a branch that the remote does not have", code == 1 and "GitHub has no commit `nowhere`" in text, text)
    # A file that only the runner of another package names, one that another file includes, and one that nobody names.
    put("packages/Other/Project.toml", 'name = "Other"\n[extras]\nSolver = "1"\n[targets]\ntest = ["ReactiveKernelsHelp"]\n'); put("packages/ReactiveKernelsHelp/Project.toml", 'name = "ReactiveKernelsHelp"\n')
    put("packages/Other/test/runtests.jl", 'include("../../ReactiveKernels/test/run_files.jl")\n"../../ReactiveKernels/test/test_far.jl",'); put(f"{core}/test/test_far.jl", "")
    put(f"{core}/test/test_inner.jl", ""); put(f"{core}/test/test_a.jl", 'include("test_inner.jl")'); far = commit("a file of another runner")
    code, text, out = planned(f'commit = "{far}"\n' + F("test_far")); check("the runner of another package, with what its tests load", code == 0 and out["packages"] == "Other ReactiveKernels ReactiveKernelsHelp", text + str(out))
    code, text, out = planned(f'commit = "{far}"\n' + F("test_*")); check("a pattern says what it leaves out", code == 0 and "ReactiveKernels/test_far" in out["tests"] and "1 files are not named here" in text and "names: test_unlisted" in text, text)
    # Only dependency discovery ignores Julia comments, including references to other files.
    put(f"{core}/test/test_a.jl", '''# using ReactiveKernelsPPL
x = A'#' ReactiveKernelsHelp
include("test_inner.jl") # include("unused.jl")
#= " #= nested =# import ReactiveKernelsHelp
include("unused.jl") =#''')
    put(f"{core}/test/test_inner.jl", '#= using ReactiveKernelsPPL =#\n# include("unused.jl")')
    put(f"{core}/test/unused.jl", "using ReactiveKernelsHelp")
    put("packages/Extra/Project.toml", '[deps]\nReactiveKernelsHelp = "1"\n')
    comments = commit("comments in the test and its include")
    loads = ["ReactiveKernels" + s for s in ("Direct", "Generated", "String", "Command", "Nested")]
    for p in loads: put(f"packages/{p}/Project.toml", f'name = "{p}"\n')
    put(f"{core}/test/test_a.jl", r'''s = "\"#="; using ReactiveKernelsDirect # ReactiveKernelsHelp
@eval using ReactiveKernelsGenerated
code = raw"""println("#"); using ReactiveKernelsString"""
run(`julia -e 'println("#="); import ReactiveKernelsCommand'`)
x = A'; c = '#'; s = "$(repr("#="))"; include("test_inner.jl") # no final newline''')
    put(f"{core}/test/test_inner.jl", '#= #= nested =# " =# import ReactiveKernelsNested\nusing ReactiveKernelsPPL # ReactiveKernelsHelp')
    put(f"{core}/test/test_unlisted.jl", "using ReactiveKernelsHelp")
    put("packages/Extra/test/runtests.jl", "using Test")
    loaded = commit("loads in Julia, generated code, subprocesses and an included file")
    past = f'commit = "{comments}"\n' + F("test_a")
    code, text, out = planned(past); check("comments add no packages or includes", code == 0 and out["packages"] == "ReactiveKernels", text)
    code, text, out = planned(past + 'packages = ["Extra"]'); check("explicit packages bring their dependencies", code == 0 and out["packages"] == "Extra ReactiveKernels ReactiveKernelsHelp", text)
    expected = sorted(["ReactiveKernels", "ReactiveKernelsPPL", *loads])
    code, text, out = planned(F("test_a")); check("quoted hashes and comments leave all loads visible", code == 0 and out["packages"].split() == expected, text)
    # Both sides use one environment, even when the comparison only runs on failure.
    code, text, out = planned(past + f'compare_with = "{loaded}"')
    check("a package only the comparison commit has", code == 1 and "ReactiveKernelsDirect/Project.toml is missing on the change" in text and not out, text)
    put(f"{core}/test/test_a.jl", '# using ReactiveKernelsDirect\ninclude("test_inner.jl")')
    put(f"{core}/test/test_inner.jl", "# using ReactiveKernelsPPL")
    put(f"{core}/test/test_unlisted.jl", "")
    put(f"{core}/test/runtests.jl", listed([*names, "test_new", "test_unlisted", "test_far"]))
    put("packages/Extra/test/test_added.jl", "using Test")
    commit("comment out the loads on one side")
    compare = f'compare_with = "{loaded}"\n' + F("test_a", "test_unlisted")
    for mode in ("red", "all"):
        code, text, out = planned(compare + f'compare = "{mode}"')
        check(f"{mode} keeps the comparison file's loads but ignores its comments and unlisted files",
              code == 0 and out["packages"].split() == expected and json.loads(out["tests"])[0]["new"] == ["ReactiveKernels/test_unlisted"], text)
    code, text, out = planned(f'compare_with = "{loaded}"\n' + F("test_far"))
    check("the other commit's runner brings its test dependencies", code == 0 and out["packages"] == "Other ReactiveKernels ReactiveKernelsHelp", text)
    code, text, out = planned(f'compare_with = "{loaded}"\nfiles = ["Extra/test_added"]')
    check("a plain runner cannot run a file absent on its side", code == 0 and json.loads(out["tests"])[0]["new"] == ["Extra/test_added"], text)
    put("packages/ReactiveKernelsNested/Project.toml", 'name = "ReactiveKernelsNested"\n[deps]\nB = "2"\n')
    commit("a different project for a comparison-only load")
    code, text, out = planned(compare)
    check("a comparison-only load needs compatible declarations", code == 1 and "ReactiveKernelsNested/Project.toml declares other packages" in text and not out, text)
    # The core runner develops DistributionKernels even for a C++ import.
    # Neither the C++ project nor the other runner asks for it.
    for p in ("ReactiveKernelsCpp", "ReactiveKernelsDistributionKernels"):
        put(f"packages/{p}/Project.toml", f'name = "{p}"\n')
    put(f"{core}/test/runtests.jl", listed(names))
    put(f"{core}/test/test_a.jl", "using ReactiveKernels, ReactiveKernelsCpp, Test")
    put(f"{core}/test/test_b.jl", "using ReactiveKernels, Test # import ReactiveKernelsCpp")
    put(f"{core}/test/test_time.jl", 'using ReactiveKernels\nbackend = "ReactiveKernelsCpp"')
    put(f"{core}/test/test_far.jl", "import ReactiveKernelsCpp")
    put(f"{core}/test/test_both_red.jl", 'include("test_inner.jl")')
    put(f"{core}/test/test_inner.jl", "import ReactiveKernels,\n    ReactiveKernelsCpp")
    cpp = commit("the same import under two runners")
    required = "ReactiveKernels ReactiveKernelsCpp ReactiveKernelsDistributionKernels"
    code, text, out = planned(F("test_a", "test_b"))
    check("prepare the core runner's packages before parallel files start", code == 0 and out["packages"] == required, text)
    code, text, out = planned(F("test_both_red"))
    check("a continued import in an include also triggers core setup", code == 0 and out["packages"] == required, text)
    code, text, out = planned(F("test_b", "test_far"))
    check("a core-only file and another runner's import do not trigger core setup",
          code == 0 and out["packages"] == "Other ReactiveKernels ReactiveKernelsCpp ReactiveKernelsHelp", text)
    code, text, out = planned(F("test_time"))
    check("a quoted package name alone does not trigger core setup", code == 0 and out["packages"] == "ReactiveKernels ReactiveKernelsCpp", text)
    put(f"{core}/test/test_a.jl", "using ReactiveKernels")
    commit("only the comparison imports the C++ package")
    code, text, out = planned(f'compare_with = "{cpp}"\n' + F("test_a"))
    check("prepare the comparison runner's packages too", code == 0 and out["packages"] == required, text)
    # ReactiveKernelsPPL has its own repository, so no Project.toml here says that it needs DistributionKernels.
    # `Extra` has a runner of its own: the core runner's rule for imports does not hide a missing dependency there.
    ppl = "ReactiveKernels ReactiveKernelsDistributionKernels ReactiveKernelsPPL"
    put("packages/Extra/Project.toml", 'name = "Extra"\n')
    put("packages/ReactiveKernelsUser/Project.toml", 'name = "ReactiveKernelsUser"\n[deps]\nReactiveKernelsPPL = "1"\n')
    put(f"{core}/test/test_a.jl", 'probe = raw"""\n# ReactiveKernelsPPL adds methods\n"""')
    put(f"{core}/test/test_b.jl", "using ReactiveKernels")
    put("packages/Extra/test/test_added.jl", "using ReactiveKernelsPPL")
    put("packages/Extra/test/test_user.jl", "using ReactiveKernelsUser")
    pinned = commit("loads of a package from another repository")
    for what, name, packages in (("a name in a string", "ReactiveKernels/test_a", ppl), ("an import", "Extra/test_added", f"Extra {ppl}"),
            ("a dependency of a package here", "Extra/test_user", f"Extra {ppl} ReactiveKernelsUser"), ("nothing", "ReactiveKernels/test_b", "ReactiveKernels")):
        code, text, out = planned(f'files = ["{name}"]'); check(f"the pinned PPL brings the packages here that it needs: {what}", code == 0 and out["packages"] == packages, text)
    put("packages/Extra/test/test_added.jl", "using Test")
    commit("only the comparison loads the pinned PPL")
    code, text, out = planned(f'compare_with = "{pinned}"\nfiles = ["Extra/test_added"]')
    check("the comparison's load of the pinned PPL brings them too", code == 0 and out["packages"] == f"Extra {ppl}", text)
    put("packages/ReactiveKernelsPPL/Project.toml", 'name = "ReactiveKernelsPPL"\n[deps]\nReactiveKernelsHelp = "1"\n')
    commit("a checkout that still holds the PPL")
    code, text, out = planned(F("test_a")); check("the PPL of an older checkout says itself what it needs", code == 0 and out["packages"] == "ReactiveKernels ReactiveKernelsHelp ReactiveKernelsPPL", text)
    # check_pinned.py, with a repository made here in place of the pinned one.
    def pinned_needs(project, rev=None):
        there = f"{d}/ppl"; shutil.rmtree(there, ignore_errors=True); os.makedirs(there); open(f"{there}/Project.toml", "w").write('name = "ReactiveKernelsPPL"\n' + project)
        git = lambda *a: subprocess.run(["git", "-C", there, "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True, text=True).stdout.strip()
        git("init", "-q"); git("add", "-A"); git("commit", "-qm", "pinned"); rev = rev or git("rev-parse", "HEAD")
        put("packages/Project.toml", f'[sources.Elsewhere]\nurl = "{d}/nowhere"\nrev = "main"\n[sources.ReactiveKernels]\npath = "ReactiveKernels"\n[sources.ReactiveKernelsPPL]\nurl = "{there}"\nrev = "{rev}"\n')
        r = subprocess.run([sys.executable, "-B", f"{repo}/.github/ci-test/check_pinned.py"], capture_output=True, text=True); return r.returncode, r.stdout + r.stderr
    two = '[deps]\nReactiveKernels = "1"\nReactiveKernelsDistributionKernels = "1"\nTest = "1"\n'
    code, text = pinned_needs(two + '[weakdeps]\nReactiveKernelsHelp = "1"\n'); check("the table names what the pin needs; a weak dependency does not count", code == 0 and "ok: PINNED names" in text, text)
    code, text = pinned_needs(two + 'ReactiveKernelsHelp = "1"\n')
    check("a pin that needs a third package is refused by name", code == 1 and "needs ReactiveKernelsHelp of this repository" in text and 'PINNED["ReactiveKernelsPPL"] in .github/ci-test/plan.py' in text, text)
    code, text = pinned_needs(two, "1" * 40); check("a pin that cannot be read is no verdict on the table", code == 1 and "UNKNOWN" in text and "MISSING" not in text and "Traceback" not in text, text)
    # The files of a job, on both commits.
    os.makedirs(f"{d}/bin"); open(f"{d}/bin/julia", "w").write(JULIA); os.chmod(f"{d}/bin/julia", 0o755)
    def ran(text, *args, plan=None, at_once=2):
        code, said, out = planned(text); work, temp = f"{d}/work", f"{d}/temp"; shutil.rmtree(work, ignore_errors=True); shutil.rmtree(temp, ignore_errors=True); os.makedirs(work); os.makedirs(temp)
        for side in ("change", "main"):
            if out.get(side): git("worktree", "prune"); git("worktree", "add", "-qf", "--detach", f"{work}/{side}", out[side]); os.makedirs(f"{work}/env/{side}")
        r = subprocess.run([sys.executable, "-B", f"{repo}/.github/ci-test/run.py", *args], capture_output=True, text=True, cwd=work, env={**os.environ, "PATH": f"{d}/bin:{os.environ['PATH']}", "PLAN": json.dumps(plan or json.loads(out["tests"])[0] | {"at_once": at_once}),
            "COMPARE": out["compare"], "GITHUB_WORKSPACE": work, "RUNNER_TEMP": temp, "CALLS": f"{temp}/calls", "GITHUB_STEP_SUMMARY": f"{temp}/summary"})
        calls = [l.split() for l in open(f"{temp}/calls")] if os.path.exists(f"{temp}/calls") else []
        now = most = 0
        for c in sorted(calls, key=lambda c: float(c[3])): now += 1 if c[0] == "start" else -1; most = max(most, now)
        return r.returncode, r.stdout + r.stderr, {(c[1], c[2]) for c in calls}, most, calls
    A = "alone = [\"ReactiveKernels/test_time\"]\n"
    code, text, calls, most, _ = ran(C + F("test_a", "test_both_red")); check("the other commit runs only what failed", calls == {("change", "test_a"), ("change", "test_both_red"), ("main", "test_both_red")}, text)
    check("green, and red on both sides alike: nothing to read", code == 0 and "BESIDE end: 2 files, to be read 0" in text, text)
    code, text, calls, most, _ = ran(C + F("test_a", "test_b")); check("a new failure ends red", code == 1 and "RED, GREEN ON MAIN" in text, text)
    code, text, calls, most, _ = ran(C + 'compare = "all"\n' + F("test_a", "test_new")); check("every file on both, a new one on its own", code == 0 and calls == {("change", "test_a"), ("main", "test_a"), ("change", "test_new")} and "green on both sides" in text, text)
    code, text, calls, most, _ = ran(f'commit = "{new}"\n' + F("test_a", "test_b")); check("without another commit a failure is red", code == 1 and "RED, no other commit to compare with" in text and all(c[0] == "change" for c in calls), text)
    code, text, calls, most, _ = ran(f'commit = "{old}"\n' + F("test_a", "test_b")); check("without another commit green is green", code == 0 and "MEMORY" in text and "STEP 2 files, 2 at a time" in text, text)
    code, text, calls, most, order = ran(C + 'compare = "all"\n' + F("test_a", "test_b", "test_both_red") + A, at_once=3); check("three at a time and not more", most == 3, order)
    last = [c for c in order if c[2] != "test_time"][-1]; first = [c for c in order if c[2] == "test_time"]; check("the file that measures runs after the others, one side after the other", float(last[3]) <= float(first[0][3]) and [c[0] for c in first] == ["start", "end"] * 2, order)
    code, text, calls, most, order = ran(f'commit = "{far}"\n' + F("test_far")); check("a file of another runner runs", code == 0 and calls == {("change", "test_far")} and "packages/Other/test/runtests.jl" in open(f"{d}/temp/calls.args").read(), text)
    code, text, *_ = ran(F("test_a"), "--extra", plan=step); request('[[extra]]\nname = "x"\nrun = "echo A STEP $ENV_CHANGE; false; echo NOT HERE"')
    r = subprocess.run([sys.executable, "-B", f"{repo}/.github/ci-test/run.py", "--extra"], capture_output=True, text=True, env={**os.environ, "PLAN": json.dumps(step), "GITHUB_WORKSPACE": d, "RUNNER_TEMP": d})
    check("a step knows the environment and stops at its first error", r.returncode == 1 and f"\nA STEP {d}/env/change\n" in r.stdout and "\nNOT HERE" not in r.stdout, r.stdout + r.stderr)
    # Times of files.
    os.makedirs(f"{d}/t"); f = f"{d}/t/x"; times = lambda: subprocess.run([sys.executable, f"{HERE}/file_times.py", f"{d}/t"], check=True) and os.stat(f).st_mtime
    open(f, "w").write("1"); one = times(); open(f, "w").write("2"); two = times(); open(f, "w").write("1"); check("the time of a file follows from its contents", one == times() != two)
print(f"{done - failed} of {done}"); sys.exit(failed > 0)
