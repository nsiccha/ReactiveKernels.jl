# beside.py on made-up logs, each written by run_part.sh as in a job. A pair is right or refused for the reason that is named.
#   python3 -B -I .github/ci-test/test_beside.py
import os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
here = os.path.dirname(os.path.abspath(__file__)); NAME = "ReactiveKernels/test_toy"; PATH = "packages/ReactiveKernels/test/test_toy.jl"
ENZYME = "Enzyme v0.13.238 from /depot/Enzyme/5XTw9"; CORE = "EnzymeCore v0.8.31 from /depot/EnzymeCore/hunHK"
RK = {side: f"ReactiveKernels v0.2.413 from /{side}/packages/ReactiveKernels" for side in ("change", "main")}
def FAIL(line=7, n=1, value="3 == 2", of="f(1) == 2"): return [f"toy: Test Failed at /x/test/test_toy.jl:{line}", f"  Expression: {of}", *([f"   Evaluated: {value}"] if value else []), "", "Stacktrace:", " [1] macro expansion", ""] * n
def ERROR(what="DomainError with 0.0:", of="g(1) == 2"): return ["toy: Error During Test at /x/test/test_toy.jl:9", *(["  Test threw exception", f"  Expression: {of}"] if of else ["  Got exception outside of a @test"]), f"  {what}", "  bad value", "  Stacktrace:", ""]
def IN(folder, file="test_toy", first="f("): return f"{first}begin\n            #= {folder}/packages/ReactiveKernels/test/{file}.jl:7 =#\n            g(1)\n        end) == 2"   # an expression of several lines
SETS = {"toy / a": (5, 1), "toy / b": (4, 0)}         # passed, failed
class Log:
    def __init__(self, failed=(), checks=None, enzyme=f"{ENZYME}, {CORE}", core=None, loaded=None, environment="unchanged", end_of=None, ends=1, events=("queued", "start", None), loads=1, exit=None, sets=None, counts=True, library=()):
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})
    def written(self, side):
        n = sum(" at /" in l for l in self.failed) if self.checks is None else self.checks; red = n > 0
        lines = [f"TEST_FILE {e or ('failed' if red else 'passed')} {PATH}{'' if e else ' 3.1 s'}" for e in self.events]
        what = f"{self.enzyme}, {self.core or RK[side]}" if self.loaded is None else self.loaded
        sets = [(k, p, 0) for k, p in (self.sets or {"toy / a": 5, "toy / b": 4}).items()]; sets[0] = (*sets[0][:2], n)
        counts = "".join(f"{k} | passed {p} failed {f} error 0 broken 0\n" for k, p, f in [("", 0, 0), *sets]) if self.counts else None
        body = lines[:2] + list(self.failed) + lines[2:] + [f"LOADED test_toy.jl: {what}"] * self.loads + [f"LIBRARY test_toy.jl: {l}" for l in self.library] + [f"SETS end: {len(sets) + 1 if self.end_of is None else self.end_of} test sets, {n} checks failed; environment {self.environment}"] * self.ends
        return "\n".join(body) + "\n", (1 if red or self.environment != "unchanged" else 0) if self.exit is None else self.exit, counts
def verdict(change, main, *mode):
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, RUNNER_TEMP=d)
        for side, given in (("change", change), ("main", main)):
            os.mkdir(f"{d}/{side}")
            if given is None: continue
            log, code, counts = given.written(side); open(f"{d}/{side}.txt", "w").write(log)
            if counts is not None: open(f"{d}/{side}/test_toy.sets", "w").write(counts)
            subprocess.run(["bash", f"{here}/run_part.sh", f"{side}/test_toy", "bash", "-c", f"cat {d}/{side}.txt; exit {code}"], env=env, stdout=subprocess.DEVNULL)
        r = subprocess.run([sys.executable, "-B", "-I", f"{here}/beside.py", *mode, "1", NAME], env=env, capture_output=True, text=True)
        return r.returncode, r.stdout.split(" | ")[1] if " | " in r.stdout else r.stdout + r.stderr, r.stdout
none, half = "no Enzyme, no EnzymeCore", f"{ENZYME}, no EnzymeCore"; other = f"{ENZYME.replace('238', '234')}, {CORE}"; red = Log(FAIL()); green = Log(); less = {"toy / a": 5, "toy / b": 1}; more = {"toy / a": 5, "toy / b": 9}
same = "red, the same checks at the same lines on main, the same printed text"; silent = same + "; 1 of 1 printed no value"; long = "[" + "1, " * 300; C, M = "NOT FINISHED on the change: ", "NOT FINISHED on main: "; B = "--both"
cases = [
    ("green on the change", green, None, 0, "green"), ("green, no Enzyme", Log(enzyme=none), None, 0, "green"), ("the same failure", red, red, 0, same), ("the same failure twice", Log(FAIL(n=2)), Log(FAIL(n=2)), 0, same),
    ("the same error", Log(ERROR()), Log(ERROR()), 0, same), ("another error", Log(ERROR()), Log(ERROR("BoundsError")), 1, "RED, OTHER VALUES ON MAIN"),
    ("the same error of another expression", Log(ERROR(of="f(x) == 1")), Log(ERROR(of="g(x) == 1")), 1, "RED, OTHER LINES ON MAIN"), ("the same error outside of a check", Log(ERROR(of=None)), Log(ERROR(of=None)), 0, same), ("another error outside of a check", Log(ERROR(of=None)), Log(ERROR("BoundsError", None)), 1, "RED, OTHER LINES ON MAIN"),
    ("an error in a check and one outside", Log(ERROR()), Log(ERROR(of=None)), 1, "RED, OTHER LINES ON MAIN"), ("no value printed on either side", Log(FAIL(value=None)), Log(FAIL(value=None)), 0, silent),
    # Ruling 337.
    ("both red without Enzyme", Log(FAIL(), enzyme=none), Log(FAIL(), enzyme=none), 1, "RED, ENZYME NOT CLEAR"), ("green, environment changed", Log(environment="CHANGED"), None, 1, C),
    ("both red, both environments changed", Log(FAIL(), environment="CHANGED"), Log(FAIL(), environment="CHANGED"), 1, C + "the environment changed"), ("both red, the environment of main changed", red, Log(FAIL(), environment="CHANGED"), 1, "RED, " + M + "the environment changed"),
    # review.ad-linalg.
    ("both red, Enzyme without EnzymeCore", Log(FAIL(), enzyme=half), Log(FAIL(), enzyme=half), 1, "RED, ENZYME NOT CLEAR"), ("the end twice", Log(FAIL(), ends=2), red, 1, C + "2 ends"), ("no end", Log(FAIL(), ends=0), red, 1, C + "0 ends"),
    ("no end on main", red, Log(FAIL(), ends=0), 1, "RED, " + M + "0 ends"), ("the end twice on main", red, Log(FAIL(), ends=2), 1, "RED, " + M + "2 ends"),
    # review.ad-bench: LOADED is complete for a green file too, and `main` counts where it ran.
    ("green, Enzyme named alone", Log(loaded=ENZYME), None, 1, C + "what was loaded is not complete"), ("green, nothing behind LOADED", Log(loaded=""), None, 1, C + "what was loaded is not complete"), ("green, Enzyme without a folder", Log(loaded=f"Enzyme v0.13.238, {CORE}, {RK['change']}"), None, 1, C + "what was loaded is not complete"),
    ("a pair, green on both", green, green, 0, "green on both sides", B), ("a pair, green on both without Enzyme", Log(enzyme=none), Log(enzyme=none), 0, "green on both sides", B), ("a pair without main", green, None, 1, "GREEN, " + M + "no log", B),
    ("a pair, environment of main changed", green, Log(environment="CHANGED"), 1, "GREEN, " + M, B), ("a pair, main at the time limit", green, Log(events=("queued", "start"), ends=0, loads=0, exit=124), 1, "GREEN, " + M, B), ("a pair, no end on main", green, Log(ends=0), 1, "GREEN, " + M + "0 ends", B),
    ("no end on main, not said to be a pair", green, Log(ends=0), 1, "GREEN, " + M + "0 ends"), ("a pair, another Enzyme on main", green, Log(enzyme=other), 1, "GREEN, ANOTHER ENZYME ON MAIN", B), ("a pair, green and red on main", green, red, 0, "green, red on main", B), ("a pair, the same failure", red, red, 0, same, B),
    # ad-linalg: values, checks that did not run, two builds.
    ("the same line, other values", Log(FAIL(value="160 == 0")), Log(FAIL(value="32 == 0")), 1, "RED, OTHER VALUES ON MAIN"), ("two values, each as often as the other's other", Log(FAIL(n=2, value="1 == 2") + FAIL()), Log(FAIL(value="1 == 2") + FAIL(n=2)), 1, "RED, OTHER VALUES ON MAIN"),
    ("a value on one side only", red, Log(FAIL(value=None)), 1, "RED, OTHER VALUES ON MAIN"), ("fewer checks, the same failure", Log(FAIL(), sets=less), red, 1, "RED, FEWER CHECKS PASSED THAN ON MAIN in 1"), ("a pair, fewer checks, green on both", Log(sets=less), green, 1, "GREEN, FEWER CHECKS PASSED THAN ON MAIN in 1", B),
    ("a set that is not there", Log(sets={"toy / a": 5}), green, 1, "GREEN, FEWER CHECKS PASSED THAN ON MAIN in 1", B), ("more checks, the same failure", Log(FAIL(), sets=more), red, 0, same), ("one build for both", red, Log(FAIL(), core=RK["change"]), 1, "RED, NOT TWO BUILDS"), ("a pair, one build for both", green, Log(core=RK["change"]), 1, "GREEN, NOT TWO BUILDS", B),
    # review.ad-bench, second reading: folders without their versions, printed text as it is, no test sets, no version.
    ("two versions from one folder", Log(FAIL(), core="ReactiveKernels v0.2.415 from /same"), Log(FAIL(), core="ReactiveKernels v0.2.414 from /same"), 1, "RED, NOT TWO BUILDS"), ("one folder, written with a slash", Log(FAIL(), core="ReactiveKernels v0.2.415 from /same/"), Log(FAIL(), core="ReactiveKernels v0.2.415 from /same"), 1, "RED, NOT TWO BUILDS"),
    ("one version from two folders", Log(FAIL(), core="ReactiveKernels v0.2.415 from /a"), Log(FAIL(), core="ReactiveKernels v0.2.415 from /b"), 0, same),
    ("no core on main", red, Log(FAIL(), core="no ReactiveKernels"), 1, "RED, NOT TWO BUILDS"), ("no core on the change", Log(FAIL(), core="no ReactiveKernels"), red, 1, "RED, NOT TWO BUILDS"), ("a pair without the core", Log(core="no ReactiveKernels"), Log(core="no ReactiveKernels"), 1, "GREEN, NOT TWO BUILDS", B),
    *((f"{x} and {y}", Log(FAIL(value=f"{x} == 0")), Log(FAIL(value=f"{y} == 0")), 1, "RED, OTHER VALUES ON MAIN") for x, y in (("0.5", "9.0"), ("0x01", "0x02"), ('"#21"', '"#34"'), ('"a => b"', '"a = > b"'), (long + "1]", long + "2]"), ("[1 2;\n 3 4]", "[1 2;\n 3 5]"))),
    ("a long value, the same", Log(FAIL(value=long)), Log(FAIL(value=long)), 0, same), ("errors that differ late", Log(ERROR("MethodError: " + long + "1")), Log(ERROR("MethodError: " + long + "2")), 1, "RED, OTHER VALUES ON MAIN"),
    ("no test sets and no counts", Log(end_of=0, counts=False), None, 1, C + "the counts of the test sets do not fit"), ("a version that is nothing", Log(enzyme=f"Enzyme vnothing from /depot/Enzyme, {CORE}"), None, 1, C + "what was loaded is not complete"),
    # Ruling 339: the C++ library in a line of its own.
    ("the same library", Log(FAIL(), library=["/a/libEnzyme-15.so"]), Log(FAIL(), library=["/a/libEnzyme-15.so"]), 0, same), ("another library", Log(FAIL(), library=["/a/libEnzyme-15.so"]), Log(FAIL(), library=["/b/libEnzyme-15.so"]), 1, "RED, ANOTHER LIBRARY OF ENZYME ON MAIN"),
    ("a library on one side only", Log(library=["/a/libEnzyme-15.so"]), green, 1, "GREEN, ANOTHER LIBRARY OF ENZYME ON MAIN", B), ("two lines of the library", Log(library=["/a", "/b"]), None, 1, C + "2 lines of the library"),
    # An expression of several lines names the folder of its own commit.
    ("each names its own folder", Log(FAIL(of=IN("/change"))), Log(FAIL(of=IN("/main"))), 0, same), ("an error, each names its own folder", Log(ERROR(of=IN("/change"))), Log(ERROR(of=IN("/main"))), 0, same),
    ("each names its own folder in the first line", Log(FAIL(of="f(/change/a.jl) == 2")), Log(FAIL(of="f(/main/a.jl) == 2")), 0, same), ("each names its own folder in a value", Log(FAIL(value='"/change/a.jl" == 2')), Log(FAIL(value='"/main/a.jl" == 2')), 0, same),
    ("each names its own folder, other values", Log(FAIL(of=IN("/change"), value="160 == 0")), Log(FAIL(of=IN("/main"), value="32 == 0")), 1, "RED, OTHER VALUES ON MAIN"),
    ("each names its own folder, another file", Log(FAIL(of=IN("/change", "a"))), Log(FAIL(of=IN("/main", "b"))), 1, "RED, OTHER VALUES ON MAIN"), ("each names its own folder, another expression", Log(FAIL(of=IN("/change", first="f("))), Log(FAIL(of=IN("/main", first="h("))), 1, "RED, OTHER LINES ON MAIN"),
    ("folders that end like the own ones", Log(FAIL(of=IN("/x/change"))), Log(FAIL(of=IN("/x/main"))), 1, "RED, OTHER VALUES ON MAIN"), ("folders that begin like the own ones", Log(FAIL(of=IN("/change-a"))), Log(FAIL(of=IN("/main-a"))), 1, "RED, OTHER VALUES ON MAIN"),
    ("the core from another folder", Log(FAIL(of=IN("/change")), core="ReactiveKernels v0.2.415 from /a"), Log(FAIL(of=IN("/main")), core="ReactiveKernels v0.2.415 from /b"), 1, "RED, OTHER VALUES ON MAIN"),
    # Other ways to be wrong.
    ("another Enzyme on main", red, Log(FAIL(), enzyme=other), 1, "RED, ANOTHER ENZYME ON MAIN"), ("green on main", red, green, 1, "RED, GREEN ON MAIN"), ("another line on main", red, Log(FAIL(8)), 1, "RED, OTHER LINES ON MAIN"), ("twice and once", Log(FAIL(n=2)), red, 1, "RED, OTHER LINES ON MAIN"),
    ("a failed check without a line", Log(FAIL(), checks=2), Log(FAIL(), checks=2), 1, "RED, FAILED CHECKS WITHOUT A LINE"), ("no line at all", Log(checks=1), Log(checks=1), 1, "RED, NO LINE NAMED"), ("the time limit", Log(events=("queued", "start"), ends=0, loads=0, exit=124), None, 1, C),
    ("main at the time limit", red, Log(FAIL(), exit=124), 1, "RED, " + M + "the process ended with 124, the time limit"), ("green with exit 1", Log(exit=1), None, 1, C + "the process ended with 1"), ("no log", None, None, 1, C + "no log"), ("no log on main", red, None, 1, "RED, " + M + "no log"),
    ("no counts of the sets", Log(counts=False), None, 1, C + "the counts of the test sets do not fit"), ("nothing loaded named", Log(loads=0), None, 1, C + "0 lines"), ("loaded named twice", Log(loads=2), None, 1, C + "2 lines"), ("finished twice", Log(events=("queued", "start", None, None)), None, 1, C + "finished"),
]
with ThreadPoolExecutor(4) as pool: got = list(pool.map(lambda c: verdict(c[1], c[2], *c[5:]), cases))
bad = 0
for (name, _, _, code, want, *_), (exit, said, _) in zip(cases, got):
    ok = exit == code and (said == want if code == 0 else said.startswith(want)); bad += not ok; print("ok " if ok else "BAD", f"{name}: exit {exit}, {said.strip()[:170]}")
# What is printed for a reader.
printed = dict((c[0], g[2]) for c, g in zip(cases, got))
prints = (("the same line, other values", ("160 == 0 | the change 1, main 0", "32 == 0 | the change 0, main 1")), ("fewer checks, the same failure", ("OTHER COUNTS: toy / b | the change: 1 passed", "main: 4 passed")), ("more checks, the same failure", ("OTHER COUNTS: toy / b | the change: 9 passed",)),
                    ("green on the change", ("library: NOT KNOWN",)), ("the same library", ("library: /a/libEnzyme-15.so",)), ("another library", ("library: the change /a/libEnzyme-15.so <> main /b/libEnzyme-15.so",)),
          ("each names its own folder", ("both:", "<checkout>/packages/ReactiveKernels/test/test_toy.jl:7", "the change 1, main 1")))
for name, words in prints:
    ok = all(w in printed[name] for w in words); bad += not ok; print("ok " if ok else "BAD", f"printed for '{name}'")
print(len(cases) + len(prints) - bad, "of", len(cases) + len(prints)); sys.exit(bad > 0)
