# beside.py [--both] COUNT PACKAGE/FILE...: what each of these test files did on the change, beside `main`, from the logs in $RUNNER_TEMP/change and
# $RUNNER_TEMP/main. COUNT is the number of files that the job is to have. Exit 0 only if no file has to be read by somebody.
#   Without --both a file that is green on the change needs no `main`, and nothing is said about `main`. A red one needs it.
#   With --both every file needs both sides. A job that claims a pair uses this.
#   If `main` ran a file, it counts, with --both or without.
#   With --single there is no `main`: a red file has to be read.
# beside.py --red PACKAGE/FILE...: only prints the files that came to their end red on the change: these are to run on `main` too.
#
# A file counts on a side only if its process came to its end by itself:
#   its log queued, started and finished this very file of this package and no other, each once,
#   the process ended with 0 for a green file and with 1 for a red one (124 is the time limit; 137 is a kill: the time limit for a process that ignores it, or memory),
#   it printed one "SETS end" that fits the counts in its .sets file, and an environment that did not change,
#   and one LOADED line for the file that says of Enzyme, EnzymeCore and ReactiveKernels which version from which folder, or that there is none.
# Anything else is NOT FINISHED. Two sides are the same if they loaded the same Enzyme and EnzymeCore from the same folders and the core from two different
# folders, and if the same checks failed at the same lines, as often, and printed the same text. These have to account for every failed check that was counted.
# The C++ library of Enzyme has to be the same file on both sides where the logs name it (LIBRARY). Logs that do not are read as before, and the line says so.
# Where a text names the folder that its own commit was checked out to, as the comments in an expression of several lines do, the two folders count as the same.
# A check that printed no value, such as `@test all(...)`, is the same as far as its expression says. The verdict counts these.
# A test set that passed fewer checks on the change than on `main`, or is not there, has to be read too. Other differences between the counts are printed:
# a new test makes some.
import collections, os, re, sys
root, args = os.environ["RUNNER_TEMP"], sys.argv[1:]
def text(path): return open(path, errors="replace").read() if os.path.exists(path) else None
PART = lambda name: rf"(?:no {name}|{name} v\d\S* from /\S+)"
WHOLE = re.compile(rf"({PART('Enzyme')}, {PART('EnzymeCore')}), ({PART('ReactiveKernels')})")
folder = lambda loaded: loaded.split(" from ", 1)[1].rstrip("/") if " from " in loaded else None
def own_folder(loaded):
    "What puts `<checkout>` for the folder of the commit that the core was loaded from. Only that very folder: a folder that ends like it stays."
    home = (folder(loaded) or "").removesuffix("/packages/ReactiveKernels")
    return (lambda l: re.sub(rf"(?<![\w.~/-]){re.escape(home)}/", "<checkout>/", l)) if home and home != folder(loaded) else lambda l: l
KINDS = ("passed", "failed", "error", "broken")
def counts(path):
    found, n = collections.defaultdict(collections.Counter), 0
    for l in (text(path) or "").split("\n"):
        m = re.fullmatch(r"(.*?)(?: )?\| passed (\d+) failed (\d+) error (\d+) broken (\d+)", l)
        if m: n += 1; found[m[1].strip() or "outside of any set"].update({"sets": 1, **dict(zip(KINDS, map(int, m.groups()[1:])))})
    return found, n
def read(side, name):
    package, file = name.split("/"); base = f"{root}/{side}/{file}"; path = f"packages/{package}/test/{file}.jl"
    log, status = text(f"{base}.log"), (text(f"{base}.log.exit") or "none").strip()
    if log is None: return dict(ran=status != "none", why=["no log"], red=None, at=[], where=[], named=0, enzyme="none", core="none", library=None, sets="none", counts={})
    lines = re.sub(r"\033\[[0-9;]*[A-Za-z]", "", log).replace("\r", "").split("\n")
    # What a test prints without a final newline may stand before an event.
    events = [m.groups() for l in lines for m in [re.search(r"TEST_FILE (queued|start|passed|failed|skipped) (\S+\.jl)(?: [\d.]+ s)?$", l)] if m]
    queued, begun, done = ([p for e, p in events if e in wanted] for wanted in (("queued",), ("start",), ("passed", "failed")))
    red = [e for e, p in events if e in ("passed", "failed")] == ["failed"]
    ends = [m.groups() for l in lines for m in [re.match(r"SETS end: (\d+) test sets, (\d+) checks failed; environment (\w+)$", l)] if m]
    loaded = [l.split(":", 1)[1].strip() for l in lines if l.startswith(f"LOADED {file}.jl:")]; whole = WHOLE.fullmatch(loaded[0]) if len(loaded) == 1 else None
    library = [l.split(":", 1)[1].strip() for l in lines if l.startswith(f"LIBRARY {file}.jl:")]
    sets, n = counts(f"{base}.sets"); why = [f"{len(library)} lines of the library"] if len(library) > 1 else []
    for word, found in (("queued", queued), ("started", begun), ("finished", done)):
        if found != [path]: why.append(f"{word} {', '.join(found) or 'nothing'}")
    if status != ("1" if red else "0"): why.append(f"the process ended with {status}" + {"124": ", the time limit", "137": ", killed: the time limit or memory"}.get(status, ""))
    if len(ends) != 1: why.append(f"{len(ends)} ends of the test sets")
    elif ends[0][2] != "unchanged": why.append("the environment changed")
    elif (ends[0][1] != "0") != red: why.append(f"{ends[0][1]} checks failed in a file that is {'red' if red else 'green'}")
    elif n == 0 or n != int(ends[0][0]) or sum(c["failed"] + c["error"] for c in sets.values()) != int(ends[0][1]): why.append(f"the counts of the test sets do not fit the end: {n} sets, not {ends[0][0]}, or another number of failed checks than {ends[0][1]}")
    if len(loaded) != 1: why.append(f"{len(loaded)} lines of what was loaded")
    elif not whole: why.append(f"what was loaded is not complete: '{loaded[0][:120]}'")
    at = collections.Counter(); where = collections.Counter(); same = own_folder(whole[2] if whole else "")
    for l in (text(f"{base}.log.at") or "").split("\n"):
        m = re.fullmatch(re.escape(f"{file}.jl") + r"\t([^\t]*)\t(.*) \((\d+) times\)", same(l))
        if m: at[m[1], m[2]] += int(m[3]); where[m[1]] += int(m[3])
    return dict(ran=True, why=why, red=red, at=at, where=where, named=sum(at.values()), sets=ends[0][1] if ends else "none", counts=sets, library=library[0] if library else None, enzyme=whole[1] if whole else "none", core=whole[2] if whole else "none")
if args[0] == "--red":
    print(" ".join(n for n in args[1:] for s in [read("change", n)] if s["red"] and not s["why"])); sys.exit(0)
mode = args.pop(0) if args[0] in ("--both", "--single") else ""; both, single = mode == "--both", mode == "--single"; count, names = int(args[0]), args[1:]
KNOWN = r"Enzyme v\S+ from \S+, EnzymeCore v\S+ from \S+"
def shown(key):
    line = key[0] + (" => " + key[1] if key[1] else " => no value printed"); return line if len(line) <= 600 else f"{line[:600]}... ({len(line)} characters, all of them compared)"
def judge(a, b):
    "The verdict, and whether somebody has to read it."
    if a["why"]: return "NOT FINISHED on the change: " + ", ".join(a["why"]), True
    if single: return ("RED, no other commit to compare with", True) if a["red"] else ("green", False)
    if not a["red"] and not both and not b["ran"]: return "green", False
    colour = "RED" if a["red"] else "GREEN"
    if b["why"]: return f"{colour}, NOT FINISHED on main: " + ", ".join(b["why"]), True
    if a["enzyme"] != b["enzyme"]: return f"{colour}, ANOTHER ENZYME ON MAIN", True
    if a["library"] != b["library"]: return f"{colour}, ANOTHER LIBRARY OF ENZYME ON MAIN", True
    if None in (x := (folder(a["core"]), folder(b["core"]))) or x[0] == x[1]: return f"{colour}, NOT TWO BUILDS: the change loaded {a['core']}, main {b['core']}", True
    if a["red"]:
        if not b["red"]: return "RED, GREEN ON MAIN", True
        if not a["at"]: return "RED, NO LINE NAMED: read both logs", True
        if a["where"] != b["where"]: return "RED, OTHER LINES ON MAIN", True
        if any(str(s["named"]) != s["sets"] for s in (a, b)): return f"RED, FAILED CHECKS WITHOUT A LINE: {a['named']} of {a['sets']} named on the change, {b['named']} of {b['sets']} on main", True
        if a["at"] != b["at"]: return "RED, OTHER VALUES ON MAIN", True
        if not re.fullmatch(KNOWN, a["enzyme"]): return "RED, ENZYME NOT CLEAR", True
    fewer = [k for k, c in b["counts"].items() if a["counts"].get(k, {}).get("passed", 0) < c["passed"] or a["counts"].get(k, {}).get("sets", 0) < c["sets"]]
    if fewer: return f"{colour}, FEWER CHECKS PASSED THAN ON MAIN in {len(fewer)} test sets", True
    silent = sum(n for (_, value), n in a["at"].items() if not value)
    return "red, the same checks at the same lines on main, the same printed text" + (f"; {silent} of {a['named']} printed no value" if silent else "") if a["red"] else "green, red on main" if b["red"] else "green on both sides", False
bad = 0; seen = collections.Counter()
if len(names) != count or len(set(names)) != count: bad += 1; print(f"WRONG LIST: {len(set(names))} different files of {len(names)} named, {count} expected")
total = lambda s: ", ".join(f"{sum(c[k] for c in s['counts'].values())} {k}" for k in KINDS)
for name in names:
    a, b = read("change", name), read("main", name); verdict, failed = judge(a, b); bad += failed; seen["to be read" if failed else verdict] += 1
    print(f"BESIDE {name} | {verdict} | the change: {total(a)}" + (f" | main: {total(b)}" if b["ran"] else "") + " | " +
        (a["enzyme"] if not b["ran"] or a["enzyme"] == b["enzyme"] else f"the change {a['enzyme']} <> main {b['enzyme']}") + " | library: " +
        ((a["library"] or "NOT KNOWN") if not b["ran"] or a["library"] == b["library"] else f"the change {a['library']} <> main {b['library']}"))
    for l in sorted(set(a["at"]) | set(b["at"])):
        x, y = (s["at"][l] if s["at"] else 0 for s in (a, b)); print(f"    {'both:      ' if x == y else 'NOT THE SAME:' if b['ran'] else 'the change:'} {shown(l)} | the change {x}" + (f", main {y}" if b["ran"] else ""))
    if b["ran"]:
        for k in sorted(set(a["counts"]) | set(b["counts"])):
            x, y = (dict(s["counts"].get(k, {})) for s in (a, b))
            if x != y: print(f"    OTHER COUNTS: {k} | " + " | ".join(f"{side}: " + (", ".join(f"{s.get(w, 0)} {w}" for w in (*KINDS, "sets")) if s else "not there") for side, s in (("the change", x), ("main", y))))
print(f"BESIDE end: {len(names)} files, to be read {bad}" + "".join(f"; {n} {k}" for k, n in sorted(seen.items()) if k != "to be read")); sys.exit(bad > 0)
