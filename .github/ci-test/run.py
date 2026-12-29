# run.py: runs the test files of one job, each in a process of its own with the flags of `Pkg.test`, and compares the two commits (beside.py). $PLAN is the
# job as plan.py wrote it, $COMPARE says which files the other commit runs: "red" those that failed, "all" every file, empty none.
# `files` run `at_once` at a time, `alone` afterwards one at a time. The logs go to $RUNNER_TEMP/change and $RUNNER_TEMP/main.
# run.py --extra: runs the step of the request that $PLAN names.
import json, os, subprocess, sys, threading, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plan
job, compare, root, temp = json.loads(os.environ["PLAN"]), os.environ.get("COMPARE", ""), os.environ["GITHUB_WORKSPACE"], os.environ["RUNNER_TEMP"]
at_once, minutes = job["at_once"], job["minutes"]
if sys.argv[1:] == ["--extra"]:
    step = plan.read_request(f"{HERE}/request.toml")["extra"][job["extra"]]; print(step["run"], flush=True)
    folders = dict(CHANGE=f"{root}/change", MAIN=f"{root}/main", ENV_CHANGE=f"{root}/env/change", ENV_MAIN=f"{root}/env/main")
    sys.exit(subprocess.run(["bash", "-eo", "pipefail", "-c", step["run"]], env={**os.environ, **folders}, cwd=root).returncode)

lock = threading.Lock(); took = {}; most = {"used": 0, "size": 0, "step": 0}; over = threading.Event()
def memory():
    "Every 5 s: the memory in use. Once a minute it is printed, at the end the most there was."
    n = 0
    while not over.is_set():
        m = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in open("/proc/meminfo")}; used = m["MemTotal"] - m["MemAvailable"]
        most.update(size=m["MemTotal"], used=max(most["used"], used), step=max(most["step"], used))
        if n % 12 == 0:
            with lock: print(f"MEMORY {time.strftime('%T')} {used} of {m['MemTotal']} MiB used", flush=True)
        n += 1; over.wait(5)
def test(side, name):
    "Runs a file on a side. Returns whether it failed."
    package, file = name.split("/"); folder = f"{root}/{side}"; logs = f"{temp}/{side}"; os.makedirs(logs, exist_ok=True)
    known = plan.runner(plan.Folder(folder), name)
    command = [f"{HERE}/plain_runner.jl", package, f"{file}.jl"] if known == "plain" else [f"{folder}/{known}", f"{file}.jl"]
    julia = ["julia", "--startup-file=no", "--check-bounds=yes", "--depwarn=yes", "--warn-overwrite=yes", "--inline=yes", f"--project={root}/env/{side}"]
    start = time.time()
    r = subprocess.run(["bash", f"{HERE}/run_part.sh", file, *julia, f"{HERE}/one_side.jl", *command], cwd=folder, text=True, errors="replace",
        env={**os.environ, "RUNNER_TEMP": logs, "SETS": f"{logs}/{file}.sets", "LIMIT": f"{minutes}m"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    took[side, name] = (time.time() - start) / 60; colour = "green" if r.returncode == 0 else "RED"
    with lock:
        print(f"::group::{side} {name}: {colour}, {took[side, name]:.1f} min\n{r.stdout}\n::endgroup::")
        print(f"FILE {side} {name} {colour} {took[side, name]:.1f} min", flush=True)
    return r.returncode != 0
def together(names, count):
    "Runs these files `count` at a time. The other commit gets a file as soon as it is known to need it."
    todo = [t for n in names for t in ([("change", n), ("main", n)] if compare == "all" and n not in job["new"] else [("change", n)])]; running = 0; changed = threading.Condition()
    def work():
        nonlocal running
        while True:
            with changed:
                while not todo and running: changed.wait()
                if not todo: return
                side, name = todo.pop(0); running += 1
            failed = True
            try: failed = test(side, name)
            finally:
                with changed:
                    if failed and side == "change" and compare == "red" and name not in job["new"]: todo.append(("main", name))
                    running -= 1; changed.notify_all()
    workers = [threading.Thread(target=work) for _ in range(count)]
    for w in workers: w.start()
    for w in workers: w.join()

watch = threading.Thread(target=memory, daemon=True); watch.start(); lines = []
for names, count, what in ((job["files"], at_once, f"{at_once} at a time"), (job["alone"], 1, "alone")):
    if not names: continue
    most["step"] = 0; start = time.time(); together(names, count)
    lines.append(f"{len(names)} files, {what}: {(time.time() - start) / 60:.1f} min, at most {most['step']} of {most['size']} MiB of memory used")
over.set(); watch.join()
both = [n for n in job["files"] + job["alone"] if n not in job["new"]]; status = 0; found = ""
for names, mode in ((both, {"all": ["--both"], "red": []}.get(compare, ["--single"])), (job["new"], ["--single"])):
    if not names: continue
    r = subprocess.run([sys.executable, "-B", "-I", f"{HERE}/beside.py", *mode, str(len(names)), *names], env={**os.environ, "RUNNER_TEMP": temp}, capture_output=True, text=True)
    status |= r.returncode; found += r.stdout + r.stderr
for (side, name), t in sorted(took.items(), key=lambda x: -x[1]): print(f"TOOK {side} {name} {t:.1f} min")
print(found + "\n".join(f"STEP {l}" for l in lines), flush=True)
if path := os.environ.get("GITHUB_STEP_SUMMARY"):
    with open(path, "a") as f: f.write(f"### {job['name']}\n" + "".join(f"- {l}\n" for l in lines) + "```\n" + "\n".join(l for l in found.split("\n") if l.startswith("BESIDE")) + "\n```\n")
sys.exit(1 if status else 0)
