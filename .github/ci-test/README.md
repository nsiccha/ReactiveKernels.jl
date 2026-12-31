# Testing a commit on GitHub

`Test a commit` (`.github/workflows/ci-test.yml`) runs chosen test files of one commit on GitHub, with another commit beside it if you ask for one.

1. Start from the commit to test. If `main` has a newer version of these scripts, merge it first.
2. Change `request.toml`, and nothing else. Its comments name every key.
3. Check the request: `python3 -B .github/ci-test/plan.py`. It says within seconds what is wrong, which jobs would run, and what a pattern leaves out.
4. Commit, then `kb-ci-test all`. The commit is not for landing.

```toml
compare_with = "main"
files = ["ReactiveKernels/test_bound_statistics", "ReactiveKernelsJAX/test_jax_host_*"]
```

GitHub only knows the commits that a branch there holds. A commit named in `commit` or `compare_with` therefore has to be an ancestor of the test commit, or
on `main`.

## What runs

- **read the request** ends within seconds if something is wrong: a commit that GitHub does not have, a file that does not exist or that no runner lists, two
  commits with the same packages, or an unknown key.
- **compile the packages**, one job for each Julia version, resolves one environment for both commits and compiles it.
- **the files**, `jobs` for each version. They compile nothing: the lines `COMPILED HERE` say so, and a job that had to carries a warning. Each file has a
  process of its own, two at a time (`at_once`, at most four). A file that measures times runs after the others, alone.

With `compare = "red"` the other commit runs only the files that failed. A job is green if nothing is left to be read: every file passed, or it failed in the
same checks with the same printed text on both commits. Look for these lines in its log:

- `BESIDE file | verdict | …`, and `BESIDE end` with the number of files to be read;
- `STEP` and `TOOK`, the minutes and the most memory used.

The artifact `logs-…` holds the whole logs of both sides, `change` and `main` (the other commit, whichever it is).

## Changing the scripts

`plan.py` reads what the packages here need from their `Project.toml`. For ReactiveKernelsPPL, which `packages/Project.toml` pins in its own repository, `PINNED`
in `plan.py` says it. When a new pin needs another package of this repository, add it there: `python3 -B .github/ci-test/check_pinned.py` reads the pinned
`Project.toml` over the network and names what is missing. `kb-fleet.toml` runs it before every landing.

`python3 -B .github/ci-test/test_request.py` and `python3 -B -I .github/ci-test/test_beside.py` test the request and comparison without Julia.
Run `julia --startup-file=no .github/ci-test/test_one_side.jl` on each Julia version to check the test counts and process exit codes. It uses only the standard library.
