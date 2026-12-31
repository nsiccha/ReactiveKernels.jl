# Compare the WebGPU shaders of two Julia projects

Use the **same test files** with each project. Each project must already load
`ReactiveKernels`, `ReactiveKernelsWGSL`, `SpecialFunctions` and the standard
libraries used by the tests. The recorder runs Julia offline. Set `JULIA` to
choose an executable. Use the same Julia version on both sides.

From the repository root in Bash, set `MAIN_ENV` and `NEW_ENV` to the two
project directories. Choose a fresh output directory for each run.

```bash
tool=benchmark/webgpu_record
tests=packages/ReactiveKernelsWGSL/test
files=(test_wgsl.jl test_wgsl_precision.jl test_wgsl_pairs.jl
       test_wgsl_specialfunctions.jl test_wgsl_providers.jl test_wgsl_rules.jl
       test_wgsl_gathered_sums.jl test_wgsl_evalpoly.jl)
out=$(mktemp -d)
"$tool/record.sh" "$MAIN_ENV" "$tests" "$out/main" "${files[@]}"
"$tool/record.sh" "$NEW_ENV"  "$tests" "$out/new"  "${files[@]}"
python3 "$tool/compare.py" "$out/main" "$out/new"
```

This example selects eight printer files. It excludes
`test_wgsl_list_aliases.jl`, which always reloads `wgsl_chrome.jl`.
Reloading it can replace the browser availability flag the recorder uses,
so Chrome could start with `DEVICE=0` or the recorder could miss a device
check with `DEVICE=1`.

The package suite checks registration separately in `test_wgsl_package.jl`.
For a smaller comparison, pass just the file names you need.

## What a recording covers

Each file runs in its own module in one Julia process. The recorder forwards
public WebGPU requests to the loaded printer. It saves each returned
`WGSLSource.shader` verbatim, each thrown `WGSLEmissionError` and each step
returned by `wgsl_refusals`. Attempts handled inside the printer stay internal.
For example, `test_wgsl_0137_2.wgsl` is the second shader returned at line 137
of `test_wgsl.jl`. A missing stack location gives line 0. Refusals have their
own sequence and the suffix `.refused`.

Check the package paths, per-file test and shader counts, and exit status in
the terminal. The full log sits beside each directory, for example
`$out/new.txt`. A failed test file leaves the remaining files to run and makes
the command exit unsuccessfully.

By default the tests skip browser checks. Set `DEVICE=1` before each
`record.sh` command to run the tests' numerical checks with Python 3 and
Chrome or Chromium on its software WebGPU device. In this mode each file
must report `device true`. For changed shaders, check the device assertions
in the affected cases on both sides. A matching text alone says nothing
about the accuracy of the result.

## Read the comparison

The counts for shaders and refusals are separate. The comparison exits 0
when at least one shader matches and all recordings agree byte for byte.
It exits 1 for differences or no shared shaders and 2 for invalid input.
Check both recording exits as well. Two failed runs can have identical
partial output.

For matched files that differ, `$out/new.raw.diff` shows the original lines.
`$out/new.diff` also shows the change with numbered `v_` and `p_` names
simplified and their simple declarations omitted. This second view helps
locate changes and has no effect on equality. For one test file with three
new lines after line 50, append `--shift=50:3` to the comparison. A negative
count describes deleted lines.

To check the comparison itself, compare `"$out/main"` with itself. Then
copy that directory to a fresh one, change one `.wgsl` file in the copy
and compare the original with the copy. Expect exit 1 and one shader
under `other text`.
