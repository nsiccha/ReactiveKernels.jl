using Test

function _ci_workflow_sections(workflow)
    workflow = replace(workflow, "\r\n" => "\n")
    workflow = replace(workflow, '\r' => '\n')
    matches = (
        match(r"(?ms)^  test:\n.*?(?=^  compiled-module-smoke:)", workflow),
        match(
            r"(?ms)^  compiled-module-smoke:\n.*?(?=^  nonallocating-integration:)",
            workflow),
    )
    any(isnothing, matches) && return nothing
    return (
        workflow = workflow,
        package_matrix = something(matches[1]).match,
        smoke = something(matches[2]).match,
    )
end

@testset "CI uses ordinary compiled modules" begin
    source = read(joinpath(@__DIR__, "..", "..", "..", ".github", "workflows", "test.yml"), String)
    sections = _ci_workflow_sections(source)
    @test sections !== nothing
    isnothing(sections) && return

    workflow = sections.workflow
    package_matrix = sections.package_matrix
    smoke = sections.smoke

    crlf_sections = _ci_workflow_sections(replace(workflow, "\n" => "\r\n"))
    @test crlf_sections == sections

    @test !occursin("JULIA_PKG_PRECOMPILE_AUTO", package_matrix)
    @test !occursin("JULIA_PKG_PRECOMPILE_AUTO", workflow)
    @test !occursin("JULIA_DEPOT_PATH", workflow)
    # Branch runs must finish; only superseded pull-request runs are cancelled.
    @test occursin(
        r"(?m)^  cancel-in-progress: \$\{\{ startsWith\(github\.ref, 'refs/pull/'\) \}\}$",
        workflow)
    @test occursin("timeout-minutes: 120", package_matrix)

    # Core runs with every Julia version on Linux and the current one elsewhere.
    @test occursin("os: [ubuntu-latest, windows-latest, macOS-latest]", package_matrix)
    @test occursin("julia-version: ['lts', '1', 'pre']", package_matrix)
    excluded = split(split(package_matrix, "exclude:")[2], "steps:")[1]
    @test [(String(m[1]), String(m[2])) for m in eachmatch(r"\{ os: (\S+), julia-version: '(\w+)' \}", excluded)] ==
        [(os, version) for os in ("windows-latest", "macOS-latest") for version in ("lts", "pre")]
    # The acceptance suites run once, with LTS on Linux.
    @test [(String(m[1]), String(m[2])) for m in eachmatch(r"\{ julia-version: '(\w+)', test-shard: (\S+) \}", excluded)] ==
        [(version, shard) for version in ("1", "pre") for shard in ("acceptance-runtime", "acceptance-benchmarks")]
    @test count("- {", excluded) == 8 && !occursin("include:", package_matrix)
    # All shards hold every core file: a missing one would hide its share of them.
    shards = match(r"(?s)test-shard: >-\n +\$\{\{ fromJSON\((.*?)\) \}\}\n", package_matrix)
    @test shards !== nothing
    isnothing(shards) && return
    rest, one, all_shards = split(shards[1], "||")
    parts = [parse.(Int, (m[1], m[2])) for m in eachmatch(r"\"core --shard=(\d+)/(\d+)\"", all_shards)]
    @test length(parts) > 1
    @test parts == [(part, length(parts)) for part in eachindex(parts)]
    # The KB starts each option except `all`. The extra Julia 1.12 run has its own part.
    options = match(r"(?m)^        options: \[(.*)\]$", workflow)
    @test options !== nothing && strip.(split(options[1], ','), Ref([' ', '\''])) ==
        ["all"; string.(eachindex(parts)); "rest"; "derivatives-1.12"]
    @test occursin("\n    if: \${{ inputs.part != 'derivatives-1.12' }}\n", package_matrix)
    @test occursin("format('[\"core --shard={0}/$(length(parts))\"]', inputs.part)", one)
    acceptance = "\"acceptance-runtime\", \"acceptance-benchmarks\""
    @test occursin("inputs.part == 'rest' && '[$acceptance]'", rest) && occursin(acceptance, all_shards)
    for job in ("compiled-module-smoke", "nonallocating-integration", "example-packages")
        text = match(Regex("(?ms)^  $job:\\n.*?(?=^    steps:)"), workflow)
        @test text !== nothing && occursin(
            "if: \${{ !inputs.part || inputs.part == 'all' || inputs.part == 'rest' }}\n", text.match)
    end
    # The example packages take two jobs, which together leave none out. The one that names
    # no package also runs the checks of all packages.
    examples = match(r"(?ms)^  example-packages:\n.*?(?=^  [\w-]+:)", workflow)
    @test examples !== nothing && occursin(
        "        packages: [ReactiveKernelsDerivatives, --exclude=ReactiveKernelsDerivatives]\n", examples.match) &&
        occursin("packages/test.jl \${{ matrix.packages }}\n", examples.match)
    # A failing shard must leave the other three running on the same commit.
    nightly = match(r"(?ms)^  derivatives-1-12:\n.*?(?=^  [\w-]+:|\z)", workflow)
    @test nightly !== nothing
    isnothing(nightly) && return
    derivatives = nightly.match
    @test occursin("\n    if: \${{ inputs.part == 'derivatives-1.12' }}\n", derivatives)
    @test occursin("\n    runs-on: ubuntu-latest\n", derivatives)
    @test occursin("\n      fail-fast: false\n", derivatives)
    @test occursin("\n        shard: ['1/4', '2/4', '3/4', '4/4']\n", derivatives)
    @test occursin("ref: \${{ inputs.commit }}\n", derivatives)
    @test occursin("version: '1.12'\n", derivatives)
    @test occursin("packages/test.jl ReactiveKernelsDerivatives --shard=\${{ matrix.shard }}\n", derivatives)
    # Every part of a day tests the same commit, and none cancels another.
    @test count("ref: \${{ inputs.commit }}\n", workflow) == count("uses: actions/checkout@", workflow)
    @test occursin("  group: \${{ github.workflow }}-\${{ github.ref }}-\${{ inputs.part }}\n", workflow)
    # setup-julia refuses x64 on the arm64 runners of macOS.
    @test !occursin(r"(?m)^ +arch:", package_matrix)
    # The parts of one Julia version and system share a cache.
    @test occursin("include-matrix: false", package_matrix)
    @test occursin("cache-name: julia-cache;tests;\${{ matrix.julia-version }}", package_matrix)
    @test occursin("uses: julia-actions/cache", package_matrix)
    @test occursin(
        "if: matrix.test-shard != 'acceptance-runtime'", package_matrix)
    @test occursin(
        "if: matrix.test-shard == 'acceptance-runtime'", package_matrix)
    @test occursin("fetch-depth: 0", package_matrix)
    @test length(collect(eachmatch(
        r"uses: actions/checkout@v[0-9]+", package_matrix))) == 2
    @test !occursin(r"compiled_modules:\s*no", workflow)
    @test !occursin("cache-compiled: false", workflow)
    @test length(collect(eachmatch(r"compiled_modules:", workflow))) == 1
    @test occursin("compiled_modules: \"yes\"", package_matrix)

    @test !occursin("uses: julia-actions/cache", smoke)
    @test occursin("timeout-minutes: 30", smoke)
    @test occursin("julia-version: ['1', 'pre']", smoke)
    @test occursin("--compiled-modules=yes", smoke)
    # The pinned unregistered source dependencies are resolved into the
    # repository project before the fresh depot instantiates it.
    sources = findfirst("--project=packages/ReactiveKernels deps/source_dependencies.jl", smoke)
    instantiate = findfirst("--compiled-modules=yes --project=packages/ReactiveKernels -e 'using Pkg; Pkg.instantiate()", smoke)
    @test sources !== nothing && instantiate !== nothing &&
        last(sources) < first(instantiate)
    @test occursin("Pkg.precompile(; strict=true)", smoke)
    @test occursin("using ReactiveKernels", smoke)

    # The required check covers every job that runs on a pull request or on `all`.
    # Including the nightly-only job would make its skipped result fail that check.
    jobs = [m[1] for m in eachmatch(r"(?m)^  ([\w-]+):$", split(workflow, "\njobs:\n")[2])]
    section = match(r"(?ms)^  all-tests:\n.*?(?=^  [\w-]+:|\z)", workflow)
    @test section !== nothing
    isnothing(section) && return
    gate = section.match
    @test occursin(r"(?m)^    name: all tests$", gate)
    # A part skips the jobs of the others. On a pull request `inputs.part` is empty.
    @test occursin("\n    if: always() && (!inputs.part || inputs.part == 'all')\n", gate)
    needs = match(r"(?m)^    needs: \[([^\]]+)\]$", gate)
    @test needs !== nothing &&
        Set(strip.(split(needs[1], ','))) == setdiff(Set(jobs), ["all-tests", "derivatives-1-12"])
    @test occursin("RESULTS: \${{ toJSON(needs) }}", gate)
    @test occursin("jq -e 'length > 0 and all(.[]; .result == \"success\")' <<< \"\$RESULTS\"", gate)
end
