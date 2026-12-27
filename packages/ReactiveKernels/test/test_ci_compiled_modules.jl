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
    pairs_of(text) = [(String(m[1]), String(m[2]), m[3] === nothing ? nothing : String(m[3]))
        for m in eachmatch(r"\{ os: (\S+), julia-version: '(\w+)'(?:, test-shard: (\S+))? \}", text)]
    excluded, included = split(split(package_matrix, "exclude:")[2], "include:")
    @test pairs_of(excluded) == [(os, version, nothing)
        for os in ("windows-latest", "macOS-latest") for version in ("lts", "pre")]
    @test pairs_of(included) == [("ubuntu-latest", "lts", shard)
        for shard in ("acceptance-runtime", "acceptance-benchmarks")]
    # The parts hold every core file: a missing one would hide its share of them.
    parts = [parse.(Int, (m[1], m[2])) for m in eachmatch(r"(?m)^ +- core --shard=(\d+)/(\d+)$", package_matrix)]
    @test length(parts) > 1
    @test parts == [(part, length(parts)) for part in eachindex(parts)]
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

    # GitHub requires one stable check after every test job. A skipped
    # dependent job would let a failed prerequisite satisfy that check.
    jobs = [m[1] for m in eachmatch(r"(?m)^  ([\w-]+):$", split(workflow, "\njobs:\n")[2])]
    section = match(r"(?ms)^  all-tests:\n.*?(?=^  [\w-]+:|\z)", workflow)
    @test section !== nothing
    isnothing(section) && return
    gate = section.match
    @test occursin(r"(?m)^    name: all tests$", gate)
    @test occursin(r"(?m)^    if: always\(\)$", gate)
    needs = match(r"(?m)^    needs: \[([^\]]+)\]$", gate)
    @test needs !== nothing &&
        Set(strip.(split(needs[1], ','))) == setdiff(Set(jobs), ["all-tests"])
    @test occursin("RESULTS: \${{ toJSON(needs) }}", gate)
    @test occursin("jq -e 'length > 0 and all(.[]; .result == \"success\")' <<< \"\$RESULTS\"", gate)
end
