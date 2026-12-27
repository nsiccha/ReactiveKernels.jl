using Pkg, TOML

# Julia 1.10 ignores Project.toml [sources]. Supply the same exact source pins
# to the batched Pkg.develop calls used by the repository's setup entrypoints:
# the core package's and the PPL examples' (MutatingFunctions, which the PPL
# examples test and the core package's MutatingFunctions extension loads),
# which must agree where both pin one package. Checkouts live beside the
# active environment so later test processes can reuse its manifest. Each
# revision has its own immutable directory. Only `url` + `rev` sources are
# pins; a project's `path` sources name this repository's own packages.
const RK_SOURCE_PROJECTS = (joinpath(@__DIR__, "..", "packages", "ReactiveKernels", "Project.toml"),
    joinpath(@__DIR__, "..", "packages", "ReactiveKernelsPPLExamples", "Project.toml"))

# ReactiveKernelsPPL lives in its own repository, nsiccha/ReactiveKernelsPPL.jl.
# The tests and benchmarks here that write `@rkppl` models take it at the commit
# `packages/Project.toml` pins (`[sources.ReactiveKernelsPPL]`).
const RK_PACKAGES_PROJECT = joinpath(@__DIR__, "..", "packages", "Project.toml")

function rk_source_pins(projects = RK_SOURCE_PROJECTS)
    sources = Dict{String,Any}()
    for project in projects
        for (name, source) in get(TOML.parsefile(project), "sources", Dict())
            haskey(source, "url") || continue
            get(sources, name, source) == source || error(
                "$name is pinned twice with different sources: $(sources[name]) and $source ($project)")
            sources[name] = source
        end
    end
    return sources
end

function rk_source_dependencies(; projects = RK_SOURCE_PROJECTS, names = nothing)
    sources = rk_source_pins(projects)
    root = joinpath(dirname(Base.active_project()), ".rk-deps")
    mkpath(root)
    specs = PackageSpec[]
    for (name, source) in sort!(collect(sources); by=first)
        isnothing(names) || name in names || continue
        url, revision = source["url"], source["rev"]
        occursin(r"^[0-9a-f]{40}$", revision) || error("expected an exact source revision for $name")
        path = joinpath(root, name * "-" * revision)
        if !isdir(path)
            run(`git clone --quiet $url $path`)
            run(`git -C $path checkout --quiet --detach $revision`)
        end
        actual = strip(read(`git -C $path rev-parse HEAD`, String))
        actual == revision || error("$name source checkout has $actual; expected $revision")
        isempty(read(`git -C $path status --porcelain`, String)) ||
            error("$name source checkout has local changes: $path")
        push!(specs, PackageSpec(path=path))
    end
    return specs
end

# The exact ReactiveKernelsPPL checkout, developed by path like the pins above:
# `Pkg.develop` takes no revision, and on Julia 1.10 a fresh environment cannot
# `Pkg.add` it before ReactiveKernels itself is developed there.
rk_ppl_dependency() =
    only(rk_source_dependencies(; projects = (RK_PACKAGES_PROJECT,), names = ("ReactiveKernelsPPL",)))

if abspath(PROGRAM_FILE) == @__FILE__
    # The core package already has URL-based [sources]. Adding the exact URL
    # pins works on 1.10 too and avoids a path/URL conflict on newer Julia.
    sources = TOML.parsefile(joinpath(@__DIR__, "..", "packages", "ReactiveKernels", "Project.toml"))["sources"]
    Pkg.add([PackageSpec(; name, url=source["url"], rev=source["rev"])
             for (name, source) in sources])
end
