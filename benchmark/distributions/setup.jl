#!/usr/bin/env julia

using Pkg
include(joinpath(@__DIR__, "..", "..", "deps", "source_dependencies.jl"))

Pkg.activate(@__DIR__)
const SOURCE_PROJECTS = (joinpath(@__DIR__, "..", "..", "packages", "ReactiveKernels", "Project.toml"),)
const PROJECT_FILE = joinpath(@__DIR__, "Project.toml")
const PROJECT_CONTRACT = read(PROJECT_FILE, String)
try
    cd(@__DIR__) do
        Pkg.develop([PackageSpec[
            PackageSpec(path = "../../packages/ReactiveKernels"),
            PackageSpec(path = "../../packages/ReactiveKernelsDistributionKernels"),
        ]; [PackageSpec(path = relpath(spec.path, @__DIR__))
            for spec in rk_source_dependencies(; projects = SOURCE_PROJECTS)]])
    end
    # Record public source URLs in the committed lock, so it remains portable.
    Pkg.add([PackageSpec(; name, url=source["url"], rev=source["rev"])
        for (name, source) in rk_source_pins(SOURCE_PROJECTS)])
finally
    # Source setup must not promote the root's transitive dependencies here.
    write(PROJECT_FILE, PROJECT_CONTRACT)
end
Pkg.resolve()
Pkg.instantiate()
