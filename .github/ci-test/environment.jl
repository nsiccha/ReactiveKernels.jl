# environment.jl OUT CHANGE MAIN PACKAGES...: resolves one environment for test files of the checkout CHANGE and writes it to OUT/change. MAIN is the checkout
# of the commit to compare with, or empty. For it the environment is written a second time, to OUT/main: the same versions and the same folders of every
# package that is not of the checkout itself. PACKAGES are the packages of the repository that the files load. plan.py has already refused two commits
# that declare other packages.
ENV["JULIA_PKG_PRECOMPILE_AUTO"] = "0"
using Pkg, TOML
const out, change = abspath.(ARGS[1:2])
const main = isempty(ARGS[3]) ? "" : abspath(ARGS[3])
const wanted = ARGS[4:end]
include(joinpath(change, "deps", "source_dependencies.jl"))
project(root, name) = joinpath(root, "packages", name, "Project.toml")
const own = filter(name -> isfile(project(change, name)), wanted)
mkpath(joinpath(out, "change"))
Pkg.activate(joinpath(out, "change"))
# The packages that no registry has at the version needed, from all the lists that name one, as `packages/setup.jl` does: FourierTools is only in the list of
# `packages/`, and ReactiveKernelsJAX needs it.
const lists = (RK_SOURCE_PROJECTS..., RK_PACKAGES_PROJECT)
const pinned = setdiff(keys(rk_source_pins(lists)), setdiff(["ReactiveKernelsPPL"], wanted))
Pkg.develop([[PackageSpec(path = dirname(project(change, name))) for name in own]; rk_source_dependencies(; projects = lists, names = pinned)])
const declared = [TOML.parsefile(project(change, name)) for name in own]
const names = union((keys(get(p, "deps", Dict())) for p in declared)..., (get(get(p, "targets", Dict()), "test", String[]) for p in declared)...,
    ("DifferentiationInterface", "Enzyme", "BenchmarkTools", "StaticArrays", "SpecialFunctions"))
Pkg.add(sort!(collect(setdiff(filter(!startswith("ReactiveKernels"), names), keys(Pkg.project().dependencies)))))
Pkg.instantiate()
const manifest = TOML.parsefile(joinpath(out, "change", "Manifest.toml"))
for (name, entries) in manifest["deps"], entry in entries
    haskey(entry, "path") && (entry["path"] = normpath(joinpath(out, "change", entry["path"])))
end
save(side) = write(joinpath(out, side, "Manifest.toml"), sprint(io -> TOML.print(io, manifest; sorted = true)))
save("change")
if !isempty(main)
    moved = String[]
    for (name, entries) in manifest["deps"], entry in entries
        startswith(get(entry, "path", ""), change * "/") || continue
        entry["path"] = main * entry["path"][length(change)+1:end]; push!(moved, name)
        theirs = get(TOML.parsefile(joinpath(entry["path"], "Project.toml")), "version", entry["version"])
        theirs == entry["version"] || println("VERSION ", name, ": ", entry["version"], " on the change, ", theirs, " on the other commit")
        entry["version"] = theirs
    end
    issetequal(moved, own) || error("the environment names the folders of $(join(moved, ", ")), not those of $(join(own, ", "))")
    mkpath(joinpath(out, "main")); save("main")
    cp(joinpath(out, "change", "Project.toml"), joinpath(out, "main", "Project.toml"); force = true)
end
println("ENVIRONMENT ", length(manifest["deps"]), " packages, of this repository ", join(own, ", "))
for name in ("Enzyme", "EnzymeCore", "Enzyme_jll", "DifferentiationInterface", "MutatingFunctions")
    haskey(manifest["deps"], name) && println("RESOLVED ", name, " ", get(only(manifest["deps"][name]), "version", ""))
end
