using FileWatching.Pidfile: mkpidlock
using Pkg

include(joinpath(@__DIR__, "..", "..", "..", "deps", "source_dependencies.jl"))

function precompile_consumer(paths; extra = nothing)
    # Julia 1.10 ignores [sources]. These checkouts belong to the temporary
    # project, so different consumers can prepare them in parallel.
    specs = [PackageSpec(path = path) for path in paths]
    append!(specs, rk_source_dependencies())

    # Pkg may also clone transitive [sources] into the shared depot. On
    # Julia 1.12 another resolver can open a clone before it has a valid HEAD.
    # Serialize only resolution and installation, not the image builds.
    lockfile = joinpath(first(DEPOT_PATH), "rk-consumer-setup.pid")
    mkpidlock(lockfile; stale_age = 300) do
        withenv("JULIA_PKG_PRECOMPILE_AUTO" => "0") do
            Pkg.develop(specs)
            isnothing(extra) || Pkg.add(extra)
        end
    end
    Pkg.precompile()
end
