module TestPiracies

using Test, TOML
import Aqua

# An extension has its own PkgId, but it can extend functions or dispatch on
# types defined by its parent package. Check the defining module so aliases
# of foreign types (such as a particular SubArray) stay foreign.
struct PackageModules
    roots::Vector{Module}
end
Base.in(x, owner::PackageModules) = Base.moduleroot(parentmodule(x)) in owner.roots

function check_package(dir, project)
    package = Base.require(@__MODULE__, Symbol(project["name"]))
    @test samefile(pkgdir(package), dir)
    roots = Module[package]
    @testset "$name" for (name, triggers) in get(project, "extensions", Dict())
        for trigger in (triggers isa String ? (triggers,) : triggers)
            Base.require(@__MODULE__, Symbol(trigger))
        end
        extension = Base.get_extension(package, Symbol(name))
        @test extension !== nothing
        isnothing(extension) || push!(roots, extension)
    end

    # Aqua.test_piracies filters out methods defined in submodules. Use the
    # same detector on its recursive collection so that the example modules
    # are covered without walking Julia's method tables once per example.
    owner = PackageModules(roots)
    pirates = filter(Aqua.Piracy.all_methods(roots...)) do method
        Aqua.Piracy.is_pirate(method; treat_as_own = owner)
    end
    @test isempty(pirates)
end

@testset "Type piracy" begin
    for dir in (dirname(@__DIR__), readdir(@__DIR__; join = true)...)
        path = joinpath(dir, "Project.toml")
        isfile(path) || continue
        project = TOML.parsefile(path)
        @testset "$(project["name"])" begin
            check_package(dir, project)
        end
    end
end

end
