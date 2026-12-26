# Our Enzyme line at an exact commit, with the EnzymeCore beside it.
using Pkg
commit = "671968b59b9e4fbbe4e32fbfe7dc952e436e82c1"; path = joinpath(ENV["RUNNER_TEMP"], "Enzyme.jl")
isdir(path) || run(`git clone --quiet --branch dogfood https://github.com/nsiccha/Enzyme.jl.git $path`); run(`git -C $path checkout --quiet --detach $commit`)
Pkg.develop([PackageSpec(; path), PackageSpec(; path = joinpath(path, "lib", "EnzymeCore"))]); Pkg.precompile(); Pkg.status(["Enzyme", "EnzymeCore", "Enzyme_jll"]; mode = PKGMODE_MANIFEST)
