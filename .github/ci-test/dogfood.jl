# After environment.jl: Enzyme and EnzymeCore of ENZYME_REV of the public repair line in place of the registered ones,
# with the native library that it declares. Nothing is precompiled before the library is in the preferences.
using Pkg
const REV = ENV["ENZYME_REV"]
Pkg.add([PackageSpec(url = "https://github.com/nsiccha/Enzyme.jl", rev = REV),
         PackageSpec(url = "https://github.com/nsiccha/Enzyme.jl", rev = REV, subdir = "lib/EnzymeCore")])
const PLACE = only(p.source for p in values(Pkg.dependencies()) if p.name == "Enzyme")
const NATIVE = joinpath(PLACE, "deps", "dogfood-libenzyme")
const HERE = dirname(Base.active_project())
run(`$(Base.julia_cmd()) --startup-file=no $(joinpath(NATIVE, "install.jl")) $HERE`)
get(ENV, "CANARIES", "1") == "1" && run(`$(Base.julia_cmd()) --startup-file=no --project=$HERE $(joinpath(NATIVE, "canaries.jl"))`)
Pkg.status(["Enzyme", "EnzymeCore", "Enzyme_jll"]; mode = Pkg.PKGMODE_MANIFEST)
println("DOGFOOD at ", PLACE)
