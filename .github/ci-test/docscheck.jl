# The site's pages without running their examples: every docstring a page asks for
# exists, every exported name is on a page, every link leads somewhere. As in
# docs/make.jl a warning is an error; Vitepress and the tutorials' figures are left out.
import Pkg
haskey(Pkg.project().dependencies, "Documenter") || Pkg.add("Documenter"; preserve = Pkg.PRESERVE_ALL, io = devnull)
using Documenter
const DOCS = joinpath(pkgdir(ReactiveKernels), "docs")
const DOCMODULES = Module[ReactiveKernels]
Base.identify_package("ReactiveKernelsDistributionKernels") === nothing ||
    push!(DOCMODULES, Core.eval(Main, :(using ReactiveKernelsDistributionKernels; ReactiveKernelsDistributionKernels)))
# The back ends that are packages of their own, as docs/make.jl names them.
for name in ("ReactiveKernelsJS", "ReactiveKernelsFlatPPL", "ReactiveKernelsCpp", "ReactiveKernelsWGSL", "ReactiveKernelsJAX")
    occursin(name, read(joinpath(DOCS, "make.jl"), String)) && push!(DOCMODULES, Core.eval(Main, :(using $(Symbol(name)); $(Symbol(name)))))
end
include(joinpath(DOCS, "lint.jl"))
@testset "the site's pages, examples not run" begin
    mktempdir() do dir
        cp(joinpath(DOCS, "src"), joinpath(dir, "src"))
        makedocs(; root = dir, sitename = "check", modules = DOCMODULES, pages = SITE_PAGES, checkdocs = :exports,
                 warnonly = false, draft = true, doctest = false, remotes = nothing,
                 format = Documenter.HTML(; prettyurls = false, edit_link = nothing, repolink = nothing, size_threshold = nothing, inventory_version = ""))
        for name in ("flatppl_source", "flatppl_segments")
            shown = sum(count("id=\"ReactiveKernels.$name\"", read(joinpath(r, f), String)) for (r, _, fs) in walkdir(joinpath(dir, "build")) for f in fs if endswith(f, ".html"))
            println(name, " is documented ", shown, " time(s) on the site"); @test shown == 1
        end
        @test isfile(joinpath(dir, "build", "emission-api.html")) || !any(p -> last(p) == "emission-api.md", reduce(vcat, last.(SITE_PAGES)))
    end
end
