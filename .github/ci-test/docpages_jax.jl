# The JAX pages of the site, with their examples run.
import Pkg
haskey(Pkg.project().dependencies, "Documenter") || Pkg.add("Documenter"; preserve = Pkg.PRESERVE_ALL, io = devnull)
using Documenter, ReactiveKernels, ReactiveKernelsDistributionKernels, ReactiveKernelsCpp, ReactiveKernelsJS, ReactiveKernelsWGSL, ReactiveKernelsJAX
const DOCPAGES = ("base-operations.md", "exported-structs.md", "fourier-sums.md", "jax-array-loops.md", "jax-helpers.md", "jax-independent-loops.md", "jax-install.md", "jax-local-functions.md", "jax-plate-layouts.md", "jax-prepared-parts.md", "jax-records.md", "jax-translations.md", "jax.md", "procedure-drivers.md", "procedures.md", "reductions-along-a-dimension.md")
# What `docs/make.jl` and the pages before these load.
using MutatingFunctions
for file in ("Tutorials.jl", "WebAssembly.jl")
    Base.include(Main, joinpath(pkgdir(ReactiveKernels), "docs", file))
end
const DOCSRC = joinpath(pkgdir(ReactiveKernels), "docs", "src")
@testset "examples of the JAX pages" begin
    mktempdir() do dir
        mkpath(joinpath(dir, "src")); foreach(p -> cp(joinpath(DOCSRC, p), joinpath(dir, "src", p)), DOCPAGES)
        write(joinpath(dir, "src", "index.md"), "# Check\n")
        # Links lead to pages that are left out here; a failing example stays an error.
        makedocs(; root = dir, sitename = "check", pages = ["index.md", DOCPAGES...], checkdocs = :none, doctest = false,
                 warnonly = [:cross_references, :docs_block, :missing_docs], remotes = nothing,
                 format = Documenter.HTML(; prettyurls = false, edit_link = nothing, repolink = nothing, size_threshold = nothing, inventory_version = ""))
        for p in DOCPAGES
            page = joinpath(dir, "build", replace(p, ".md" => ".html"))
            @test isfile(page)
            println(p, ": ", filesize(page), " bytes")
        end
    end
end
