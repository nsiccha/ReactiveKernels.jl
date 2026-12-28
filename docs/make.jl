using Documenter, DocumenterVitepress, ReactiveKernels
using ReactiveKernelsDistributionKernels, ReactiveKernelsJAX, ReactiveKernelsCpp, ReactiveKernelsFlatPPL, ReactiveKernelsJS, ReactiveKernelsWGSL
using AlgebraOfVega: write_vitepress_head
using DocsFits: vitepress_theme_install

include("lint.jl")  # also defines `SITE_PAGES`
include("Tutorials.jl")
include("WebAssembly.jl")

# Figures: DocsFits' script draws them, and AlgebraOfVega supplies what it loads.
# Both write into `src`, where Git ignores it. The site serves every script itself.
let site = joinpath(@__DIR__, "src", ".vitepress")
    vitepress_theme_install(joinpath(site, "theme"))
    write_vitepress_head(joinpath(site, "vega-head.mts"), joinpath(@__DIR__, "src", "public"); source=:vendor)
end

makedocs(
    sitename = "ReactiveKernels.jl",
    repo = Documenter.Remotes.GitHub("nsiccha", "ReactiveKernels.jl"),
    modules = [ReactiveKernels, ReactiveKernelsDistributionKernels, ReactiveKernelsJAX, ReactiveKernelsCpp, ReactiveKernelsFlatPPL, ReactiveKernelsJS, ReactiveKernelsWGSL],
    plugins = [Tutorials.BuildAssets()],
    format = DocumenterVitepress.MarkdownVitepress(
        repo = "github.com/nsiccha/ReactiveKernels.jl",
        devurl = "dev",
        devbranch = "main",
    ),
    pages = SITE_PAGES,
    checkdocs = :exports,
    warnonly = false,
)

DocumenterVitepress.deploydocs(
    repo = "github.com/nsiccha/ReactiveKernels.jl",
    devbranch = "main",
    push_preview = true,
    # Keep `gh-pages` at one commit. Pkg fetches every branch of a repository it
    # installs by URL, so each kept build would be downloaded by every such install.
    forcepush = true,
)
