using Documenter, DocumenterVitepress, ReactiveKernels
using ReactiveKernelsDistributionKernels, ReactiveKernelsCpp, ReactiveKernelsFlatPPL, ReactiveKernelsJS, ReactiveKernelsWGSL, AlgebraOfVega

include("pages.jl")
include("lint.jl")
lint_docs(SITE_PAGES)
include("Tutorials.jl")
include("WebAssembly.jl")

makedocs(
    sitename = "ReactiveKernels.jl",
    repo = Documenter.Remotes.GitHub("nsiccha", "ReactiveKernels.jl"),
    modules = [ReactiveKernels, ReactiveKernelsDistributionKernels, ReactiveKernelsCpp, ReactiveKernelsFlatPPL, ReactiveKernelsJS, ReactiveKernelsWGSL],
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
