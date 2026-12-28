# The lint that all our documentation sites share, from the DocsFits commit that
# Project.toml pins. It needs no installed package, but the network: `julia docs/lint.jl`.
# Through git, because raw.githubusercontent.com refuses some GitHub runners (503).
using TOML
include("pages.jl")
let source = TOML.parsefile(joinpath(@__DIR__, "Project.toml"))["sources"]["DocsFits"], dir = mktempdir()
    run(`git clone -q --no-checkout $(source["url"]) $dir`)
    run(`git -C $dir checkout -q --detach $(source["rev"])`)
    include(joinpath(dir, "src", "Lint.jl"))
end
let root = dirname(@__DIR__), packages = ("DistributionKernels", "JAX", "Cpp", "JS", "FlatPPL")
    Lint.lint_docs(@__DIR__, SITE_PAGES; figure="fit_figure(", readme=joinpath(root, "README.md"),
        example_contains=["Tutorials.receipt(", "<summary>Reproduce</summary>"],
        # C declarations, messages and commands for the reader, which no page can execute.
        static_fences=["cpp-gradient.md" => "c", "cpp-aggregate.md" => "c", "cpp-bindings.md" => "text",
            "cpp-categorical.md" => "text", "cpp-library.md" => "text", "jax-install.md" => "text",
            "jax-data.md" => "text", "jax-records.md" => "text",
            "undefined-names.md" => "text"],
        # Exported docstrings are rendered into the reference pages too.
        sources=[joinpath(root, "packages", "ReactiveKernels", "src"); [joinpath(root, "packages", "ReactiveKernels" * p, "src") for p in packages]])
end
