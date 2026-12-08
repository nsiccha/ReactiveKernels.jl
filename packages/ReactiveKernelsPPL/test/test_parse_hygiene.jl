# Parse hygiene (runs FIRST in runtests.jl): every `.jl` file under
# `test/` must whole-parse with zero `:error`/`:incomplete` nodes. A file
# that fails this aborts the suite at its own `include` with a `LoadError`
# AFTER all earlier legs ran — on 2026-09-28 a missing `end` in
# `test_spline.jl` (dropped by `b83fcbcf`'s HLO-leg insertion) surfaced
# only after the minute-long XLA leg and was misattributed to
# Reactant/XLA for a full investigation cycle
# (snag `spline-xla-leg-t-d1e7f6ca`). Failing fast here names the file.
function _parse_hygiene_bad_nodes(code::String)
    n = 0
    function walk(x)
        if x isa Expr
            (x.head === :error || x.head === :incomplete) && (n += 1)
            foreach(walk, x.args)
        end
    end
    walk(Meta.parseall(code))
    return n
end

@testset "test-file parse hygiene" begin
    bad = String[]
    total = 0
    for (root, _, files) in walkdir(@__DIR__)
        for f in sort(files)
            endswith(f, ".jl") || continue
            total += 1
            p = joinpath(root, f)
            _parse_hygiene_bad_nodes(read(p, String)) > 0 && push!(bad, p)
        end
    end
    @test total > 0
    @test isempty(bad)
end

# A comment line between a docstring and its definition makes Julia parse the
# docstring as a separate string that documents nothing: `?PartitionQuery` and
# every `@ref` to it then find no docstring. Each such string is a bare string
# statement at a module's top level, so this reads the package sources with
# Julia's parser and reports where one is.
function _detached_docstrings!(found, ex, file)
    Meta.isexpr(ex, (:toplevel, :block)) || return found
    line = 0
    for a in ex.args
        if a isa LineNumberNode
            line = a.line
        elseif a isa String || Meta.isexpr(a, :string)
            push!(found, "$file:$line")
        elseif Meta.isexpr(a, :module)
            _detached_docstrings!(found, a.args[3], file)
        end
    end
    return found
end

@testset "source docstrings attach to their definitions" begin
    found = String[]
    total = 0
    for pkg in (ReactiveKernelsPPL.ReactiveKernels, ReactiveKernelsPPL), dir in ("src", "ext")
        root = pkgdir(pkg, dir)
        isdir(root) || continue
        for (d, _, files) in walkdir(root), f in sort(files)
            endswith(f, ".jl") || continue
            total += 1
            p = joinpath(d, f)
            _detached_docstrings!(found, Meta.parseall(read(p, String); filename = p), p)
        end
    end
    @test total > 0
    @test isempty(found)
    # The public query types whose docstrings a comment had detached.
    meta = Base.Docs.meta(ReactiveKernelsPPL)
    for name in (:PartitionQuery, :FactorQueryAD, :CellFactorQuery, :MarginalizedLatentQuery)
        @test haskey(meta, Base.Docs.Binding(ReactiveKernelsPPL, name))
    end
end
