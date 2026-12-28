using ReactiveKernels, ReactiveKernelsWGSL, Test
using ReactiveKernels.Procedures: Procedure, Call
isdefined(@__MODULE__, :rk_wgsl_available) || include("wgsl_chrome.jl")

@kernel wgsl_rows(x::Matrix{Float64}, table::Matrix{Float64}, index::Vector{Int}) = begin
    rows = table[index, :]
    y::Vector{Float64} = vec(sum(x .* rows; dims = 2))
end
@kernel wgsl_columns(x, table, index) = begin
    rows = table[index, :]
    products = rows .* x
    y = sum(products; dims = 1)
end
@kernel wgsl_inline_rows(x, table, index) = begin
    y = sum(table[index, :] .* x; dims = 2)
end
@kernel wgsl_inline_columns(x, table, index) = begin
    y = dropdims(sum(x .* table[index, :]; dims = 1); dims = 1)
end
@kernel wgsl_selected_rows(table, index::AbstractVector{Int}) = begin
    rows = table[index, :]
    return rows
end
@kernel wgsl_checked_rows(x, table, index) = begin
    rows = wgsl_selected_rows(table, index)
    y = vec(sum(x .* rows; dims = 2))
end
@kernel wgsl_alias_columns(x, table, index) = begin
    rows = table[index, :]
    same = identity(rows)
    products = identity(same .* x)
    y = sum(products; dims = 1)
end
@kernel wgsl_keep_tables(x, table, index) = begin
    rows = table[index, :]
    products = rows .* x
    y = sum(products; dims = 1)
    return rows, products, y
end

@kernel wgsl_squared_rows(table, index) = begin
    rows = table[index, :]
    y = sum(rows .* rows; dims = 1)
end
@kernel wgsl_squared_alias(table, index) = begin
    rows = table[index, :]
    y = sum(rows .* identity(rows); dims = 1)
end

@noinline gathered_bytes(f::F, inputs) where {F} = @allocated f(inputs...)

@testset "sums of products with indexed rows" begin
    # Only the small table varies between items. The two large intermediates
    # would take n*k entries each, including when a single row is repeated.
    shared = (:x, :index)
    inputs(n, k) = (reshape(collect(1.0:n*k), n, k), reshape(collect(2.0:2k+1), 2, k),
                     [mod1(i + 1, 2) for i in 1:n])
    for (spec, axis, flatten) in ((wgsl_rows, 2, true), (wgsl_columns, 1, false),
                                  (wgsl_inline_rows, 2, false), (wgsl_inline_columns, 1, true),
                                  (wgsl_checked_rows, 2, true), (wgsl_alias_columns, 1, false))
        p = Procedure(:gathered; inputs = [:x => Matrix{Float64}, :table => Matrix{Float64}, :index => Vector{Int}],
                      outputs = (:y,), body = [Call(:y, KernelCallee(spec; want = :y), (:x, :table, :index))])
        held = prepare_nonallocating(p)
        native = prepare(spec; want = :y)
        x, table, index = inputs(5, 3)
        for args in ((x, table, index), (x, table, [2]), (x, table[:, 1:1], index),
                     (x[1:1, :], table, index), inputs(5, 0), inputs(0, 3))
            a, b, j = args
            expected = sum(a .* b[j, :]; dims = axis)
            result = flatten ? vec(expected) : expected
            @test native(args...) == result
            @test held(args...) == result
            @test gathered_bytes(held, args) == 0
        end
        @test_throws DimensionMismatch held(x, table, index[1:3])
        @test_throws BoundsError held(x, table, [0])
        source = wgsl_source(spec, x, table, index; shared)
        large = wgsl_source(spec, inputs(37, 13)...; shared)
        @test source.shader == large.shader
        entries = sum(m -> parse(Int, m[1]), eachmatch(r"entries: (\d+)", large.layout))
        @test 0 < entries <= 2 * 13 + (axis == 2 ? 37 : 13)
        if rk_wgsl_available(source)
            other = reverse(table; dims = 1)
            got = rk_wgsl_evaluate(source, (; x, table = [vec(table); vec(other)], index), 2)
            @test got["failures"] == [0, 0]
            @test got["y"] == vcat([vec(sum(x .* t[index, :]; dims = axis)) for t in (table, other)]...)
            bad = rk_wgsl_evaluate(source, (; x, table, index = [0; index[2:end]]), 1)
            @test bad["failures"] == [ReactiveKernels.ProceduresDevice.THREW]
        end
    end
    x, table, index = inputs(5, 3)
    for spec in (wgsl_squared_rows, wgsl_squared_alias)
        squared = wgsl_source(spec, table, index)
        if rk_wgsl_available(squared)
            got = rk_wgsl_evaluate(squared, (; table, index), 1)
            @test got["y"] == vec(sum(abs2, table[index, :]; dims = 1))
        end
    end
    kept = wgsl_source(wgsl_keep_tables, x, table, index; shared)
    if rk_wgsl_available(kept)
        got = rk_wgsl_evaluate(kept, (; x, table, index), 1)
        @test got["failures"] == [0]
        @test got["rows"] == vec(table[index, :])
        @test got["products"] == vec(x .* table[index, :])
        @test got["y"] == vec(sum(x .* table[index, :]; dims = 1))
    end
end
