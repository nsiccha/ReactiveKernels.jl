module NonallocatingMatrixHcatTests
using ReactiveKernels, MutatingFunctions, Test
using DifferentiationInterface: AutoEnzyme
using LinearAlgebra: Transpose
import Enzyme
include(joinpath(@__DIR__, "fixtures", "nonallocating_called_ops.jl"))

const RK = ReactiveKernels
const native_join = RK._ConcatenateStep(RK._native_hcat)

# Registered Enzyme 0.13.244 refuses the gradient of a join of a matrix, a vector and a
# transpose in Base's `_typed_hcat`, and allocates in the gradient of a join of slices. Both
# also happen in 0.2.484, with more bytes. Enzyme's `dogfood` line with its own native library
# has to give both gradients, in 0 bytes. A gradient that is given is checked with either Enzyme.
const ENZYME_REPAIRED = isdefined(Enzyme, :dogfood_libenzyme) && Enzyme.dogfood_libenzyme().matches
# The value of the first gradient call, or `nothing` where registered Enzyme refuses it.
function first_gradient!(ad, g, args)
    try
        first(ad_value_and_gradient!(ad, g, args...))
    catch e
        !ENZYME_REPAIRED && e isa Enzyme.Compiler.IllegalTypeAnalysisException || rethrow()
        nothing
    end
end
# A result that nobody reads can vanish with its bytes, so the count keeps it, and the call stays a call.
@noinline kept_call(f::F, args::T) where {F,T} = f(args...)
value_bytes(k::K, args::T) where {K,T} = (k(args...); @allocated Base.donotdelete(kept_call(k, args)))
gradient_bytes(ad::A, g, args::T) where {A,T} =
    (ad_value_and_gradient!(ad, g, args...);
     @allocated Base.donotdelete(kept_call(ad_value_and_gradient!, (ad, g, args...))))

@testset "native matrix hcat fills a matching, independent destination" begin
    for n in (2, 18, 33, 40, 200)
        parts = ntuple(i -> fill(Float64(i), 3, 1 + iseven(i)), n)
        expected = hcat(parts...)
        out = fill(NaN, size(expected))
        @test MutatingFunctions.apply!!(out, native_join, parts...) === out
        @test out == expected
    end
    a, b = [1.0 2.0; 3.0 4.0], fill(5.0, 2, 1)
    block = reshape(view(vec(a), 1:4), 2, 2)
    for parts in ((a, vec(b)), (block, b), (transpose(a), b),
                  (Float32.(a), b), (a[1:1, :], 0.25))
        expected = hcat(parts...)
        out = fill!(similar(expected), NaN)
        @test MutatingFunctions.apply!!(out, native_join, parts...) === out
        @test out == expected
    end
    for out in (zeros(2, 2), zeros(3, 3), zeros(Float32, 2, 3), zeros(6))
        result = MutatingFunctions.apply!!(out, native_join, a, b)
        @test result isa Matrix{Float64} && result == hcat(a, b)
        @test !Base.mightalias(out, result) && all(iszero, out)
    end
    out = zeros(2, 3)
    @test_throws DimensionMismatch MutatingFunctions.apply!!(out, native_join, a, ones(3, 1))
    @test all(iszero, out)
    # A distinct header can still cover the entire destination.
    alias = reshape(vec(a), size(a))
    @test Base.mightalias(a, alias)
    result = MutatingFunctions.apply!!(a, native_join, zeros(2, 0), alias)
    @test result == a == [1.0 2.0; 3.0 4.0]
    @test !Base.mightalias(result, a)
end

@kernel joined_columns(x::Matrix{Float64}, w) = begin
    n = size(x, 1)
    shifted::Matrix{Float64} = x .- 0.125
    joined = hcat(shifted[2:n, :], x[2:n, 1], transpose(w))
    squares = sum(abs2, joined)
end

@testset "native hcat reads a matrix, a vector and a transpose" begin
    x = [0.25i - 0.5j for i in 1:5, j in 1:3]
    w = [0.5i + 0.25j for i in 1:2, j in 1:4]
    k = prepare_nonallocating(joined_columns, x, w; have = (:x, :w), want = :squares)
    @test native_join in called_ops(k)
    ad = prepare_ad(k, AutoEnzyme(mode = Enzyme.Reverse), x, w; active = :x)
    for (a, b) in ((x, w), (-x, 2 .* w), (x, w))
        tail = a[2:end, :] .- 0.125
        expected = sum(abs2, tail) + sum(abs2, a[2:end, 1]) + sum(abs2, b)
        ref = zero(a)
        ref[2:end, :] .= 2 .* tail
        ref[2:end, 1] .+= 2 .* a[2:end, 1]
        @test k(a, b) == expected
        @test value_bytes(k, (a, b)) == 0
        g = fill(NaN, size(a))
        found = first_gradient!(ad, g, (a, b))
        if found === nothing
            @test_broken false
            continue
        end
        @test found == expected && g == ref
        fill!(g, NaN)
        value, dest = ad_value_and_gradient!(ad, g, a, b)
        @test value == expected && dest === g && g == ref
        @test gradient_bytes(ad, g, (a, b)) == 0
        @test g == ref
    end
end

# The transpose takes the native operation to hcat. Its method can give a
# dense matrix with precisely the shape and element type of a stored join.
struct Offset <: Number
    value::Float64
end
Base.hcat(a::Matrix{Float64}, b::Vector{Float64}, w::Transpose{Offset,Matrix{Offset}}) =
    fill(a[1] + b[1] + parent(w)[1].value, size(a, 1), size(a, 2) + 1 + size(w, 2))

@testset "a transpose with its own hcat retains its method" begin
    x = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    w = fill(Offset(10.0), 1, 2)
    k = prepare_nonallocating(joined_columns, x, w; have = (:x, :w), want = :squares)
    @test native_join ∉ called_ops(k)
    for a in (x, -x, x)
        @test k(a, w) == 8 * (2 * a[2, 1] - 0.125 + 10)^2
    end
end

# The slices read a dotted computation and its input. Inlining the reader
# brings the native spelling of hcat into the non-allocating program.
@kernel joined_slices(x::Matrix{Float64}) = begin
    n = size(x, 1)
    shifted::Matrix{Float64} = x .- 0.125
    joined = hcat(shifted[2:n, :], x[2:n, :])
    squares = sum(abs2, joined)
    prefixes = cumsum(joined; dims = 2)
    total = sum(prefixes)
end

nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init = 0) : 0

@testset "matrix slices share the input gradient with and without a sweep" begin
    x = [0.25i - 0.5j for i in 1:5, j in 1:3]
    for want in (:squares, :total)
        k = prepare_nonallocating(joined_slices, x; have = (:x,), want)
        ops = called_ops(k)
        swept = want === :total
        @test count(op -> op === native_join, ops) == Int(!swept)
        @test count(op -> op isa RK._SweepStep, ops) == Int(swept)
        # Reverse reads the original steps even when a row sweep consumes
        # the columns of the join without storing the joined matrix.
        ordered = RK._ad_na_ordered(k)
        @test count(op -> op === native_join, called_ops(ordered)) == 1
        ordered(x)
        slot = only(i for i in eachindex(ordered.callables) if ordered.callables[i] === native_join)
        buffer = ordered.caches[slot][]
        ordered(-x)
        @test ordered.caches[slot][] === buffer
        @test buffer == hcat(-x[2:end, :] .- 0.125, -x[2:end, :])
        ad = prepare_ad(k, AutoEnzyme(mode = Enzyme.Reverse), x; active = :x)
        for a in (x, -x, x)
            before = copy(a)
            tail = a[2:end, :]
            joined = hcat(tail .- 0.125, tail)
            expected = swept ? sum(cumsum(joined; dims = 2)) : sum(abs2, joined)
            ref = zero(a)
            for j in axes(a, 2), i in 2:size(a, 1)
                # Each of the two copies contributes to every subsequent prefix.
                ref[i, j] = swept ? 3 * size(a, 2) + 2 - 2j : 4 * a[i, j] - 0.25
            end
            @test k(a) == expected
            g = fill(NaN, size(a))
            value, dest = ad_value_and_gradient!(ad, g, a)
            @test value == expected && dest === g && g == ref
            @test value_bytes(k, (a,)) == 0
            @test gradient_bytes(ad, g, (a,)) == 0 skip = !ENZYME_REPAIRED
            @test g == ref && a == before
        end
        for a in (x[1:1, :], x[:, 1:1], repeat(x, 4, 3), x)
            tail = a[2:end, :]
            joined = hcat(tail .- 0.125, tail)
            @test k(a) == (swept ? sum(cumsum(joined; dims = 2)) : sum(abs2, joined))
        end
        large = prepare_nonallocating(joined_slices, repeat(x, 4, 3); have = (:x,), want)
        @test nodes(code_expr(k)) == nodes(code_expr(large))
    end
end
end
