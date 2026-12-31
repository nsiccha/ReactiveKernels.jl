module TestJSBoolProducts

using ReactiveKernels, LinearAlgebra, Test
import ReactiveKernelsJS
const RK = ReactiveKernels

@kernel product(a, b) = begin
    y = a * b
end
@kernel transposed_product(a, b) = begin
    y = transpose(a) * b
end
@kernel row_product(a, b) = begin
    # Row wrappers have a separate host representation contract. Return their
    # entries explicitly so this check covers the multiplication itself.
    y = transpose(transpose(a) * b)
end
@kernel outer_product(a, b) = begin
    y = a * transpose(b)
end
@kernel lazy_product(a, b, take) = begin
    y = take ? sum(a * b) : 7.0
end

same(a::Bool, b::Bool) = a === b
same(a::Real, b::Real) = isnan(a) ? isnan(b) :
    iszero(a) ? iszero(b) && signbit(a) == signbit(b) : isapprox(a, b; rtol = 1e-12, atol = 0)
same(a::AbstractArray, b::AbstractArray) = size(a) == size(b) && all(same.(a, b))
same(a, b) = false

# Julia 1.11 and 1.12 give NaN for `false * NaN` in a Bool matrix times a Float64
# matrix: `muladd` promotes `false` to 0.0 first, which Julia 1.13 repaired. The
# module keeps Julia's strong zero. The transposed product keeps it on every
# version, and gives the expected value there.
const STRONG_ZERO = iszero(only(fill(false, 1, 1) * fill(NaN, 1, 1)))
bool_by_float(a, b) = STRONG_ZERO ? a * b : permutedims(permutedims(b) * permutedims(a))

function check(k, types, cases; have = (:a, :b), native = prepare(k; have, want = :y))
    source = RK.js_source(k; have, want = :y, types, name = :bool_product)
    for vectors in (:array, :float64array)
        outcomes = RK.js_run(source, :bool_product, cases; vectors)
        for (c, r) in zip(cases, outcomes)
            expected = try
                native(c...)
            catch e
                e
            end
            @test !r.inputs_mutated
            if expected isa Exception
                @test r.julia_error && r.error == string(nameof(typeof(expected)))
            else
                @test r.error === nothing
                r.error === nothing || continue
                @test typeof(r.value) === typeof(expected)
                @test same(expected, r.value)
            end
        end
    end
    source
end

@testset "JS Bool products preserve Julia scalar methods and promotion" begin
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "no node on PATH"
    else
        floats = [-1.0, -0.0, 0.0, NaN, Inf, -Inf]
        @testset "matrix-vector $V" for V in (Vector{Bool}, BitVector)
            cases = [(repeat(reshape(floats, :, 1), 1, n), V(fill(false, n))) for n in (0, 1, 3, 33)]
            append!(cases, [([NaN 1.0; 2.0 Inf], V([false, true])),
                            (ones(2, 3), V([true, false]))])
            source = check(product, (; a = Matrix{Float64}, b = V), cases)
            @test occursin("for (let j = 0; j < cols; j++)", source)
            @test occursin("_rk_matvec_typed", source) == (V === BitVector)
        end
        check(product, (; a = Matrix{Bool}, b = Vector{Float64}),
              [(fill(false, 0, 0), Float64[])])
        @testset "Boolean matrix $n columns" for n in (0, 1, 3, 33)
            a = fill(false, 2, n)
            b = [floats[mod1(i, length(floats))] for i in 1:n]
            check(product, (; a = Matrix{Bool}, b = Vector{Float64}), [(a, b), (.!a, b)])
        end
        @testset "transposed matrix" begin
            check(transposed_product, (; a = Matrix{Float64}, b = BitVector),
                  [([NaN 1.0; 2.0 Inf], BitVector([false, true]))])
            check(row_product, (; a = Vector{Bool}, b = Matrix{Float64}),
                  [(Bool[false, true], [NaN 1.0; 2.0 Inf]), (Bool[], zeros(0, 2))])
            check(row_product, (; a = Vector{Float64}, b = Matrix{Bool}),
                  [([NaN, Inf], Bool[false true; true false]), (Float64[], fill(false, 0, 2))])
        end
        @testset "matrix-matrix" begin
            for n in (0, 1, 2, 3, 4)
                a = repeat(reshape(floats, :, 1), 1, n)
                b = fill(false, n, 2)
                check(product, (; a = Matrix{Float64}, b = Matrix{Bool}), [(a, b), (a, .!b)])
                check(product, (; a = Matrix{Bool}, b = Matrix{Float64}),
                      [(permutedims(b), permutedims(a)), (permutedims(.!b), permutedims(a))];
                      native = bool_by_float)
            end
            check(product, (; a = Matrix{Float64}, b = Matrix{Bool}),
                  [(zeros(0, 2), fill(false, 2, 3)), (ones(2, 3), fill(true, 2, 2))])
            check(product, (; a = Matrix{Bool}, b = Matrix{Bool}),
                  [(Bool[true false; true true], Bool[false true; true false]),
                   (fill(false, 2, 0), fill(false, 0, 3))])
        end
        @testset "dot and outer" begin
            for k in (transposed_product, outer_product), V in (Vector{Bool}, BitVector)
                k === outer_product && V === BitVector && continue
                pairs = [(floats, V(fill(false, length(floats)))),
                         (floats, V(fill(true, length(floats)))), (Float64[], V())]
                check(k, (; a = Vector{Float64}, b = V), pairs)
                # Row wrappers of BitVector are not yet part of _js_rowlike.
                if V === Vector{Bool}
                    check(k, (; a = V, b = Vector{Float64}), [(b, a) for (a, b) in pairs])
                end
            end
            # Bool-only dot has a shape-dependent Bool/Int result whose host
            # decoding is a separate limitation; mixed numeric dots above have
            # a concrete result type and exercise the strong-zero contract.
            check(outer_product, (; a = Vector{Bool}, b = Vector{Bool}),
                  [(Bool[false, true], Bool[true, false]), (Bool[], Bool[true])])
        end
        @testset "ordinary numeric products and lazy invalid dimensions" begin
            numeric = check(product, (; a = Matrix{Float64}, b = Vector{Float64}),
                            [([1.0 2.0; 3.0 4.0], [2.0, 3.0]), (zeros(2, 0), Float64[])])
            @test occursin("s += r[j] * x[j]", numeric)
            @test !occursin("_rk_matvec_typed", numeric)
            check(product, (; a = Matrix{Int}, b = Vector{Bool}),
                  [([1 2; 3 4], Bool[false, true])])
            check(lazy_product, (; a = Matrix{Bool}, b = Vector{Float64}, take = Bool),
                  [(fill(false, 2, 3), [NaN, Inf], false),
                   (fill(false, 2, 3), [NaN, Inf], true),
                   (fill(false, 2, 2), [NaN, Inf], true)]; have = (:a, :b, :take))
        end
    end
end

end
