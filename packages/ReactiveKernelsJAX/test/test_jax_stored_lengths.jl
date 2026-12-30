module JAXStoredLengthTests

# `A[...] = x` takes as many numbers as it writes. JAX's `.at[...].set(x)` repeats an axis of `x`
# that has one entry, as only `A[...] .= x` does in Julia. Native Julia is the reference: a module
# gives its value, or raises where it throws.

using ReactiveKernels
using Test

include("jax_python.jl")

const V, M, F = Vector{Float64}, Matrix{Float64}, Float64

@kernel column(x::V) = begin y = let a = zeros(2, 3); a[:, 2] = x; vec(a) end end
@kernel columns(x::V) = begin y = let a = zeros(2, 3); a[:, 1:2] = x; vec(a) end end
@kernel row_range(x::V) = begin y = let a = zeros(2, 3); a[1:1, :] = x; vec(a) end end
@kernel slice(x::V, lo::Int, hi::Int) = begin y = let a = zeros(4); a[lo:hi] = x; vec(a) end end
@kernel listed(x::V, at::Vector{Int}) = begin y = let a = zeros(4); a[at] = x; vec(a) end end
@kernel masked(x::V, at::Vector{Bool}) = begin y = let a = zeros(4); a[at] = x; vec(a) end end
@kernel masked_column(x::V, at::Vector{Bool}) = begin y = let a = zeros(4, 2); a[at, 2] = x; vec(a) end end
@kernel in_a_loop(x::V) = begin
    y = let a = zeros(2, 2), v = x
        for k in 1:2
            a[:, k] = v
            v = 2 .* v
        end
        vec(a)
    end
end
# Julia compares a matrix with the lengths of all indices, a number's length being one.
@kernel into_a_row(z::M) = begin y = let a = zeros(2, 6); a[2, :] = z; vec(a) end end
@kernel into_a_column(z::M) = begin y = let a = zeros(6, 2); a[:, 2] = z; vec(a) end end
@kernel into_a_block(z::M) = begin y = let a = zeros(3, 3); a[1:2, :] = z; vec(a) end end
@kernel into_a_page(z::M) = begin y = let a = zeros(2, 3, 2); a[:, :, 2] = z; vec(a) end end
@kernel into_all_pages(z::M) = begin y = let a = zeros(2, 3, 2); a[:, :, :] = z; vec(a) end end
@kernel into_listed_pages(z::M, at::Vector{Int}) = begin y = let a = zeros(2, 3, 4); a[1, :, at] = z; vec(a) end end
@kernel into_a_vector(z::M) = begin y = let a = zeros(6); a[:] = z; vec(a) end end
# Only a store that runs has to fit.
@kernel in_a_branch(x::V, on::Int) = begin
    y = let a = zeros(2, 3)
        if on > 0
            a[:, 2] = x
        end
        vec(a)
    end
end
# Rows of ragged data count by their own lengths, not by the widest row's.
@kernel whole_rows(rows::Vector{V}) = begin
    y = plate(rows) do r
        let a = zeros(3, 2)
            a[:, 1] = r
            sum(a) + a[3, 1]
        end
    end
end
@kernel parts_of_rows(rows::Vector{V}) = begin
    y = plate(rows) do r
        let a = zeros(4, 2), n = length(r)
            a[1:n, 1] = r[1:n]
            sum(a) + a[1, 1]
        end
    end
end
@kernel rows_in_a_branch(rows::Vector{V}) = begin
    y = plate(rows) do r
        let a = zeros(3, 2)
            if length(r) == 3
                a[:, 2] = r
            end
            sum(a)
        end
    end
end
# A dotted store repeats, in both.
@kernel dotted(x::V) = begin y = let a = zeros(2, 3); a[:, 2] .= x; vec(a) end end
# What the data alone gives, `prepare_data` computes with NumPy.
@kernel column_of_data(s::F, x::V) = begin
    filled = let a = zeros(2, 3); a[:, 2] = x; a end
    y = vec(s .* filled)
end

r(n) = collect(1.0:n)
z(m, n) = reshape(r(m * n), m, n)
const CALLS = [column => [(r(2),), (r(1),), (r(3),)], columns => [(r(4),), (r(1),), (r(2),)],
    row_range => [(r(3),), (r(1),)], slice => [(r(2), 2, 3), (r(1), 2, 3), (r(1), 2, 2), (F[], 3, 2), (r(1), 3, 2)],
    listed => [(r(3), [4, 1, 2]), (r(1), [4, 1, 2]), (r(1), [2])],
    masked => [(r(2), [true, false, true, false]), (r(1), [true, false, true, false]), (F[], fill(false, 4))],
    masked_column => [(r(2), [true, false, true, false]), (r(1), [true, false, true, false])],
    in_a_loop => [(r(2),), (r(1),)], into_a_row => [(z(2, 3),), (z(1, 6),), (z(1, 1),)],
    into_a_column => [(z(6, 1),), (z(1, 6),), (z(2, 3),), (z(1, 1),)],
    into_a_block => [(z(2, 3),), (z(1, 6),), (z(1, 3),), (z(2, 1),), (z(3, 2),)],
    into_a_page => [(z(2, 3),), (z(1, 3),), (z(2, 1),), (z(1, 1),)], into_all_pages => [(z(2, 6),), (z(1, 12),), (z(6, 2),)],
    into_listed_pages => [(z(3, 2), [3, 1]), (z(1, 2), [3, 1]), (z(3, 1), [3, 1])],
    into_a_vector => [(z(2, 3),), (z(1, 6),), (z(1, 1),)],
    in_a_branch => [(r(2), 1), (r(1), 1), (r(1), 0), (r(3), 0)],
    whole_rows => [([r(3), r(3)],), ([r(3), r(2)],), ([r(3), r(1)],), ([r(1), r(1)],)],
    parts_of_rows => [([r(3), r(2)],), ([r(1), r(4)],), ([r(1), r(1)],)],
    rows_in_a_branch => [([r(3), r(2)],), ([r(1), r(1)],), ([r(5), r(3)],)],
    dotted => [(r(2),), (r(1),)], column_of_data => [(2.0, r(2)), (2.0, r(1)), (2.0, r(3))]]
@kernel one_number(x::F) = begin y = let a = zeros(2, 3); a[:, 2] = x; vec(a) end end

@testset "a store of another length than the entries it writes" begin
    # Julia throws an ArgumentError for `A[:, 2] = 1.0` wherever it runs.
    @test_throws ArgumentError prepare(one_number; want = :y)(1.0)
    @test_throws r"stores one number into several entries.*write `a\[:, 2\] \.= \.\.\.`"s jax_source(one_number; want = :y)
    if rk_jax_available()
        cases = [(; spec, args, prepare = spec === column_of_data) for (spec, calls) in CALLS for args in calls]
        sources = Dict(spec => spec === column_of_data ? jax_source(spec; want = :y, data = (:x,)) :
                               jax_source(spec; want = :y) for (spec, _) in CALLS)
        got = rk_jax_evaluate_cases([(; src = sources[c.spec], c.args, grad = false, c.prepare) for c in cases])
        @testset "$(c.spec) $(c.args)" for (c, g) in zip(cases, got)
            expected = try
                prepare(c.spec; want = :y)(c.args...)
            catch e
                e
            end
            if expected isa Exception
                @test expected isa DimensionMismatch
                @test occursin("DimensionMismatch", get(g, :error, ""))
            else
                @test get(g, :value, get(g, :error, nothing)) == expected
            end
        end
    else
        @test_skip "RK_JAX_PYTHON is not set"
    end
end

end
