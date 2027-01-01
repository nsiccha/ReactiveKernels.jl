# Adding to single entries of an array that the call has just made: `add!(add!(zero(x), a, 1), b, 2)`,
# in a branch and in a loop, as a kernel of `ReactiveKernelsDerivatives.gradient_kernel` has it.
using ReactiveKernels, ReactiveKernelsJAX, Test
isdefined(@__MODULE__, :rk_jax_test_cases) || include("jax_python.jl")

module JAXAddedEntries
using ReactiveKernels
@traceable one!(out, v, i) = begin out[i] += v; out end
@traceable one_if!(out, runs, v, i) = begin if runs; one!(out, v, i); end; out end
# Plain Julia functions, whose loops are read back from their lowered code.
function each!(out::AbstractVector, values::AbstractVector, index::AbstractVector{<:Integer})
    for k in 1:length(index)
        out[index[k]] += values[k]
    end
    out
end
function same!(out::AbstractVector, value::Number, index::AbstractVector{<:Integer})
    for k in eachindex(index)
        out[index[k]] += value
    end
    out
end
function shifted!(out::AbstractVector, values::AbstractVector, before::Int)
    @inbounds for k in 1:length(values)
        out[before+k] += 2 * values[k] - values[k]
    end
    out
end
function in_row!(out::AbstractMatrix, c, i::Integer)
    for j in 1:size(out, 2)
        out[i, j] += c isa Number ? c : c[j]
    end
    out
end
function in_column!(out::AbstractMatrix, values::AbstractVector, rows::AbstractVector{<:Integer}, j::Integer)
    for k in 1:length(rows)
        out[rows[k], j] += values[k]
    end
    out
end
# These steps depend on each other, or do more than add: they stay loops.
function running!(out::AbstractVector, index::AbstractVector{<:Integer})
    for k in 1:length(index)
        out[index[k]] += out[1] + 1
    end
    out
end
function logs!(out::AbstractVector, values::AbstractVector, index::AbstractVector{<:Integer})
    for k in 1:length(index)
        out[index[k]] += log(values[k])
    end
    out
end
weigh(x) = x .* [1.0, 10.0, 100.0]
@kernel untaken(x::Vector{Float64}, group::Vector{Int}) = begin r = x[1] < 9 ? x[2] : sum(each!(zeros(length(x)), x, group)) end
@kernel a_column(x::Vector{Float64}, group::Vector{Int}, j::Int) = begin r = sum(in_column!(zeros(length(x), 2), x[group], group, j)) end
@kernel nested(x::Vector{Float64}, group::Vector{Int}) = begin r = sum(weigh(one!(one!(one!(zero(x), x[1], 1), x[2]^2, 2), x[3], 1))) end
@kernel branched(x::Vector{Float64}, group::Vector{Int}) = begin
    r = sum(weigh(one_if!(one_if!(zero(x), x[1] > 0, x[2], 2), x[1] <= 0, x[3]^2, 3)))
end
@kernel grouped(x::Vector{Float64}, group::Vector{Int}) = begin r = sum(weigh(each!(zeros(length(x)), x[group] .^ 2, group))) end
@kernel shared(x::Vector{Float64}, group::Vector{Int}) = begin r = sum(weigh(same!(copy(x), x[2], group))) end
@kernel unnamed(x::Vector{Float64}, group::Vector{Int}) = begin
    r = sum(weigh(each!(x .+ 1, x[group], group))) + sum(in_column!(reshape(x, 3, 1) .+ 1, x[group] .^ 2, group, 1)) +
        sum(weigh(one!(x .* 2, x[1]^2, 3)))
end
@kernel in_a_row(x::Vector{Float64}, group::Vector{Int}) = begin r = sum(weigh(shifted!(zeros(length(x)), x[1:2], 1))) end
@kernel rows(x::Vector{Float64}, group::Vector{Int}) = begin
    A = in_row!(zeros(length(x) - 1, length(x)), x, 2)
    B = in_row!(copy(A), x[1], 1)
    r = sum(weigh(B[2, :])) + sum(weigh(B[1, :]))^2
end
@kernel columns(x::Vector{Float64}, group::Vector{Int}) = begin
    A = in_column!(zeros(length(x), 2), x[group], group, 2)
    r = sum(weigh(A[:, 2])) + sum(A[:, 1])
end
@kernel dependent(x::Vector{Float64}, group::Vector{Int}) = begin r = sum(weigh(running!(copy(x), group))) end
@kernel logarithms(x::Vector{Float64}, group::Vector{Int}) = begin r = sum(weigh(logs!(copy(x), x[group] .^ 2 .+ 1, group))) end
@kernel per_cell(x::Vector{Float64}, group::Vector{Int}) = begin
    @plate for i in eachindex(x)
        y[i] = sum(weigh(each!(zeros(length(x)), x[group] .* x[i], group)))
    end
    r = sum(y)
end
@kernel unchecked(x::Vector{Float64}, group::Vector{Int}) = begin r = x[1] > 0 ? x[2] : sum(each!(zeros(length(x) - 1), x[group], group)) end
end

@testset "jax_source: adding to entries of a new array" begin
    K = JAXAddedEntries
    names = (:nested, :branched, :grouped, :shared, :in_a_row, :unnamed, :rows, :columns, :dependent, :logarithms, :per_cell, :untaken)
    rk_jax_test_cases([(; name = "$name $x $group $data", kernel = getfield(K, name), args = (x, group), have = (:x, :group), data, want = :r, grad = true)
                       for name in names for (x, group) in (([0.5, -2.0, 3.0], [3, 1, 3, 2, 3]), ([-0.5, 2.0, 1.5], Int[])) for data in ((), (:group,))])
    # One operation for all terms, and a loop where a step reads what an earlier one left.
    source(name) = string(jax_source(getfield(K, name); have = (:x, :group), want = :r))
    @testset "$name adds at once" for name in (:grouped, :shared, :in_a_row, :unnamed); @test occursin("_rk_add_entries(", source(name)) end
    @testset "$name has no loop" for name in (:rows, :columns); @test occursin(".add(", source(name)) && !occursin("fori_loop", source(name)) end
    @testset "$name keeps its loop" for name in (:dependent, :logarithms); @test occursin("fori_loop", source(name)) && !occursin("_rk_add_entries(", source(name)) end
    if rk_jax_available()
        # An index outside of the array fails as in Julia, and only where the branch runs.
        src = jax_source(K.unchecked; have = (:x, :group), want = :r)
        good, bad = rk_jax_evaluate_cases([(; src, args = (x, [1, 3]), grad = false, prepare = false) for x in ([1.0, 2.0, 3.0], [-1.0, 2.0, 3.0])])
        @test good.value == 2.0
        @test occursin("BoundsError", bad.error)
        @test_throws BoundsError prepare(K.unchecked; want = :r)([-1.0, 2.0, 3.0], [1, 3])
        # A loop without steps does not look at the column.
        src, x = jax_source(K.a_column; want = :r), [1.0, 2.0, 3.0]
        some, none = rk_jax_evaluate_cases([(; src, args = (x, group, 3), grad = false, prepare = false) for group in ([1, 3], Int[])])
        @test occursin("BoundsError", some.error)
        @test get(none, :value, none) == 0.0
        @test_throws BoundsError prepare(K.a_column; want = :r)(x, [1, 3], 3)
        @test prepare(K.a_column; want = :r)(x, Int[], 3) == 0.0
    end
end
