module ProcedureDeviceJuliasTests

# What a method does where its callees can need Julia's own arrays: results with a number that holds an array.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using Test

const V = Vector{Float64}
const Q = [1.0 2.0 3.0; 4.0 5.0 6.0]

# A number can hold an array that its type does not name. Such a number leaves the kernel: as a
# result, for a later step, or kept from one launch to the next.
struct Untyped <: Real; c::Any end
struct Optional <: Real; c::Union{Nothing,AbstractVector{Float64}} end
struct Around <: Real; n::Real end
struct Entries <: Real; c::Vector{Any} end
mutable struct Changing <: Real; c::Any end
struct TwoParts{T,N} <: Real; value::T; parts::NTuple{N,T} end
@kernel gives_number(q::V) = begin; out::Untyped = Untyped(2 .* q); end
@kernel gives_plain_number(q::V) = begin; out::Untyped = Untyped(q[1]); end
@kernel gives_several(q::V) = begin; out::Vector{Untyped} = [Untyped(k .* q) for k in 1:2]; end
@kernel gives_reals(q::V) = begin; out::Vector{Real} = Real[Untyped(2 .* q), 1.0]; end
@kernel gives_missing(q::V) = begin; out::Vector{Union{Missing,Untyped}} = Union{Missing,Untyped}[Untyped(2 .* q), missing]; end
@kernel gives_big(q::V) = begin; out::BigFloat = big(q[1]); end
@kernel adds_to(kept::Untyped, q::V) = begin; out::Untyped = Untyped(kept.c .+ q); end
function crossed(kept, q)
    made = similar(q)
    for i in eachindex(q); made[i] = kept.c[length(q) + 1 - i] + q[i]; end
    Untyped(made)
end
@kernel adds_crossed(kept::Untyped, q::V) = begin; out::Untyped = crossed(kept, q); end
@kernel first_and_last(x::Untyped) = begin; out::Float64 = x.c[1] + 10 * x.c[2]; end
within(x) = x isa Untyped ? within(x.c) : x isa Array{<:Union{Missing,Real,V}} && !(x isa V) ? map(within, x) : x
in_julia(x) = x isa Untyped ? !(x.c isa AbstractArray) || x.c isa V : !(x isa Array) || all(in_julia, x)
# Each with and without a step before it.
function beside(run, steps, outputs, types)
    run(Procedure(:alone; inputs = [:q => V], outputs, types, body = steps), ())
    first_step = Call(:n, FunctionCallee(:first_step, identity), (:x,))
    run(Procedure(:beside; inputs = [:q => V, :x => Float64], outputs, types = (; n = Float64, types...), body = [first_step, steps...]), (0.0,))
end
@testset "A result with a number that holds an array: $T" for (k, T, value) in (
        (gives_number, Untyped, q -> 2 .* q), (gives_plain_number, Untyped, first), (gives_big, BigFloat, q -> big(q[1])),
        (gives_several, Vector{Untyped}, q -> [q, 2 .* q]), (gives_reals, Vector{Real}, q -> [2 .* q, 1.0]),
        (gives_missing, Vector{Union{Missing,Untyped}}, q -> [2 .* q, missing]))
    beside([Call(:out, KernelCallee(k), (:q,))], (:out,), (; out = T)) do p, rest
        many = prepare_device(p, 3; storage = storage_needed(p, Q[:, 1], rest...))
        numbers, results = fill(-1, 3), T <: Vector ? Matrix{eltype(T)}(undef, 2, 3) : Vector{T}(undef, 3)
        launch!(many, numbers, (results,), (Q, rest...))
        @test all(iszero, numbers)
        @test isequal([within(T <: Vector ? results[:, j] : results[j]) for j in 1:3], [value(q) for q in eachcol(Q)])
        @test in_julia(results)
        if T <: Vector
            one = prepare_nonallocating(p)
            for q in eachcol(Q)
                result = one(collect(q), rest...)
                @test isequal(within(result), value(q))
                @test in_julia(result)
            end
        else
            @test_throws "is neither an `Array`, nor plain data" prepare_nonallocating(p)
        end
    end
end
# Within a list of lists: only a method for one item gives one. Each result is looked at before the next
# call, which writes over it.
@kernel gives_lists(q::V) = begin; out::Vector{Vector{Untyped}} = [[Untyped((j * k) .* q) for k in 1:2] for j in 1:2]; end
@kernel gives_plain_lists(q::V) = begin; out::Vector{V} = [k .* q for k in 1:2]; end
@kernel gives_matrix(q::V) = begin; out::Matrix{Untyped} = [Untyped((j * k) .* q) for k in 1:2, j in 1:2]; end
inner(x) = x isa Untyped ? copy(x.c) : x isa V ? copy(x) : map(inner, x)
@testset "A list of lists with numbers that hold an array: $T" for (k, T, value) in (
        (gives_lists, Vector{Vector{Untyped}}, q -> [[q, 2 .* q], [2 .* q, 4 .* q]]), (gives_plain_lists, Vector{V}, q -> [q, 2 .* q]),
        (gives_matrix, Matrix{Untyped}, q -> [(j * k) .* q for k in 1:2, j in 1:2]))
    beside([Call(:out, KernelCallee(k), (:q,))], (:out,), (; out = T)) do p, rest
        one = prepare_nonallocating(p)
        for q in eachcol(Q)
            result = one(collect(q), rest...)
            @test inner(result) == value(q)
            @test in_julia(result)
        end
        # Without such a number the arrays stay in the method's storage.
        T === Vector{V} && isempty(rest) && @test !occursin("Julia's own arrays", sprint(show, one))
    end
end
@testset "A kept number that holds an array: $name" for (name, kernel, next) in (
        ("read in the order in which it is written", adds_to, (c, q) -> c .+ q),
        ("read in another order", adds_crossed, (c, q) -> reverse(c) .+ q))
    p = Procedure(:keeps; inputs = [:from => Untyped, :q => V], outputs = (:to, :out), types = (; to = Untyped, out = Float64),
        body = [Call(:to, KernelCallee(kernel), (:from, :q)), Call(:out, KernelCallee(first_and_last), (:to,))])
    none = Untyped(zeros(2))
    m = prepare_device(p, 3; storage = storage_needed(p, none, Q[:, 1]), keep = (; from = none, to = none))
    # The start value differs between the slots and between the entries.
    expected = [[0.25k, 100.0k] for k in 1:3]
    keep!(m, :from, [Untyped(copy(c)) for c in expected])
    out, from, to, name_of_to = zeros(3), m.kept.from, m.kept.to, :to
    for launch in 1:4
        numbers = fill(-1, 3)
        launch!(m, numbers, (to, out), (from, Q))
        expected = [next(expected[k], Q[:, k]) for k in 1:3]
        @test all(iszero, numbers)
        @test out == [c[1] + 10 * c[2] for c in expected]
        @test in_julia(kept(m, name_of_to))
        @test [x.c for x in kept(m, name_of_to)] == expected
        from, to, name_of_to = to, from, name_of_to === :to ? :from : :to
    end
end
@testset "Which numbers are looked into" begin
    looked_into(T) = (ProceduresDevice._of_a_slot(T, :x) !== false,
        ProceduresDevice._may_hide(T), ProceduresDevice._takes_arrays(T))
    for T in (Float64, Float32, Int, Bool, BigInt, BigFloat, ComplexF64, Rational{Int}, Rational{BigInt}, Complex{BigFloat},
            TwoParts{Float64,2}, TwoParts{TwoParts{Float64,2},2}, Union{Float64,Int}, Union{Float64,TwoParts{Float64,2}})
        @test looked_into(T) === (false, false, false)
    end
    for T in (Untyped, Optional, Around, Entries, Changing, Real)
        @test looked_into(T) === (true, true, true)
    end
end

end
