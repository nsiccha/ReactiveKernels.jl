module ProcedureDeviceJuliasTests

# What a method does where its callees can need Julia's own arrays: whether a helper keeps
# state, so that a run cannot start again, and results with a number that holds an array.

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
using LinearAlgebra: ldiv!, lmul!, mul!, transpose!
using Test

const V = Vector{Float64}
const Q = [1.0 2.0 3.0; 4.0 5.0 6.0]

const ticks = Ref(0)
@noinline tick_once(x) = (ticks[] += 1; x)
const tick_closure = let n = Ref(0)
    x -> (n[] += 1; x)
end
global_ticks::Int = 0
@noinline tick_global(x) = (global global_ticks += 1; x)

# A declaration and a comprehension name mutable type objects even though
# the only writes go to a new array. The return still converts the entries.
@traceable function converted_entries(x::AbstractVector{T})::Vector{Float64} where {T}
    y::Vector{T} = zeros(T, length(x))
    for k in eachindex(x)
        y[k] = x[k]
    end
    y
end
@traceable function maybe_borrowed(x, use_x)
    y = zeros(Float64, length(x))
    use_x && (y = x)
    y[1] += 1
    y
end
@traceable function supplied_constructor(zeros, n)
    y = zeros(Float64, n)
    y[1] += 1
    y
end
@traceable function separate_declaration(storage, n)
    local y::storage
    y = zeros(Float64, n)
    y[1] += 1
    y
end
@traceable function counted_entries(x)
    y = [2v for v in x]
    y[1] += 1
    ticks[] += 1
    y
end
# These write to nothing but what they make, in Julia's lowered code also a `Core.Box` for `s`.
function chosen_entries(x, k)
    if k == 1
        s = 2.0
    else
        throw(ArgumentError("no such case"))
    end
    y = zeros(2)
    for j in 1:2
        y[j] = sum([v * s * j for v in x])
    end
    y
end
function stacked_entries(x::Vector{T}, n) where {T}
    w = [T(2) * v for v in x]
    @inbounds for k in 1:n
        w[k] += k
    end
    y = stack([v, v * n] for v in w)
    y[1, 1] = sum([begin z = zeros(T, 2); z[1] = v; sum(z) end for v in w])
    y .*= 2
    y
end
# Dotted arithmetic makes a new array, and `reshape` and `vec` give its entries another shape.
function dotted_entries(x)
    r = 2 .* x
    y::Matrix{Float64} = reshape(r, 1, length(r))
    r[1] = 0.0
    y[2] = 5.0
    r
end
function dotted_columns(x)
    total = 0.0
    for k in 1:3
        A = k .* [x x] .+ 1
        y::Vector{Float64} = vec(A)
        A[1] = 0.0
        total += y[1]
    end
    total
end
# The mark gives the dotted calls of a function other names.
@traceable marked_entries(x) = (y::V = x .* 2; z = vec(y .+ 1); y[1] = 7.0; z[1] = y[2]; z)
@traceable marked_identity(x) = (y::V = identity.(Ref(x)); y[1] = 7.0; y)
# Any other dotted call can give back what a `Ref` holds, and a `reshape` the entries of the argument.
dotted_identity(x) = (y = identity.(Ref(x)); y[1] = Float64(2); y)
dotted_product(x) = (y = (*).(Ref(x)); y[1] = Float64(2); y)
dotted_row(rows) = (r = getindex.(Ref(rows), 1); r[1] = Float64(0); r)
dotted_larger(a, b) = (r = max.(Ref(a), Ref(b)); r[1] = Float64(0); r)
dotted_bounded(a, b) = (r::V = clamp.(Ref(a), 0, Ref(b)); r[1] = 0.0; r)
dotted_exp(x) = (r = exp.(x); r[1] = Float64(0); r)
# These never give back an array, or not beside a number.
dotted_square(x) = (r::V = x .^ 2; r[1] = 0.0; r)
dotted_power(x, p) = (r::V = x .^ p; r[1] = 0.0; r)
dotted_positive(x) = (r::V = max.(x, 0.0); r[1] = 1.0; r)
dotted_clamped(x) = (r::V = clamp.(x, 0.0, 1.0); r[1] = 1.0; r)
dotted_inverse(x) = (r::V = inv.(x); r[1] = 0.0; r)
dotted_negative(x) = (r::V = .-x; r[1] = 0.0; r)
transposed(A) = (B = zeros(Float64, 2, 2); transpose!(B, A); B)
reshaped_argument(x) = (y = reshape(x, 1, :); y[1] = Float64(2); y)
vec_of_argument(x) = (y = vec(x); y[1] = Float64(2); y)
# `mul!` writes to its first argument alone. `lmul!` and `ldiv!` of two write to the second one.
multiplied(A, x) = (y = zeros(Float64, 2); mul!(y, A, x); y[1] = Float64(3); y)
scaled_second(D, b) = (W = 2 .* D; W[1, 1] = Float64(3); lmul!(W, b); W)
solved_second(U, b) = (W = 2 .* U; W[1, 1] = Float64(3); ldiv!(W, b); W)
# What a helper writes into its argument counts, also where the caller has made that array: the
# helper can reach more than it is given, here a row by the default of its second argument.
first_zero!(x) = (y::V = x; y[1] = 0.0; nothing)
zeroed_entries(x) = (y = [2v for v in x]; first_zero!(y); y)
zero_row!(ys, z = first(ys)) = (z[1] = Float64(0); nothing)
zeroed_row(rows) = (y = [r for r in rows]; zero_row!(y); y)
@generated generated_sum(x) = :(x + 1)
calls_generated(x) = generated_sum(x)
# And these to something else: in the function of a comprehension, to the argument or a row of
# it, to what a function gives back, and to a global. The last one draws.
counted_inside(x) = (y = [(ticks[] += 1; 2v) for v in x]; y[1] += 1; y)
counted_deeper(x) = (y = [sum([tick_once(v) for _ in 1:2]) for v in x]; y[1] += 1; y)
in_argument(x) = (y = zeros(Float64, 2); x .+= 1; y[1] = 1.0; y)
first_row(rows, n) = (y = zeros(Float64, n); rows[1][1] = 2.0; y[1] = 1.0; y)
same_array(x) = (y = identity(x); y[1] = Float64(2); y)
draws(n) = (y = zeros(Float64, n); y[1] = rand(); y)
# Each way to make a new array, beside a type that the function names.
const made_new = (x -> (y = zeros(2); y[1] = floor(Int, x[1]); y), x -> (y = ones(2); y[1] = floor(Int, x[1]); y),
    x -> (y = fill(0.0, 2); y[1] = floor(Int, x[1]); y), x -> (y = similar(x, 2); y[1] = floor(Int, x[1]); y),
    x -> (y = copy(x); y[1] = floor(Int, x[1]); y), x -> (y = Vector{Float64}(undef, 2); y[1] = floor(Int, x[1]); y),
    x -> (y = V(undef, 2); y[1] = floor(Int, x[1]); y), x -> (y = Vector{eltype(x)}(undef, 2); y[1] = floor(Int, x[1]); y),
    x -> (y = Array{Float64,2}(undef, 2, 1); y[1, 1] = floor(Int, x[1]); y),
    x -> (y = 2 .* x; y[1] = floor(Int, x[1]); y .+= 1; y))
function new_of_type(x::Vector{T}) where {T}
    y = Vector{T}(undef, length(x))
    y[1] = floor(Int, x[1])
    y
end
# `@traceable` writes a dotted expression with calls of its own.
@traceable new_by_dots(x) = (y = 2 .* x .+ 1; y[1] = floor(Int, x[1]); y)
# An entry of a new array can be an old one, and the second of two ways can give the argument.
# `materialize` gives an array back as it is.
entry_of_new(x) = (y = fill(x, 2); y[1][1] = floor(Int, x[1]); y)
entry_of_copy(rows) = (y = copy(rows); y[1][1] = Float64(2); y)
new_or_given(x) = (y = V(undef, 2); length(x) > 2 && (y = x); y[1] = floor(Int, x[1]); y)
made_by_argument(make, x) = (y = make(undef, 2); y[1] = floor(Int, x[1]); y)
beside_global(x) = (y = V(undef, 2); y[1] = floor(Int, x[1]); ticks[] += 1; y)
given_back(x) = (y = Base.materialize(x); y[1] = floor(Int, x[1]); y)
@testset "writes in a helper" begin
    R = ReactiveKernels
    writes(f) = R._may_write(typeof(f), IdDict{Any,Any}())
    @test !writes(converted_entries)
    @test writes(maybe_borrowed)
    @test writes(supplied_constructor)
    @test writes(separate_declaration)
    @test writes(counted_entries)
    @test !writes(chosen_entries) && !writes(stacked_entries)
    @test !writes(dotted_entries) && !writes(dotted_columns) && !writes(marked_entries)
    @test !writes(multiplied) && !writes(transposed) && !writes(calls_generated)
    for f in (dotted_exp, dotted_square, dotted_power, dotted_positive, dotted_clamped, dotted_inverse, dotted_negative)
        @test !writes(f)
    end
    for f in (scaled_second, solved_second, zeroed_entries, zeroed_row, marked_identity, dotted_identity, dotted_product,
        dotted_row, dotted_larger, dotted_bounded, reshaped_argument, vec_of_argument)
        @test writes(f)
    end
    for f in (made_new..., new_of_type, new_by_dots)
        @test !writes(f)
    end
    for f in (counted_inside, counted_deeper, in_argument, first_row, same_array, tick_once, tick_closure, tick_global, draws, () -> rand(),
        entry_of_new, entry_of_copy, new_or_given, made_by_argument, beside_global, given_back)
        @test writes(f)
    end
end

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
# Each with and without a step that keeps state, which has to run once for an item.
function with_state(run, steps, outputs, types)
    count = Ref(0)
    tick = Call(:n, FunctionCallee(:tick, x -> (count[] += 1; x)), (:x,))
    run(Procedure(:alone; inputs = [:q => V], outputs, types, body = steps), (), () -> nothing)
    run(Procedure(:beside; inputs = [:q => V, :x => Float64], outputs, types = (; n = Float64, types...), body = [tick, steps...]), (0.0,),
        (times = nothing) -> (times === nothing || @test count[] == times; count[] = 0))
end
@testset "A result with a number that holds an array: $T" for (k, T, value) in (
        (gives_number, Untyped, q -> 2 .* q), (gives_plain_number, Untyped, first), (gives_big, BigFloat, q -> big(q[1])),
        (gives_several, Vector{Untyped}, q -> [q, 2 .* q]), (gives_reals, Vector{Real}, q -> [2 .* q, 1.0]),
        (gives_missing, Vector{Union{Missing,Untyped}}, q -> [2 .* q, missing]))
    with_state([Call(:out, KernelCallee(k), (:q,))], (:out,), (; out = T)) do p, rest, ran
        many = prepare_device(p, 3; storage = storage_needed(p, Q[:, 1], rest...))
        numbers, results = fill(-1, 3), T <: Vector ? Matrix{eltype(T)}(undef, 2, 3) : Vector{T}(undef, 3)
        isempty(rest) || ran()
        launch!(many, numbers, (results,), (Q, rest...))
        isempty(rest) || ran(3)
        @test all(iszero, numbers)
        @test isequal([within(T <: Vector ? results[:, j] : results[j]) for j in 1:3], [value(q) for q in eachcol(Q)])
        @test in_julia(results)
        if T <: Vector
            one = prepare_nonallocating(p)
            isempty(rest) || ran()
            for (runs, q) in enumerate(eachcol(Q))
                result = one(collect(q), rest...)
                @test isequal(within(result), value(q))
                @test in_julia(result)
                isempty(rest) || ran(1)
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
    with_state([Call(:out, KernelCallee(k), (:q,))], (:out,), (; out = T)) do p, rest, ran
        one = prepare_nonallocating(p)
        isempty(rest) || ran()
        for q in eachcol(Q)
            result = one(collect(q), rest...)
            @test inner(result) == value(q)
            @test in_julia(result)
            isempty(rest) || ran(1)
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
    may_hold = ProceduresDevice._may_hold_in_number
    @test all(may_hold, (Untyped, Vector{Untyped}, Vector{Union{Missing,Untyped}}, Vector{Vector{Untyped}}, Tuple{Untyped,Float64}))
    @test !any(may_hold, (Float64, V, Vector{Union{Missing,Float64}}, Vector{V}, Vector{Tuple{Float64,Int}}, Tuple{V,Float64}))
end

end
