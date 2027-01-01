# Called functions, owned rules and the laws of ReactiveKernelsDistributionKernels.
# Each gradient against Enzyme and against a central difference.

module Calls
using ReactiveKernels, ReactiveKernelsDerivatives, Test
using ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice
using DifferentiationInterface: AutoEnzyme
import Enzyme, MutatingFunctions, ReactiveKernelsJS
isdefined(@__MODULE__, :kept_bytes) || include("kept_bytes.jl")
# In a module, since it has an `allocated` of its own.
module Differences
using Test
include("differences.jl")
end
using .Differences: like_enzyme, ask_enzyme, close_to

module In64
const T = Float64
include("calling.jl")
end
module In32
const T = Float32
include("calling.jl")
end
module Laws
include("laws.jl")
end

central(f, x::Vector; step = cbrt(eps())) = map(eachindex(x)) do i
    h = step * max(1, abs(x[i]))
    up, down = copy(x), copy(x)
    up[i] += h
    down[i] -= h
    (f(up) - f(down)) / (up[i] - down[i])
end
# Against the kernel itself and its differences, and against Enzyme where it takes the kernel.
function compare(kernel, q::Vector{T}, data...; step = cbrt(eps(T))) where {T}
    value, given = prepare(gradient_kernel(kernel; active = :q))(q, data...)
    theirs = ask_enzyme(ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp), q, data...)
    density = prepare(kernel)
    right = density(q, data...)
    @test typeof(value) === typeof(right) && given isa Vector{T}
    @test value ≈ right rtol = 16eps(T)
    true_ones, known = central(x -> density(x, data...), q; step), T === Float64 ? 1e-6 : 1e-2
    theirs === nothing ? (@test close_to(given, true_ones; tolerance = known)) :
        like_enzyme((given,), (last(theirs),), (true_ones,); tolerance = 64eps(T), known)
end

allocated(f, args...) = kept_bytes(f, args...)

@testset "calls: $name, $(M.T)" for M in (In64, In32), name in (:recorded, :lowered, :default_argument, :early_return,
        :tuple_result, :last_arguments, :whole_arrays, :dotted_helper, :dotted_branch, :sign_of_a_number, :whole_numbers, :text_of_an_error, :read_from_the_data, :converted_result, :rounded_result, :shape_of_the_call, :keywords, :all_keywords_given, :keywords_in_a_helper, :loop_in_a_helper, :of_captured_data,
        :calls_a_kernel, :of_a_value, :of_a_closure, :of_a_reference)
    # A step that a value rounded to 32 bits still shows.
    step = name === :converted_result ? 2.0^-7 : cbrt(eps(M.T))
    foreach(q -> compare(getglobal(M, name), q, M.T[0.75, -0.5]; step), (M.T[0.5, 1.25], M.T[1.5, 0.25]))
end

@testset "calls: the method for the types it is written for" begin
    chosen(k) = prepare(gradient_kernel(In64.chooses; active = :q, types = (; k = typeof(k))); want = :q_bar)([0.5, 1.0], k)
    @test chosen(3.0) == [3.0, 0.0]
    @test chosen(Int32(3)) == [9.0, 0.0]
end

# One call of a gradient in the form that runs on a GPU, and what a later one allocates.
bytes(m, numbers, results, inputs) = kept_bytes(launch!, m, numbers, results, inputs)
function on_device(g, q::V, y::Y) where {V,Y}
    once = Procedure(:once; inputs = Pair{Symbol,DataType}[:q => V, :y => Y], outputs = (:lp, :slope),
        body = [Call((:lp, :slope), KernelCallee(g; want = (:lp, :q_bar)), (:q, :y))])
    p = update_in_place(once)
    m = prepare_device(p, 1; storage = storage_needed(p, q, y))
    results, inputs = (zeros(1), zeros(length(q), 1)), (reshape(q, :, 1), y isa Number ? [y] : reshape(y, :, 1))
    numbers = [-1]
    @test all(iszero, launch!(m, numbers, results, inputs))
    bytes(m, numbers, results, inputs)
    @test bytes(m, numbers, results, inputs) == 0
    results[1][1], results[2][:, 1]
end
@testset "calls: other targets, $name" for (name, M, y) in ((:lowered, In64, [0.75, -0.5]), (:tuple_result, In64, [0.75, -0.5]),
        (:whole_arrays, In64, [0.75, -0.5]), (:dotted_helper, In64, [0.75, -0.5]), (:calls_a_kernel, In64, [0.75, -0.5]),
        (:of_normal, Laws, 0.5), (:of_poisson_log_rate, Laws, 3), (:of_binomial_logit, Laws, 3))
    g, q = gradient_kernel(getglobal(M, name); active = :q), [1.5, 0.75]
    value, slope = prepare(g)(q, y)
    close((v, s)) = isapprox(v, value; rtol = 8eps()) && isapprox(s, slope; rtol = 16eps())
    @test close(on_device(g, q, y))
    ReactiveKernelsJS.default_node() === nothing ||
        @test close(only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, y)])).value)
end

@testset "calls: no entry, no call, $(M.T)" for M in (In64, In32)
    slope = prepare(gradient_kernel(M.only_for_entries; active = :q))
    @test slope(M.T[], M.T[-1]) == (0, M.T[])
    @test_throws DomainError slope(M.T[2], M.T[-1])
    compare(M.only_for_entries, M.T[1.5, 1.25], M.T[0.75, 0.5])
end

@testset "calls in the cells of a plate: $name, $(M.T)" for M in (In64, In32), name in (:recorded_in_cells,
        :shared_in_cells, :branch_in_cells, :array_in_cells, :tuple_in_cells, :only_for_cells, :keywords_in_cells)
    kernel = getglobal(M, name)
    for y in (M.T[0.75, -0.5, 1.5], M.T[0.75], M.T[]), q in (M.T[0.5, 1.25], M.T[1.5, 0.25])
        compare(kernel, q, y)
        reused = prepare_nonallocating(gradient_kernel(kernel; active = :q), q, y)
        @test last(reused(q, y)) ≈ last(prepare(gradient_kernel(kernel; active = :q))(q, y)) rtol = 64eps(M.T)
        @test allocated(reused, q, y) == 0
    end
end
@testset "calls in the cells of a plate: a scale that throws" begin
    slope = prepare(gradient_kernel(In64.only_for_cells; active = :q))
    @test slope([0.5, -1.0], Float64[]) == (0.0, [0.0, 0.0])
    @test_throws DomainError slope([0.5, -1.0], [1.0])
end
@testset "calls in the cells of a plate: places of type $K" for K in (Int, Int32, UInt8)
    slope = prepare(gradient_kernel(In64.places_in_cells; active = :q, types = (; k = Vector{K})))
    density = prepare(In64.places_in_cells)
    for k in (K[1, 3, 3, 2], K[3], K[]), q in ([0.5, 1.25, -0.5],)
        @test last(slope(q, k)) ≈ central(x -> density(x, k), q) rtol = 1e-6 atol = 1e-9
    end
end

@testset "calls: bits of the data" begin
    # Enzyme does not compile this one.
    k = collect(reinterpret(Int, [1.5, -0.25]))
    q = [0.5, 1.25]
    @test prepare(gradient_kernel(In64.bits_of_the_data; active = :q))(q, k) == (prepare(In64.bits_of_the_data)(q, k), [3.0, -0.25])
end

# A whole number that is made from the bits of a number, and one that is not.
module Whole
bits(x) = reinterpret(Int64, x)
as_bits(::Type{I}, x) where {I} = reinterpret(I, x)
by_a_parameter(x, ::Val{I}) where {I} = round(Int, Float64(as_bits(I, x)))
in_a_branch(x) = x > 0 ? bits(x) & 7 : 0
@noinline apart(x) = bits(x) + 1
through_a_call(x) = apart(x) - 1
@noinline put!(v, x) = (v[1] = bits(x); nothing)
through_an_array(x) = (v = [0]; put!(v, x); v[1])
comes_back(x, n) = n == 0 ? bits(x) : comes_back(x, n - 1)
of_an_array(x) = reinterpret(Int64, x)[1]
in_a_tuple(x) = last((x, bits(x)))
struct Halves
    low::UInt32
    high::UInt32
end
as_a_tuple(x) = reinterpret(Tuple{UInt32,UInt32}, x)
as_bytes(x) = reinterpret(NTuple{8,UInt8}, x)
as_a_struct(x) = reinterpret(Halves, x)
as_a_named_tuple(x) = reinterpret(@NamedTuple{low::UInt32, high::UInt32}, x)
through_a_pointer(x) = (r = Ref(x); GC.@preserve r unsafe_load(Ptr{Tuple{UInt32,UInt32}}(pointer_from_objref(r))))
const KEPT = Ref(0)
@noinline keep!(i) = (KEPT[] = i; nothing)
kept_for_later(x) = (keep!(bits(x)); 0)
@noinline plus_one(i) = i + 1
handed_back(x) = plus_one(bits(x))
powers(x) = trunc(Int, x^2.5) + round(Int, round(x; digits = 2)) + floor(Int, ldexp(x, 3)) + Int(mod(round(x), 4.0))
through_a_float(x) = round(Int32, Float64(reinterpret(Int32, x)))
through_a_float_in_a_call(x) = 1 + through_a_float(x)
by_exponent(x) = Float64(exponent(x))
by_hash(x) = Float64(hash(x) >> 12)
by_decompose(x) = round(Int, Float64(Base.decompose(x)[1]))
by_map(x) = length(map(bits, x))
by_a_dot(x) = sum(reinterpret.(Int64, x))
picked(x) = (findmax(x)[2], sort(x)[2] > 0.5, clamp(round(Int, x[1]), 1, 3))
binned(x) = (n = zeros(Int, 3); for v in x; n[clamp(floor(Int, v), 1, 3)] += 1; end; n[2])
near(x) = floor(Int, nextfloat(x) + eps(x) + hypot(x, 1.0) + evalpoly(x, (1.0, 2.0)) + rem2pi(x, RoundNearest) + sin(x))
by_print(x) = (io = IOBuffer(); print(io, x); round(Int, parse(Float64, String(take!(io)))))
by_string(x) = round(Int, parse(Float64, string(x)))
splatted(x) = round(Int32, Float64(reinterpret(Int32, (x,)...)))
from_a_tuple(x) = (t = (Int32, x); round(Int32, Float64(reinterpret(t...))))
maybe(x) = (y = x > 0 ? x : nothing; y === nothing ? Int32(0) : round(Int32, Float64(reinterpret(Int32, y))))
as_float(x) = Float64(reinterpret(Int32, x))
reader_of() = v -> Float64(reinterpret(Int32, v))
struct Reader end
(::Reader)(v) = as_float(v)
struct Read
    value::Float64
    Read(v) = new(as_float(v))
end
two_ways(v) = as_float(v)
two_ways(v::Int) = v
typed(x::Float32) = Float64(reinterpret(Int32, x))
two_types(x::Float32) = Float64(reinterpret(Int32, x))
two_types(x::Float64) = Float64(reinterpret(Int64, x))
far(x::Float32) = as_float(x)
mixed(x) = 1.0
mixed(x::AbstractFloat) = as_float(x)
with_a_keyword(x::Float32; by = 1.0) = as_float(x) * by
forwards_a_reader(x) = round(Int, forward(as_float, x[1]))
forward(f, xs...) = f(xs...)
_input_check(f, args...) = (f(args...); nothing)
const CACHE = Ref{Any}(0)
keeps(x) = (CACHE[] = reinterpret(Int64, Float64(x)); nothing)
positive(x, s) = s > 0 || throw(DomainError(s, "the scale is $s"))
each_of(f, x) = sum(f, x)
struct Applied{F}
    f::F
end
(a::Applied)(v) = a.f(v)
struct Held{F}
    f::F
end
@generated generated_size(x) = :(length(x) + $(x === Vector{Float64} ? 1 : 2))
@generated generated_bits(x) = :(Float64(reinterpret(Int32, Float32(x))))
reads_where(x::T) where {T<:AbstractFloat} = Float64(reinterpret(Int32, Float32(x)))
twice(x) = 2x
bad(x) = throw(ArgumentError("x must be positive, got " * string(x)))
function asserted(x)
    @assert x > 0 "x is $x"
    round(Int, x)
end
# A method of the author's for one of Julia's functions, which only Julia's code calls.
struct Wrapped
    x::Float32
end
Base.Float64(w::Wrapped) = Float64(reinterpret(Int32, w.x))
through_julia(x) = round(Int, sum(Float64, map(Wrapped, x)))
# The same for one that computes with the number, and for one that hands out bits by another method only.
struct Doubled
    x::Float32
end
Base.Float64(w::Doubled) = 2 * Float64(w.x)
struct Either
    x::Float32
end
Base.Float64(w::Either) = Float64(w.x)
Base.Int64(w::Either) = Int64(reinterpret(Int32, w.x))
for W in (:Wrapped, :Doubled, :Either)
    @eval Base.convert(::Type{Float64}, w::$W) = Float64(w)
end
# The ways in which Julia's code comes to the method, by itself or by a function of the author's.
by_julia(::Type{W}) where {W} = (; sum = x -> round(Int, sum(Float64, map(W, x))), mapreduce = x -> round(Int, mapreduce(w -> Float64(w), +, map(W, x))),
    foldl = x -> foldl((a, w) -> a + round(Int, Float64(w)), map(W, x); init = 0), count = x -> count(w -> Float64(w) > 1e9, map(W, x)),
    any = x -> any(w -> Float64(w) > 1e9, map(W, x)) ? 1 : 2, dots = x -> round(Int, sum(Float64.(map(W, x)))),
    nested_dots = x -> round(Int, sum(abs.(Float64.(map(W, x)) .+ 1))), comprehension = x -> round(Int, sum([Float64(w) for w in map(W, x)])),
    generator = x -> round(Int, sum(Float64(w) for w in map(W, x))), conversion = x -> (v = zeros(1); v[1] = W(x[1]); round(Int, v[1])))
by_the_other(x) = Int(sum(Int64.(map(Either, x))))
# Converted into by Julia's code, which gets the type as a value, also inside of another type.
struct Stored
    v::Float64
end
Base.convert(::Type{Stored}, a::Float32) = Stored(Float64(reinterpret(Int32, a)))
struct Kept
    v::Float64
end
Base.convert(::Type{Kept}, a::Float32) = Kept(Float64(a))
const CONVERTED = (x -> round(Int, only(convert(Tuple{Stored}, (x[1],))).v), x -> round(Int, convert(@NamedTuple{a::Stored}, (; a = x[1])).a.v),
    x -> round(Int, convert(Pair{Int,Stored}, 1 => x[1]).second.v), x -> round(Int, Ref{Stored}(x[1])[].v), x -> round(Int, Stored[x[1], x[2]][1].v),
    x -> round(Int, convert(Union{Nothing,Stored}, x[1]).v), x -> round(Int, convert(Vector{Stored}, x)[1].v))
const CONVERTED_WITHOUT_BITS = (x -> round(Int, only(convert(Tuple{Kept}, (x[1],))).v), x -> round(Int, convert(@NamedTuple{a::Kept}, (; a = x[1])).a.v),
    x -> round(Int, convert(Pair{Int,Kept}, 1 => x[1]).second.v), x -> round(Int, Ref{Kept}(x[1])[].v), x -> round(Int, Kept[x[1], x[2]][1].v),
    x -> round(Int, convert(Union{Nothing,Kept}, x[1]).v))
# Here Julia's code makes the object too, by a function of the author's whose type does not name `Wrapped`.
const MADE_BY_JULIA = (x -> round(Int, sum(Float64, (Wrapped(v) for v in x))), x -> round(Int, sum(Float64, Iterators.map(v -> Wrapped(v), x))),
    x -> round(Int, sum(Float64 ∘ (v -> Wrapped(v)), x)), x -> round(Int, sum(Float64.((v -> Wrapped(v)).(x)))), x -> round(Int, sum(Float64.(Wrapped.(x)))),
    x -> round(Int, sum(Float64 ∘ Wrapped, x)), x -> round(Int, x[1] |> Wrapped |> Float64), x -> round(Int, sum(Float64, ntuple(i -> Wrapped(x[i]), 2))))
const MADE_WITHOUT_BITS = (x -> round(Int, sum(Float64, (Doubled(v) for v in x))), x -> round(Int, sum(Float64 ∘ (v -> Doubled(v)), x)),
    x -> round(Int, sum(Float64.(Doubled.(x)))), x -> round(Int, sum(Float64, (Either(v) for v in x))))
# The parameters of a type, handed on one by one: the size of an array that stands in its type, as in StaticArrays, ...
entries_of(::Type{T}) where {T} = tuple(T.parameters...)
struct Sized{S,T} <: AbstractVector{T}
    data::Vector{T}
end
Base.size(::Sized{S}) where {S} = entries_of(S)
Base.getindex(a::Sized, i::Int) = a.data[i]
sized(x) = Sized{Tuple{2},eltype(x)}(x)
const BY_THE_SIZE = (x -> size(sized(x), 1), x -> length(sized(x)), x -> lastindex(sized(x)), x -> size(sized(x))[1])
# ... and the type to read the bits as, or the function that reads them.
as_float32s_bits(x) = Float64(reinterpret(Int32, x))
run_on(f, xs...) = f(xs...)
const BY_PARAMETERS = (x -> round(Int, Float64(reinterpret(Tuple{Int32}.parameters..., x[1]))),
    x -> round(Int, Float64(run_on(Val{reinterpret}.parameters..., Int32, x[1]))),
    x -> round(Int, run_on(Val{as_float32s_bits}.parameters..., x[1])))
# A variable that Julia 1.10 knows more about where it is read than where it is made.
from_a_loop(xs) = (last_one = nothing; for x in xs; last_one = x; end; last_one === nothing ? 0 : round(Int, typed(last_one)))
struct Box{F}
    held::F
end
# Shapes in which a helper can find `f` that was put there outside of it.
captured(f) = map(call -> call(f), (f -> (fs = (f, twice); x -> round(Int, sum(g -> g(x[1]), fs))),
    f -> (fs = (f, twice); x -> round(Int, sum(map(g -> g(x[1]), fs)))),
    f -> (fs = (f, twice); x -> (t = Ref(0.0); foreach(g -> (t[] += g(x[1])), fs); round(Int, t[]))),
    f -> (fs = (; f, twice); x -> round(Int, sum(g -> g(x[1]), fs))), f -> (fs = [f]; x -> round(Int, sum(g -> g(x[1]), fs))),
    f -> (c = Base.Fix1(map, f); x -> round(Int, sum(c(x)))), f -> (c = f ∘ twice; x -> round(Int, c(x[1]))),
    f -> (c = f ∘ twice; x -> round(Int, sum(map(c, x)))), f -> (b = Box((f, twice)); x -> round(Int, sum(g -> g(x[1]), b.held)))))
# A callable in a plain field, which the type of the object does not name in its parameters.
struct ReadsBits
    a::Float64
end
(r::ReadsBits)(x) = as_float(x) * r.a
struct Scales
    a::Float64
end
(s::Scales)(x) = s.a * x
struct ReadingModel
    part::ReadsBits
    next::Union{ReadingModel,Nothing}
end
struct ScalingModel
    part::Scales
    next::Union{ScalingModel,Nothing}
end
# The field's type leaves its own parameter open.
struct Tagged{P,T}
    part::P
    tag::T
end
struct ReadingInside
    inner::Tagged{ReadsBits}
end
struct ScalingInside
    inner::Tagged{Scales}
end
two_deep(m) = map(call -> call(m), (m -> (x -> round(Int, sum(map(q -> q.inner.part(x[1]), [m])))), m -> (x -> round(Int, sum(q -> q.inner.part(x[1]), (m,)))),
    m -> (x -> round(Int, sum(q.inner.part(x[1]) for q in [m])))))
in_a_field(m) = map(call -> call(m), (m -> (x -> round(Int, m.part(x[1]))), m -> (ms = [m]; x -> round(Int, sum(map(q -> q.part(x[1]), ms)))),
    m -> (ms = (m, m); x -> round(Int, sum(q -> q.part(x[1]), ms))), m -> (ms = (Box(m),); x -> round(Int, sum(q -> q.held.part(x[1]), ms))),
    m -> (x -> round(Int, sum(map(q -> q.part(x[1]), [typeof(m)(typeof(m.part)(2.0), nothing)]))))))
const ONE_OF_TWO = (x -> (x[1] > 0 ? exponent : twice)(x[1]) + 1.0, x -> (f = x[1] > 0 ? twice : exponent; f(x[2])), x -> sum(map(x[1] > 0 ? exponent : twice, x)),
    x -> (x[1] > 0 ? exponent : x[1] < -1 ? abs : twice)(x[1]) + 1.0)
const HANDED_ON = (two_deep(ReadingInside(Tagged(ReadsBits(2.0), 1)))..., in_a_field(ReadingModel(ReadsBits(2.0), nothing))..., from_a_loop, captured(as_float)..., x -> round(Int, (x[1] > 0 ? as_float : twice)(x[1])), x -> round(Int, sum(map(x[1] > 0 ? as_float : twice, x))),
    x -> round(Int, each_of(as_float, x)), x -> round(Int, each_of(v -> as_float(v), x)),
    x -> round(Int, sum(Applied(as_float), x)), x -> round(Int, sum(Applied(v -> typed(v)), x)),
    x -> (h = Held(as_float); round(Int, sum(v -> h.f(v), x))), x -> round(Int, sum(h -> h.f(x[1]), [Held(as_float)])),
    x -> round(Int, Applied(generated_bits)(x[1])), Applied(x -> round(Int, typed(x[1]))),
    x -> _input_check(keeps, x[1]), forwards_a_reader, x -> round(Int, sum(v -> reads_where(v), x)),
    x -> (t = x[1]; round(Int, sum(v -> as_float(v - t), x))),
    x -> round(Int, sum(v -> typed(v), x)), x -> round(Int, sum([typed(v) for v in x])),
    x -> round(Int, sum(two_types(v) for v in x)), x -> round(Int, sum([far(v) for v in x])), x -> round(Int, sum(typed, x)),
    x -> round(Int, sum([mixed(v) for v in x])), x -> round(Int, sum([with_a_keyword(v; by = 2.0) for v in x])),
    x -> round(Int, sum(v -> Float64(reinterpret(Int32, v)), x)),
    x -> round(Int, sum([Float64(reinterpret(Int32, v)) for v in x])),
    x -> round(Int, sum(Float64(reinterpret(Int32, v)) for v in x)),
    x -> round(Int, sum(map(x) do v; Float64(reinterpret(Int32, v)); end)),
    x -> round(Int, sum(Float64 ∘ (v -> reinterpret(Int32, v)), x)),
    x -> round(Int, sum(x .|> (v -> Float64(reinterpret(Int32, v))))),
    x -> round(Int, sum(reader_of(), x)), x -> round(Int, sum(Reader(), x)), x -> round(Int, sum(two_ways, x)),
    x -> round(Int, map(Read, x)[1].value), x -> round(Int, sum([Float64(hash(v) >> 12) for v in x])),
    x -> sortperm(x; by = v -> Float64(reinterpret(Int32, v)))[1])
struct Scaled
    by::Float64
end
(s::Scaled)(v) = floor(Int, v / s.by)
rounded_type(x::Float64) = round(Int, x)
rounded_type(x::Float32) = round(Int, 2x)
const HARMLESS = (two_deep(ScalingInside(Tagged(Scales(2.0), 1)))..., in_a_field(ScalingModel(Scales(2.0), nothing))..., captured(abs2)..., captured(rounded_type)..., x -> round(Int, (x[1] > 0 ? rounded_type : twice)(x[1])), x -> round(Int, sum(map(x[1] > 0 ? abs2 : twice, x))),
    x -> asserted(x[1]), x -> x[1] > 0 ? round(Int, x[1]) : bad(x[1]),
    x -> (_input_check(generated_size, x); length(x)), Applied(generated_size), x -> each_of(rounded_type, x),
    x -> sum(Applied(rounded_type), x), x -> _input_check(positive, x[1], x[2]), x -> forward(rounded_type, x[1]), x -> (t = x[1]; count(v -> v > t, x)),
    x -> count(i -> x[i] > 0.5, eachindex(x)), x -> sum([floor(Int, x[i]) for i in eachindex(x)]),
    x -> ntuple(k -> floor(Int, x[k]), 2)[1], x -> count(>(zero(eltype(x))), x),
    x -> sum([rounded_type(v) for v in x]), x -> sum(v -> count(w -> w <= v, x), x),
    x -> count(v -> v > zero(typeof(v)), x), x -> eltype(x) === Float64 ? 1 : 2, x -> 3, x -> round(Int, sum(x) * zero(eltype(x))),
    x -> count(v -> v > 0.5, x), x -> sum(v -> round(Int, v), x), x -> sum([floor(Int, v) for v in x]),
    x -> sum(floor(Int, v) for v in x), x -> sortperm(x; by = v -> abs(v))[1], x -> mapreduce(v -> round(Int, 2v), +, x),
    x -> length(filter(v -> v > 0, x)), x -> sum(Scaled(0.1), x))
through_a_text(x) = parse(Int, bitstring(x)[2:20]; base = 2)
by_c(x) = ccall(:lrint, Clong, (Cdouble,), x)
by_the_compiler(x) = Base.llvmcall("%r = bitcast double %0 to i64\nret i64 %r", Int64, Tuple{Float64}, x)
chosen_later(x, f) = f[](x)::Int
@noinline by_another_method(x) = bits(x)
@noinline by_another_method(x::Float64) = invoke(by_another_method, Tuple{Any}, x)
rounded(x) = round(Int, x) + floor(Int, x) + trunc(Int, exp(x))
sign_number(x) = signbit(x) ? -1 : 1
checked(x) = x > 0 ? round(Int, x) : throw(DomainError(x, "x is $x"))
how_many(x) = count(>(0.5), x) + length(x)
place(x) = argmax(x) + argmin(x) + searchsortedfirst(x, 0.5)
order(x) = sortperm(x)
sizes(x) = size(x, 1) + last(eachindex(x)) + cmp(x[1], x[2]) + length(findall(>(0.0), x))
@noinline copies(x) = vcat(x[2:end], copy(x))
after_copies(x) = floor(Int, log(sum(abs, copies(x))) / 0.1)
end
@testset "calls: whether a whole number is made from bits" begin
    asked(f, types...) = ReactiveKernelsDerivatives.takes_bits(Tuple{typeof(f),types...})
    for f in (Whole.bits, Whole.in_a_branch, Whole.through_a_call, Whole.through_an_array, Whole.in_a_tuple,
            Whole.by_another_method, hash, objectid, exponent, Whole.as_a_tuple, Whole.as_bytes, Whole.as_a_struct,
            Whole.as_a_named_tuple, Whole.through_a_pointer, Whole.by_the_compiler, Whole.by_c,
            Whole.kept_for_later, Whole.handed_back, Whole.through_a_text,
            Whole.by_string, Whole.by_print)
        @test asked(f, Float64)
    end
    @test asked(Whole.through_a_float, Float32) && asked(Whole.through_a_float_in_a_call, Float32)
    @test all(f -> asked(f, Float64), (Whole.by_exponent, Whole.by_hash, Whole.by_decompose))
    @test all(f -> asked(f, Float32), (Whole.splatted, Whole.from_a_tuple, Whole.maybe))
    for f in Whole.HANDED_ON
        @test asked(f, Vector{Float32})
    end
    # One of two functions is called. On 1.10 Julia finds no methods for the two together
    # where they stand in a module that has no name in `Main`.
    for T in (Float32, Float64), f in Whole.ONE_OF_TWO
        @test asked(f, Vector{T})
    end
    apart = Base.include_string(Module(), "as_float(x) = Float64(reinterpret(Int32, x)); twice(x) = 2x; x -> round(Int, (x[1] > 0 ? as_float : twice)(x[1]))")
    @test asked(apart, Vector{Float32})
    # A parameter of the method is a value in its code.
    @test asked(Whole.by_a_parameter, Float64, Val{Int64})
    # A call of C inside Julia: only the bits' way can tell.
    @test asked(x -> Int(round(BigFloat(x))), Float64)
    @test asked(Whole.by_map, Vector{Float64}) && asked(Whole.by_a_dot, Vector{Float64})
    @test asked(Whole.comes_back, Float64, Int) && asked(Whole.of_an_array, Vector{Float64})
    @test asked(Whole.chosen_later, Float64, Base.RefValue{Any})
    for f in (length, size, axes, eachindex, firstindex, lastindex), T in (Float64, Float32)
        @test !asked(f, Vector{T})
    end
    @test !asked(size, Matrix{Float64}, Int)
    # What cannot be read at all.
    @test ReactiveKernelsDerivatives.takes_bits(Int) && asked(Whole.bits)
    # On a version whose code is not read, nothing else is known to be harmless.
    closed = !ReactiveKernelsDerivatives.CAN_READ_CODE
    for f in (Whole.rounded, Whole.sign_number, Whole.checked, Whole.powers, Whole.near), T in (Float64, Float32)
        @test asked(f, T) == closed
    end
    for f in (Whole.how_many, Whole.place, Whole.order, Whole.sizes, Whole.after_copies,
            Whole.picked, Whole.binned, argmax, argmin, sortperm, Whole.HARMLESS...), T in (Float64, Float32)
        @test asked(f, Vector{T}) == closed
    end
    # A method of the author's that only Julia's code calls, with a trail that ends in a floating-point number.
    @test asked(Whole.through_julia, Vector{Float32}) && asked(Whole.by_the_other, Vector{Float32})
    @test all(f -> asked(f, Vector{Float32}), (Whole.MADE_BY_JULIA..., Whole.CONVERTED...))
    @test all(f -> asked(f, Vector{Float32}) == closed, (Whole.MADE_WITHOUT_BITS..., Whole.CONVERTED_WITHOUT_BITS...))
    for T in (Float32, Float64)
        @test all(f -> asked(f, Vector{T}) == closed, Whole.BY_THE_SIZE)
        @test asked(size, Whole.Sized{Tuple{2},T}, Int) == closed
    end
    @test all(f -> asked(f, Vector{Float32}), Whole.BY_PARAMETERS)
    @testset "$name" for name in keys(Whole.by_julia(Whole.Wrapped))
        @test asked(Whole.by_julia(Whole.Wrapped)[name], Vector{Float32})
        # `Either` has another method that hands out bits, which none of these calls. From Julia 1.12 on the
        # way of the bits is not known through a dot over such objects.
        for W in (Whole.Doubled, Whole.Either)
            f = Whole.by_julia(W)[name]
            @test closed || !ReactiveKernelsDerivatives.author_reads_bits(Tuple{typeof(f),Vector{Float32}})
            @test asked(f, Vector{Float32}) == (closed || VERSION >= v"1.12" && name in (:dots, :nested_dots))
        end
    end
end
# The slope of the refused ones was 0 without an error: in the first kernel `[3, 10.5]` for `[11.389, 12.597]`.
module BitsByJulia
using ReactiveKernels
using ..Whole: Wrapped, Doubled, through_julia
@kernel by_sum(q::Vector{Float32}) = begin lp::Float64 = 1e-6 * through_julia(q) + sum(abs2, q) end
own(x) = round(Int, mapreduce(w -> Float64(w), +, map(Wrapped, x)))
@kernel by_mapreduce(q::Vector{Float32}) = begin lp::Float64 = 1e-6 * own(q) + sum(abs2, q) end
doubled(x) = round(Int, sum(Float64, map(Doubled, x)))
@kernel without_bits(q::Vector{Float32}) = begin lp::Float64 = doubled(q) + sum(abs2, q) end
end
@testset "calls: refused where Julia's code calls a method that hands out bits" begin
    @test_throws "`through_julia` may hand out the bits" gradient_kernel(BitsByJulia.by_sum; active = :q)
    @test_throws "`own` may hand out the bits" gradient_kernel(BitsByJulia.by_mapreduce; active = :q)
    ReactiveKernelsDerivatives.CAN_READ_CODE &&
        @test prepare(gradient_kernel(BitsByJulia.without_bits; active = :q))(Float32[1.5, 5.25]) == (43.8125, Float32[3, 10.5])
end

# Functions that do what one of Julia's does and that cannot be read, for a loop or a call of C. A refusal
# says what to write instead, and each of those ways gives the right slopes.
module Unreadable
using ReactiveKernels
const V = Vector{Float64}
spins(x) = (i = 0; while i < 2; i += 1; end; x)
calls_c(x) = (ccall(:jl_breakpoint, Cvoid, (Any,), nothing); x)
own(by, f) = Symbol(by, :_, f)
for by in (:spins, :calls_c)
    for f in (:sign, :round, :floor, :one, :zero)
        @eval $(own(by, f))(x) = $f($by(x))
        @eval @kernel $(own(by, Symbol(f, :_graph)))(x::Float64) = begin
            y::Float64 = $(own(by, f))(x)
            dy::Float64 = 0.0
            return y, dy
        end
        @eval const $(own(by, Symbol(f, :_rule))) = scalar_derivative_rule($(own(by, Symbol(f, :_graph))); primal = :y, partials = (x = :dy,))
    end
    @eval @kernel $(own(by, :zeros_graph))(x::V, y_bar::V) = begin
        y::V = $(own(by, :zero))(x)
        x_bar::V = zero(x)
        return y, x_bar
    end
    @eval const $(own(by, :zeros_rule)) = derivative_rule($(own(by, :zeros_graph)); primal = :y, covector = :y_bar, cotangents = (x = :x_bar,))
    @eval @kernel $(own(by, :refused_number))(q::V) = begin lp::Float64 = $(own(by, :sign))(q[1]) * q[2] end
    @eval @kernel $(own(by, :refused_dot))(q::V) = begin lp::Float64 = sum($(own(by, :floor)).(q) .* q) end
    @eval @kernel $(own(by, :refused_array))(q::V) = begin lp::Float64 = sum($(own(by, :zero))(q) .+ q) end
    r(f) = own(by, Symbol(f, :_rule))
    @eval @kernel $(own(by, :ruled))(q::V, x::V) = begin
        a::Float64 = $(r(:sign))(q[1]) * q[2] + sum($(r(:sign)).(q) .* q)
        b::Float64 = $(r(:round))(q[3]) * q[2] + sum($(r(:floor)).(q) .* x .* q)
        c::Float64 = $(r(:one))(q[1]) * q[2] + $(r(:zero))(q[1]) + q[2] + sum($(r(:zeros))(q) .+ q)
        lp::Float64 = a + 10 * b + 100 * c
    end
end
c_length(x) = length(calls_c(x))
c_size(x) = size(calls_c(x))
@kernel refused_length(q::V) = begin lp::Float64 = sum(q) * c_length(q) end
@kernel refused_size(q::V) = begin lp::Float64 = sum(q) * c_size(q)[1] end
@kernel julias(q::V) = begin lp::Float64 = sum(q) * length(q) + sum(q) * size(q)[1] end
end
@testset "calls: a refusal names what to write instead" begin
    said(k) = try gradient_kernel(getglobal(Unreadable, k); active = :q); "" catch e; e isa GradientError || rethrow(); sprint(showerror, e) end
    for by in (:spins, :calls_c), k in (:refused_number, :refused_dot, :refused_array)
        text = said(Symbol(by, :_, k))
        @test all(part -> occursin(part, text), ("no derivative is known for `$by`", "`scalar_derivative_rule`", "`derivative_rule`", "call that one"))
    end
    for k in (:refused_length, :refused_size)
        text = said(k)
        # No rule here: the reverse of one takes no result that is a whole number.
        @test occursin("may hand out the bits", text) && occursin("such as `length` or `size`, call that one", text) && !occursin("rule", text)
    end
end
@testset "calls: what a refusal names gives the right slopes" begin
    q, x = [0.7, -0.4, 1.2], [0.4, -1.1, 0.7]
    # Of `a`, `b` and `c`, each linear in `q` around here.
    slopes = [1.0, 0.0, 1.0] .+ 10 .* [0.0, 2.1, 0.7] .+ 100 .* [1.0, 3.0, 1.0]
    for k in (Unreadable.spins_ruled, Unreadable.calls_c_ruled)
        v, g = prepare(gradient_kernel(k; active = :q))(q, x)
        @test v ≈ sum(slopes .* q) && g ≈ slopes
    end
    v, g = prepare(gradient_kernel(Unreadable.julias; active = :q))(q)
    @test v ≈ 6 * sum(q) && g ≈ fill(6.0, 3)
end

module Writing
include("writing.jl")
end
# The same functions as the author calls them: in a kernel, whose steps are read too where
# the answer for the whole function is that it is not known.
module WritingKernels
using ReactiveKernels, LinearAlgebra
using ..Writing: Changes, Lazy, OF_LAWS, twice, one_of
const V = Vector{Float64}
const Runs, nothing_of = OF_LAWS.Runs, OF_LAWS.nothing_of
# An object of the author's writes into the data when Julia's code reads it.
for (name, a) in pairs((under_a_dot = :(sum(twice.(Changes(y)))), under_two_dots = :(sum(twice.(Changes(y)) .+ 1.0)), largest = :(maximum(twice.(Changes(y)))),
        beside_an_array = :(sum(one_of.([1.0, 2.0], Changes(y)))), when_the_dot_starts = :(sum(one_of.(Lazy(y), [1.0, 2.0]))),
        by_its_own_dots = :(sum(nothing_of.(Runs(), y))), by_a_function = :(sum(twice, Changes(y))), by_an_index = :(Changes(y)[1]),
        by_an_operator = :(sum(Changes(y) .+ q)), in_a_loop = :(c = Changes(y); s = 0.0; for k in 1:2; s += c[k]; end; s)))
    @eval @kernel $name(q::V, y::V) = begin
        a = $a
        lp = a * q[1] + sum(y) * q[2]
    end
end
end
@testset "calls: refused in a kernel's own statement for what an object writes, $name" for name in (:under_a_dot, :under_two_dots, :largest,
        :beside_an_array, :when_the_dot_starts, :by_its_own_dots, :by_a_function, :by_an_index, :by_an_operator, :in_a_loop)
    @test_throws r"writes? into|with Julia's code" gradient_kernel(getglobal(WritingKernels, name); active = :q)
end
# `getindex` and `size` of these only read. Another method that Julia calls on its way to a
# value writes into the data, which the call of each kernel shows.
module HiddenWrites
using ReactiveKernels
const ARRAY = :(struct Own <: AbstractVector{Float64}
    a::Vector{Float64}
end; Base.size(s::Own) = size(s.a); Base.getindex(s::Own, k::Int) = s.a[k])
const PLAIN = :(struct Own
    a::Vector{Float64}
end)
const HELD = :(struct Own <: Real
    a::Vector{Float64}
end)
const CONVERT = :(Base.convert(::Type{Float64}, s::Own) = (s.a[1] = 9.0; 2.0); Base.promote_rule(::Type{Own}, ::Type{Float64}) = Float64)
# A number that holds no array, and a way to run the dots that writes into the second operand.
const NUMBER = :(struct Own <: Real
    x::Float64
end)
const STYLE = :(struct Mine <: Base.Broadcast.BroadcastStyle end; Base.Broadcast.BroadcastStyle(a::Mine, ::Base.Broadcast.BroadcastStyle) = a; times(s::Own, x) = s.x * x;
    Base.similar(bc::Base.Broadcast.Broadcasted{Mine}, ::Type{T}) where {T} = (bc.args[2][1] = 9.0; similar(Array{T}, axes(bc))))
const CASES = Dict{Symbol,Any}()
for (name, own, method, a) in ((:dots, ARRAY, :(Base.broadcasted(f, s::Own, q) = (s.a[1] = 9.0; Base.Broadcast.Broadcasted(f, (s.a, q)))), :(sum(Own(y) .* q))),
        (:axes_of_it, ARRAY, :(Base.axes(s::Own) = (s.a[1] = 9.0; (Base.OneTo(length(s.a)),))), :(sum(Own(y) .* q))),
        (:extrude, ARRAY, :(Base.Broadcast.extrude(s::Own) = (s.a[1] = 9.0; s.a)), :(sum(Own(y) .* q))),
        (:newindexer, ARRAY, :(Base.Broadcast.newindexer(s::Own) = (s.a[1] = 9.0; Base.Broadcast.shapeindexer(axes(s)))), :(sum(Own(y) .* q))),
        (:style_of_an_index, ARRAY, :(Base.IndexStyle(s::Own) = (s.a[1] = 9.0; IndexLinear())), :(sum(Own(y)[1:2] .* q))),
        (:bounds, ARRAY, :(Base.checkbounds(::Type{Bool}, s::Own, k...) = (s.a[1] = 9.0; true)), :(sum(Own(y)[1:2] .* q))),
        (:similar_to_it, ARRAY, :(Base.similar(s::Own, ::Type{T}, d::Dims) where {T} = (s.a[1] = 9.0; Vector{T}(undef, d))), :(sum(Own(y)[1:2] .* q))),
        (:as_an_index, PLAIN, :(Base.to_index(s::Own) = (s.a[1] = 9.0; 2)), :(q[1] * y[Own(y)])),
        (:as_indices, PLAIN, :(Base.to_indices(A, I::Tuple{Own}) = (I[1].a[1] = 9.0; (2,))), :(q[1] * y[Own(y)])),
        (:array_of_indices, :(struct Own <: AbstractVector{Int}
            a::Vector{Float64}
        end), :(Base.size(s::Own) = size(s.a); Base.getindex(s::Own, k::Int) = (s.a[1] = 9.0; k)), :(sum(y[Own(y)] .* q))),
        (:number, :(struct Own <: Number
            a::Vector{Float64}
        end), :(Base.getindex(s::Own) = (s.a[1] = 9.0; s); Base.:*(s::Own, x::Float64) = s.a[2] * x), :(sum(Own(y) .* q))),
        (:hash_of_a_key, PLAIN, :(Base.hash(s::Own, h::UInt) = (s.a[1] = 9.0; h); Base.:(==)(s::Own, t::Own) = true; const TABLE = Dict(Own([1.0]) => 2.0)), :(q[1] * TABLE[Own(y)])),
        (:key_is_equal, PLAIN, :(Base.hash(s::Own, h::UInt) = h; Base.isequal(s::Own, t::Own) = (s.a[1] = t.a[1] = 9.0; true); const TABLE = Dict(Own([1.0]) => 2.0)),
            :(q[1] * TABLE[Own(y)])),
        (:turned, PLAIN, :(Base.adjoint(s::Own) = (s.a[1] = 9.0; 2.0)), :(Own(y)' * q[1])),
        (:in_a_text, PLAIN, :(Base.print(io::IO, s::Own) = (s.a[1] = 9.0; print(io, "own"))), :(length("$(Own(y))") * q[1])),
        (:in_a_list, HELD, CONVERT, :([Own(y), 1.0][2] * q[1])), (:in_a_typed_list, HELD, CONVERT, :(Float64[Own(y), 1.0][2] * q[1])),
        (:entry_type, ARRAY, :(Base.eltype(s::Own) = (s.a[1] = 9.0; Float64)), :(sum(Own(y) .* q))),
        (:is_it_empty, ARRAY, :(Base.isempty(s::Own) = (s.a[1] = 9.0; false)), :(sum(Own(y) .* q))),
        (:positions, ARRAY, :(Base.eachindex(::IndexLinear, s::Own) = (s.a[1] = 9.0; eachindex(s.a))), :(sum(Own(y)[1:2] .* q))),
        (:other_shape, :(struct Own <: AbstractMatrix{Float64}
            a::Vector{Float64}
        end), :(Base.size(s::Own) = (2, 1); Base.getindex(s::Own, i::Int, j::Int) = s.a[i];
            Base.reshape(s::Own, d::Tuple{Vararg{Int}}) = (s.a[1] = 9.0; reshape(s.a, d)); Base.reshape(s::Own, ::Val{N}) where {N} = (s.a[1] = 9.0; reshape(s.a, Val(N)))), :(sum(Own(y)[:] .* q))),
        (:collected, PLAIN, :(Base.length(s::Own) = 2; Base.eltype(::Type{Own}) = Float64; Base.iterate(s::Own, k = 1) = k > 2 ? nothing : (s.a[1] = 9.0; (s.a[k], k + 1))), :(sum(Own(y) .* q))),
        (:style_of_a_view, ARRAY, :(struct Mine <: Base.Broadcast.AbstractArrayStyle{1} end; Mine(::Val{1}) = Mine(); Base.Broadcast.BroadcastStyle(::Type{<:SubArray{Float64,1,Own}}) = Mine();
            Base.similar(bc::Base.Broadcast.Broadcasted{Mine}, ::Type{T}) where {T} = (bc.args[1].parent.a[1] = 9.0; Vector{T}(undef, 2))), :(sum(view(Own(y), 1:2) .* q))),
        (:in_a_loop, :(struct Own <: AbstractRange{Float64}
            a::Vector{Float64}
        end), :(Base.length(s::Own) = 2; Base.first(s::Own) = s.a[1]; Base.last(s::Own) = s.a[2]; Base.step(s::Own) = 1.0; Base.getindex(s::Own, k::Int) = (s.a[1] = 9.0; s.a[k]);
            Base.iterate(s::Own, k = 1) = k > 2 ? nothing : (s[k], k + 1)), :(t = 0.0; for v in Own(y); t += v * q[1]; end; t)),
        # Holds no array itself, but its way to run the dots gets the other operands.
        (:own_way_of_the_dots, NUMBER, :($(STYLE.args...); Base.Broadcast.BroadcastStyle(::Type{Own}) = Mine()), :(sum(times.(Own(2.0), y)) * q[1])),
        # The style can also belong to a list of such numbers, or to what stands in for the list.
        (:own_way_for_a_list, NUMBER, :($(STYLE.args...); Base.Broadcast.BroadcastStyle(::Type{Vector{Own}}) = Mine()), :(sum(times.([Own(2.0), Own(1.0)], y)) * q[1])),
        (:own_way_in_place_of_a_list, NUMBER, :($(STYLE.args...); struct Instead <: AbstractVector{Own}
                l::Vector{Own}
            end; Base.size(s::Instead) = size(s.l); Base.getindex(s::Instead, k::Int) = s.l[k]; Base.broadcastable(l::Vector{Own}) = Instead(l);
            Base.Broadcast.BroadcastStyle(::Type{Instead}) = Mine()), :(sum(times.([Own(2.0), Own(1.0)], y)) * q[1])),
        # Names the function only. Julia calls it with the style in front.
        (:dots_of_a_function, :(times(a, x) = a * x), :(Base.broadcasted(::Base.Broadcast.DefaultArrayStyle{1}, ::typeof(times), a, x) = (x[1] = 9.0; Base.Broadcast.Broadcasted(times, (a, x)))),
            :(sum(times.(2.0, y)) * q[1])),
        (:entries_of_a_list, ARRAY, :(Base.issorted(s::Own) = (s.a[1] = 9.0; true)), :(count(issorted, [Own(y), y]) * q[1])))
    m = Core.eval(@__MODULE__, Expr(:module, true, Symbol(:Of_, name), Expr(:block, :(using ReactiveKernels))))
    for x in (own, method), s in (Meta.isexpr(x, (:block, :toplevel)) ? x.args : Any[x])
        s isa Expr && Core.eval(m, s)
    end
    CASES[name] = Core.eval(m, :(@kernel kernel(q::Vector{Float64}, y::Vector{Float64}) = begin
        lp = $a + sum(abs2, q)
    end))
end
end
@testset "calls: refused in a kernel's own statement for a write in another method, $name" for name in sort!(collect(keys(HiddenWrites.CASES)))
    kernel, y = HiddenWrites.CASES[name], [1.5, 2.5]
    Base.invokelatest(kernel, [0.3, 0.8], y)
    # Plain Julia asks `isempty` there from 1.11 on, to see whether the new array overlaps an operand. The core knows that it does not.
    name === :is_it_empty || @test y != [1.5, 2.5]
    @test_throws r"writes? into|reads a `Own` with Julia's code" gradient_kernel(kernel; active = :q)
end
# Objects of the author's that only read, or whose methods Julia does not call there.
module ReadingKernels
using ReactiveKernels, LinearAlgebra
const V = Vector{Float64}
struct Config
    scale::Float64
    name::Symbol
end
struct Prior
    mu::Float64
    w::V
end
struct Shifted <: AbstractVector{Float64}
    a::V
    by::Float64
end
Base.size(s::Shifted) = size(s.a)
Base.getindex(s::Shifted, k::Int) = s.a[k] + s.by
struct Around{T,A<:AbstractVector{T}} <: AbstractVector{T}
    parent::A
end
Base.size(s::Around) = size(s.parent)
Base.@propagate_inbounds Base.getindex(s::Around, k::Int) = (@boundscheck checkbounds(s.parent, k); @inbounds s.parent[k])
struct Key
    name::Symbol
end
Base.hash(k::Key, h::UInt) = hash(k.name, h)
Base.:(==)(a::Key, b::Key) = a.name === b.name
Base.IndexStyle(::Type{<:Shifted}) = IndexLinear()
const BY_KEY = Dict(Key(:a) => 2.0)
const CONFIG = Ref(Config(2.0, :a))
const HELD = Ref(Prior(0.5, [1.0, 2.0]))
const PRIORS = Dict(:a => Prior(0.5, [1.0, 2.0]))
const LIST = [Prior(0.5, [1.0, 2.0]), Prior(1.5, [3.0, 4.0])]
for (name, a) in pairs((out_of_a_ref = :(q[1] * CONFIG[].scale), an_array_out_of_a_ref = :(dot(q, HELD[].w)), out_of_a_dict = :(q[1] * PRIORS[:a].mu),
        out_of_a_list = :(dot(q, LIST[2].w)), own_array_under_a_dot = :(sum(Shifted(y, 0.5) .* q)), around_another = :(sum(Around(y) .* q)),
        own_key = :(q[1] * BY_KEY[Key(:a)]), own_array_at_an_index = :(q[1] * Shifted(y, 0.5)[2]), part_of_an_own_array = :(sum(Shifted(y, 0.5)[1:2] .* q))))
    @eval @kernel $name(q::V, y::V) = begin
        lp = $a + sum(abs2, q)
    end
end
end
# Which methods of such an array Julia calls differs from version to version, so that they
# only read is not looked into. A gradient that is wrong is worse than none.
@testset "calls: an array of an own type is refused where Julia's code reads it, $name" for (name, type) in ((:own_array_under_a_dot, "Shifted"), (:around_another, "Around"),
        (:part_of_an_own_array, "Shifted"))
    @test_throws "reads a `$type` with Julia's code" gradient_kernel(getglobal(ReadingKernels, name); active = :q)
end
@testset "calls: an object that only reads is taken in a kernel's own statement, $name" for name in (:out_of_a_ref, :an_array_out_of_a_ref, :out_of_a_dict,
        :out_of_a_list, :own_key, :own_array_at_an_index)
    compare(getglobal(ReadingKernels, name), [0.3, 0.8], [1.5, 2.5])
end
@testset "calls: a function that writes is refused in a kernel too" begin
    count = 0
    for cases in (Writing.WRITES, Writing.NOT_KNOWN, Writing.HIDDEN, Writing.WRITES_UNDER_A_DOT, Writing.OF_LAWS.WRITES, Writing.OF_OWN_NUMBERS.WRITES, Writing.OF_CONVERSIONS.WRITES), f in cases
        writer, kernel = Symbol(:writer_, count += 1), Symbol(:calls_, count)
        Core.eval(WritingKernels, quote
            const $writer = $f
            @kernel $kernel(q::V, y::V) = begin
                a = $writer(y, q[1])
                lp = a + sum(y)
            end
        end)
        @test_throws GradientError Base.invokelatest(gradient_kernel, Base.invokelatest(getglobal, WritingKernels, kernel); active = :q)
    end
    @test count > 200
end
@testset "calls: the operand of the inner dots in a helper" begin
    function entry(b, outer = Base.broadcasted)
        types = Any[typeof(outer), typeof(*), Vector{Float64}, typeof(b)]
        ReactiveKernelsDerivatives.called_with(typeof(b.f), outer, types, 4)
    end
    x = [1.0, 2.0]
    inner = Base.broadcasted(Writing.twice, x)
    @test entry(inner) === Float64
    @test entry(Base.broadcasted(isodd, [1, 2])) === Int
    @test entry(Base.broadcasted(Writing.twice, inner)) === Any
    @test entry(Base.broadcasted(Writing.one_of, x, x)) === Any
    @test entry(Base.Broadcast.Broadcasted(Writing.OF_LAWS.RunsStyle(), Writing.twice, (x,))) === Any
    @test entry(inner, map) === Any
    @test entry(Base.Broadcast.instantiate(inner)) === Any
    # With a leading style, the third slot holds the callable.
    styled = Any[typeof(Base.broadcasted), Base.Broadcast.DefaultArrayStyle{1}, typeof(inner), typeof(x)]
    @test ReactiveKernelsDerivatives.called_with(typeof(inner.f), Base.broadcasted, styled, 3) === Any
    styled[2] = Any
    @test ReactiveKernelsDerivatives.called_with(typeof(inner.f), Base.broadcasted, styled, 3) === Any
    # One function can see different entries in the two calls.
    f = Writing.change_on_vector
    a = Base.broadcasted(f, x)
    b = Base.broadcasted(f, [x])
    both = Any[typeof(Base.broadcasted), typeof(+), typeof(a), typeof(b)]
    @test ReactiveKernelsDerivatives.called_with(typeof(f), Base.broadcasted, both, 3) === Float64
    @test ReactiveKernelsDerivatives.called_with(typeof(f), Base.broadcasted, both, 4) === Vector{Float64}
end
@testset "calls: whether a function writes into what it is given" begin
    writes(f, types...) = ReactiveKernelsDerivatives.writes_into_operands(Tuple{Core.Typeof(f),types...})
    why(f) = something(ReactiveKernelsDerivatives.why_it_writes(Tuple{Core.Typeof(f),Writing.Numbers,Float64}), "taken")
    for (k, f) in enumerate(Writing.WRITES)
        writes(f, Writing.Numbers, Float64) || println("not seen: writer ", k)
        @test writes(f, Writing.Numbers, Float64)
    end
    for (k, f) in enumerate(Writing.LEAVES)
        writes(f, Writing.Numbers, Float64) && println("refused without need: ", k, " in line ", first(methods(f)).line, ", ", why(f))
        @test !writes(f, Writing.Numbers, Float64)
    end
    foreach(f -> (h = Writing.Holder([0.5, 0.25]); f(h, 1.0); @test h.a != [0.5, 0.25] && writes(f, Writing.Holder, Float64)), Writing.WRITES_INTO_OWN)
    foreach(f -> @test(f(Writing.Holder([0.5, 0.25]), 1.0) isa Float64 && !writes(f, Writing.Holder, Float64)), Writing.LEAVES_OWN)
    # These write by a way that the check cannot follow, so what it does not know is refused.
    for (name, f) in pairs(Writing.NOT_KNOWN)
        x = [0.5, 0.25]
        f(x, 1.0)
        @test x != [0.5, 0.25]
        @test writes(f, Writing.Numbers, Float64)
        @test occursin(get(Writing.NAMED_IN_A_REFUSAL, name, ""), why(f))
    end
    foreach(f -> @test(f([0.5, 0.25], 1.0) isa Float64 && writes(f, Writing.Numbers, Float64)), Writing.NOT_KNOWN_TO_READ)
    for (cases, start, written) in ((Writing.LEAVES_BESIDE_A_LAW, [0.5, 0.25], false), (Writing.LEAVES_A_MATRIX, [0.5 0.25; 1.0 2.0], false), (Writing.OF_LAWS.WRITES, [0.5, 0.25], true), (Writing.WRITES_UNDER_A_DOT, [0.5, 0.25], true)), (k, f) in enumerate(cases)
        x = copy(start)
        @test f(x, 1.0) isa Float64 && (x != start) == written
        writes(f, typeof(x), Float64) == written || println("beside a law: ", k, " of those that ", written ? "write" : "read", ", ", why(f))
        @test writes(f, typeof(x), Float64) == written
    end
    @test occursin(r"calls `count` for a value whose type is not known, and that may mean the method at writing.jl:\d+, which writes",
        ReactiveKernelsDerivatives.why_it_writes(Tuple{typeof(Writing.INTO_THE_OTHER.for_julias_types),Writing.Table,Float64}))
    for (cases, start) in ((Writing.HIDDEN, [0.5, 0.25]), (Writing.INTO_THE_OTHER, [0.5 0.25])), (name, f) in pairs(cases)
        x = copy(start)
        f(x, 1.0)
        writes(f, typeof(x), Float64) || println("not seen: ", name)
        @test x != start && writes(f, typeof(x), Float64)
    end
    @test writes(Writing.on_to_another, Writing.Loose, Float64) && writes(Writing.on_to_another, Writing.Untyped, Float64)
    for (k, f) in enumerate(Writing.LEAVES_WITH_OPEN)
        writes(f, Writing.Numbers, Float64) && println("refused without need: ", k, " with an open type, ", why(f))
        @test f([0.5, 0.25], 1.0) isa Float64 && !writes(f, Writing.Numbers, Float64)
    end
    # Fields of an open type, in a package that has no type which could stand there.
    one, another = Writing.OF_ONE_PACKAGE, Writing.OF_ANOTHER
    model(y) = one.Model(y, [1.0 2.0; 3.0 4.0], 1:2, 2.0)
    foreach(f -> @test(f([0.5, 0.25], model([1.0, 2.0])) isa Float64 && !writes(f, Writing.Numbers, one.Model)), one.READS)
    @test writes(one.by_any, Writing.Numbers, Float64)
    @test all(ReactiveKernelsDerivatives.by_convention, (Base, Core, Core.Compiler, Writing.LinearAlgebra)) && !ReactiveKernelsDerivatives.by_convention(Writing)
    for (cases, written) in ((Writing.OF_OWN_NUMBERS.READS, false), (Writing.OF_OWN_NUMBERS.WRITES, true), (Writing.OF_CONVERSIONS.READS, false),
            (Writing.OF_CONVERSIONS.WRITES, true)), (k, f) in enumerate(cases)
        x = [0.5, 0.25]
        f(x, 1.0)
        writes(f, Writing.Numbers, Float64) == written || println("beside own numbers: ", k, " in line ", first(methods(f)).line, ", ", why(f))
        @test (x != [0.5, 0.25]) == written && writes(f, Writing.Numbers, Float64) == written
    end
    # Known way to a wrong gradient: an array type of another package stands there.
    changed = [0.5, 0.25]
    one.read_from([1.0], model(another.Changes(changed)))
    @test changed != [0.5, 0.25]
    @test_broken writes(one.read_from, Writing.Numbers, one.Model)
    # From Julia 1.11 on one array can be given the memory of another.
    if hasfield(Writing.Numbers, :ref)
        for f in ((x, v) -> (y = [1.0, 2.0]; setfield!(y, :ref, getfield(x, :ref)); y[1] = v; 0.0), (x, v) -> (y = [1.0, 2.0]; setfield!(y, 1, Base.memoryref(x.ref.mem)); fill!(y, v); 0.0))
            x = [0.5, 0.25]
            f(x, 1.0)
            @test x != [0.5, 0.25] && writes(f, Writing.Numbers, Float64)
        end
    end
    # Known ways to a wrong gradient: these write, and the answer today is that they do not.
    for (cases, start) in ((Writing.LET_THROUGH, [0.5 0.25]), (Writing.OF_LAWS.LET_THROUGH, [0.5, 0.25])), f in cases
        x = copy(start)
        f(x, 1.0)
        @test x != start
        @test_broken writes(f, typeof(x), Float64)
    end
    # What is used up by reading it, and what text is written into.
    for (f, a) in ((sum, Iterators.Stateful([0.5, 0.25])), (first, Iterators.Stateful([0.5, 0.25])), ((io, v) -> print(io, v), IOBuffer()), ((io, v) -> join(io, (v, v)), IOBuffer()))
        call = (a, v) -> f === sum || f === first ? f(a) * v : (f(a, v); v)
        @test occursin("it is given, which that may change", something(ReactiveKernelsDerivatives.why_it_writes(Tuple{typeof(call),typeof(a),Float64}), "taken"))
    end
    @test occursin("`rand`, and it is not known that this only reads it", why((x, v) -> rand(x)))
    # That always throws for an array, so no gradient follows it, unless something catches the error.
    @test why((x, v) -> filesize(x)) == "taken"
    @test why((x, v) -> try filesize(x) catch; x[1] end) != "taken"
    @test writes(Writing.adds_up!, Writing.Total, Float64) && writes(setindex!, Writing.Numbers, Float64, Int)
    @test !writes(Writing.from_the_end, Writing.Numbers, Int) && !writes(+, Writing.Numbers, Writing.Numbers)
    keywords = @NamedTuple{into::Writing.Numbers}
    @test writes(Core.kwcall, keywords, typeof(Writing.by_a_keyword), Float64)
    @test !writes(Core.kwcall, keywords, typeof(Writing.only_a_keyword), Float64)
    @test writes((A, v) -> (z = *(A); z[1] = v; 0.0), Writing.Table, Float64) && !writes((A, v) -> (z = A * A; z[1] = v; 0.0), Writing.Table, Float64)
    # A method that does not exist, and a function that is not known.
    @test writes(Writing.put_at, Writing.Numbers) && ReactiveKernelsDerivatives.writes_into_operands(Tuple{Function,Writing.Numbers})
end
# One of Julia's arrays that computes its entries with the methods of the numbers it holds.
# It stands behind the set above: with more methods of `*` and `+` Julia infers less there.
module ComputedEntries
using ReactiveKernels, LinearAlgebra
const V = Vector{Float64}
struct Held <: Real
    a::V
end
Held(h::Held) = h
Base.:*(k::Integer, h::Held) = (h.a[1] = 9.0; h)
Base.:+(a::Held, b::Held) = a
Base.float(h::Held) = h.a[2]
Base.adjoint(h::Held) = (h.a[1] = 9.0; h)
# Holds no array, so its methods have nothing to write into.
struct Plain <: Real
    x::Float64
end
Plain(p::Plain) = p
Base.:*(k::Integer, p::Plain) = Plain(k * p.x)
Base.:*(p::Plain, x::Float64) = p.x * x
Base.:+(a::Plain, b::Plain) = Plain(a.x + b.x)
Base.float(p::Plain) = p.x
range_of(T, a, b) = StepRangeLen{T,T,T,Int}(T(a), T(b), 3, 1)
const Steps, Turned, PlainSteps = typeof(range_of(Held, [1.0], [1.0])), Adjoint{Held,Vector{Held}}, typeof(range_of(Plain, 1.0, 1.0))
for (name, T, a) in ((:entry_of_a_range, Steps, :(s[2].a[2] * q[1])), (:range_under_a_dot, Steps, :(sum(float.(s)) * q[1])), (:sum_over_a_range, Steps, :(sum(float, s) * q[1])),
        (:loop_over_a_range, Steps, :(t = 0.0; for h in s; t += h.a[2] * q[1]; end; t)), (:entry_of_an_adjoint, Turned, :(s[1, 2].a[2] * q[1])),
        (:adjoint_under_a_dot, Turned, :(sum(float.(s)) * q[1])), (:plain_range_under_a_dot, PlainSteps, :(sum(float.(s)) * q[1])),
        (:plain_number_under_a_dot, Float64, :(sum(Plain(s) .* y) * q[1])))
    @eval @kernel $name(q::V, y::V, s::$T) = begin
        lp = $a + sum(abs2, q)
    end
end
end
@testset "calls: an array of Julia's that computes its entries with own methods is refused, $name" for name in (:entry_of_a_range, :range_under_a_dot,
        :sum_over_a_range, :loop_over_a_range, :entry_of_an_adjoint, :adjoint_under_a_dot)
    kernel, y = getglobal(ComputedEntries, name), [1.5, 2.5]
    held = ComputedEntries.Held(y)
    kernel([0.3, 0.8], y, endswith(string(name), "range") || name === :range_under_a_dot ? ComputedEntries.range_of(ComputedEntries.Held, y, y) : [held, held]')
    @test y != [1.5, 2.5]
    @test_throws "reads a `Held` with Julia's code" gradient_kernel(kernel; active = :q)
end
@testset "calls: own numbers that hold no array are taken there" begin
    compare(ComputedEntries.plain_range_under_a_dot, [0.3, 0.8], [1.5, 2.5], ComputedEntries.range_of(ComputedEntries.Plain, 1.5, 0.5))
    compare(ComputedEntries.plain_number_under_a_dot, [0.3, 0.8], [1.5, 2.5], 2.0)
end

@testset "calls: whether the cell of a plate writes into what it is given" for (name, expected) in
        (:cells_that_write => true, :cells_that_read => false, :cells_of_cells_that_write => true, :cells_of_cells_that_read => false)
    k = getglobal(In64, name)
    r = only(r for r in k.graph.recipes if ReactiveKernels.recipe_kind(r) === :plate)
    @test ReactiveKernelsDerivatives.writes_into_operands(r, [Vector{Float64} for _ in r.inputs]) == expected
end

@testset "calls: for loops in plain helpers" for kernel in (In64.has_a_loop, In64.own_matrix)
    g = gradient_kernel(kernel; active = :q)
    given = prepare(g)
    for q in ([0.5, -0.75, 1.25], Float64[], [-2.0])
        before = copy(q)
        expected = kernel === In64.own_matrix ?
            ((sum(q)^2 + sum(abs2, q)) / 2, sum(q) .+ q) : (sum(q), ones(length(q)))
        @test given(q) == expected
        reused = prepare_nonallocating(g, q)
        @test reused(q) == expected
        @test allocated(reused, q) == 0
        @test q == before
    end
    compare(kernel, [0.5, -0.75, 1.25])
end

# In Julia's code a range calls the function `:` itself. Only by its name does the core write the loop out with its arrays.
@testset "calls: a range in a plain helper, $name" for (name, expected) in (
        :counts_up => q -> (q[1] + 2q[2] + 3q[3], [1.0, 2.0, 3.0]),
        :counts_down => q -> (q[1] + q[2] * q[1] + q[3] * q[1]^2, [1 + q[2] + 2q[3] * q[1], q[1], q[1]^2]),
        :own_matrix => q -> ((sum(q)^2 + sum(abs2, q)) / 2, sum(q) .+ q))
    g = gradient_kernel(getglobal(In64, name); active = :q)
    reused = prepare_nonallocating(g, [0.5, -0.75, 1.25])
    for q in ([0.5, -0.75, 1.25], [-1.5, 0.25, 2.0])
        @test prepare(g)(q) == expected(q)
        @test reused(q) == expected(q)
        @test allocated(reused, q) == 0
    end
end

# A step returning an Int could already run whole when its helper could not be read.
@testset "calls: rounding the result of a loop in a helper" begin
    g = gradient_kernel(In64.rounded_total; active = :q)
    y = [2.0, 3.0]
    reused = prepare_nonallocating(g, [0.5, 0.75], y)
    for (q, n) in (([0.5, 0.75], 3), ([-0.5, 0.75], 1))
        expected = (n * q[1], [n, 0.0])
        @test prepare(g)(q, y) == expected
        @test reused(q, y) == expected
        @test allocated(reused, q, y) == 0
    end
end

@testset "calls: refused by name" begin
    @test_throws "`rand` reads none of them" gradient_kernel(In64.draws; active = :q)
    @test_throws "`maximum` with keyword arguments" gradient_kernel(In64.keyword_of_base; active = :q)
    # Julia throws for these two calls.
    @test_throws "handed on whole" gradient_kernel(In64.a_keyword_it_has_not; active = :q)
    @test_throws "handed on whole" gradient_kernel(In64.a_keyword_is_missing; active = :q)
    @test_throws "`calls_itself` calls itself" gradient_kernel(In64.recursive; active = :q)
    @test_throws "`fills!` changes what it is given" gradient_kernel(In64.writes_an_array; active = :q)
    @test_throws "reads the bits" gradient_kernel(In64.reads_bits; active = :q)
    for kernel in (In64.reads_far_bits, In64.bits_under_a_dot, In64.bits_out_of_a_branch, In64.bits_in_a_helper)
        @test_throws "`bits_two_calls_away` may hand out the bits" gradient_kernel(kernel; active = :q)
    end
    for kernel in (In64.bits_in_halves, In64.bits_in_a_statement, In64.bits_of_a_sum)
        @test_throws "the bits of a number" gradient_kernel(kernel; active = :q)
    end
    @test_throws "`rounded_in_c` may hand out the bits" gradient_kernel(In64.calls_c; active = :q)
    for kernel in (In64.read_from_a_text, In64.read_from_one_of_two, In64.read_in_a_statement, In64.read_by_its_digits)
        @test_throws "reads a text or an error" gradient_kernel(kernel; active = :q)
    end
    for kernel in (In64.read_in_the_cells, In64.read_from_a_buffer, In64.read_from_an_error)
        @test_throws GradientError gradient_kernel(kernel; active = :q)
    end
    @test_throws "neither a number nor an array" gradient_kernel(In64.tuple_beside_an_array; active = :q)
    @test_throws "neither a number nor an array" gradient_kernel(In64.reference_beside_an_array; active = :q)
    # A helper must leave its input intact. The reader cannot reconstruct a while loop.
    @test_throws "writes into an array it is given" gradient_kernel(In64.squares_input; active = :q)
    @test_throws "`total_while`" gradient_kernel(In64.has_a_while; active = :q)
end

@testset "calls: refused for writing into an array it is given, $name" for name in (keys(In64.WRITING_CALLS)..., keys(In64.WRITING_JULIAS)...,
        :writes_for_another, :writes_data_for_another, :writes_in_a_cell, :writes_in_an_outer_loop)
    @test_throws "writes into an array it is given" gradient_kernel(getglobal(In64, name); active = :q)
end
@testset "calls: refused where an operand always throws" begin
    # `q[ki]` at a `Float64`, which is not a place in an array.
    for kernel in (In64.places_in_cells, In64.under_a_dot, In64.by_its_field)
        @test_throws "always throws" gradient_kernel(kernel; active = :q, types = (; k = Float64))
    end
    @test gradient_kernel(In64.places_in_cells; active = :q, types = (; k = Vector{Int})) isa KernelSpec
end
@testset "calls: refused where it writes, for another reason, $name" for name in keys(In64.WRITING_ELSEWHERE)
    @test_throws GradientError gradient_kernel(getglobal(In64, name); active = :q)
end
# A constructor can write as a function can. Julia 1.14 has other types for types than the versions before.
module WritingTypes
using ReactiveKernels
struct Wipes end
Wipes(v::Vector{Float64}) = (s = sum(v); v[1] = 0.0; s)
struct Clears end
Clears(v::Vector{Float64}) = (v[1] = 0.0; true)
struct Totals end
Totals(v::Vector{Float64}) = sum(v)
total(v::Vector{Float64}) = sum(v)
# A call for it leaves `B` open in the types that its signature names.
struct Two{A,B}; v::Vector{A}; end
const V = Vector{Float64}
# Each reads `y` before the call, so the reverse would read what the constructor has left there.
@kernel mapped(q::V, y::V) = begin; s = sum(y .* q); t = map(Wipes, (y,))[1]; lp = s + t * q[1]; end
@kernel summed(q::V, y::V) = begin; s = sum(y .* q); t = sum(Wipes, (y,)); lp = s + t * q[1]; end
@kernel mapped_lazily(q::V, y::V) = begin; s = sum(y .* q); t = only(Iterators.map(Wipes, (y,))); lp = s + t * q[1]; end
@kernel counted(q::V, y::V) = begin; s = sum(y .* q); t = count(Clears, (y,)); lp = s + t * q[1]; end
@kernel all_of_them(q::V, y::V) = begin; s = sum(y .* q); t = all(Clears, (y,)) ? 2.0 : 1.0; lp = s + t * q[1]; end
@kernel called(q::V, y::V) = begin; s = sum(y .* q); t = Wipes(y); lp = s + t * q[1]; end
@kernel mapped_and_reads(q::V, y::V) = begin; s = sum(y .* q); t = map(Totals, (y,))[1]; lp = s + t * q[1]; end
@kernel called_and_reads(q::V, y::V) = begin; s = sum(y .* q); t = Totals(y); lp = s + t * q[1]; end
@kernel function_reads(q::V, y::V) = begin; s = sum(y .* q); t = total(y); lp = s + t * q[1]; end
end
@testset "calls: refused for a type whose constructor writes, $name" for name in (:mapped, :summed, :mapped_lazily, :counted, :all_of_them, :called)
    @test_throws "writes into an array it is given" gradient_kernel(getglobal(WritingTypes, name); active = :q, want = :lp)
end
@testset "calls: taken for a type or a function that only reads, $name" for name in (:mapped_and_reads, :called_and_reads, :function_reads)
    q, y = [0.7, -1.3, 0.4], [1.5, 2.5, -0.5]
    value, slope = prepare(gradient_kernel(getglobal(WritingTypes, name); active = :q, want = :lp))(q, y)
    @test value ≈ sum(y .* q) + sum(y) * q[1]
    @test slope ≈ y .+ [sum(y), 0.0, 0.0]
end
@testset "calls: whose a type is, asked by the type of the type, $asked" for asked in (Core.Typeof, T -> Type{T})
    RKD = ReactiveKernelsDerivatives
    @test RKD.of_the_author(asked(WritingTypes.Wipes)) && !RKD.of_the_author(asked(Float64))
    @test RKD.home_of(asked(WritingTypes.Wipes)) === WritingTypes && RKD.home_of(asked(Float64)) === Core
    @test RKD.of_the_author_inside(asked(Tuple{WritingTypes.Wipes})) && !RKD.of_the_author_inside(asked(Tuple{Float64}))
    @test RKD.may_be_julias(asked(Float64)) && !RKD.may_be_julias(asked(WritingTypes.Wipes))
    # Types that leave a parameter open, as those out of a method's signature.
    @test length(RKD.named_in(Base.unwrap_unionall(Type{<:Vector}))) == 1
    open = Base.unwrap_unionall(Tuple{WritingTypes.Two{W},Vector{WritingTypes.Two{W}}} where W)
    @test only(RKD.own_data_in(open)) == open.parameters[1]
end
@testset "calls: a helper that writes only into its own array, $name, $(M.T)" for M in (In64, In32), name in keys(M.OWN_WRITES)
    for q in ([0.3, 0.4], [1.5, -0.75])
        compare(getglobal(M, name), M.T.(q), M.T[2.0])
    end
end

@testset "calls: a function over the entries of a triangle, $(M.T)" for M in (In64, In32)
    compare(M.over_a_triangle, M.T[0.3, -0.4], M.T[2.0, 1.5])
end
@testset "calls: a factorization that a helper hands back, $(M.T)" for M in (In64, In32)
    compare(M.of_a_factorization, M.T[0.3, -0.4], M.T[2 0.5; 0.5 1])
end
@testset "calls: a field of an object that can be called, $(M.T)" for M in (In64, In32)
    compare(M.field_of_a_callable, M.T[0.3, -0.4], M.Counter(2, [0]))
end

@testset "calls: an input check of the core is read as the call it makes" begin
    check(f, types...) = ReactiveKernelsDerivatives.takes_bits(Tuple{typeof(ReactiveKernels._input_check),typeof(f),types...})
    @test check(Whole.keeps, Float64)
    @test !check(Whole.positive, Float64, Float64)
end

@testset "laws: $name" for (name, points) in pairs(Laws.LAWS)
    for y in points, q in ([1.5, 0.75], [0.6, 2.0])
        compare(getglobal(Laws, name), q, y)
    end
end
@testset "laws of many observations: $name" for (name, y) in ((:method_with_a_dot, [0.5, 2.5, -1.0]), (:log_of_one_scale, [0.5, 2.5, -1.0]),
        (:normal_of_a_line, [0.5, 2.5, -1.0]), (:normal_of_a_line_dotted, [0.5, 2.5, -1.0]),
        (:normal_with_a_known_scale, [0.5, 2.5, -1.0]),
        (:normal_for_all, [0.5, 2.5, -1.0]), (:normal_for_all_weighted, [0.5, 2.5, -1.0]),
        (:normal_for_all_in_steps, [0.5, 2.5, -1.0]), (:normal_for_all_in_helpers, [0.5, 2.5, -1.0]), (:normal_for_all_in_a_helper, [0.5, 2.5, -1.0]),
        (:normal_for_all_named, [0.5, 2.5, -1.0]), (:normal_for_all_twice, [0.5, 2.5, -1.0]), (:sum_written_out, [0.5, 2.5, -1.0]), (:sum_named_again, [0.5, 2.5, -1.0]), (:sum_in_another, [0.5, 2.5, -1.0]), (:sum_beside_it, [0.5, 2.5, -1.0]),
        (:sum_step_of_it, [0.5, 2.5, -1.0]), (:sum_chained, [0.5, 2.5, -1.0]), (:sum_of_a_total, [0.5, 2.5, -1.0]),
        (:sum_in_an_arm, [0.5, 2.5, -1.0]), (:named_sum_in_an_arm, [0.5, 2.5, -1.0]), (:sum_in_an_arm_of_a_helper, [0.5, 2.5, -1.0]),
        (:sum_in_an_arm_by_the_data, [0.5, 2.5, -1.0]), (:sum_step_in_the_graph, [0.5, 2.5, -1.0]),
        (:normal_for_a_matrix, [0.5, 2.5, -1.0]),
        (:weighted_in_a_helper, [0.5, 2.5, -1.0]), (:rows_weighted_in_a_helper, [0.5, 2.5, -1.0]), (:squares_in_a_helper, [0.5, 2.5, -1.0]),
        (:sum_chained_in_a_helper, [0.5, 2.5, -1.0]), (:sum_of_a_block, [0.5, 2.5, -1.0]),
        (:binomial_of_a_line, [0, 3, 7]), (:normal_in_a_loop, [0.5, 2.5, -1.0]), (:counts_in_a_loop, [0.5, 2.5, -1.0]),
        # One side of the law's branch can throw: a loop runs only the one that is taken.
        (:normal_dotted, [0.5, 2.5, -1.0]), (:normal_dotted_scales, [0.5, 2.5, -1.0]), (:normal_in_cells, [0.5, 2.5, -1.0]))
    kernel = getglobal(Laws, name)
    # An array that is made anew in each call can stay unnoticed for a few rows.
    for observed in (y, y[1:1], y[1:0], y isa Vector{Int} ? mod.(1:1_000, 8) : [y[1] + sin(i) for i in 1:1_000]), q in ([1.5, 0.75], [0.6, 2.0])
        X = [sin(i + 2j) for i in eachindex(observed), j in 1:2]
        compare(kernel, q, X, observed)
        reused = prepare_nonallocating(gradient_kernel(kernel; active = :q), q, X, observed)
        @test last(reused(q, X, observed)) ≈ last(prepare(gradient_kernel(kernel; active = :q))(q, X, observed)) rtol = 64eps()
        @test allocated(reused, q, X, observed) == 0
    end
end
@testset "laws of many observations: a call of constants is worked out once, when the gradient is written" begin
    worked_out(f, args...) = ReactiveKernelsDerivatives.worked_out(f, Any[args...])
    asks_for_zero(kernel) = occursin(r"== 0\b", string(code_expr(gradient_kernel(kernel; active = :q))))
    @test worked_out(==, 0.8, 0) === false && worked_out(log, 0.8) === log(0.8) && worked_out(*, 2, GlobalRef(Base, :π)) === 2π
    @test !asks_for_zero(Laws.normal_of_a_line) && !asks_for_zero(Laws.normal_of_a_line_dotted)
    # Not with a parameter or data among the operands: a name stands for them.
    @test worked_out(==, :s, 0) === nothing && worked_out(+) === nothing
    @test asks_for_zero(Laws.normal_in_cells) && asks_for_zero(Laws.of_normal)
    # Not where Julia does not prove that it gives the same each time and does nothing else.
    counted, times = Ref(0), Ref(2.0)
    counts(x) = (counted[] += 1; x)
    @test worked_out(counts, 0.5) === nothing && counted[] == 0
    @test worked_out(x -> x * times[], 0.5) === nothing && worked_out(x -> x + rand(), 0.5) === nothing
    # A function with a rule for numbers depends on its operands alone, though Julia proves it for none of these.
    lgamma = Laws.SpecialFunctions.loggamma
    @test worked_out(lgamma, 8.0) === lgamma(8.0) && worked_out(lgamma, 8.0f0) === lgamma(8.0f0) && worked_out(lgamma, -0.5) === nothing
    @test worked_out(Laws.loggamma, 8.0) === Laws.loggamma(8.0) && worked_out(Laws.own_rule, 0.8) === nothing
    @test worked_out(Laws.logbeta, 2.0, 3.5) === Laws.logbeta(2.0, 3.5) && worked_out(Laws.loggamma, -0.5) === nothing
    @test worked_out(x -> lgamma(x), 8.0) === nothing
    @test !occursin(r"loggamma\(8", string(code_expr(gradient_kernel(Laws.binomial_of_a_line; active = :q))))
    @test prepare(gradient_kernel(Laws.throws_if_taken; active = :q))([2.0, 3.0], 0.5) == (3.0, [1.5, 1.0])
    @test_throws DomainError prepare(gradient_kernel(Laws.throws_if_taken; active = :q))([200.0, 3.0], 0.5)
    # Not a method of the author's, nor one of Julia's that calls it: it can be defined again.
    @test worked_out(Laws.halved, 0.8) === nothing && worked_out(==, Laws.OWN_ZERO, 0) === nothing
    @test worked_out(*, 2, Laws.own_ratio) === worked_out(*, 2, GlobalRef(Laws, :own_ratio)) === nothing && worked_out(Laws.OwnNumber, 0.8) === nothing
    @test worked_out(*, 2, π) === worked_out(*, 2, GlobalRef(Base, :π)) === 2π
    # Nor a function of Julia's that holds one.
    @test all(f -> worked_out(f, 0.8) === nothing, (sin ∘ Laws.halved, Laws.SCALED_BY_TWO, Base.Fix2(Laws.scaled, 2.0), Laws.NOT_SMALL))
    @test occursin("halved(0.8)", string(code_expr(gradient_kernel(Laws.of_an_own_constant; active = :q))))
    # `identity` gives a value a name.
    @test worked_out(identity, 2.0) === nothing
    # One that throws does so only where the gradient comes to it, and `exp` is the core's.
    @test worked_out(log, -1.0) === nothing && worked_out(/, 1, 0) === nothing && worked_out(exp, 0.5) === nothing
    f = prepare(gradient_kernel(Laws.scale_below_zero; active = :q))
    @test f([2.0, 1.0], zeros(0, 2), Float64[]) == (0.0, [0.0, 0.0])
    @test_throws DomainError f([2.0, 1.0], zeros(1, 2), [1.0])
end
@testset "laws of many observations: what the author defines again after the gradient is written" begin
    again(f, args...) = Base.invokelatest(f, args...)
    for (name, other, as_before) in (
            (:of_an_own_constant, :(halved(x) = x / 4), :(halved(x) = x / 2)),
            (:of_an_own_function_inside, :(halved(x) = x / 4), :(halved(x) = x / 2)),
            (:of_an_own_function_held, :(scaled(s, x) = s * x / 8), :(scaled(s, x) = s * x / 4)),
            (:of_an_own_question, :(is_small(x) = x < 0.5), :(is_small(x) = x < 1)),
            (:of_an_own_number, :(Base.:(==)(a::OwnNumber, b::OwnNumber) = false), :(Base.:(==)(a::OwnNumber, b::OwnNumber) = a.x == b.x)),
            (:of_an_own_irrational, :(Base.Float64(::Irrational{:own_ratio}) = 0.1), :(Base.Float64(::Irrational{:own_ratio}) = 0.2)))
        kernel = getfield(Laws, name)
        f, slope = prepare(kernel), prepare(gradient_kernel(kernel; active = :q))
        @test f([3.0], 0.5) ≈ first(slope([3.0], 0.5)) ≈ 0.4 * 3 * 0.5 && last(slope([3.0], 0.5)) ≈ [0.2]
        Core.eval(Laws, other)
        try
            @test again(f, [3.0], 0.5) ≈ first(again(slope, [3.0], 0.5)) ≈ 0.2 * 3 * 0.5 && last(again(slope, [3.0], 0.5)) ≈ [0.1]
        finally
            Core.eval(Laws, as_before)
        end
    end
end
@testset "calls: a function that the gradient flows through is defined again" begin
    again(f, args...) = Base.invokelatest(f, args...)
    gradient() = prepare(gradient_kernel(Laws.of_an_own_slope; active = :q))
    f, slope = prepare(Laws.of_an_own_slope), gradient()
    enzyme = ad_value_and_gradient_kernel(Laws.of_an_own_slope, AutoEnzyme(); active = :q, want = :lp)
    @test f([3.0], 0.5) == 4.5 && slope([3.0], 0.5) == enzyme([3.0], 0.5) == (4.5, [3.0])
    Core.eval(Laws, :(bent(x) = x^3))
    try
        # The docstring says so: the old gradient keeps the old function, and a new one has the new.
        @test again(f, [3.0], 0.5) == 13.5 && again(slope, [3.0], 0.5) == (4.5, [3.0])
        @test again(again(gradient), [3.0], 0.5) == (13.5, [13.5])
        # Enzyme 0.13.233 keeps the old function in a gradient that was made before, with the old value.
        theirs = again(enzyme, [3.0], 0.5)
        if theirs == (4.5, [3.0])
            println("  Enzyme is wrong for a function that is defined again: it keeps the old one")
            @test_broken false
        else
            @test theirs == (13.5, [13.5])
        end
    finally
        Core.eval(Laws, :(bent(x) = x^2))
    end
end
@testset "laws of many observations: one loop for a law that all rows share" begin
    written(name) = string(code_expr(gradient_kernel(getglobal(Laws, name); active = :q)))
    @test all((:normal_for_all, :normal_for_all_in_steps, :normal_for_all_in_a_helper, :sum_of_a_total)) do name
        occursin("for ", written(name)) && !occursin(r"broadcasted\([^,]*ifelse", written(name))
    end
    # Over a matrix, where the gradient flows into an array and where more is done with the
    # values than to add them up, the steps stay array by array.
    @test !any(name -> occursin("for ", written(name)), (:normal_for_a_matrix, :normal_with_a_known_scale,
        :normal_for_all_weighted, :normal_for_all_named))
end
# The loop took the steps of the array away, and nothing made it any more for a statement
# that was called whole after all.
@testset "laws of many observations: `$name` reads the array whose sum it takes" for name in (:beside_a_global, :of_a_law,
        :whole_number, :in_a_scan, :after_a_softplus, :after_a_sum_of_exps, :shared_by_cells, :shared_beside_a_loop, :shared_and_called)
    for q in ([1.3, 0.8], [0.6, 2.0]), y in ([1.5, 2.5, -1.0], [4.0, 0.5, 0.25])
        compare(getglobal(Laws.SumsBeforeACall, name), q, y)
    end
    # The global of the module is one only as long as the array has this name.
    name === :beside_a_global &&
        @test occursin("chosen_2", string(code_expr(gradient_kernel(Laws.SumsBeforeACall.beside_a_global; active = :q))))
end
# Below all of it: a program that reads a name of ours without a value is never handed out.
@testset "a gradient that reads what no line assigns is refused" begin
    RKD = ReactiveKernelsDerivatives
    function lines(ls...; names = (:a, :b, :c, :k))
        b = RKD.Builder(Main)
        union!(b.used, names)
        there = Set{Symbol}((:a,))
        foreach(x -> RKD.only_assigned_line!(b, there, x), ls)
        there
    end
    lost = "which no line before it assigns"
    @test_throws lost lines(:(b = a + c))
    @test_throws lost lines(:(b = a + b))
    @test_throws lost lines(:(b = c.x), :(c = a))
    @test_throws lost lines(:(a[c] = 1.0))
    @test_throws lost lines(:(a[1] += b))
    @test_throws lost lines(:(b = f.(a, c)))
    @test_throws lost lines(:(b = (; x = c)))
    @test_throws lost lines(:(b = f(a; dims = c)))
    @test_throws lost lines(:(b = if a; c = 1; c else 2 end), :(b = c))
    # A name inside one line has no value in the next, whatever the block it stands in.
    @test_throws lost lines(:(b = begin c = a; c + 1 end), :(k = c))
    @test_throws lost lines(:(b = if a; c = 1; c else c = 2; c end), :(k = c))
    @test_throws lost lines(:(b = begin k = (if a; c = 1 else 2 end); c end))
    @test_throws lost lines(Expr(:for, :(k = 1:3), :(c = k)), :(b = c))
    @test_throws lost lines(Expr(:for, :(k = 1:c), :(b = k)))
    # What has a value, or is no name of ours.
    @test lines(:(b = a), :(c = b)) == Set((:a, :b, :c))
    @test lines(:((b, c) = if a; (1, 2) else (3, 4) end), :(k = b + c)) == Set((:a, :b, :c, :k))
    @test lines(:(b = begin k = (if a; c = 1 else c = 2 end); c + k end)) == Set((:a, :b))
    @test lines(:(b = begin c = 0.0; $(Expr(:for, :(k = 1:3), :(c = c + a[k]))); c end), :(k = b)) == Set((:a, :b, :k))
    @test lines(:(b = f(a.c, y; k = 2)), :(c = (; k = a)), :(k = $(QuoteNode(:k)))) == Set((:a, :b, :c, :k))
end
@testset "taking steps back leaves those that stood there, whatever was taken away in between" begin
    b = ReactiveKernelsDerivatives.Builder(Main)
    one, two, three = (ReactiveKernelsDerivatives.Written(n, 1.0, false) for n in (:one, :two, :three))
    append!(b.steps, (one, two))
    before = ReactiveKernelsDerivatives.mark(b)
    for left in (Any[one], Any[one, three], Any[three, three, three])
        copy!(b.steps, left)
        ReactiveKernelsDerivatives.take_back!(b, before)
        @test length(b.steps) == 2 && b.steps[1] === one && b.steps[2] === two
    end
end
@testset "laws of many observations: a value that runs over an array is not handed on again for it" begin
    # Two such steps around the density made its pass six times slower.
    @test !occursin(r"\bafter\b", string(code_expr(gradient_kernel(Laws.normal_with_a_known_scale; active = :q))))
    # `one_of_two` reads only `y`, and has a value for each entry of the matrix beside it.
    @test prepare(gradient_kernel(Laws.reads_one_of_two; active = :q))([2.0, 3.0], ones(3, 2), [1.0, 2.0, 4.0]) == (84.0, [42.0, 28.0])
    # Julia's dot alone would repeat the one entry.
    @test_throws DimensionMismatch prepare(gradient_kernel(Laws.normal_with_a_known_scale; active = :q))([2.0, 3.0], ones(3, 2), [1.0])
end
@testset "laws of many observations: a step that all rows share runs once" begin
    g = gradient_kernel(Laws.log_of_one_scale; active = :q)
    f, X = prepare(g), zeros(0, 2)
    @test f([2.0, -1.0], X, Float64[]) == (0.0, [0.0, 0.0])
    @test_throws DomainError f([2.0, -1.0], X, [1.0])
    # An entry beside none is no entry, whichever comes first.
    h = prepare(gradient_kernel(Laws.log_beside_a_matrix; active = :q))
    @test h([2.0, -1.0], zeros(2, 0), [1.0, 2.0]) == (0.0, [0.0, 0.0])
    @test_throws DomainError h([2.0, -1.0], ones(2, 1), [1.0, 2.0])
    @test_throws "`throw` reads none of them" gradient_kernel(Laws.scale_is_checked; active = :q)
    @test length(collect(eachmatch(r"\blog\b", string(code_expr(g))))) == 1 && !occursin(r"broadcasted\([\w.]*\blog\b", string(code_expr(g)))
end
end
