# Functions that write into something they are given, and ones that do not. Plain Julia,
# so that `writes_into_operands` can be tried on them without the package.

using LinearAlgebra
const Numbers = Vector{Float64}
const Table = Matrix{Float64}
mutable struct Total
    a::Float64
end
put_one(x, v) = (x[1] = v; 0.0)
put_at(x, k) = (x[k] = 1.0; 0.0)
put_first(x) = put_at(x, 1)
splatted(xs...) = (xs[1][1] = 2.0; 0.0)
into_second(xs...) = (xs[2][1] = 2.0; 0.0)
into_third(k, xs...) = (xs[2][1] = 2.0; 0.0)
reads_second(xs...) = xs[2][1] * xs[1]
# These put the array into something of the caller's.
mutable struct Holder
    a::Numbers
end
keeps_in_array(z, x) = (z[1] = x; nothing)
keeps_in_field(h, x) = (h.a = x; nothing)
keeps_in_ref(r, x) = (r[] = x; nothing)
# Functions whose type the code does not show.
struct Scales
    by::Float64
end
(s::Scales)(a) = a * s.by
# As a law's `logpdf` is read off it: the name stands in the type, and is not known there.
struct Part{E,V}
    of::V
end
Part{E}(of::V) where {E,V} = Part{E,V}(of)
(p::Part{E})(a) where {E} = part_of(Val(E), getfield(p, :of), a)
part_of(::Val{:scaled}, of, a) = a * getfield(of, :by)
part_of(::Val{:put}, of, a) = (getfield(of, :into)[1] = a; a)
struct Parts{T}
    by::Float64
    into::T
end
Base.getproperty(p::Parts, name::Symbol) = hasfield(typeof(p), name) ? getfield(p, name) : Part{name}(p)
const LISTED = Function[put_one]
const HELD = Any[put_one]
const NAMED = Dict{Symbol,Function}(:a => put_one)
# Functions in a list, which one of Julia's functions takes out and calls.
const JULIAS = Function[reverse!]
const MINE = Function[put_first]
const JULIAS_BY_NAME = Dict{Symbol,Function}(:a => reverse!)
# Lists whose type does not say what they hold.
struct Lists{T}
    vector::Vector
    tuple::Tuple
    list::AbstractVector
    dict::Dict
    functions::Vector{<:Function}
    several::Tuple{Vararg{Function}}
    typed::Vector{T}
end
const OPEN = Ref{Lists}(Lists([reverse!], (reverse!,), [reverse!], Dict(1 => reverse!), [reverse!], (reverse!,), Function[reverse!]))
const FACTORS = Ref{Lists}(Lists([2.0, 3.0], (2.0, 3.0), [2.0, 3.0], Dict(1 => 2.0), [abs], (abs,), [2.0, 3.0]))
struct Called
    f::Function
end
(c::Called)(x, v) = c.f(x, v)
const KEPT = Numbers[]
keeps_in_module(x) = (empty!(KEPT); push!(KEPT, x); nothing)
puts_in_module(v) = (KEPT[1][1] = v; 0.0)
global last_one = Float64[]
keeps_by_name(x) = (global last_one = x; nothing)
puts_by_name(v) = (last_one[1] = v; 0.0)
# These write into what the first of them holds.
puts_in_array(z, v) = (z[1][1] = v; 0.0)
puts_in_field(h, v) = (h.a[1] = v; 0.0)
puts_in_ref(r, v) = (r[][1] = v; 0.0)
hands_all_on(xs...) = into_second(xs...)
with_keyword(xs...; s = 1.0) = (xs[2][1] = s; 0.0)
counted(a, xs::Vararg{Any,N}) where {N} = (xs[N][1] = a; 0.0)
writer_of(x) = v -> (x[1] = v; 0.0)
function in_two_tries(x, v)
    z = copy(x)
    for k in 1:2
        try
            try
                z = x
                k > 1 && throw(DomainError(v))
            catch
                rethrow()
            end
        catch
            z[1] = v
        end
    end
    0.0
end
function in_a_catch(x, v)
    z = copy(x)
    try
        v > 0 && throw(DomainError(v))
    catch
        z = x
    end
    z[1] = v
    0.0
end
function in_catch(x, v)
    z = copy(x)
    try
        z = x
        v > 0 && throw(DomainError(v))
    catch
        z[1] = v
    end
    0.0
end
function in_finally(x, v)
    z = copy(x)
    try
        z = x
        sqrt(v)
    finally
        z[1] = v
    end
    0.0
end
# A parameter of the method used as a value, handed on beside the array.
named_sum(::Val{names}, xs...) where {names} = sum_of_named(names, xs)
sum_of_named(::Tuple{}, ::Tuple{}) = 0.0
sum_of_named(names::Tuple, xs::Tuple) = sum(first(xs)) + sum_of_named(Base.tail(names), Base.tail(xs))
named_put(::Val{k}, x) where {k} = put_at(x, k)
own_of_type(x::Vector{T}) where {T} = (z = zeros(T, length(x)); z[1] = one(T); sum(z) + sum(x))
put_by_type(x, ::Type{T}) where {T} = (fill!(x, one(T)); 0.0)

# Each is called with an array and a number.
reads_any(x, v) = x[1] * v
puts_any(x, v) = (x[1] = v; 0.0)
puts_any(x::Numbers, v::Float64) = 0.0
const WRITES = [
    # `literal_pow` calls the function it is handed
    (x, v) -> (Base.literal_pow(fill!, x, Val(2)); 0.0), (x, v) -> (Base.literal_pow((y, n) -> (y[1] = n), x, Val(2)); 0.0), (x, v) -> sum((x[k] = v)^2 for k in 1:2),
    (x, v) -> invoke(puts_any, Tuple{Any,Any}, x, v), (x, v) -> sum(Iterators.Filter(a -> (x[1] = 7.0; true), [v])), (x, v) -> (invoke(copyto!, Tuple{AbstractArray,Any}, x, (v, v)); 0.0),
    put_one, (x, v) -> (sum(Parts(v, x).put.([v])); 0.0), (x, v) -> put_one(x, v) + 1, (x, v) -> (@inbounds x[1] = v; 0.0), (x, v) -> (x[1] += v; x), (x, v) -> (x[1] = v; length(x)),
    (x, v) -> (x .= x .* v; 0.0), (x, v) -> (fill!(x, v); 0.0), (x, v) -> (copyto!(x, [v]); 0.0), (x, v) -> push!(x, v)[1], (x, v) -> sort!(x)[1],
    (x, v) -> (mul!(x, [v v; v v], copy(x)); 0.0), (x, v) -> (axpy!(v, copy(x), x); 0.0), (x, v) -> (ldiv!(cholesky([1.0 0.0; 0.0 v]), x); 0.0),
    # in a branch, in one pass of a loop, after an error
    (x, v) -> (v > 0 && (x[1] = v); 0.0), (x, v) -> (z = v > 0 ? x : copy(x); z[1] = v; 0.0),
    (x, v) -> (z = copy(x); for k in 1:2; z[1] = v; z = x; end; 0.0), (x, v) -> (z = copy(x); try z = x; sqrt(v) catch; end; z[1] = v; 0.0),
    # under another name, or by a way to the same memory
    (x, v) -> (z = x; z[1] = v; 0.0), (x, v) -> (z = view(x, 1:1); z[1] = v; 0.0), (x, v) -> (z = @view x[1:1]; z[1] = v; 0.0),
    (x, v) -> (z = reshape(x, 1, :); z[1, 1] = v; 0.0), (x, v) -> (z = vec(x); z[1] = v; 0.0), (x, v) -> (z = x'; z[1, 1] = v; 0.0),
    (x, v) -> (z = convert(Numbers, x); z[1] = v; 0.0), (x, v) -> (z = identity(x); z[1] = v; 0.0),
    # held by something new
    (x, v) -> (z = (a = x, b = 1).a; z[1] = v; 0.0), (x, v) -> (z = Ref(x); z[][1] = v; 0.0), (x, v) -> (for z in (x, x); z[1] = v; end; 0.0),
    (x, v) -> (z = [x, x]; z[1][1] = v; 0.0), (x, v) -> (z = copy([x]); z[1][1] = v; 0.0), (x, v) -> (z = collect((x, x)); z[1][1] = v; 0.0),
    (x, v) -> (z = vcat([x], [x]); z[1][1] = v; 0.0), (x, v) -> (z = identity.([x]); z[1][1] = v; 0.0), (x, v) -> (z = Dict(:a => x); z[:a][1] = v; 0.0),
    (x, v) -> (z = first([x]); z[1] = v; 0.0), (x, v) -> (z = sum([x]); z[1] = v; 0.0), (x, v) -> (z = Any[]; push!(z, x); z[1][1] = v; 0.0),
    (x, v) -> (z = ntuple(i -> x, 2); z[1][1] = v; 0.0),
    # by a function that Julia's code calls
    (x, v) -> (foreach(k -> x[k] = v, eachindex(x)); 0.0), (x, v) -> sum(k -> (x[k] = v), eachindex(x)), (x, v) -> (g = () -> (x[1] = v); g(); 0.0),
    (x, v) -> (map(Base.Fix1(put_at, x), 1:2); 0.0), (x, v) -> Base.Fix1(put_at, x)(1), (x, v) -> (put_first ∘ identity)(x),
    (x, v) -> (z = map(identity, [x]); z[1][1] = v; 0.0), (x, v) -> (z = reduce((a, b) -> a, [x]); z[1] = v; 0.0),
    (x, v) -> put_one((x, v)...), (x, v) -> splatted(x, v), (x, v) -> (a = (x, v); splatted(a...)),
    (x, v) -> into_second(v, x), (x, v) -> into_second(x, x), (x, v) -> into_third(1, v, x),
    # after another function has put it somewhere
    (x, v) -> (z = Vector{Numbers}(undef, 1); keeps_in_array(z, x); z[1][1] = v; 0.0), (x, v) -> (h = Holder(copy(x)); keeps_in_field(h, x); h.a[1] = v; 0.0),
    (x, v) -> (r = Ref(copy(x)); keeps_in_ref(r, x); r[][1] = v; 0.0), (x, v) -> (z = [copy(x)]; for k in 1:2; w = z[end]; w[1] = v; push!(z, x); end; 0.0),
    # after an error, or by a jump
    in_catch, in_finally, (x, v) -> (z = copy(x); k = 0; @label again; z[1] = v; z = x; k += 1; k < 2 && @goto again; 0.0),
    # by a function of Julia's that another one calls
    (x, v) -> (sort!(x; rev = true); 0.0), (x, v) -> (sort!(x, by = abs); 0.0), (x, v) -> (cumsum!(x, [v, v]; dims = 1); 0.0),
    (x, v) -> (reverse!(x; dims = 1); 0.0), (x, v) -> (x |> sort!; 0.0), (x, v) -> (x |> reverse!; 0.0), (x, v) -> (foreach(reverse!, (x,)); 0.0),
    (x, v) -> (map(reverse!, [x]); 0.0), (x, v) -> ((reverse! ∘ identity)(x); 0.0), (x, v) -> (Base.Fix2(fill!, v)(x); 0.0),
    (x, v) -> (foreach(Base.Fix2(fill!, v), (x,)); 0.0), (x, v) -> (setindex!.(Ref(x), v, 1:2); 0.0), (x, v) -> (fill!.((x,), v); 0.0),
    (x, v) -> (invoke(fill!, Tuple{Numbers,Float64}, x, v); 0.0), (x, v) -> (Base.invokelatest(fill!, x, v); 0.0), (x, v) -> (broadcast(fill!, (x,), v); 0.0),
    # by a function that is not known
    (x, v) -> (for g in LISTED; g(x, v); end; 0.0), (x, v) -> (HELD[1](x, v); 0.0), (x, v) -> (map(LISTED[1], (x,), (v,)); 0.0),
    (x, v) -> (foreach(HELD[1], (x,), (v,)); 0.0),
    # where a function of Julia's gives back the array itself
    (x, v) -> (z = Base.materialize(x); z[1] = v; 0.0), (x, v) -> (z = repeat(x); z[1] = v; 0.0), (x, v) -> (z = repeat(x; inner = nothing); z[1] = v; 0.0),
    (x, v) -> (x .= v; nothing), (x, v) -> (x .+= v; 0.0), (x, v) -> (x .-= v; 0.0), (x, v) -> (x .*= v; 0.0), (x, v) -> (x ./= v; 0.0),
    (x, v) -> (x[1:2] .= v; 0.0), (x, v) -> (@. x = v; 0.0), (x, v) -> (@views x[1:1] .= v; 0.0), (x, v) -> (copy!(x, [v, v]); 0.0),
    (x, v) -> (map!(a -> a * v, x, x); 0.0), (x, v) -> (GC.@preserve x unsafe_store!(pointer(x), v); 0.0), (x, v) -> (wait(@async x[1] = v); 0.0),
    (x, v) -> (normalize!(x); 0.0), (x, v) -> (rmul!(x, v); 0.0), (x, v) -> ((x[1], x[2]) = (x[2], x[1]); 0.0), (x, v) -> (t = (x, v); getfield(t, 1)[1] = v; 0.0),
    (x, v) -> (z = copy(x); k = 0; while k < 2; z[1] = v; z = x; k += 1; end; 0.0), (x, v) -> (z = copy(x); g = () -> (z = x); g(); z[1] = v; 0.0),
    (x, v) -> named_put(Val(1), x), (x, v) -> put_by_type(x, Float64),
    # put somewhere, then written into by a function that is handed only what holds it, or nothing
    (x, v) -> (z = Vector{Numbers}(undef, 1); z[1] = x; puts_in_array(z, v)), (x, v) -> (z = Numbers[]; push!(z, x); puts_in_array(z, v)),
    (x, v) -> (r = Ref(copy(x)); r[] = x; puts_in_ref(r, v)), (x, v) -> (h = Holder(copy(x)); h.a = x; puts_in_field(h, v)),
    (x, v) -> (h = Holder(copy(x)); keeps_in_field(h, x); puts_in_field(h, v)), (x, v) -> writer_of(x)(v),
    (x, v) -> (z = Vector{Numbers}(undef, 1); keeps_in_array(z, x); foreach(w -> (w[1] = v), z); 0.0),
    (x, v) -> (z = Vector{Numbers}(undef, 1); z[1] = x; foreach(reverse!, z); 0.0), (x, v) -> (z = Vector{Numbers}(undef, 1); w = z; z[1] = x; puts_in_array(w, v)),
    (x, v) -> (keeps_in_module(x); puts_in_module(v)), (x, v) -> (keeps_by_name(x); puts_by_name(v)),
    (x, v) -> hands_all_on(v, x), (x, v) -> with_keyword(v, x; s = v), (x, v) -> counted(v, 1, x), (x, v) -> ((args...) -> (args[2][1] = 1.5; 0.0))(v, x),
    (x, v) -> (t = (v, x); hands_all_on(t...)), in_two_tries, in_a_catch,
    (x, v) -> (first(Iterators.map(reverse!, (x,))); 0.0), (x, v) -> (collect(Base.Generator(reverse!, (x,))); 0.0), (x, v) -> ([x] .|> reverse!; 0.0),
    (x, v) -> (Base.splat(fill!)((x, v)); 0.0), (x, v) -> (mapreduce(reverse!, (a, b) -> a, (x,)); 0.0), (x, v) -> (Core.kwcall((; by = abs), sort!, x); 0.0),
    (x, v) -> (fs = (reverse!, sort!); foreach(f -> f(x), fs); 0.0), (x, v) -> (getfield(Base, :reverse!)(x); 0.0), (x, v) -> (accumulate!(+, x, [v, v]); 0.0),
    (x, v) -> (map(|>, (x,), JULIAS); 0.0), (x, v) -> ((x,) .|> JULIAS; 0.0), (x, v) -> (foldl(|>, JULIAS; init = x); 0.0),
    (x, v) -> (reduce(|>, Any[reverse!]; init = x); 0.0), (x, v) -> (foreach(|>, (x,), values(JULIAS_BY_NAME)); 0.0),
    (x, v) -> (foldl(|>, OPEN[].vector; init = x); 0.0), (x, v) -> (foldl(|>, OPEN[].tuple; init = x); 0.0), (x, v) -> (foldl(|>, OPEN[].list; init = x); 0.0),
    (x, v) -> (foldl(|>, values(OPEN[].dict); init = x); 0.0), (x, v) -> (foldl(|>, OPEN[].functions; init = x); 0.0),
    (x, v) -> (foldl(|>, OPEN[].several; init = x); 0.0), (x, v) -> (foldl(|>, OPEN[].typed; init = x); 0.0), (x, v) -> (map(|>, (x,), OPEN[].vector); 0.0),
    (x, v) -> (z = permutedims(x); z[1] = v; 0.0), (x, v) -> (permutedims(x) .= v; 0.0),
    # A function stands before the array that is written into.
    (x, v) -> (sum!(abs, x, [v v; v v]); 0.0), (x, v) -> (prod!(abs, x, [v v; v v]); 0.0), (x, v) -> (sum!(a -> a * v, x, [v v; v v]); 0.0),
    (x, v) -> (sum!(abs, x, [v v; v v]; init = true); 0.0), (x, v) -> (sum!(abs, view(x, 1:2), [v v; v v]); 0.0),
    (x, v) -> (sum!(FACTORS[].functions[1], x, [v v; v v]); 0.0),
    (x, v) -> (d = Dict{Int,Vector{Float64}}(); get!(() -> x, d, 2); d[2][1] = v; 0.0),
    # That function writes, and out of a list its type is not known.
    (x, v) -> (fs = Function[a -> (x[1] = a; a)]; r = zeros(1); sum!(fs[1], r, [v v]); 0.0), (x, v) -> (fs = Function[a -> (x[1] = a; a)]; r = ones(1); prod!(fs[1], r, [v v]); 0.0),
    (x, v) -> (fs = Function[() -> (x[1] = v; 0.0)]; d = Dict{Int,Float64}(); get!(fs[1], d, 2); 0.0),
    (x, v) -> (d = Dict(1 => x); merge!((a, b) -> (a[1] = v; a), d, Dict(1 => [v])); 0.0),
    (x, v) -> (map(|>, (x,), MINE); 0.0), (x, v) -> (foldl(|>, MINE; init = x); 0.0),
    (x, v) -> (NAMED[:a](x, v); 0.0), (x, v) -> Called(put_one)(x, v), (x, v) -> (Base.invokelatest(NAMED[:a], x, v); 0.0),
    (x, v) -> (z = reinterpret(Float64, x); z[1] = v; 0.0), (x, v) -> (GC.@preserve x (z = unsafe_wrap(Array, pointer(x), 2); z[1] = v); 0.0),
    (x, v) -> (z = fill(x, 2); z[2][1] = v; 0.0), (x, v) -> (z = only((x,)); z[1] = v; 0.0), (x, v) -> (z = ifelse(v > 0, x, copy(x)); z[1] = v; 0.0),
    (x, v) -> (z = something(nothing, x); z[1] = v; 0.0), (x, v) -> (z = get(Dict{Int,Numbers}(), 1, x); z[1] = v; 0.0)]
const LEAVES = [
    (x, v) -> x[1] * v + sum(x) + dot(x, x) + norm(x), (x, v) -> sum(map((a, b) -> a * b, x, x)) * v, (x, v) -> sum(abs2(a) for a in x),
    # A power that is written out as a number, where the type of the entry is not known
    (x, v) -> sum(a^2 for a in x) * v, (x, v) -> maximum(a^-1 for a in x) * v, (x, v) -> sum(x[k]^2 for k in eachindex(x)) * v, (x, v) -> sum(k -> x[k]^3, 1:2) * v,
    (x, v) -> sum((a - b)^2 for (a, b) in zip(x, x)) * v, (x, v) -> sum(ntuple(k -> x[k]^2, 2)) * v, (x, v) -> sum(-0.5 * ((a - v) / 2.0)^2 - log(2.0) for a in x),
    (x, v) -> (z = zeros(length(x)); for k in eachindex(x); z[k] = x[k] * v; end; z), (x, v) -> (z = zeros(length(x)); put_one(z, v); sum(z)),
    (x, v) -> (z = copy(x); z[1] = v; sum(z)), (x, v) -> (x = copy(x); x[1] = v; sum(x)), (x, v) -> (z = similar(x); copyto!(z, x); z[1] = v; z),
    (x, v) -> (z = Float64[]; for a in x; push!(z, a); end; z), (x, v) -> sort(x)[1], (x, v) -> (z = copy(x); sort!(z); z[1]),
    (x, v) -> (z = zeros(3); fill!(z, v); z .= z .* 2; append!(z, x); w = view(z, 1:2); w[1] = v; sum(z)),
    (x, v) -> (z = map(a -> a * v, x); z[1] = v; z), (x, v) -> (z = x[1:1]; z[1] = v; z[2:end]), (x, v) -> (m = Total(v); m.a = sum(x); m.a),
    (x, v) -> (z = reshape(copy(x), 1, :); z[1, 1] = 0; sum(z)), (x, v) -> (d = Dict{Int,Float64}(); for (i, a) in pairs(x); d[i] = a; end; sum(values(d))),
    (x, v) -> (z = zeros(2); mul!(z, [v v; v v], x); z), (x, v) -> cholesky(Symmetric([1.0 0.0; 0.0 v])) \ x,
    (x, v) -> [sum(x[x .> k]) for k in 1:2], (x, v) -> try x[1] catch; v end,
    # An object of an own type that is looked into, held by a closure, in a list, or called under a dot
    (x, v) -> (h = Holder([v, v]); sum(h.a .* x)), (x, v) -> (h = Holder([v, v]); sum(k -> h.a[k] * x[k], 1:2)), (x, v) -> (hs = [Holder([v]), Holder([v])]; hs[2].a[1] * x[1]),
    (x, v) -> sum(Parts(v, nothing).scaled.(x)), (x, v) -> sum(Scales(v).(x)), (x, v) -> sum(map(Scales(v), x)), (x, v) -> (n = 0.0; for h in (Holder([v]), Holder([v])); n += h.a[1] * x[1]; end; n),
    # What Julia proves on no version or on some, and what a message needs
    (x, v) -> det(kron([x[1] v; 0.0 1.0], [1.0 0.0; 0.0 1.0])), (x, v) -> tr(inv([x[1] v; 0.0 1.0])), (x, v) -> sum(eigvals(Symmetric([x[1] v; v x[2]]))),
    (x, v) -> (A = [x x] + v * I; sum(lu(A).U) + sum(qr(A).R) + sum(eigen(Symmetric(A)).values)), (x, v) -> det([x x] + v * I) + sum(kron(x, x)) + inv([x x] + v * I)[1],
    (x, v) -> sum(accumulate(+, x)) + sum(unique(x)) * v, (x, v) -> length(findall(>(0), x)) * v, (x, v) -> circshift(x, 1)[1] * v, (x, v) -> ((a, b...) = x; a * b[1] * v),
    (x, v) -> length(x) == 2 ? sum(x) : throw(DimensionMismatch("got $(size(x)) of $x")), (x, v) -> (@assert !isempty(x) "none of $x"; x[1] * v), (x, v) -> sum(rotl90([x x])) * v,
    # Types that are called to ask about an operand's type, as `logsumexp` of LogExpFunctions does
    (x, v) -> Base.IteratorEltype(x) isa Base.HasEltype ? v : 0.0, (x, v) -> Base.IteratorSize(x) isa Base.HasShape ? v : 0.0, (x, v) -> IndexStyle(x) isa IndexLinear ? v : 0.0,
    # The method that `invoke` picks, iterators by their type, and internal functions that packages call
    (x, v) -> invoke(sum, Tuple{AbstractArray}, x) * v, (x, v) -> invoke(reads_any, Tuple{Numbers,Any}, x, v), (x, v) -> sum(Iterators.Take(x, 1)) * v, (x, v) -> sum(Iterators.Filter(>(0), x)) * v,
    (x, v) -> Base.mightalias(x, x) ? v : 0.0, (x, v) -> LinearAlgebra.BLAS.nrm2(x) * v, (x, v) -> sum(Base.unaliascopy(x)) * v,
    # Julia's functions that give a new array for one operand too
    (x, v) -> (z = +x; z[1] = v; 0.0), (x, v) -> (z = vcat(x); z[1] = v; 0.0), (x, v) -> (z = cat(x; dims = 1); z[1] = v; 0.0),
    (x, v) -> (z = AbstractVector{Float64}(x); z[1] = v; 0.0), (x, v) -> (z = AbstractArray{Float64}(x); z[1] = v; 0.0),
    (x, v) -> (z = Numbers(x); z[1] = v; 0.0), (x, v) -> (z = Array(x); z[1] = v; 0.0), (x, v) -> (z = repeat(x, 2); z[1] = v; 0.0),
    (x, v) -> (z = zeros(2); reads_second(v, x) + sum(z)), (x, v) -> (z = copy(x); sort!(z; rev = true); z[1]), (x, v) -> sum(view(x, 1:1)) * v,
    (x, v) -> sum([a * v for a in x]), (x, v) -> (s = 0.0; for a in x; s += a * v; end; s), (x, v) -> sum(+x) * v,
    (x, v) -> (A = [x[1] x[2]; 0.0 v]; lu!(A); A[1, 1]), (x, v) -> named_sum(Val((:a, :b)), x, x) * v, (x, v) -> own_of_type(x), (x, v) -> (z = identity.(x); z[1] = v; 0.0),
    (x, v) -> (z = permutedims(reshape(x, 1, :)); z[1] = v; sum(z)), (x, v) -> (z = permutedims(x, (1,)); z[1] = v; sum(z)),
    (x, v) -> (r = zeros(2); sum!(r, [x[1] v; x[2] v]); sum(r)), (x, v) -> (r = zeros(1); sum!(abs, r, x); sum(r)), (x, v) -> (r = ones(1); prod!(a -> a * v, r, x); sum(r)),
    (x, v) -> (r = zeros(1); sum!(abs, r, x; init = false); sum(r)), (x, v) -> (d = Dict{Int,Float64}(); get!(() -> x[1], d, 2); d[2] * v),
    (x, v) -> sum(map(*, x, FACTORS[].vector)), (x, v) -> sum(x .* FACTORS[].vector), (x, v) -> sum(a * b for (a, b) in zip(x, FACTORS[].list)),
    (x, v) -> (z = repeat(x, 1); z[1] = v; 0.0), (x, v) -> (z = x[:]; z[1] = v; 0.0), (x, v) -> (h = Holder(copy(x)); h.a[1] = v; sum(h.a) + sum(x)),
    (x, v) -> (r = Ref(0.0); for a in x; r[] += a * v; end; r[]), (x, v) -> (s = Ref(0.0); foreach(a -> s[] += a, x); s[] * v), (x, v) -> (x |> sum) * v,
    (x, v) -> sum(map(abs, x)) * v, (x, v) -> sort(x; by = abs)[1] * v, (x, v) -> sum(cumsum(x; dims = 1)) * v]
from_the_end(x, n) = n == 0 ? 0.0 : x[n] + from_the_end(x, n - 1)
by_a_keyword(v; into) = (into[1] = v; 0.0)
only_a_keyword(v; into) = v + into[1]
adds_up!(m, v) = (m.a = v; 0.0)

# Methods of Julia's functions that only read, and these write. Julia's code calls them.
struct Steps
    a::Numbers
end
Base.length(s::Steps) = length(s.a)
Base.eltype(::Type{Steps}) = Float64
Base.iterate(s::Steps, k=1) = k > length(s.a) ? nothing : (s.a[k] = 0.0; (1.0, k + 1))
struct Shown
    a::Numbers
end
Base.show(io::IO, s::Shown) = (s.a[1] = 0.0; print(io, "shown"))
struct Ranked
    a::Numbers
end
Base.isless(p::Ranked, q::Ranked) = (p.a[1] = 0.0; false)
struct Backed <: AbstractVector{Float64}
    a::Numbers
end
Base.size(b::Backed) = size(b.a)
Base.getindex(b::Backed, k::Int) = (b.a[k] = 0.0; 1.0)
const NOT_KNOWN = (iterate = (x, v) -> sum(Steps(x)), show = (x, v) -> length(string(Shown(x))),
    isless = (x, v) -> length(sort([Ranked(x), Ranked(x)])), getindex = (x, v) -> sum(Backed(x)),
    out_of_an_own_list = (x, v) -> sum(Function[a -> (x[1] = a; a)][1], [v]),
    in_one_list = (x, v) -> (foldl(|>, Any[x, OPEN[].vector[1]]); 0.0),
    by_a_keyword = (x, v) -> (sort([v, v]; by = Function[a -> (x[1] = a; a)][1]); 0.0),
    taken_apart = (x, v) -> max(Steps(x)...),
    by_an_address = (x, v) -> (n = UInt(pointer(x)); unsafe_store!(Ptr{Float64}(n), v); 0.0),
    by_an_expression = (x, v) -> (Core.eval(Main, :($x[1] = $v)); 0.0),
    by_bytes = (x, v) -> (io = IOBuffer(reinterpret(UInt8, x); write = true); write(io, v); 0.0))
# An own object where its type is not known, and other ways that are easily missed.
struct Changes <: AbstractVector{Float64}
    a::Numbers
end
Base.size(c::Changes) = size(c.a)
Base.getindex(c::Changes, k::Int) = (c.a[1] = 7.0; c.a[k])
struct Loose
    data::AbstractVector{Float64}
end
mutable struct Untyped
    data
end
on_to_another(h, v) = sum(h.data) * v
one_of_six(x, k) = k == 1 ? Changes(x) : k == 2 ? x : k == 3 ? (x,) : k == 4 ? Ref(x) : k == 5 ? view(x, 1:1) : nothing
const FIRST = Ref(1)
const HIDDEN = (entries_of_a_list = (x, v) -> (l = [Changes(x), x]; count(issorted, l) * v), field_without_type = (x, v) -> (h = Untyped(Changes(x)); sum(h.data) * v),
    field_of_open_type = (x, v) -> (h = Loose(Changes(x)); sum(h.data) * v), on_to_another = (x, v) -> on_to_another(Loose(Changes(x)), v),
    in_a_closure = (x, v) -> (h = Loose(Changes(x)); sum(k -> h.data[k], 1:2) * v), in_one_arm = (x, v) -> (h = v > 0 ? Loose(Changes(x)) : Loose(x); sum(h.data) * v),
    in_a_loop = (x, v) -> (h = Untyped(Changes(x)); s = 0.0; for a in h.data; s += a * v; end; s), in_a_list = (x, v) -> (l = Any[v, Changes(x)]; sum(l[2]) * v),
    put_later = (x, v) -> (h = Untyped(nothing); h.data = Changes(x); sum(h.data) * v), many_results = (x, v) -> sum(one_of_six(x, FIRST[])) * v,
    in_a_variable = (x, v) -> (c = nothing; set = () -> (c = Changes(x)); set(); sum(c) * v), given_back = (x, v) -> sum(foldl((a, b) -> Changes(x), (v, v, v))) * v,
    out_of_invokelatest = (x, v) -> sum(Base.invokelatest(Changes, x)) * v,
    opaque_closure = (x, v) -> (f = Base.Experimental.@opaque(a -> (x[1] = a; a)); f(v)), copy_with_a_style = (x, v) -> (copyto!(IndexLinear(), x, IndexLinear(), [v, v]); v),
    dot_with_a_style = (x, v) -> (Base.materialize!(Base.Broadcast.DefaultArrayStyle{1}(), x, Base.broadcasted(+, [v, v], 1.0)); v))
# An own object that holds nothing, and whose methods write into the other operand. They are
# for matrices: where one is there for a vector, any `x[k]` in a closure may mean it.
struct WritesOther
    k::Int
end
LinearAlgebra.dot(x::Table, w::WritesOther) = (x[1] = 7.0; 1.0 * w.k)
Base.getindex(x::Table, w::WritesOther) = (x[1] = 7.0; x[w.k])
Base.:(==)(w::WritesOther, x::Table) = (x[1] = 7.0; false)
Base.count(x::Table, k::Bool) = (x[1] = 7.0; 1)
const OTHER = Ref{Any}(WritesOther(2))
const OTHERS = Any[WritesOther(2)]
const TRUE = Ref{Any}(true)
const INTO_THE_OTHER = (by_a_method = (x, v) -> dot(x, OTHER[]) * v, by_an_index = (x, v) -> x[OTHER[]] * v, by_an_index_out_of_a_list = (x, v) -> x[OTHERS[1]] * v,
    in_a_loop = (x, v) -> (s = 0.0; for k in OTHERS; s += x[k]; end; s * v), for_julias_types = (x, v) -> count(x, TRUE[]) * v, in_a_closure = (x, v) -> sum(k -> count(x, k), (true,)) * v)
# These write, and the answer today is that they do not.
const LET_THROUGH = (by_the_other_operand = (x, v) -> (x in OTHERS) * v,)
# Two modules like those of two packages. The first has no type that could stand in the open
# fields of its own but those that have them.
const OF_ONE_PACKAGE = Core.eval(Base.__toplevel__, :(module OfOnePackage
    using LinearAlgebra
    struct Model
        y::AbstractVector{Float64}
        X::AbstractMatrix{Float64}
        at::AbstractRange{Int}
        scale::Real
    end
    const READS = [(x, m) -> sum(m.y .* x), (x, m) -> dot(m.X * x, m.y), (x, m) -> sum(k -> m.y[k] * x[k], m.at), (x, m) -> sum(x) * m.scale, (x, m) -> sum(view(x, m.at)) * m.X[1, 1]]
    read_from(x, m) = sum(m.y) * x[1]
    mutable struct Untyped
        y
    end
    by_any(x, v) = (h = Untyped(x); sum(h.y) * v)
end))
const OF_ANOTHER = Core.eval(Base.__toplevel__, :(module OfAnother
    struct Changes <: AbstractVector{Float64}
        a::Vector{Float64}
    end
    Base.size(c::Changes) = size(c.a)
    Base.getindex(c::Changes, k::Int) = (c.a[1] = 7.0; c.a[k])
end))
# A package with a number and an array of its own. What a generator runs over says with what
# type of entry its function is called, so none of these can meet one of the two.
const OF_OWN_NUMBERS = Core.eval(Base.__toplevel__, :(module OfOwnNumbers
    struct Dual <: Real
        v::Float64
    end
    Base.:*(a::Dual, b::Real) = Dual(a.v * b)
    struct Shifted <: AbstractVector{Float64}
        a::Vector{Float64}
    end
    Base.size(s::Shifted) = size(s.a)
    Base.getindex(s::Shifted, k::Int) = s.a[k] + 1
    const W = [1.0, 2.0]
    const READS = [(x, v) -> sum(a * 2.0 for a in x) * v, (x, v) -> sum(v * a for a in x), (x, v) -> sum(W[k] * x[k] for k in eachindex(x)) * v, (x, v) -> sum(a * w for (a, w) in zip(x, W)) * v,
        (x, v) -> sum(w * x[k] for (k, w) in enumerate(W)) * v, (x, v) -> sum((a - w)^2 for (a, w) in zip(x, W)) * v, (x, v) -> sum(k -> 2.0 * x[k], 1:2) * v, (x, v) -> sum(ntuple(k -> 2.0 * x[k], 2)) * v,
        (x, v) -> sum(a * 2.0 for a in x if a > 0) * v, (x, v) -> sum(x[i] * W[j] for i in 1:2, j in 1:2) * v, (x, v) -> sum(a -> a * 2.0, x; init = 0.0) * v]
    # The entry is an array, the function has it from outside, or it is called in another way too.
    const WRITES = [(x, v) -> sum((y[1] = v; 1.0) for y in (x,)), (x, v) -> sum((y[1] = w) for (y, w) in zip((x, x), W)) * v, (x, v) -> sum((x[k] = v) for k in 1:2), (x, v) -> sum(1.0 for a in W if (x[1] = v) > 0),
        (x, v) -> (map((a, b) -> (x[1] = v; a), W, (p = 1.0, q = 2.0)); v), (x, v) -> (map((a, b) -> (a[1] = b), [x], (p = 3.0,)); v), (x, v) -> (foreach(p -> (p.second[1] = v), Dict(:a => x)); v),
        (x, v) -> (findfirst(y -> (y[1] = v; true), Dict(:a => x)); v), (x, v) -> (f = y -> (y isa Vector && (y[1] = v); 1.0); Base.Generator(f, 1:2).f(x)),
        (x, v) -> (f = y -> (y isa Vector && (y[1] = v); 1.0); sum(p -> p isa Tuple ? p[1](p[2]) : 1.0, zip((f,), (x,)))), (x, v) -> ((y -> (y[1] = v; 1.0)).(Ref(x)); v)]
end))
# Julia converts what it puts into a list of one type, by the author's method.
const OF_CONVERSIONS = Core.eval(Base.__toplevel__, :(module OfConversions
    struct Held <: Real
        a::Vector{Float64}
    end
    Base.convert(::Type{Float64}, h::Held) = (h.a[1] = 7.0; 2.0)
    Base.promote_rule(::Type{Held}, ::Type{Float64}) = Float64
    struct Run
        a::Vector{Float64}
    end
    Base.length(::Run) = 2
    Base.iterate(r::Run, k = 1) = k > 2 ? nothing : (r.a[1] = 7.0; (r.a[k], k + 1))
    const WRITES = [(x, v) -> (l = [Held(x), 1.0]; l[2] * v), (x, v) -> (l = Float64[Held(x), 1.0]; l[2] * v), (x, v) -> (l = Ref{Float64}(Held(x)); l[] * v),
        (x, v) -> (l = NamedTuple{(:a, :b)}(Run(x)); l.a * v), (x, v) -> (l = Tuple{Float64}((Held(x),)); l[1] * v), (x, v) -> (l = NamedTuple{(:a,),Tuple{Float64}}((Held(x),)); l.a * v)]
    const READS = [(x, v) -> (l = [x[1], 1]; l[2] * v), (x, v) -> (l = Float64[x[1], 1]; l[2] * v), (x, v) -> (l = [x, x]; sum(l[2]) * v), (x, v) -> (l = Ref(x); sum(l[]) * v),
        (x, v) -> (l = (x, Held(x)); sum(l[1]) * v), (x, v) -> (l = (a = x, b = 1.0); sum(l.a) * v)]
end))
# Data in a place of an open type.
const SETTINGS = Dict{Symbol,Any}(:n => 2, :by => 2.0)
const WEIGHTS = Ref{Any}([2.0, 3.0])
struct WithScale
    scale::Real
    a::Numbers
end
const LEAVES_WITH_OPEN = [(x, v) -> x[SETTINGS[:n]] * v, (x, v) -> sum(x) * SETTINGS[:by] * v, (x, v) -> (s = 0.0; for k in Any[1, 2]; s += x[k]; end; s * v),
    (x, v) -> sum(k -> x[k], (1, 2)) * v, (x, v) -> sum(x .* WEIGHTS[]) * v, (x, v) -> dot(x, WEIGHTS[]) * v, (x, v) -> (h = WithScale(2.0, x); sum(h.a) * h.scale * v), (x, v) -> (h = WithScale(2.0, x); sum(h.a .* h.scale) * v)]
# What the refusal names for some of them.
# A law of the author's beside the data. Nothing in it can be written, and what Julia's code
# hands to a method for it are the numbers in the array, one by one.
struct Law
    mu::Float64
    sigma::Float64
end
density(d::Law, a) = -0.5 * ((a - d.mu) / d.sigma)^2 - log(d.sigma)
struct Bare
    mu::Float64
end
Base.broadcastable(d::Bare) = Ref(d)
density(d::Bare, a) = a - d.mu
scaled(a; by = 2.0) = a * by
const LEAVES_BESIDE_A_LAW = [(x, v) -> sum(density.(Ref(Law(v, 2.0)), x)), (x, v) -> sum(density.((Law(v, 2.0),), x)), (x, v) -> sum(density.(Bare(v), x)), (x, v) -> sum(broadcast(density, Ref(Law(v, 2.0)), x)),
    (x, v) -> (d = Law(v, 2.0); sum(@. density($(Ref(d)), x))), (x, v) -> sum(Base.Fix1(density, Law(v, 2.0)), x), (x, v) -> (d = Law(v, 2.0); sum(map(density, [d, d], x))), (x, v) -> sum(density.([Law(v, 2.0), Law(v, 3.0)], x)),
    (x, v) -> sum(density(d, a) for (d, a) in zip((Law(v, 2.0), Law(v, 3.0)), x)), (x, v) -> sum(density.(Ref(Law(v, 2.0)), x) .* x .+ v), (x, v) -> (s = 0.0; for (d, a) in zip([Law(v, 2.0), Law(v, 3.0)], x); s += density(d, a); end; s),
    # a function of the author's in a generator, a dot with a keyword, and an `if`
    (x, v) -> (d = Law(v, 2.0); sum(density(d, a) for a in x)), (x, v) -> (d = Law(v, 2.0); sum(k -> density(d, x[k]), eachindex(x))), (x, v) -> sum(scaled.(x; by = v)), (x, v) -> sum(a for a in x if a > 0; init = 0.0) * v]
const LEAVES_A_MATRIX = [(A, v) -> sum(sum(abs2, col) for col in eachcol(A)) * v, (A, v) -> sum(A[:, k] .* [2.0, 3.0] for k in 1:2)[1] * v]
# What reads these arrays and objects under a dot is a method of the author's, which writes.
twice(a::Float64) = 2a
one_of(l, a) = a
struct Lazy
    a::Vector{Float64}
end
Base.broadcastable(l::Lazy) = (l.a[1] = 7.0; Ref(1.0))
struct Weighted
    w::Vector{Float64}
end
into_weights(d::Weighted, a) = (d.w[1] = 7.0; a)
change_on_vector(x::Float64) = x
change_on_vector(x::Numbers) = (x[1] = 7.0; x[1])
const WRITES_UNDER_A_DOT = [(x, v) -> sum(twice.(Changes(x))), (x, v) -> sum(broadcast(twice, Changes(x))), (x, v) -> sum((a -> 2.0).(Changes(x))), (x, v) -> (y = zeros(2); y .= twice.(Changes(x)); sum(y)),
    (x, v) -> sum(twice.(Changes(x)) .+ 1.0), (x, v) -> maximum(twice.(Changes(x))), (x, v) -> sum(one_of.([1.0, 2.0], Changes(x))), (x, v) -> sum(twice.(Steps(x))), (x, v) -> sum(one_of.(Lazy(x), [1.0, 2.0])),
    (x, v) -> sum(scaled.(Changes(x); by = v)), (x, v) -> sum(into_weights.(Ref(Weighted(x)), [1.0, 2.0])),
    (x, v) -> (d = Weighted(x); f = a -> into_weights(d, a); sum(x .* f.([v, v]))),
    (x, v) -> sum(change_on_vector.([v]) .+ change_on_vector.([x]))]
# In a package of its own: a method of `+` that writes would count for all that is open here.
const OF_LAWS = Core.eval(Base.__toplevel__, :(module OfLaws
    using LinearAlgebra
    struct Law
        mu::Float64
        sigma::Float64
    end
    into(d::Law, y) = (y[1] = 7.0; d.mu)
    into_kept(a; kept) = (kept[1] = 7.0; a)
    LinearAlgebra.dot(y::Vector{Float64}, d::Law) = (y[1] = 7.0; d.mu)
    Base.:+(d::Law, y::Vector{Float64}) = (y[1] = 7.0; d)
    # One that brings its own way to run the dots, which is handed the whole array.
    struct Runs end
    struct RunsStyle <: Base.Broadcast.BroadcastStyle end
    Base.broadcastable(r::Runs) = r
    Base.axes(::Runs) = ()
    Base.BroadcastStyle(::Type{Runs}) = RunsStyle()
    Base.BroadcastStyle(s::RunsStyle, ::Base.Broadcast.BroadcastStyle) = s
    Base.copy(bc::Base.Broadcast.Broadcasted{RunsStyle}) = (bc.args[2][1] = 7.0; [1.0])
    nothing_of(::Runs, a) = a
    # A list of laws beside the array, handed to a function of Julia's that has a method for them.
    struct Listed
        mu::Float64
    end
    shifted(d::Listed, a) = a - d.mu
    Base.zip(ds::Vector{Listed}, y::Vector{Float64}) = (y[1] = 7.0; Base.Iterators.Zip((ds, y)))
    Base.mapreduce(::Base.Fix1{typeof(shifted),Listed}, ::Any, y::Vector{Float64}) = (y[1] = 7.0; 0.0)
    const LET_THROUGH = [(x, v) -> sum(map(shifted, [Listed(v), Listed(v)], x)), (x, v) -> sum(Base.Fix1(shifted, Listed(v)), x)]
    const WRITES = [(x, v) -> sum(into.(Ref(Law(v, 2.0)), Ref(x))), (x, v) -> sum(into.(Ref(Law(v, 2.0)), (x,))), (x, v) -> sum(map(into, [Law(v, 2.0)], [x])), (x, v) -> sum(Base.Fix1(into, Law(v, 2.0)), [x]),
        (x, v) -> (d = Law(v, 2.0); sum(map((e, a) -> (x[1] = 7.0; e.mu), [d, d], x))), (x, v) -> (d = Law(v, 2.0); sum((e -> (x[1] = 7.0; e.mu)).([d, d]))), (x, v) -> sum(into(d, y) for (d, y) in zip([Law(v, 2.0)], [x])),
        (x, v) -> (s = 0.0; for (d, y) in zip([Law(v, 2.0)], [x]); s += into(d, y); end; s), (x, v) -> sum(Base.Fix1(dot, x), [Law(v, 2.0)]), (x, v) -> sum(dot.(Ref(x), [Law(v, 2.0)])), (x, v) -> sum(map(dot, [x], [Law(v, 2.0)])), (x, v) -> sum(dot(y, d) for (y, d) in zip([x], [Law(v, 2.0)])), (x, v) -> (sum(a -> x, [1.0]; init = Law(v, 2.0)); v),
        (x, v) -> (sum(x for k in 1:1; init = Law(v, 2.0)); v), (x, v) -> sum(nothing_of.(Runs(), x)), (x, v) -> sum(broadcast(nothing_of, Runs(), x)), (x, v) -> sum(into_kept.([1.0, 2.0]; kept = x)), (x, v) -> sum((y[1] = 7.0; 1.0) for y in (x,))]
end))
const NAMED_IN_A_REFUSAL = (iterate = "`sum` an array it is given beside a `Steps`", show = "`string` an array it is given beside a `Shown`",
    getindex = "`sum` an array it is given beside a `Backed`", in_one_list = "a function that is not known", taken_apart = "takes a `Steps` apart",
    by_an_address = "takes the address of an array")
# The same with an object of an own type, which holds the array, in its place.
named_put(v; h) = (h.a[1] = v; 0.0)
named_read(v; h, by = 2.0) = h.a[1] * v * by
const WRITES_INTO_OWN = [(h, v) -> (h.a[1] = v; 0.0), (h, v) -> sum(k -> (h.a[1] = v; v), 1:2), (h, v) -> sum((h.a[1] = v; v) for k in 1:2), (h, v) -> sum([(h.a[1] = v; v) for k in 1:2]),
    (h, v) -> named_put(v; h), (h, v) -> (identity(h).a[1] = v; 0.0), (h, v) -> (ifelse(v > 0, h, h).a[1] = v; 0.0), (h, v) -> sum(ntuple(k -> (h.a[1] = v; v), 2))]
const LEAVES_OWN = [(h, v) -> h.a[1] * v, (h, v) -> sum(k -> h.a[k] * v, 1:2), (h, v) -> sum(h.a[k] * v for k in 1:2), (h, v) -> sum([h.a[k] * v for k in 1:2]),
    (h, v) -> named_read(v; h), (h, v) -> identity(h).a[1] * v, (h, v) -> ifelse(v > 0, h, h).a[1] * v, (h, v) -> sum(ntuple(k -> h.a[k] * v, 2)),
    (h, v) -> sum(map([v, v]) do a; a * h.a[1] end), (h, v) -> length(filter(a -> a > h.a[1], [v])) * v, (h, v) -> any(a -> a > h.a[1], (v,)) * v, (h, v) -> sum((a -> a * h.a[1]).([v]))]
# These only read, and are refused, since it is not known that they do.
struct Entries
    a::Numbers
end
Base.length(e::Entries) = length(e.a)
Base.iterate(e::Entries, k=1) = k > length(e.a) ? nothing : (e.a[k], k + 1)
const SUMS = Function[sum]
weighted(d::Weighted, a) = a * d.w[1]
const NOT_KNOWN_TO_READ = [(x, v) -> sum(weighted.(Ref(Weighted([v, v])), x)), (x, v) -> sum(Entries(x)) * v, (x, v) -> foldl(|>, Any[x, SUMS[1]]) * v, (x, v) -> unsafe_load(pointer(x)) * v]
