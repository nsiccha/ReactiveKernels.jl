module JAXLibrarySecondNamesTests

# Which functions of Julia give back an array that they are given, measured and not listed: each function with
# a translation of its own is called with small arrays. Where the result shares memory with an argument, the
# analysis of second names knows it, so that a later write into the argument reaches the result or stops the
# export, or the call has no translation. `LIBRARY` has functions that are translated from their lowered code.

using ReactiveKernels, ReactiveKernelsJAX, LinearAlgebra, Test
using ReactiveKernels: jax_source
include("jax_python.jl")
const RKJ = ReactiveKernelsJAX
const Y = [0.3, 0.7, 1.1, 0.2]

# The functions that the translation hooks have methods for.
function translated()
    found = IdDict{Any,Nothing}()
    add(T) = T isa Union ? (add(T.a); add(T.b)) : T isa UnionAll ? add(Base.unwrap_unionall(T)) : T isa TypeVar ? add(T.ub) :
        !(T isa DataType) ? nothing : Base.issingletontype(T) ? (found[T.instance] = nothing) :
        T.name === Type.body.name && T.parameters[1] isa Type ? (found[T.parameters[1]] = nothing) : nothing
    for hook in (RKJ._jax_call, RKJ._jax_call_keywords, RKJ._jax_call_positional, RKJ._jax_function_call), m in methods(hook)
        p = Base.unwrap_unionall(m.sig).parameters
        length(p) >= 3 && add(p[3])
    end
    filter!(f -> f isa Union{Function,Type}, collect(keys(found)))
end
const LIBRARY = Any[promote, oftype, Base.front, Base.tail, Base.notnothing, Base.cconvert, Base.rest, Base.to_index, reim, fetch,
                    conj!, iterate, clamp, circshift, typejoin, LinearAlgebra.symmetric, Ref, Tuple, Array, Vector, Pair, Some,
                    Diagonal, Symmetric, Adjoint, Transpose, UpperTriangular, PermutedDimsArray]

# What a call is given: a vector `a` or a matrix `m`, which is written later, by itself or in a tuple, a list or a record.
const GIVEN = (; a = :(a = copy(y)), x = :(x = 2 .* y), m = :(m = reshape(copy(y), 2, 2)), w = :(w = reshape(2 .* y, 2, 2)),
               t = :(t = (a, x)), l = :(l = [a, x]), r = :(r = (; p = a, q = x)))
const FORMS = Any[(:a,), (:a, :x), (:x, :a), (:m,), (:m, :w), (:m, :((2, 1))), (:t,), (:l,), (:r,), (:((x, a)),), (:(t...),), (:(l...),),
                  (:a, 2, 2), (:a, 1), (:a, :(1:2)), (:m, :(:), 1), (:t, 1), (:l, 1), (:l, :(1:2)), (:r, QuoteNode(:p)),
                  (identity, :a), (identity, :t), (identity, :l), (Vector{Float64}, :a), (:(p -> p), :l), (:((p, q) -> p), :l),
                  (:((p, q) -> p), :t), (:x, :t), (:x, :l)]
mentions(ex, n) = ex === n || ex isa Expr && any(a -> mentions(a, n), ex.args)
function given(form)
    names = Symbol[n for n in keys(GIVEN) if any(a -> mentions(a, n), form)]
    isdisjoint(names, (:t, :l, :r)) || union!(names, (:a, :x))
    Expr[GIVEN[n] for n in keys(GIVEN) if n in names]
end
written(form) = any(a -> mentions(a, :m), form) ? :m : :a

# What is written and the arguments of each form, one function for each: a call of `f` compiles `f` alone.
const MADE = Any[Core.eval(@__MODULE__, :(y -> begin $(given(form)...); ($(written(form)), tuple($(form...))) end)) for form in FORMS]
# What is read of a result: all of it, and each array in it that shares memory with what is written.
struct Whole end
read_of(b, ::Whole) = b
read_of(b, i::Int) = b[i]
read_of(b, s::Symbol) = getfield(b, s)
read_of(b, ::Tuple{}) = b[]
spelled(call, ::Whole) = call
spelled(call, i::Int) = Expr(:ref, call, i)
spelled(call, s::Symbol) = Expr(:., call, QuoteNode(s))
spelled(call, ::Tuple{}) = Expr(:ref, call)
parts(b::Tuple) = eachindex(b)
parts(b::Vector) = eltype(b) <: Number ? () : filter(i -> isassigned(b, i), eachindex(b))
parts(b::NamedTuple) = keys(b)
parts(::Pair) = (:first, :second)
parts(::Ref) = ((),)
parts(_) = ()
# The reads of the call of `f` that share memory with what is written; none where it does not run in Julia
# or gives what cannot be read, as `Adjoint((a, x))` is.
function shared_reads(f, k)
    a, args = Base.invokelatest(MADE[k], Y)
    applicable(f, args...) || return Any[]
    try
        b = Base.invokelatest(f, args...)
        Any[part for part in (Whole(), parts(b)...) if ReactiveKernels._any_storage_shared(a, read_of(b, part))]
    catch
        Any[]
    end
end

# One call, `f(form...)`, and what is read of it. `source` is how the caller spells that: as it is, or as the
# call of a `plain` function, one without `@traceable`, that returns it.
struct Case; f; form::Tuple; read; plain::Bool; source; end
const COUNT = Ref(0)
function case(f, form, read; plain = false)
    k = (COUNT[] += 1)
    # Functions by a name of this module: a source has no function as a value.
    named(u, j) = u isa Union{Function,Type} || Meta.isexpr(u, :->) ?
        (n = Symbol(:given_, k, :_, j); Core.eval(@__MODULE__, :(const $n = $(u isa Expr ? u : QuoteNode(u)))); n) : u
    source = spelled(Expr(:call, named(f, 0), Any[named(u, j) for (j, u) in enumerate(form)]...), read)
    if plain
        names, helper = Symbol[n for n in keys(GIVEN) if any(a -> mentions(a, n), form)], Symbol(:plain_, k)
        Core.eval(@__MODULE__, :($helper($(names...)) = $source))
        source = Expr(:call, helper, names...)
    end
    Case(f, form, read, plain, source)
end
text(c::Case) = replace(string(spelled(Expr(:call, Symbol(string(c.f)), c.form...), c.read), c.plain ? " in a plain function" : ""),
                        r"#=.*?=#" => "", r"\s+" => " ")
# The body `b = source; a .= 0.25; read`.
body(c::Case, read) = Expr(:block, given(c.form)..., :(b = $(c.source)), :($(written(c.form)) .= 0.25), read)
# Whether the analysis gives `b` the new entries or refuses.
function known(c::Case)
    completed = try
        RKJ._jax_complete_writes(body(c, :b), (:y,), RKJ._jax_source_callee(@__MODULE__, (;)); live = (:y,), returned = RKJ._AnyTable())
    catch e
        e isa JAXEmissionError || rethrow()
        return true
    end
    found = Ref(false)
    RKJ._jax_each_added(s -> (s.name === :b && (found[] = true)), completed)
    found[]
end

# The sum of the numbers in the arrays of a result, read by its value in Julia; `nothing` where it has none.
reader(b, v) = v isa AbstractArray{<:Real} ? :(sum($b)) :
    v isa Union{Tuple,AbstractVector} ? joined(Any[reader(:($b[$i]), u) for (i, u) in enumerate(v)]) :
    v isa NamedTuple ? joined(Any[reader(:($b.$k), u) for (k, u) in pairs(v)]) :
    v isa Pair ? joined(Any[reader(:($b.first), v.first), reader(:($b.second), v.second)]) :
    v isa Ref ? reader(:($b[]), v[]) : nothing
joined(parts) = (parts = filter(!isnothing, parts); isempty(parts) ? nothing : foldl((p, q) -> :($p + $q), parts))
# The module of each case, with the numbers of `b` after the write, and what Julia has for them; `nothing`
# where there is no such module. One kernel has them all: a kernel for each would take minutes to compile.
function exported(cases)
    native(c, read) = Base.invokelatest(Core.eval(@__MODULE__, :(y -> $(body(c, read)))), Y)
    reads = Any[try reader(:b, native(c, :b)) catch; nothing end for c in cases]
    answers = Any[read === nothing ? nothing : native(c, read) for (c, read) in zip(cases, reads)]
    k = (COUNT[] += 1)
    kernel = Symbol(:kernel_, k)
    helper(i) = Symbol(:helper_, k, :_, i)
    total(i) = Symbol(:total_, i)
    there = findall(!isnothing, reads)
    Core.eval(@__MODULE__, Expr(:block, Any[:(@traceable $(helper(i))(y) = $(body(cases[i], reads[i]))) for i in there]...))
    Core.eval(@__MODULE__, :(@kernel $kernel(y::Vector{Float64}) = begin $(Any[:($(total(i)) = $(helper(i))(y)) for i in there]...) end))
    Any[i in there ? try
            (Base.invokelatest(() -> jax_source(getfield(@__MODULE__, kernel); have = (:y,), want = total(i), name = :kernel)), answers[i])
        catch e
            e isa InterruptException && rethrow()
            nothing
        end : nothing for i in eachindex(cases)]
end

# Every such call, and one of each function and kind of read in a plain function.
function measured()
    found = redirect_stdio(; stdout = devnull, stderr = devnull) do
        Any[(f, form, read) for f in unique([translated(); LIBRARY]) for (k, form) in enumerate(FORMS) for read in shared_reads(f, k)]
    end
    Case[Case[case(r...) for r in found]; Case[case(r...; plain = true) for r in unique(((f, _, read),) -> (f, typeof(read)), found)]]
end

@testset "an array that a function of Julia hands back" begin
    cases = measured()
    # The measurement finds them: each of `LIBRARY` gives back an array, and so do many others.
    @test length(cases) > 800
    @test isempty(setdiff(LIBRARY, [c.f for c in cases], (clamp, circshift, typejoin)))
    # Those that the analysis does not know have no translation, or none of that call.
    unknown = filter(!known, cases)
    left = [(text(c), made...) for (c, made) in zip(unknown, exported(unknown)) if made !== nothing]
    if rk_jax_available()
        there = rk_jax_evaluate_cases([(; src, args = (Y,), grad = false, prepare = false) for (_, src, _) in left])
        @test String[name for ((name, _, answer), r) in zip(left, there) if hasproperty(r, :value) && !(r.value ≈ answer)] == String[]
    end
end

@testset "a new array of a function of Julia is no second name" begin
    fresh = Any[(copy, (:a,)), (-, (:a,)), (+, (:a, :x)), (cumsum, (:a,)), (sort, (:a,)), (collect, (:a,)), (vcat, (:a, :x)), (map, (abs, :a)),
                (hcat, (:a, :x)), (permutedims, (:m,)), (Base.tail, (:t,)), (Diagonal, (:m,))]
    cases = Case[case(f, form, Whole()) for (f, form) in fresh]
    @test String[text(c) for (c, made) in zip(cases, exported(cases)) if made === nothing] == String[]
end
end
