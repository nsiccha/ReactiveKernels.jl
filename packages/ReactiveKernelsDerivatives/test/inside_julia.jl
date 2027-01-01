# What Julia runs inside `sum`, `maximum`, the dots and a loop over a `zip` is not in the text: `sum(q)` comes to `mapreduce`, `_mapreduce` and
# `add_sum`, and which functions these are differs from version to version. The author can have a method for each. The gradient takes such a call
# apart by Julia's own code, so it is right beside that method or refused, and never wrong without an error.
module InsideJulia
using ReactiveKernels, ReactiveKernelsDerivatives, LinearAlgebra, Test

const BEFORE = quote
    using ReactiveKernels, LinearAlgebra
    struct Mine <: Real; v::Float64; end
    const OWN = Mine[Mine(1.0), Mine(3.0)]
    half(x) = x / 2
    other(x) = x / 2
end
const Q = [2.0, 4.0]
"The call as a function and as a kernel, in a module of its own."
function with_call(call)
    m = Module(:Of)
    foreach(x -> Core.eval(m, x), BEFORE.args)
    Core.eval(m, :(q -> $call)), Core.eval(m, :(@kernel made(q::Vector{Float64}) = begin; lp::Float64 = $call; end))
end
value(plain, q = Q) = Base.invokelatest(plain, copy(q))
slope(plain) = [(value(plain, Q .+ h) - value(plain, Q .- h)) / 2e-5 for h in ([1e-5, 0.0], [0.0, 1e-5])]
"`:refused`, `:right` or what is wrong with the gradient of the `kernel` beside the methods that there are now."
function outcome(plain, kernel)
    wanted = try value(plain) catch; return :throws end
    given = try
        made = Base.invokelatest(gradient_kernel, kernel; active = :q, want = :lp)
        Base.invokelatest(Base.invokelatest(prepare, made; have = (:q,), want = (:lp, :q_bar)), copy(Q))
    catch e
        e isa GradientError || rethrow()
        return :refused
    end
    good = isapprox(given[1], wanted) && isapprox(given[2], slope(plain); atol = 1e-5, rtol = 1e-5)
    good ? :right : (given, wanted, slope(plain))
end
"What `look` gives beside the method that `define()` makes, which is gone afterwards."
function beside(look, define)
    before = Base.get_world_counter()
    f = define()
    try look() finally foreach(m -> m.primary_world > before && Base.delete_method(m), methods(f)) end
end
defined_in(plain, method) = () -> (Core.eval(parentmodule(plain), method); Core.eval(parentmodule(plain), method.args[1].head === :where ? method.args[1].args[1].args[1] : method.args[1].args[1]))

# The method, and a call that comes to it in Julia. Each gave a wrong value or slope, but for `maximum`, which ended in a `BoundsError`,
# and the `mapfoldl` for a tuple, which was refused.
const RUN = [
    :(Base._mapreduce(::typeof(identity), ::typeof(Base.add_sum), ::IndexLinear, ::Vector{Float64}) = 50.0) => :(sum(q)),
    :(Base._mapreduce(::typeof(identity), ::typeof(Base.add_sum), ::IndexLinear, ::Vector{Float64}) = 50.0) => :(sum([q[1], q[2]])),
    :(Base._sum(::LinearAlgebra.Adjoint{Float64,Vector{Float64}}, ::Colon) = 50.0) => :(sum(q')),
    :(Base._mapreduce(::typeof(half), op, ::IndexLinear, ::Vector{Float64}) = 7.0) => :(sum(half, q)),
    # Without the last arguments, of which there can be none.
    :(Base._mapreduce(::typeof(half), op, ::IndexLinear, ::Vector{Float64}, others::Mine...) = 7.0) => :(sum(half, q)),
    :(Base.mapreduce(::typeof(identity), ::typeof(Base.add_sum), ::Matrix{Float64}) = 50.0) => :(sum(q * q')),
    :(Base._mapreduce(::typeof(identity), ::typeof(max), ::IndexLinear, ::Vector{Float64}) = 50.0) => :(maximum(q)),
    :(Base.reduce(::typeof(hcat), X::typeof(eachcol(zeros(2, 2)))) = 7 .* parent(X)) => :(sum(reduce(hcat, eachcol(q * q')))),
    :(Base._mapreduce_dim(::typeof(identity), op, ::Base._InitialValue, ::Matrix{Float64}, ::Int) = [50.0 50.0]) => :(sum(sum(q * q'; dims = 1))),
    :(Base._mapreduce_dim(::typeof(half), op, ::Base._InitialValue, ::Matrix{Float64}, ::Int) = [50.0 50.0]) => :(sum(sum(half, q * q'; dims = 1))),
    :(Base.mapfoldl_impl(::typeof(half), op, ::Base._InitialValue, ::Tuple{Float64,Float64}) = 50.0) => :(sum(half, (q[1], q[2]))),
    :(Base.mapfoldl(::typeof(identity), ::typeof(Base.add_sum), ::Tuple{Float64,Float64}) = 50.0) => :(sum((q[1], q[2]))),
    :(Base.Broadcast._broadcast_getindex_evalf(::typeof(half), x::Float64) = 7.0) => :(sum(half.(q))),
    :(Base.Iterators.Zip(::Tuple{Vector{Mine},Vector{Float64}}) = zip((Mine(5.0),), (6.0,))) => :(let t = 0.0; for (x, y) in zip(OWN, q); t += x.v * y; end; t; end),
]
@testset "refused for $(method.args[1]) in $call" for (method, call) in RUN
    plain, kernel = with_call(call)
    before = value(plain)
    @test outcome(plain, kernel) === :right
    beside(defined_in(plain, method)) do
        @test value(plain) != before
        @test outcome(plain, kernel) === :refused
    end
end
# A method may change Julia's map, or the dots the gradient would use for it.
@testset "inside vector iteration" begin
    for (method, call, changes) in [
            (:(Base.collect_similar(::Vector{Float64}, ::Base.Generator{Vector{Float64},typeof(abs2)}) = [7.0]), :(sum(map(abs2, q))), true),
            (:(Base.zip(::Vector{Float64}, ::Vector{Float64}) = zip((2.0,), (3.0,))), :(sum(map(*, q, q))), true),
            (:(Base.mapfoldl_impl(::typeof(identity), ::typeof(-), ::Base._InitialValue, ::Vector{Float64}) = 7.0), :(foldl(-, q)), true),
            (:(Base.mapfoldr_impl(::typeof(identity), ::typeof(-), ::Base._InitialValue, ::Vector{Float64}) = 7.0), :(foldr(-, q)), true),
            (:(Base._reverse_iter(::Vector{Float64}) = (7.0,)), :(foldr(-, q)), true),
            (:(Base.iterate(::Base.Iterators.Reverse{Vector{Float64}}) = (7.0, (1:0,))), :(foldr(-, q)), true),
            (:(Base.iterate(::Base.Iterators.Reverse{Vector{Float64}}, ::Tuple{Any,Any}) = nothing), :(foldr(-, q)), true),
            (:(Base.Iterators.Take(::Vector{Float64}, ::Int) = Base.Iterators.Take((7.0,), 1)), :(sum(Iterators.take(q, 1))), true),
            (:(Base.sum(::Vector{Float64}) = 7.0), :(sum(skipmissing(q))), false),
            (:(Base.broadcasted(::typeof(abs2), ::Vector{Float64}) = [7.0]), :(sum(map(abs2, q))), false)]
        plain, kernel = with_call(call)
        before = value(plain)
        @test outcome(plain, kernel) === :right
        beside(defined_in(plain, method)) do
            @test (value(plain) != before) == changes
            @test outcome(plain, kernel) in (:right, :refused)
        end
    end
end
# The same methods for another function, for which the call does not come to them.
@testset "taken beside $(method.args[1]) in $call" for (method, call) in [
        :(Base._mapreduce(::typeof(half), op, ::IndexLinear, ::Vector{Float64}) = 7.0) => :(sum(q) + sum(other, q) + sum(half, q * q') + sum(half.(q))),
        :(Base._mapreduce_dim(::typeof(half), op, ::Base._InitialValue, ::Matrix{Float64}, ::Int) = [50.0 50.0]) => :(sum(sum(q * q'; dims = 1)) + sum(sum(other, q * q'; dims = 2))),
        :(Base.mapfoldl(::typeof(half), ::typeof(Base.add_sum), ::Tuple{Float64,Float64}) = 50.0) => :(sum((q[1], q[2])) + sum(half, q)),
        :(Base.Broadcast._broadcast_getindex_evalf(::typeof(half), x::Float64) = 7.0) => :(sum(other.(q) .* q)),
        :(Base._mapreduce(::typeof(identity), ::typeof(Base.add_sum), ::IndexLinear, ::Vector{Mine}) = Mine(7.0)) => :(sum(q) + sum(half, q)),
        # What adds up has the array last.
        :(Base.count(::Matrix{Float64}, k::Bool) = 7) => :(sum(q * q' .* q[1]) + maximum(q * q') + sum(half, q * q')),
        :(Base.sum(::Vector{Float64}, k::Bool, others::Bool...) = 7.0) => :(sum(q) + sum(half.(q))),
        :(Base.reduce(::typeof(hcat), X::typeof(eachrow(zeros(2, 2)))) = 7 .* parent(X)) => :(sum(reduce(hcat, eachcol(q * q'))))]
    plain, kernel = with_call(call)
    before = value(plain)
    beside(defined_in(plain, method)) do
        @test value(plain) == before
        @test outcome(plain, kernel) === :right
    end
end
@testset "$(method.args[1]) may run for the sum of a matrix: $runs" for (method, runs) in (:(Base.count(::Matrix{Float64}, k::Bool) = 7) => false,
        :(Base.count(::Matrix{Float64}, others::Bool...) = 7) => true, :(Base.mapreduce(f, op, ::Matrix{Float64}, k::Bool) = 7) => true)
    plain, _ = with_call(:(sum(q)))
    beside(defined_in(plain, method)) do
        f = Core.eval(parentmodule(plain), method.args[1].args[1])
        own = only(filter(m -> m.module === parentmodule(plain), Base.invokelatest(methods, f)))
        @test ReactiveKernelsDerivatives.may_run(ReactiveKernelsDerivatives.OwnWay(f, own, false), typeof(identity), Any[Matrix{Float64}]) == runs
    end
end
# Not seen, and named as a limit in the docstring of `gradient_kernel`: what stands inside of Julia's other functions.
@testset "passed over: $(method.args[1]) in $call" for (method, call) in [
        :(LinearAlgebra.BLAS.dot(x::Vector{Float64}, y::Vector{Float64}) = 9.0) => :(dot(q, q)),
        :(Base.Math._hypot(x::Float64, y::Float64) = 9.0) => :(hypot(q[1], q[2]))]
    plain, kernel = with_call(call)
    before = value(plain)
    beside(defined_in(plain, method)) do
        @test value(plain) != before
        @test_broken outcome(plain, kernel) in (:refused, :right)
    end
end

# Every function that Julia itself went through, whatever this version calls it, with a method for exactly the types it was called with.
const THROUGH = [getglobal(Base, n) for n in names(Base; all = true) if isdefined(Base, n) && getglobal(Base, n) isa Function &&
    occursin(r"^_?(map)?(reduce|fold|sum|prod|max|min|add_sum|mul_prod)", string(n)) && !occursin(r"empty|dim_init|promote|type", string(n))]
# No other function and no other array than those of the call: what has run elsewhere stays as it is.
of_this_call(P, given) = !occursin(r"Type\{|Symbol|String|Dict|Any", string(P)) && all(ReactiveKernelsDerivatives.named_in(P)) do T
    T isa DataType && (T <: Function && !isabstracttype(T) || T <: AbstractArray) ? T in given : true
end
@testset "a method for each function inside of $call" for (call, f, X) in [
        (:(sum(q)), nothing, Vector{Float64}), (:(sum(half, q)), :half, Vector{Float64}), (:(sum([q[1], q[2]])), nothing, Vector{Float64}),
        (:(maximum(q)), nothing, Vector{Float64}), (:(minimum([q[1], q[2]])), nothing, Vector{Float64}), (:(sum((q[1], q[2]))), nothing, Tuple{Float64,Float64}),
        (:(sum(half, (q[1], q[2]))), :half, Tuple{Float64,Float64}), (:(sum(q * q')), nothing, Matrix{Float64}), (:(sum(sum(q * q'; dims = 1))), nothing, Matrix{Float64}),
        (:(sum(sum(half, q * q'; dims = 2))), :half, Matrix{Float64}), (:(sum(maximum(q * q'; dims = 1))), nothing, Matrix{Float64}), (:(sum(half.(q))), nothing, Vector{Float64}),
        (:(sum(q')), nothing, LinearAlgebra.Adjoint{Float64,Vector{Float64}})]
    plain, kernel = with_call(call)
    before, m = value(plain), parentmodule(plain)
    @test outcome(plain, kernel) === :right
    given = Any[X, typeof(identity), typeof(Base.add_sum), typeof(max), typeof(min)]
    f === nothing || push!(given, Core.Typeof(getglobal(m, f)))
    tried = Tuple{Any,Vector{Any}}[]
    for g in THROUGH, way in methods(g), instance in Base.specializations(way)
        types = Base.unwrap_unionall(instance.specTypes).parameters[2:end]
        any(P -> P === X || P === Float64, types) && all(P -> P isa Type && isconcretetype(P) && of_this_call(P, given), types) || continue
        way.sig == Tuple{typeof(g),types...} || push!(tried, (g, Any[types...]))
    end
    runs = 0
    for (g, types) in unique!(tried)
        beside(() -> (Core.eval(m, Expr(:(=), Expr(:call, GlobalRef(Base, nameof(g)), (Expr(:(::), P) for P in types)...), 50.0)); g)) do
            value_now = try value(plain) catch; nothing end
            value_now == before && return
            runs += 1
            found = outcome(plain, kernel)
            found in (:refused, :right, :throws) ? (@test true) : (@test (g, types, found) === :right)
        end
    end
    @test runs > 0
end
end
