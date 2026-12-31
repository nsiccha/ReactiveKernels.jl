module StableLogisticBroadcastTests

using Test, ReactiveKernels, MutatingFunctions
using LogExpFunctions: logistic, loglogistic
using Base.Broadcast: Broadcasted, DefaultArrayStyle

@kernel log_probability(x) = y = log.(logistic.(x))

struct Own{Mode} <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(x::Own) = size(x.data)
Base.getindex(x::Own, i::Int) = x.data[i]

Base.broadcasted(::typeof(logistic), x::Own{:absolute}) = Base.broadcasted(abs, x.data)
Base.broadcasted(::typeof(logistic), x::Own{:eager}) = abs.(x.data)
# Same function, different operand.
Base.broadcasted(::typeof(logistic), x::Own{:half}) =
    Base.broadcasted(logistic, Base.broadcasted(*, 0.5, x.data))
# Even the operand type can stay the same.
Base.broadcasted(::typeof(logistic), x::Own{:same}) =
    Broadcasted(DefaultArrayStyle{1}(), logistic, (Own{:same}(0.5 .* x.data),))
# Only the outer call has a method of its own.
Base.broadcasted(::typeof(log), bc::Broadcasted{DefaultArrayStyle{1},A,typeof(logistic),Tuple{Own{:outer}}}) where {A} =
    Base.broadcasted(abs, only(bc.args).data)

# A style of the array type alone, as a static array has: Julia's own logistic and log.
struct SizedStyle{N} <: Base.Broadcast.AbstractArrayStyle{N} end
SizedStyle{N}(::Val{M}) where {N,M} = SizedStyle{M}()
Base.BroadcastStyle(::Type{Own{:sized}}) = SizedStyle{1}()
Base.similar(b::Broadcasted{SizedStyle{1}}, ::Type{T}) where {T} = similar(Vector{T}, axes(b))

@testset "log of a dotted logistic uses the array's broadcast methods" begin
    k = prepare(log_probability)
    for T in (Own{:absolute}, Own{:eager}, Own{:half}, Own{:same}, Own{:outer})
        reused = prepare_nonallocating(log_probability, T(fill(-2.0, 8)))
        for data in (fill(-2.0, 8), [1.0, -4.0, 0.5], Float64[], [-0.5])
            x = T(copy(data))
            expected = log.(logistic.(x))
            @test k(x) ≈ expected
            @test reused(x) ≈ expected
            @test x.data == data
        end
    end

    # The same untyped kernel still gives finite answers in the tail.
    x = [-1000.0, -2.0, 0.5, 40.0]
    @test k(x) ≈ loglogistic.(x)
    @test prepare_nonallocating(log_probability, x)(x) ≈ loglogistic.(x)
    t = Tuple(x)
    @test k(t) == loglogistic.(t)
    @test prepare_nonallocating(log_probability, t)(t) == loglogistic.(t)
    s = Own{:sized}(x)
    @test k(s) ≈ loglogistic.(x)
    @test prepare_nonallocating(log_probability, s)(s) ≈ loglogistic.(x)
end

# Julia supplies the lazy logistic to a nested log, but passes a vector to
# the log after a separate assignment. Record both constructors in order.
const calls = Symbol[]
function Base.broadcasted(::typeof(logistic), x::Own{:counted})
    push!(calls, :logistic)
    Broadcasted(DefaultArrayStyle{1}(), logistic, (x,))
end
function Base.broadcasted(::typeof(log), bc::Broadcasted{DefaultArrayStyle{1},A,typeof(logistic),Tuple{Own{:counted}}}) where {A}
    push!(calls, :nested)
    Base.broadcasted(abs, only(bc.args).data)
end

# Same logistic on a different ordinary vector.
Base.broadcasted(::typeof(logistic), x::Own{:shifted}) = Base.broadcasted(logistic, x.data .+ 1)
function Base.broadcasted(::typeof(*), n::Int, x::Own{:multiply})
    push!(calls, :multiply)
    n .* x.data
end

# The descriptor's style can own the next constructor even though its
# operands are a number and a plain vector.
struct OwnStyle{Mode} <: Base.Broadcast.AbstractArrayStyle{1} end
Base.similar(b::Broadcasted{OwnStyle{M}}, ::Type{T}) where {M,T} =
    similar(Vector{T}, axes(b))
function Base.broadcasted(::typeof(*), n::Int, x::Union{Own{:style_abs},Own{:style_shift}})
    push!(calls, :multiply)
    style = x isa Own{:style_abs} ? OwnStyle{:abs}() : OwnStyle{:shift}()
    Broadcasted(style, *, (n, x.data))
end
function Base.broadcasted(::typeof(logistic), b::Broadcasted{OwnStyle{:abs}})
    push!(calls, :abs)
    Base.broadcasted(abs, b.args[2])
end
function Base.broadcasted(::typeof(logistic), b::Broadcasted{OwnStyle{:shift}})
    push!(calls, :shift)
    Base.broadcasted(logistic, b.args[2] .+ 1)
end

@kernel stored(x) = begin
    p = logistic.(x)
    y = log.(p)
    return y
end
@kernel retained(x) = begin
    p = logistic.(x)
    y = log.(p)
    return (p, y)
end
@kernel twice(x) = begin
    p = logistic.(x)
    y = log.(p) .+ log.(p)
    return y
end
@kernel scaled(x) = begin
    p = logistic.(2 .* x)
    y = log.(p)
    return y
end
@kernel translated(x, r) = begin
    p = logistic.(x .+ r)
    y = log.(p)
    return y
end
@kernel added(x, y, z) = begin
    p = logistic.((+).(x, y, z))
    result = log.(p)
    return result
end
@kernel multiplied(x, y, z) = begin
    p = logistic.((*).(x, y, z))
    result = log.(p)
    return result
end
const buffer = zeros(2)
buffered(x) = copyto!(buffer, x)
@kernel saved_input(q::Vector{Float64}, w::Vector{Float64}) = begin
    y::Float64 = begin
        u = buffered(q)
        p = logistic.(2 .* u)
        c = buffered(w)
        sum(log.(p)) + sum(c)
    end
end
@kernel aliased(x) = begin
    y::Float64 = begin
        p = logistic.(x)
        q = p
        sum(log.(q))
    end
end
@kernel declared(x) = begin
    y::Float64 = begin
        local p::Vector{Float64}
        p = logistic.(x)
        sum(log.(p))
    end
end
@kernel assignment_value(x) = begin
    y::Float64 = begin
        q = begin
            p = logistic.(x)
        end
        sum(log.(p)) + sum(q)
    end
end
@kernel sometimes(x, take_log::Bool) = begin
    y::Float64 = begin
        p = logistic.(x)
        take_log ? sum(log.(p)) : 7.0
    end
    return y
end

@testset "log of a stored logistic reads the materialized array" begin
    for prep in ((k, args...) -> prepare(k), prepare_nonallocating)
        x = Own{:counted}([-2.0])
        prob = logistic.(x.data)
        logged = log.(prob)
        for (k, args, expected, events) in (
                (log_probability, (x,), [2.0], [:logistic, :nested]),
                (stored, (x,), logged, [:logistic]),
                (twice, (x,), 2 .* logged, [:logistic]),
                (aliased, (x,), sum(logged), [:logistic]),
                (declared, (x,), sum(logged), [:logistic]),
                (assignment_value, (x,), sum(logged) + sum(prob), [:logistic]),
                (sometimes, (x, true), only(logged), [:logistic]),
                (sometimes, (x, false), 7.0, [:logistic]))
            f = prep(k, args...)
            empty!(calls)
            @test f(args...) ≈ expected
            @test calls == events
        end
        keep = prep(retained, x)
        empty!(calls)
        p, y = keep(x)
        @test p ≈ logistic.(x.data)
        @test y ≈ log.(p)
        @test calls == [:logistic]

        # A custom constructor may itself produce an ordinary descriptor.
        a = Own{:absolute}([-2.0])
        @test prep(stored, a)(a) ≈ [log(2.0)]
        a = Own{:outer}([-2.0])
        @test prep(stored, a)(a) ≈ log.(logistic.(a.data))
        for T in (Own{:half}, Own{:same}, Own{:shifted}, Own{:eager})
            a = T([-2.0, 0.25])
            z = logistic.(a)
            @test prep(stored, a)(a) ≈ log.(z)
        end
        v = [-800.0, -2.0]
        @test prep(stored, v)(v) ≈ loglogistic.(v)
        @test prep(twice, v)(v) ≈ 2 .* loglogistic.(v)
        @test prep(aliased, v)(v) ≈ sum(loglogistic, v)
        mode = prep === prepare_nonallocating ? :reuse : :fresh
        @testset "declared ($mode)" begin
            @test prep(declared, v)(v) ≈ sum(loglogistic, v)
        end
        p, y = prep(retained, v)(v)
        @test p ≈ logistic.(v)
        @test y ≈ loglogistic.(v)
        r = -800:-799
        @test prep(log_probability, r)(r) ≈ loglogistic.(r)
        @test prep(stored, r)(r) ≈ loglogistic.(r)
        p, y = prep(retained, r)(r)
        @test p ≈ logistic.(r)
        @test y ≈ loglogistic.(r)
        z = zeros(length(r))
        @test prep(translated, z, r)(z, r) ≈ loglogistic.(z .+ r)
        t, a, b = [-800.0], [0.0], [1.0]
        @test prep(added, t, a, a)(t, a, a) ≈ loglogistic.(t)
        @test prep(multiplied, t, b, b)(t, b, b) ≈ loglogistic.(t)
        row = transpose(v)
        @test prep(stored, row)(row) ≈ loglogistic.(row)

        # A dotted argument can construct an ordinary vector, or keep
        # referring to a buffer that a later call writes over.
        m = Own{:multiply}(v)
        f = prep(scaled, m)
        empty!(calls)
        @test f(m) ≈ loglogistic.(2 .* v)
        @test calls == [:multiply]
        for (u, event, expected) in ((Own{:style_abs}([-2.0]), :abs, log(2.0)),
                                     (Own{:style_shift}([-2.0]), :shift, log(logistic(-1.0))))
            empty!(calls)
            p = logistic.(2 .* u)
            @test log.(p) ≈ [expected]
            @test calls == [:multiply, event]
            run_scaled = prep(scaled, u)
            empty!(calls)
            @test run_scaled(u) ≈ [expected]
            @test calls == [:multiply, event]
        end
        w = [3.0, 5.0]
        @test prep(saved_input, v, w)(v, w) ≈ sum(loglogistic, 2 .* v) + sum(w)
    end
end

# A conversion can preserve every Float64 entry and change which method
# implements log.(p).
struct BoxedProbability <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(p::BoxedProbability) = size(p.data)
Base.getindex(p::BoxedProbability, i::Int) = p.data[i]
function Base.convert(::Type{BoxedProbability}, x::Vector{Float64})
    push!(calls, :convert)
    BoxedProbability(x)
end
function Base.broadcasted(::typeof(log), p::BoxedProbability)
    push!(calls, :log)
    Base.broadcasted(identity, p.data)
end

@kernel converted(x) = begin
    p::BoxedProbability = logistic.(x)
    y = log.(p)
    return (p, y)
end
@kernel typed_alias(x) = begin
    p = logistic.(x)
    q::BoxedProbability = p
    y = log.(q)
    return (q, y)
end
@kernel after_conversion(x) = begin
    p::BoxedProbability = logistic.(x)
    q = p
    y = log.(q)
    return (q, y)
end
@kernel converted_only(x) = begin
    p::BoxedProbability = logistic.(x)
    y = log.(p)
end
@kernel converted_identity(x) = begin
    p::BoxedProbability = logistic.(x)
    y = log.(identity(p))
end
@kernel widened(x) = begin
    p::Vector{Float64} = logistic.(x)
    y = log.(p)
end
@kernel widened_alias(x) = begin
    p = logistic.(x)
    q::Vector{Float64} = p
    y = log.(q)
end

const halved_types = DataType[]
const halved_inputs = Dict{Symbol,Vector{DataType}}()
struct HalvedProbability <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(p::HalvedProbability) = size(p.data)
function Base.getindex(p::HalvedProbability, i::Int)
    push!(calls, :index)
    p.data[i]
end
function Base.convert(::Type{HalvedProbability}, x::Vector{Float64})
    push!(halved_types, typeof(x))
    push!(calls, :halve)
    HalvedProbability(x ./ 2)
end
# A lowered cell conversion can receive a lazy array. Keep the concrete
# Vector method above for the separate, materialized declaration.
struct HalvedCell <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(p::HalvedCell) = size(p.data)
function Base.getindex(p::HalvedCell, i::Int)
    push!(calls, :index)
    p.data[i]
end
Base.convert(::Type{HalvedCell}, x::HalvedCell) = x
function Base.convert(::Type{HalvedCell}, x::AbstractVector{Float64})
    push!(halved_types, typeof(x))
    push!(calls, :halve)
    HalvedCell(x ./ 2)
end
@kernel converted_index(x::Vector{Float64}) = begin
    p::HalvedCell = logistic.(x)
    y = log(p[1])
end
@kernel widened_index(x::Vector{Float32}) = begin
    p::Vector{Float64} = logistic.(x)
    y = log(p[1])
end
@kernel plain_index(x::Vector{Float64}) = begin
    p::Vector{Float64} = logistic.(x)
    y = log(p[1])
end

# The public graph can already have joined two names. Exercise the
# separate declaration and each alias directly in the rewrite as well.
function converted_body(T, source, reader; form = :stored)
    bc = GlobalRef(ReactiveKernels, :_native_broadcasted)
    mat = GlobalRef(ReactiveKernels, :_native_broadcast_materialize)
    inner = GlobalRef(@__MODULE__, :logistic)
    outer = GlobalRef(Base, :log)
    body = Expr(:block, :(local $source::$T), :(p = $mat($bc($inner, x))))
    reader === :q && push!(body.args, :(q = p))
    if form === :index
        push!(body.args, :($outer($reader[1])))
        return Expr(:->, Expr(:tuple, :(x::$(Vector{Float64}))), body)
    end
    operand = form === :identity ? :($(GlobalRef(Base, :identity))($reader)) : reader
    push!(body.args, :(y = $mat($bc($outer, $operand))), form === :stored ? :(($reader, y)) : :y)
    Expr(:->, Expr(:tuple, :x), body)
end

# After cell lowering the declaration is plain and the RHS converts.
function cell_index_body(X, T, named)
    bc = GlobalRef(ReactiveKernels, :_native_broadcasted)
    lazy = GlobalRef(ReactiveKernels, :_cell_array_broadcast)
    convert_cell = GlobalRef(ReactiveKernels, :_cell_array_as)
    inner = GlobalRef(@__MODULE__, :logistic)
    value = :($lazy($bc($inner, x)))
    body = Expr(:block, :(local p))
    if named
        push!(body.args, :(u = $value))
        value = :u
    end
    push!(body.args, :(p = $convert_cell($T, $value)), :($(GlobalRef(Base, :log))(p[1])))
    Expr(:->, Expr(:tuple, :(x::$X)), body)
end
function wrapped_index_body(copy_value)
    body = converted_body(HalvedProbability, :p, :p; form = :index)
    source = copy_value ? :($(GlobalRef(ReactiveKernels, :_owned_copy))(p)) :
        :($(GlobalRef(ReactiveKernels, :_cell_array_as))($(AbstractVector), p))
    statements = body.args[2].args
    pop!(statements)
    push!(statements, :(q = $source), :($(GlobalRef(Base, :log))(q[1])))
    body
end
@testset "log sees the converted probability" begin
    x = [0.0]
    for (source, reader) in ((:p, :p), (:q, :q), (:p, :q))
        body = converted_body(BoxedProbability, source, reader)
        for ast in (body, ReactiveKernels._stable_rewrites(body, ()))
            empty!(calls)
            p, y = Base.invokelatest(eval(ast), x)
            @test p isa BoxedProbability
            @test p.data == y == [0.5]
            @test calls == [:convert, :log]
        end
        plain = ReactiveKernels._stable_rewrites(converted_body(Vector{Float64}, source, reader), ())
        @test last(Base.invokelatest(eval(plain), [-800.0])) == [-800.0]
        p, y = Base.invokelatest(eval(plain), Float32[0])
        @test eltype(p) === eltype(y) === Float64
        @test y == [-log(2.0)]
    end
    for form in (:only, :identity)
        body = converted_body(BoxedProbability, :p, :p; form)
        f = eval(ReactiveKernels._stable_rewrites(body, ()))
        empty!(calls)
        @test Base.invokelatest(f, x) == [0.5]
        @test calls == [:convert, :log]
    end
    indexed(T) = eval(ReactiveKernels._stable_rewrites(converted_body(T, :p, :p; form = :index), (); asks = true))
    f = indexed(HalvedProbability)
    empty!(calls)
    empty!(halved_types)
    @test Base.invokelatest(f, x) == log(0.25)
    halved_inputs[:materialized] = copy(halved_types)
    @test calls == [:halve, :index]
    @test Base.invokelatest(indexed(Vector{Float64}), [-800.0]) == -800.0
    for named in (false, true)
        cell(X, T) = eval(ReactiveKernels._stable_rewrites(cell_index_body(X, T, named), (); asks = true))
        halved = cell(Vector{Float64}, HalvedCell)
        empty!(calls)
        empty!(halved_types)
        @test Base.invokelatest(halved, x) == log(0.25)
        halved_inputs[named ? :named : :inline] = copy(halved_types)
        @test calls == [:halve, :index]
        wide = Base.invokelatest(cell(Vector{Float32}, Vector{Float64}), Float32[0])
        @test wide isa Float64
        @test wide == log(0.5)
        @test Base.invokelatest(cell(Vector{Float64}, Vector{Float64}), [-800.0]) == -800.0
    end
    for copied in (false, true)
        wrapped = eval(ReactiveKernels._stable_rewrites(wrapped_index_body(copied), (); asks = true))
        empty!(calls)
        @test Base.invokelatest(wrapped, x) == log(0.25)
        @test calls == [:halve, :index]
    end
    for k in (converted, typed_alias, after_conversion), prep in ((k, x) -> prepare(k), prepare_nonallocating)
        f = prep(k, x)
        empty!(calls)
        p, y = f(x)
        @test p isa BoxedProbability
        @test p.data == y == [0.5]
        @test calls == [:convert, :log]
    end
    for prep in ((k, x) -> prepare(k), prepare_nonallocating)
        for k in (converted_only, converted_identity)
            g = prep(k, x)
            empty!(calls)
            @test g(x) == [0.5]
            @test calls == [:convert, :log]
        end
        for k in (widened, widened_alias)
            y = prep(k, Float32[0])(Float32[0])
            @test eltype(y) === Float64
            @test y == [-log(2.0)]
            @test prep(k, [-800.0])([-800.0]) == [-800.0]
        end
        g = prep(converted_index, x)
        empty!(calls)
        empty!(halved_types)
        @test g(x) == log(0.25)
        halved_inputs[prep === prepare_nonallocating ? :reuse : :fresh] = copy(halved_types)
        @test calls == [:halve, :index]
        wide = prep(widened_index, Float32[0])(Float32[0])
        @test wide isa Float64
        @test wide == log(0.5)
        @test prep(plain_index, x)([-800.0]) == -800.0
    end
end

@kernel declared_box(x) = begin
    y::Float64 = begin
        local p::BoxedProbability
        p = logistic.(x)
        sum(log.(p))
    end
end
struct RejectedProbability <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(p::RejectedProbability) = size(p.data)
Base.getindex(p::RejectedProbability, i::Int) = p.data[i]
function Base.convert(::Type{RejectedProbability}, x::Vector{Float64})
    push!(calls, :reject)
    first(x) == 0.5 && throw(DomainError(first(x)))
    RejectedProbability(x)
end
@kernel declared_error(x) = begin
    y::Float64 = begin
        local p::RejectedProbability
        p = logistic.(x)
        sum(log.(p))
    end
end
@kernel declared_again(x) = begin
    y::Float64 = begin
        local p::Vector{Float64}
        p = logistic.(x)
        p = logistic.(-x)
        sum(log.(p))
    end
end

@testset "a typed probability inside the scalar block" begin
    v = [-800.0, -2.0]
    for mode in (:fresh, :reuse)
        build(k, x) = mode === :fresh ? prepare(k) : prepare_nonallocating(k, x)
        @testset "typed block ($mode)" begin
            f = build(declared, v)
            for x in (v, [-1.0, 0.5], v)
                @test f(x) ≈ sum(loglogistic, x)
            end
            for k in (declared, aliased)
                literal = mode === :fresh ? prepare(k; simplify = false) :
                    prepare_nonallocating(k, v; simplify = false)
                @test literal(v) === -Inf
            end
            x = Float32[0]
            @test build(declared, x)(x) === log(0.5)
            @test build(declared_again, v)(v) ≈ sum(loglogistic, -v)
            box = build(declared_box, [0.0])
            empty!(calls)
            @test box([0.0]) === 0.5
            @test calls == [:convert, :log]
            reject = build(declared_error, [-2.0])
            empty!(calls)
            @test_throws DomainError reject([0.0])
            @test calls == [:reject]
        end
    end
end

@testset "only the single unshadowed definition crosses the typed declaration" begin
    ctx = (; mod = @__MODULE__, argmap = Dict(:x => :input), argtypes = Dict(:x => Vector{Float64}))
    scope = Dict(:x => :input, :p => :probability)
    decl = :(local p::Vector{Float64})
    store = :(p = logistic.(x))
    result = :(sum(log.(p)))
    check(s, statements, read) = ReactiveKernels._body_probability_local(ctx, s, statements, read)
    @test check(scope, [decl, store], result) === :probability
    for name in (:Vector, :Float64, :logistic, :sum, :log)
        @test check(merge(scope, Dict(name => :masked)), [decl, store], result) === nothing
    end
    for body in ([decl, :(x = -x), store], [decl, store, store],
                 [decl, store, :(q = p), :(q[1] = 0.25)], [decl, store, :(x[1] = 1.0)],
                 [:(local p::Vector{typeof(x[1])}), store])
        @test check(scope, body, result) === nothing
    end
    @test check(scope, [decl, store], :(sum(log.((p[1] = 0.25; p))))) === nothing
end

@kernel plain_plate(x::Vector{Float64}) = begin
    p::Vector{Float64} = logistic.(x)
    z = plate(p) do v
        log(v)
    end
    return z
end
@kernel widened_plate(x::Vector{Float32}) = begin
    p::Vector{Float64} = logistic.(x)
    z = plate(p) do v
        log(v)
    end
    return z
end
@kernel visible_input(x::Vector{Float64}) = begin
    p::Vector{Float64} = logistic.(x)
    z = plate(p) do v
        log(v)
    end
    return (z, x)
end
@kernel owned_plate(x::Own{:absolute}) = begin
    p::Vector{Float64} = logistic.(x)
    z = plate(p) do v
        log(v)
    end
    return z
end
function Base.similar(p::HalvedCell, ::Type{T}, ax::Tuple{Base.OneTo{Int}}) where {T}
    push!(calls, :similar)
    similar(p.data, T, ax)
end
@kernel converted_plate(x::Vector{Float64}) = begin
    p::HalvedCell = logistic.(x)
    z = plate(p) do v
        log(v)
    end
    return z
end

@testset "pointwise log keeps the stored probability as its marker" begin
    for mode in (:fresh, :reuse)
        build(k, x; kw...) = mode === :fresh ? prepare(k; kw...) :
            prepare_nonallocating(k, x; kw...)
        @testset "pointwise log ($mode)" begin
            v = [-800.0, -2.0]
            f = build(plain_plate, v)
            for x in (v, Float64[], [-800.0], [-4.0, 1.0], v)
                expected = loglogistic.(x)
                y = f(x)
                @test y isa Vector{Float64}
                @test axes(y) == axes(x)
                @test y ≈ expected
            end
            borrowed = f(v)
            expected = loglogistic.(copy(borrowed))
            @test f(borrowed) ≈ expected
            z, original = build(visible_input, v)(v)
            @test z ≈ loglogistic.(v)
            @test original == v == [-800.0, -2.0]
            literal = build(plain_plate, v; simplify = false)
            @test literal(v) == log.(logistic.(v))
            @test first(literal(v)) === -Inf
            for simplify in (true, false)
                wide = build(widened_plate, Float32[0, 0]; simplify)
                for x in (Float32[0, 0], Float32[-2, 1])
                    result = wide(x)
                    @test result isa Vector{Float64}
                    @test result == log.(convert(Vector{Float64}, logistic.(x)))
                end
                own = Own{:absolute}([-2.0])
                @test build(owned_plate, own; simplify)(own) == [log(2.0)]
                converted = build(converted_plate, [0.0]; simplify)
                empty!(calls)
                @test converted([0.0]) == [log(0.25)]
                @test calls == [:halve, :similar, :index]
            end
        end
    end
end

# Julia compiles a prepared kernel into its caller, and there an array whose only
# reader is a dropped result can vanish. So each call stays one and its result is kept.
@noinline kept_call(k::K, x) where {K} = k(x)
@noinline function kept_calls(k::K, x, n) where {K}
    for _ in 1:n
        Base.donotdelete(kept_call(k, x))
    end
end
function reused_bytes(k::K, x) where {K}
    kept_calls(k, x, 2)
    @allocated kept_calls(k, x, 10)
end
@testset "the ordinary reused array needs no allocations" begin
    for n in (8, 1000)
        x = fill(-2.0, n)
        @test reused_bytes(x -> sum(logistic.(x)), x) >= 10 * sizeof(x)
        @test reused_bytes(prepare_nonallocating(log_probability, x), x) == 0
    end
end

@testset "only ordinary unary broadcast descriptors are fused" begin
    ordinary = ReactiveKernels._rw_default_unary
    x = [-2.0]
    style = DefaultArrayStyle{1}()
    @test ordinary(Base.broadcasted(logistic, x), logistic)
    @test ordinary(Base.broadcasted(logistic, Tuple(x)), logistic)
    @test !ordinary(Base.broadcasted(abs, x), logistic)
    @test !ordinary(Broadcasted(style, logistic, (x, x)), logistic)
    @test !ordinary(Broadcasted(style, logistic, (x,), axes(x)), logistic)
    @test !ordinary(Broadcasted(nothing, logistic, (x,)), logistic)
    @test !ordinary(x, logistic)
    own = Broadcasted(OwnStyle{:shift}(), *, (2, x))
    for b in (own, Broadcasted(style, +, (x, own)))
        @test !ReactiveKernels._rw_log_input(b)
        @test !ReactiveKernels._rw_skip_logistic(b, Base.broadcasted(logistic, x))
    end
    for n in (18, 33), op in (+, *)
        args = ntuple(_ -> x, n)
        @test ReactiveKernels._rw_log_input(Broadcasted(style, op, args))
        custom = Base.setindex(args, Own{:outer}(x), n)
        @test !ReactiveKernels._rw_log_input(Broadcasted(style, op, custom))
    end
end

end
