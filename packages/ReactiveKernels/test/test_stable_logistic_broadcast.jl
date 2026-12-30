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
        @test prep(declared, v)(v) ≈ sum(loglogistic, v)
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
        w = [3.0, 5.0]
        @test prep(saved_input, v, w)(v, w) ≈ sum(loglogistic, 2 .* v) + sum(w)
    end
end

function reused_bytes(k::K, x) where {K}
    k(x)
    k(x)
    @allocated k(x)
end
@testset "the ordinary reused array needs no allocations" begin
    for n in (8, 1000)
        x = fill(-2.0, n)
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
    for n in (18, 33), op in (+, *)
        args = ntuple(_ -> x, n)
        @test ReactiveKernels._rw_log_input(Broadcasted(style, op, args))
        custom = Base.setindex(args, Own{:outer}(x), n)
        @test !ReactiveKernels._rw_log_input(Broadcasted(style, op, custom))
    end
end

end
