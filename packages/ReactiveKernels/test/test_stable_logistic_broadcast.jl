module StableLogisticBroadcastTests

using Test, ReactiveKernels, MutatingFunctions
using LogExpFunctions: logistic, loglogistic

@kernel log_probability(x) = y = log.(logistic.(x))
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
@kernel standardized(x, m, s) = begin
    p = logistic.((x .- m) ./ s)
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
@kernel aliased(x) = begin
    y::Float64 = begin
        p = logistic.(x)
        q = p
        sum(log.(q))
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

@testset "log of a stored logistic is finite where the logistic is 0" begin
    for prep in ((k, args...) -> prepare(k), prepare_nonallocating)
        v = [-800.0, -2.0]
        @test prep(log_probability, v)(v) ≈ loglogistic.(v)
        @test prep(stored, v)(v) ≈ loglogistic.(v)
        @test prep(twice, v)(v) ≈ 2 .* loglogistic.(v)
        @test prep(scaled, v)(v) ≈ loglogistic.(2 .* v)
        @test prep(standardized, v, 1.0, 0.5)(v, 1.0, 0.5) ≈ loglogistic.((v .- 1) ./ 0.5)
        @test prep(aliased, v)(v) ≈ sum(loglogistic, v)
        # Behind the inner block `p` has no definition, and the log reads the stored numbers.
        u = [-3.0, -2.0]
        @test prep(assignment_value, u)(u) ≈ sum(loglogistic, u) + sum(logistic, u)
        @test prep(sometimes, v, true)(v, true) ≈ sum(loglogistic, v)
        @test prep(sometimes, v, false)(v, false) == 7.0
        p, y = prep(retained, v)(v)
        @test p ≈ logistic.(v)
        @test y ≈ loglogistic.(v)
        t = Tuple(v)
        @test prep(log_probability, t)(t) == loglogistic.(t)
        r = -800:-799
        @test prep(log_probability, r)(r) ≈ loglogistic.(r)
        @test prep(stored, r)(r) ≈ loglogistic.(r)
        z = zeros(length(r))
        @test prep(translated, z, r)(z, r) ≈ loglogistic.(z .+ r)
        x, a, b = [-800.0], [0.0], [1.0]
        @test prep(added, x, a, a)(x, a, a) ≈ loglogistic.(x)
        @test prep(multiplied, x, b, b)(x, b, b) ≈ loglogistic.(x)
        row = transpose(v)
        @test prep(stored, row)(row) ≈ loglogistic.(row)
    end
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
@kernel widened_probability(x) = begin
    p::Vector{Float64} = logistic.(x)
    return p
end
@kernel widened_call(x) = begin
    q = widened_probability(x)
    y = log.(q)
end
@kernel widened_index(x::Vector{Float32}) = begin
    p::Vector{Float64} = logistic.(x)
    y = log(p[1])
end
@kernel typed(x::Vector{Float64}) = begin
    p::Vector{Float64} = logistic.(x)
    y = log.(p)
end
@kernel declared(x::Vector{Float64}) = begin
    y::Float64 = begin
        local p::Vector{Float64}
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

# The public graph can already have joined two names. Exercise the
# separate declaration and each alias directly in the rewrite as well.
function converted_body(X, source, reader)
    bc = GlobalRef(ReactiveKernels, :_native_broadcasted)
    mat = GlobalRef(ReactiveKernels, :_native_broadcast_materialize)
    inner = GlobalRef(@__MODULE__, :logistic)
    outer = GlobalRef(Base, :log)
    body = Expr(:block, :(local $source::$(Vector{Float64})), :(p = $mat($bc($inner, x))))
    reader === :q && push!(body.args, :(q = p))
    push!(body.args, :(y = $mat($bc($outer, $reader))), :(($reader, y)))
    Expr(:->, Expr(:tuple, :(x::$X)), body)
end

# After cell lowering the declaration is plain and the RHS converts.
function cell_body(X, named)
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
    push!(body.args, :(p = $convert_cell($(Vector{Float64}), $value)),
          :($(GlobalRef(ReactiveKernels, :_native_broadcast_materialize))($bc($(GlobalRef(Base, :log)), p))))
    Expr(:->, Expr(:tuple, :(x::$X)), body)
end

@testset "log of a declared logistic has the declared element type" begin
    rewritten(body; kw...) = eval(ReactiveKernels._stable_rewrites(body, (); kw...))
    for (source, reader) in ((:p, :p), (:q, :q), (:p, :q))
        @test last(Base.invokelatest(rewritten(converted_body(Vector{Float64}, source, reader)), [-800.0])) == [-800.0]
        # `Float32` numbers, where the type of `x` says so and where it says nothing.
        for X in (Vector{Float32}, Any)
            p, y = Base.invokelatest(rewritten(converted_body(X, source, reader)), Float32[0])
            @test eltype(p) === eltype(y) === Float64
            @test y == [-log(2.0)]
        end
    end
    for named in (false, true)
        y = Base.invokelatest(rewritten(cell_body(Vector{Float32}, named); asks = true), Float32[0])
        @test eltype(y) === Float64 && y == [-log(2.0)]
    end
    for prep in ((k, x) -> prepare(k), prepare_nonallocating)
        for k in (widened, widened_alias, widened_call)
            y = prep(k, Float32[0])(Float32[0])
            @test eltype(y) === Float64
            @test y == [-log(2.0)]
        end
        @test prep(widened_index, Float32[0])(Float32[0]) === log(0.5)
        x = [-800.0, -2.0]
        @test prep(typed, x)(x) ≈ loglogistic.(x)
        @test prep(declared, x)(x) ≈ sum(loglogistic, x)
        @test prep(declared_again, x)(x) ≈ sum(loglogistic, -x)
    end
end

@testset "as written, the log of an underflowed logistic is -Inf" begin
    v = [-800.0, -2.0]
    for k in (declared, aliased)
        @test prepare(k; simplify = false)(v) === -Inf
        @test prepare_nonallocating(k, v; simplify = false)(v) === -Inf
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

end
