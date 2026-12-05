module NativeSoftmaxTests
using ReactiveKernels, LogExpFunctions, Test
const RK = ReactiveKernels
const column_probabilities = softmax

@kernel columns(x) = softmax(x; dims=1)
@kernel qualified(x) = LogExpFunctions.softmax(x; dims=1)
@kernel aliased(x) = column_probabilities(x; dims=1)
@kernel dimension(x, dims) = softmax(x; dims)
@kernel scaled(x, scale) = softmax(scale .* x; dims=1)
@kernel shadowed(softmax, x) = softmax(x; dims=1)
@kernel guarded(x, active) = active ? sum(softmax(x; dims=0)) : sum(x)

struct CustomMatrix <: AbstractMatrix{Float64}
    data::Matrix{Float64}
end
Base.size(x::CustomMatrix) = size(x.data)
Base.getindex(x::CustomMatrix, i::Int, j::Int) = x.data[i,j]
LogExpFunctions.softmax(x::CustomMatrix; dims=:) = fill(Float64(dims), size(x))

function outcome(f)
    try
        f()
    catch error
        error
    end
end
function equivalent(a, b)
    a isa Exception && return typeof(a) == typeof(b)
    b isa Exception && return false
    typeof(a) == typeof(b) && size(a) == size(b) &&
        (isequal(a,b) || isapprox(a,b))
end
nodes(x::Expr) = 1 + sum(nodes, x.args; init=0)
nodes(x) = 1

@testset "dense column softmax preserves library values and dispatch" begin
    k = prepare(columns)
    for T in (Float32, Float64), (rows, cols) in ((0,0), (0,3), (3,0), (4,0),
            (1,1), (1,128), (2,700), (3,7), (4,7), (5,7), (5,333), (10,129), (1024,2))
        x = reshape(T.(sin.(collect(1:rows*cols))), rows, cols)
        saved = copy(x)
        expected = outcome(() -> softmax(x; dims=1))
        @test equivalent(expected, outcome(() -> RK._native_softmax(x; dims=1)))
        actual = outcome(() -> k(x))
        @test equivalent(expected, actual)
        if actual isa AbstractArray
            @test actual !== x
            fill!(actual, zero(T))
        end
        @test x == saved
    end
    for T in (Float32, Float64), values in ([0,0,0], [1000,-1000,0], [Inf,1,2],
            [-Inf,-Inf,-Inf], [NaN,1,2], [1,NaN,2], [-0.0,0.0,-0.0])
        x = reshape(T.(values), :, 1)
        @test equivalent(softmax(x; dims=1), k(x))
    end
    for T in (Float32, Float64)
        for values in ([0,0,0,0], [1000,-1000,0,999], [Inf,1,2,3],
                [-Inf,-Inf,-Inf,-Inf], [-0.0,0.0,-0.0,0.0])
            x = reshape(T.(values), 4, 1)
            @test equivalent(softmax(x; dims=1), k(x))
        end
        for position in 1:4
            x = zeros(T, 4, 2)
            x[position, 1] = T(NaN)
            saved = copy(x)
            @test equivalent(softmax(x; dims=1), k(x))
            @test isequal(x, saved)
        end
    end
    x = reshape(collect(1.0:12.0), 3, 4)
    for spec in (qualified, aliased)
        prepared = prepare(spec)
        @test prepared(x) ≈ softmax(x; dims=1)
        @test occursin("_native_softmax", string(code_expr(prepared)))
    end
    kd = prepare(dimension)
    for input in (x, reshape(collect(1.0:16.0), 4, 4)),
            dims in (:, 1, Int32(1), (1,), 2, (1,2), 3, 0, -1)
        @test equivalent(outcome(() -> softmax(input; dims)), outcome(() -> kd(input, dims)))
    end
    for input in (view(x, :, :), x', Float16.(x), Int.(x), vec(x), CustomMatrix(x))
        @test equivalent(softmax(input; dims=1), k(input))
    end
    @test prepare(shadowed)((x; dims) -> x .+ dims, x) == x .+ 1
    @test prepare(guarded)(x, false) == sum(x)
    @test equivalent(outcome(() -> sum(softmax(x; dims=0))),
        outcome(() -> prepare(guarded)(x, true)))
end

@testset "softmax dimensions remain runtime data" begin
    programs = Expr[]
    for rows in (1, 3, 4, 5, 10), n in (1, 7, 129)
        x = reshape(sin.(collect(1.0:rows*n)), rows, n)
        k = prepare(scaled; bound=(; x))
        for scale in (0.0, 0.3, -1.2)
            @test k(scale) ≈ softmax(scale .* x; dims=1)
        end
        push!(programs, code_expr(k))
    end
    # The prepared program calls one helper with runtime-sized loops; larger
    # bound data does not replicate the softmax body in RK's emitted program.
    @test all(==(nodes(first(programs))), nodes.(programs))
end
end
