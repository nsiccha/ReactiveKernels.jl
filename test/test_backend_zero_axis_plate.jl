module TestBackendZeroAxisPlate
using ReactiveKernels, Test
import ReactiveKernelsJS
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")
_rk_py(x::AbstractArray{T,0}) where {T} = _rk_py(x[])

@kernel addition(x, y) = begin
    cells = plate(x, y) do a, b
        a + b
    end
    total = sum(cells)
    return cells
end
@kernel vector_cells(x) = begin
    cells = plate(x) do a
        [a, 2a]
    end
    total = sum(cells)
    return cells
end
@kernel shared(x, w) = begin
    cells = plate(x, Ref(w)) do a, b
        a + sum(b)
    end
    return cells
end
@kernel guarded(x, active) = begin
    cells = plate(x, active) do a, selected
        selected ? sqrt(a) : 0.0
    end
    return cells
end
@kernel plain_sqrt(x::Float64) = begin
    cells = sqrt(x)
    return cells
end
@kernel dotted_sqrt(x::Vector{Float64}) = begin
    cells = sqrt.(x)
    return cells
end
@kernel complex_sqrt(x::Float64) = begin
    cells = imag(sqrt(complex(x, 0.0)))
    return cells
end
@kernel padded_sqrt(x::Vector{Vector{Float64}}) = begin
    cells = plate(x) do row
        sum(sqrt.(row .- 1))
    end
    return cells
end
@kernel literal_sqrt(x::Float64) = begin
    cells = x + sqrt(4.0)
    return cells
end

function evaluate(backend, spec, args; have, types, want = :cells, grad = false, data = nothing)
    if backend === :jax
        source = jax_source(spec; have, want, types, data)
        return rk_jax_evaluate(source, :kernel, args; grad, prepare = data !== nothing)
    end
    source = ReactiveKernels.js_source(spec; have, want, types)
    result = only(ReactiveKernels.js_run(source, :kernel, [args]))
    result.error === nothing || error(result.error)
    (; value = result.value)
end

for backend in (:jax, :js)
    @testset "zero-axis authored plates in $backend" begin
        available = backend === :jax ? rk_jax_available() : ReactiveKernelsJS.default_node() !== nothing
        if available
            for (x, T) in ((2.0, Float64), ([2.0, 4.0], Vector{Float64}), (Float64[], Vector{Float64}), (3.0, Float64))
                args = (x, 3.0)
                @test evaluate(backend, addition, args; have = (:x, :y), types = (; x = T, y = Float64)).value == x .+ 3.0
                @test evaluate(backend, addition, args; have = (:x, :y), types = (; x = T, y = Float64), want = :total).value == sum(x .+ 3.0)
            end
            @test evaluate(backend, vector_cells, (2.0,); have = (:x,), types = (; x = Float64)).value == [2.0, 4.0]
            @test evaluate(backend, vector_cells, (2.0,); have = (:x,), types = (; x = Float64), want = :total).value == 6.0
            @test evaluate(backend, shared, (2.0, [3.0, 4.0]); have = (:x, :w), types = (; x = Float64, w = Vector{Float64})).value == 9.0
            @test evaluate(backend, guarded, (-1.0, false); have = (:x, :active), types = (; x = Float64, active = Bool)).value == 0.0
            @test_throws ErrorException evaluate(backend, guarded, (-1.0, true); have = (:x, :active), types = (; x = Float64, active = Bool))
            if backend === :jax
                @test evaluate(backend, addition, (fill(2.0), 3.0); have = (:x, :y), types = (; x = Array{Float64,0}, y = Float64)).value == 5.0
                @test evaluate(backend, addition, (2.0, 3.0); have = (:x, :y), types = (; x = Float64, y = Float64), grad = true).grad == 1.0
                @test evaluate(backend, addition, (2.0, 3.0); have = (:x, :y), types = (; x = Float64, y = Float64), data = (; y = 3.0)).value == 5.0
                @test_throws ErrorException evaluate(backend, plain_sqrt, (-1.0,); have = (:x,), types = (; x = Float64))
                @test isnan(evaluate(backend, plain_sqrt, (NaN,); have = (:x,), types = (; x = Float64)).value)
                positive = evaluate(backend, plain_sqrt, (4.0,); have = (:x,), types = (; x = Float64), grad = true)
                @test (positive.value, positive.grad) == (2.0, 0.25)
                @test evaluate(backend, dotted_sqrt, ([1.0, 4.0],); have = (:x,), types = (; x = Vector{Float64})).value == [1.0, 2.0]
                @test_throws ErrorException evaluate(backend, dotted_sqrt, ([1.0, -1.0],); have = (:x,), types = (; x = Vector{Float64}))
                # A complex square root has no domain check.
                for x in (4.0, -4.0, 0.0, 2.25)
                    @test evaluate(backend, complex_sqrt, (x,); have = (:x,), types = (; x = Float64)).value == imag(sqrt(complex(x, 0.0)))
                end
                @test evaluate(backend, padded_sqrt, ([[2.0, 5.0], Float64[]],); have = (:x,), types = (; x = Vector{Vector{Float64}})).value == [3.0, 0.0]
                @test evaluate(backend, literal_sqrt, (1.0,); have = (:x,), types = (; x = Float64)).value == 3.0
            end
        else
            @test_skip false
        end
    end
end
end
