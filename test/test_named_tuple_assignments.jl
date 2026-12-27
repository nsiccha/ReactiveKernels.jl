module NamedTupleAssignments

import ReactiveKernelsJAX
using ReactiveKernels, ReactiveKernelsCpp, Test
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

@testset "Assignments inside named tuples" begin
    for (expr, expected) in (
        (:(r = (total = y, b = z)), [:r]),
        (:(r = (total = (t = x), b = (inner = (s += 1),))), [:r, :t, :s]),
        (:(r = (; total = (a = y), b = z)), [:r, :a]),
        (:((u, v) = pair), [:u, :v]),
    )
        @test ReactiveKernelsCpp._cpp_assigned_names!(Symbol[], expr) == expected
        @test ReactiveKernelsJAX._jax_assigned_names!(Set{Symbol}(), expr) == Set(expected)
        @test ReactiveKernelsJAX._jax_scope_assigned!(Set{Symbol}(), expr) == Set(expected)
    end
end

@traceable function vector_collision(x)
    total = x .* 2.0
    s = 0.0
    for i in 1:length(x)
        r = (total = x[i], b = 2.0)
        s += r.total * r.b
    end
    s + sum(total)
end

@traceable function callable_collision(x)
    f = abs
    s = 0.0
    for i in eachindex(x)
        r = (f = x[i],)
        s += f(r.f)
    end
    s
end

# Neither the outer local nor the global becomes a branch local.
const factor = 2
@traceable function branch_collision(x)
    total = 4.0
    if x > 0
        r = (total = x, factor = 1.0)
    else
        r = (total = -x, factor = -1.0)
    end
    total + factor * r.total * r.factor
end

@kernel with_vector(x::Vector{Float64}) = begin result = vector_collision(x) end
@kernel with_callable(x::Vector{Float64}) = begin result = callable_collision(x) end
@kernel with_branch(x::Float64) = begin result = branch_collision(x) end

@testset "A field name does not add its namesake to a JAX loop's carry" begin
    for (spec, reference, derivative) in (
        (with_vector, vector_collision, x -> fill(4.0, length(x))),
        (with_callable, callable_collision, x -> sign.(x)),
    )
        src = jax_source(spec; want = :result)
        @test occursin(r"\(s\w*,\) = carry", string(src))
        if rk_jax_available()
            for x in ([1.0, -2.0, 3.0], Float64[])
                got = rk_jax_evaluate(src, :kernel, (x,); grad = true)
                @test got.value ≈ reference(x)
                @test got.grad == derivative(x)
            end
        else
            @test_skip "RK_JAX_PYTHON not set"
        end
    end
end

@testset "A branch can use a field named like a global" begin
    for runtime in (:portable, :exceptions)
        @test !isempty(cpp_source(with_branch; want = :result, runtime))
    end
    src = jax_source(with_branch; want = :result)
    if rk_jax_available()
        for x in (-1.0, 1.0)
            got = rk_jax_evaluate(src, :kernel, (x,); grad = true)
            @test got.value == branch_collision(x)
            @test got.grad == factor
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

# Neither the saved length n nor the parameter p changes. Each iteration
# writes only its own row, and the plate condition still reads only data.
@traceable function row_collision(x, p)
    n = length(x)
    scale = (n = p,)
    y = zeros(n)
    for i in eachindex(x)
        r = (p = x[i],)
        y[i] = scale.n * r.p
    end
    y
end
@kernel rows(p::Float64, xs::Vector{Vector{Float64}}) = begin
    values = plate(xs) do x
        sum(row_collision(x, p))
    end
    result = sum(values)
end
@kernel lanes(p::Float64, xs::Vector{Float64}) = begin
    values = plate(xs) do v
        v > 0 ? (v = sqrt(v) * p,).v : -p
    end
    result = sum(values)
end

@testset "Field names preserve independent rows and data-only lane partitions" begin
    mapped = jax_source(rows; want = :result)
    partitioned = jax_source(lanes; want = :result, data = (:xs,))
    @test occursin(" = _rk_mapped_rows(position", string(mapped))
    @test occursin("values_lanes_1", string(partitioned))
end

end
