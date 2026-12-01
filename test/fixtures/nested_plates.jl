module NestedPlates
using ReactiveKernels

# One public source authority, also replayed by acceptance and shown in docs.
const NORMAL_SOURCE = raw"""
@kernel visible_observations(observation_groups, scale::Float64) = begin
    group_logdensity = plate(observation_groups) do observations
        pointwise = plate(observations) do observation
            -0.5 * log(2 * pi) - log(scale) - 0.5 * (observation / scale)^2
        end
        sum(pointwise)
    end
    logdensity = sum(group_logdensity)
    return logdensity
end
"""
Core.eval(@__MODULE__, Meta.parse(NORMAL_SOURCE))

# Complete public source also exercises replay without producer-side bindings.
const ENDPOINT_SOURCE = raw"""
@kernel scalar_normal(y, mu, sigma) = begin
    standardized = (y - mu) / sigma
    density = -0.5 * log(2 * pi) - log(sigma) - 0.5 * standardized^2
    logpdf()::Float64 = density
end
@kernel normal_method(mu, sigma) = begin
    logpdf(y::Float64)::Float64 = begin
        z = (y - mu) / sigma
        -0.5 * log(2 * pi) - log(sigma) - 0.5 * z^2
    end
end
@kernel object_observations(groups, mu::Float64, sigma::Float64) = begin
    grouped = plate(groups) do observations
        pointwise = plate(observations) do value
            scalar_normal(value, mu, sigma).logpdf()
        end
        sum(pointwise)
    end
    total = sum(grouped)
    return total
end
@kernel method_observations(groups, mu::Float64, sigma::Float64) = begin
    grouped = plate(groups) do observations
        sum(plate(observations) do value
            normal_method(; mu=mu, sigma=sigma).logpdf(value)
        end)
    end
    total = sum(grouped)
    return total
end
@kernel computed_observations(groups, mu::Float64, sigma::Float64) = begin
    grouped = plate(groups) do observations
        shifted = mu + 0.25
        pointwise = plate(observations) do value
            centered = value - shifted
            normal_method(0.0, sigma).logpdf(centered + 0.25) + 0.0
        end
        sum(pointwise)
    end
    total = sum(grouped)
    return total
end
@kernel guarded_observations(groups, mu::Float64, sigma::Float64) = begin
    grouped = plate(groups) do observations
        pointwise = plate(observations) do value
            value >= 0 ? normal_method(mu, sigma).logpdf(value) :
                         normal_method(mu, -sigma).logpdf(value)
        end
        sum(pointwise)
    end
    total = sum(grouped)
    return total
end
@kernel deep_object_observations(groups, mu::Float64, sigma::Float64) = begin
    grouped = plate(groups) do group
        middle = plate(group) do observations
            pointwise = plate(observations) do value
                scalar_normal(value, mu, sigma).logpdf()
            end
            sum(pointwise)
        end
        sum(middle)
    end
    total = sum(grouped)
    return total
end
@kernel scanned_object_observations(groups, mu::Float64, sigma::Float64) = begin
    grouped = plate(groups) do observations
        terms = scan(observations; init=0.0) do carry, value
            density = normal_method(mu, sigma).logpdf(value)
            (carry + density, density)
        end
        sum(terms)
    end
    total = sum(grouped)
    return total
end
"""
Core.eval(@__MODULE__, Meta.parseall(ENDPOINT_SOURCE))

const DOCS_SOURCE = NORMAL_SOURCE * raw"""

inputs = (observation_groups = [[0.2, 0.7], Float64[], [-1.2]], scale = 1.3)
reader = prepare(visible_observations)
output = reader(values(inputs)...)
expected = -1.5 * log(2 * pi) - 3 * log(inputs.scale) -
           (0.2^2 + 0.7^2 + 1.2^2) / (2 * inputs.scale^2)
@assert output ≈ expected
docs_example = (; name = :nested_observation_plate,
                 origin = "test/fixtures/nested_plates.jl",
                 inputs, kernel = reader, output)
"""

@kernel cross_product(xs, ys) = begin
    out = plate(xs) do x
        inner = plate(ys) do y
            x * y
        end
        sum(inner)
    end
    return out
end

# Computed axes and several shared ports require concrete type propagation
# through a materialized inner plate followed by its sum consumer.
@kernel indexed_projection(matrix, rates, groups, parameters::Vector{Float64}) = begin
    scale = parameters[1]
    decay = parameters[2]
    coefficients = reshape(parameters[4:end], 2, size(matrix, 2))
    projected = plate(axes(matrix, 1), groups) do i, g
        terms = plate(axes(matrix, 2)) do j
            weight = scale * exp(-decay * rates[j])
            matrix[i, j] * weight * coefficients[g, j]
        end
        sum(terms)
    end
    values() = projected
end

@kernel indexed_loss(matrix, rates, groups, targets, parameters::Vector{Float64}) = begin
    predictions = indexed_projection(matrix, rates, groups, parameters).values()
    shifted = parameters[3] .* ones(length(targets)) .+ predictions
    errors = plate(shifted, targets) do prediction, target
        (prediction - target)^2
    end
    total = sum(errors)
    return total
end

@kernel inline_product(xs, ys) = begin
    out = plate(xs) do x
        sum(plate(ys) do y
            x * y
        end)
    end
    return out
end

@kernel inner_product(ys, x) = begin
    cells = plate(ys) do y
        x * y
    end
    total = sum(cells)
    return total
end

@kernel composed_product(xs, ys) = begin
    out = plate(xs) do x
        inner_product(ys, x)
    end
    return out
end

@kernel three_levels(groups, scale) = begin
    values = plate(groups) do group
        middle = plate(group) do observations
            inner = plate(observations) do x
                scale * x
            end
            sum(inner)
        end
        sum(middle)
    end
    total = sum(values)
    return total
end

@kernel rectangular(X, scale) = begin
    values = plate(eachcol(X)) do observations
        pointwise = plate(observations) do x
            scale * x
        end
        sum(pointwise)
    end
    total = sum(values)
    return total
end

@kernel nested_axes(groups, scales) = begin
    values = plate(groups) do observations
        cells = plate(observations, scales) do x, s
            x * s
        end
        sum(cells)
    end
    return values
end

@kernel guarded(groups, scale) = begin
    values = plate(groups) do observations
        pointwise = plate(observations) do x
            x >= 0 ? log(x + scale) : -scale * x
        end
        sum(pointwise)
    end
    total = sum(values)
    return total
end

# Work that reads only shared values in a cell holding another plate runs
# once, before the outer loop: `scaled` reads the captured weights and scale.
@kernel shared_cell_work(groups, weights::Vector{Float64}, scale::Float64) = begin
    grouped = plate(groups) do positions
        scaled = scale .* weights
        picked = plate(positions) do position
            scaled[position]
        end
        sum(picked)
    end
    total = sum(grouped)
    return total
end

# A plate read only by `logsumexp` streams its total.
using ReactiveKernels: LogExpFunctions
@kernel streamed_logsumexp(x::Vector{Float64}, scale::Float64) = begin
    scores = plate(x) do value
        scale * value
    end
    return LogExpFunctions.logsumexp(scores)
end

# A broadcast vector is materialized, so `logsumexp` itself reduces it.
@kernel materialized_logsumexp(x::Vector{Float64}, scale::Float64) =
    LogExpFunctions.logsumexp(scale .* x)

# Another function that only shares the name is an ordinary consumer.
module ShadowedFold
using ReactiveKernels
logsumexp(values) = sum(values)
@kernel shadowed_logsumexp(x::Vector{Float64}) = begin
    scores = plate(x) do value
        2 * value
    end
    return logsumexp(scores)
end
end

# A plate loop that runs as a program of its own (`_PlateProgram`) is counted
# in that program's code.
head_count(ex, head) = ex isa ReactiveKernels._PlateProgram ? head_count(ex.ast, head) :
    ex isa Expr ?
    Int(ex.head === head) + sum(x -> head_count(x, head), ex.args; init=0) : 0
# The `if` that selects a plate's variant from its arguments' runtime types
# (`isconcretetype(T) && T <: D` for each authored check).
type_guard(c) = Meta.isexpr(c, :&&) ? all(type_guard, c.args) :
    Meta.isexpr(c, :call, 2) && occursin("isconcretetype", string(c.args[1])) ||
    Meta.isexpr(c, :call, 3) && c.args[1] == GlobalRef(Core, :(<:))
# `for` loops of the program as authored. Since RK 0.1.448 (CHANGELOG 0.1.447,
# "Native plate lowering can select a dimensional loop from runtime type
# evidence while retaining a checked fallback") a plate whose authored checks
# its declared argument types cannot prove lowers to `if <types prove the
# checks> <loops without them> else <checked loop> end`; the fast arm may
# split its loop (direct reads, then a SIMD loop). Count the checked arm.
function checked_arm_loops(ex)
    ex isa ReactiveKernels._PlateProgram && return checked_arm_loops(ex.ast)
    ex isa Expr || return 0
    ex.head === :if && length(ex.args) == 3 && type_guard(ex.args[1]) &&
        return checked_arm_loops(ex.args[3])
    Int(ex.head === :for) + sum(checked_arm_loops, ex.args; init = 0)
end
allocated(k::K, args::Vararg{Any,N}) where {K,N} = @allocated k(args...)
end
