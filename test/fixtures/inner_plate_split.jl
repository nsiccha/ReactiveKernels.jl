module InnerPlateSplit

using ReactiveKernels

# Instrumentation is a semantic control only.
const calls = Ref(0)
counted_term(y) = (calls[] += 1; log(y + 1.0))
counted_root(y) = (calls[] += 1; sqrt(y))
counted_sum(y) = (calls[] += 1; sum(log1p, y))
counted_pair(y) = (calls[] += 1; (y, y + 1.0))
counted_span(y) = (calls[] += 1; y:(y + 1.0))

@traceable function checked_square(x)
    x > 0 || throw(ArgumentError("positive x required"))
    x * x
end
@kernel factor_error_policy(x::Float64, y::Float64) = begin
    result = checked_square(x) + y
end

# A data-only call beside a live term in one top-level recipe.
@kernel top_level(q::Vector{Float64}, y) = begin
    total::Float64 = sum(y .* q) - counted_sum(y)
end

# Keep a data-only dotted term cached while fusing the live dotted residual.
@kernel dotted_residual(q, t, dose) = begin
    cells = plate(eachindex(t)) do i
        dose[i] .* exp.(-exp(q[1]) .* t[i]) .+ counted_term.(t[i])
    end
    total = sum(sum, cells)
end

# A data-only subexpression inside a cell recipe that also reads a live value.
@kernel mixed(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        d * parameter - exp(parameter) - counted_term(d)
    end
    total::Float64 = sum(pointwise)
end

# The same cell with its live argument's rank declared.
@kernel mixed_typed(q::AbstractVector, y) = begin
    pointwise = plate(y, q) do d, parameter
        d * parameter - exp(parameter) - counted_term(d)
    end
    total::Float64 = sum(pointwise)
end

# A data-bound branch whose taken arm holds the data-only subexpression.
@kernel guarded(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        d > 0 ? counted_term(d) + d * parameter : parameter
    end
    total::Float64 = sum(pointwise)
end

# A branch on a live value: its arm's data-only subexpression is computed for
# every lane at preparation, and the arm reads it where it is taken.
@kernel live_branch(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        parameter > 0 ? counted_term(d) * parameter : parameter
    end
    total::Float64 = sum(pointwise)
end

# A short-circuit operand is not entered either.
@kernel short_circuit(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        parameter * ((parameter > 0) && (counted_term(d) > 1.0))
    end
    total::Float64 = sum(pointwise)
end

# A validity check that reads the live value guards the data-only term, as in
# a count likelihood.
@kernel live_guard(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        (d >= 0) & (parameter > -5) ? d * parameter - counted_term(d) : -Inf
    end
    total::Float64 = sum(pointwise)
end

# A guarded term that throws on a lane whose arm is never taken.
@kernel live_guard_domain(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        (d >= 0) & (parameter > -5) ? parameter * counted_root(d) : 0.0
    end
    total::Float64 = sum(pointwise)
end

# A data-only subexpression that throws on a bound cell an empty live input
# leaves unvisited.
@kernel guarded_domain(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        parameter * counted_root(d)
    end
    total::Float64 = sum(pointwise)
end

# The shape of a count likelihood's normalizer: a data-only difference of
# data-only terms beside the live terms.
@kernel nested(q, y, n) = begin
    pointwise = plate(y, n, q) do d, m, parameter
        counted_term(m) - counted_term(d) - d * log1p(exp(parameter)) +
            (m - d) * parameter
    end
    total::Float64 = sum(pointwise)
end

# The endpoint is inlined into a let inside the outer branch; its retained
# arm graph, rather than those let-local spellings, supplies dependencies.
@kernel endpoint(scale::Float64) = begin
    value(d::Float64)::Float64 = begin
        live = scale + 1.0
        shifted = d + 1.0
        live > 0 ? live * d - counted_term(shifted) : 0.0
    end
end
@kernel guarded_endpoint(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        parameter > -0.5 ? endpoint(parameter).value(d) : 0.0
    end
    total::Float64 = sum(pointwise)
end

@kernel compound_endpoint(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        parameter > 0 ? counted_term(d) + endpoint(parameter).value(d) : parameter
    end
    total::Float64 = sum(pointwise)
end

@kernel domain_endpoint(scale::Float64) = begin
    value(d::Float64)::Float64 = begin
        valid = d >= 0
        valid ? scale * counted_root(d) : 0.0
    end
end
@kernel guarded_domain_endpoint(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        parameter > 0 ? domain_endpoint(parameter).value(d) : 0.0
    end
    total::Float64 = sum(pointwise)
end

# The throwing call sits under a second live guard inside the endpoint, so
# refusing its speculation records a key nested in the outer arm's.
@kernel nested_domain_endpoint(scale::Float64) = begin
    value(d::Float64)::Float64 = begin
        live = scale + 1.0
        live > 1.5 ? live * counted_root(d) : live
    end
end
@kernel guarded_nested_domain(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        parameter > 0 ? nested_domain_endpoint(parameter).value(d) : 0.0
    end
    total::Float64 = sum(pointwise)
end

@kernel sequential_arm(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        if parameter > 0
            live = parameter + 1.0
            transformed = counted_term(d)
            live * transformed
        else
            parameter
        end
    end
    total::Float64 = sum(pointwise)
end

# The arm binds an endpoint with a written number beside a live value. The
# number feeds a data-only computation, and the live part reads it too.
counted_shift(y, shape) = (calls[] += 1; log(y + shape))
@kernel written_endpoint(shape::Float64, scale::Float64) = begin
    value(d::Float64)::Float64 = scale * shape - counted_shift(d, shape)
end
@kernel written_number_arm(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        parameter > -0.5 ? written_endpoint(; shape = 3.0, scale = parameter).value(d) : 0.0
    end
    total::Float64 = sum(pointwise)
end

# A range is no cache value, so the arm keeps its producer.
@kernel uncacheable_arm(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        if parameter > 0
            span = counted_span(d)
            parameter * first(span) + last(span)
        else
            parameter
        end
    end
    total::Float64 = sum(pointwise)
end

# A tuple is cached by its fields (todo 0r1g1v3), speculatively over every lane.
@kernel record_arm(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        if parameter > 0
            pair = counted_pair(d)
            parameter * pair[1] + pair[2]
        else
            parameter
        end
    end
    total::Float64 = sum(pointwise)
end

@kernel throwing_arm(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        if parameter > 0
            transformed = counted_root(d)
            parameter * transformed
        else
            parameter
        end
    end
    total::Float64 = sum(pointwise)
end

# Outside a plate: a scalar validity check that reads the live value guards a
# data-only term, as a count likelihood's normalizer is guarded.
@kernel top_live_guard(q::Float64, y::Float64) = begin
    total::Float64 = (y >= 0) & (q > -5) ? y * q - counted_term(y) : -Inf
end

# The same guard over a data-only term that throws where the arm is not taken.
@kernel top_live_guard_domain(q::Float64, y::Float64) = begin
    total::Float64 = (y >= 0) & (q > -5) ? q * counted_root(y) : 0.0
end

# Two independent arm nodes, only one of which throws on negative data.
@kernel top_two_nodes(q::Float64, y::Float64, n::Float64) = begin
    total::Float64 = q > 0 ? q * counted_root(y) + counted_term(n) : q
end

# A bound scalar beside a live array, as a law's shared degrees of freedom:
# its normalizer, behind a data-only branch, is one value every cell reads.
@kernel shared_scalar(q, nu) = begin
    pointwise = plate(q, nu) do parameter, df
        normalizer = df == Inf ? 0.0 : counted_term(df)
        normalizer - log1p(parameter^2 / df)
    end
    total::Float64 = sum(pointwise)
end

# A data-only factor that is infinite where its arm is not taken.
@kernel top_nonfinite_factor(q::Float64, y::Float64) = begin
    total::Float64 = q > 0 ? q * counted_term(y) : 0.0
end

# An endpoint arm graph outside a plate.
@kernel top_guarded_endpoint(q::Float64, y::Float64) = begin
    total::Float64 = q > -0.5 ? endpoint(q).value(y) : 0.0
end

@kernel data_result_arm(q, y) = begin
    pointwise = plate(y, q) do d, parameter
        if parameter > 0
            live = parameter + 1.0
            result = fill(d, 2)
            result
        else
            fill(parameter, 2)
        end
    end
    total::Float64 = sum(sum, pointwise)
end

end
