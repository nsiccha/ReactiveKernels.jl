# Precompile workload: cache this package's own authoring, planning, lowering
# and preparation code in the package image, so a fresh process does not
# JIT-compile it on first use. Construction compiles little per-model code
# (`_kernel_eval_definition`); without a workload a fresh process still
# compiled this package code once, and Julia serializes that compilation
# across threads. The workload authors, prepares and calls a small kernel
# with an authored plate, the shape generated programs use, and authored
# `for`/`while` loops, and binds data to a second one.

# A regression with group effects over bound data, for the preparations that
# start from data. The MutatingFunctions extension prepares it further.
const _PRECOMPILE_REGRESSION = :(_precompile_regression(
        coefficients::Vector{Float64}, effects::Vector{Float64}, scale::Float64,
        design::Matrix{Float64}, group::Vector{Int}, observed::Vector{Float64}) = begin
    location = design * coefficients .+ effects[group]
    pointwise = plate(location, observed, scale) do mu, y, sigma
        z = (y - mu) / sigma
        term::Float64 = -0.5 * z * z - log(sigma)
        term
    end
    prior::Float64 = -0.5 * sum(abs2, effects) - scale
    total::Float64 = sum(pointwise) + prior
    return total
end)
_precompile_regression_data() =
    (; design = [1.0 0.5; 1.0 -0.5; 1.0 1.5], group = [1, 2, 1], observed = [0.2, -0.3, 0.9])

@setup_workload begin
    workload_definition = :(_precompile_workload(
            x::Vector{Float64}, a::Float64, b::Float64) = begin
        cells = plate(x, a, b) do value, intercept, slope
            cell::Float64 = intercept + slope * log(value + 1.0)
            cell
        end
        prefix::Vector{Float64} = let
            out = zero(cells)
            acc = 0.0
            for i in eachindex(cells)
                acc = acc + cells[i]
                out[i] = acc
            end
            out
        end
        steps::Int = let
            k = 0
            while k < length(x)
                k = k + 1
            end
            k
        end
        total::Float64 = sum(prefix) + steps
        return total
    end)
    @compile_workload begin
        workload_spec = _kernel_eval_definition(@__MODULE__, workload_definition)
        workload_kernel = Base.invokelatest(prepare, workload_spec)
        Base.invokelatest(workload_kernel, [1.0, 2.0], 0.5, 2.0)
        bound_spec = _kernel_eval_definition(@__MODULE__, _PRECOMPILE_REGRESSION)
        bound_kernel = Base.invokelatest(prepare, bound_spec; bound = _precompile_regression_data())
        Base.invokelatest(bound_kernel, [0.1, 0.2], [0.3, -0.1], 1.5)

        symbols = Set{Symbol}
        bindings = Dict{Symbol,Any}
        # Construction also reaches these methods through runtime dispatch.
        # In Julia 1.10 the workload alone retains their inferred code but
        # can omit the standalone entry points.
        # A `@traceable` method has no ports, so its walk carries no port types.
        for (port_types, scope) in ((bindings, Nothing), (bindings, Symbol), (Nothing, Nothing))
            types = (Expr, Module, symbols, bindings, port_types, String,
                     Vector{Tuple{Symbol,Any,Any}}, symbols, Bool, symbols,
                     IdDict{Any,Dict{Any,KernelSpec}}, scope, Dict{Symbol,Vector{Any}})
            precompile(_kernel_constructed_endpoint, types) || error("no endpoint walk for $types")
        end
        for (f, types) in (
                (_kernel_free_ports, (Symbol, symbols)),
                (_kernel_hygienic_catches, (Float64, symbols)),
                (_kernel_lift_invariant_operands!, (Vector{Any}, Symbol, symbols, symbols, Bool)),
                (_kernel_selection, (KernelSpec, Vector{Symbol}, Vector{Symbol}, Symbol)),
                (_lane_has_macro, (Expr,)),
                (_local_symbols!, (symbols, Symbol)),
                (_metadata_callable, (Symbol, Module, Tuple{})))
            precompile(f, types) || error("no $f method for $types")
        end
    end
end
