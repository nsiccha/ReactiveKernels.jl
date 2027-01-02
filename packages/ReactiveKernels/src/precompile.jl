# Precompile workload: cache this package's own authoring, planning, lowering
# and preparation code in the package image, so a fresh process does not
# JIT-compile it on first use. Construction compiles little per-model code
# (`_kernel_eval_definition`); without a workload a fresh process still
# compiled this package code once, and Julia serializes that compilation
# across threads. The workload authors, prepares and calls a small kernel
# with an authored plate, the shape generated programs use, and authored
# `for`/`while` loops, binds data to a second one, and prints and runs a method.

# A regression with group effects over bound data, for the preparations that
# start from data. The MutatingFunctions extension prepares it further.
# The first plate is a plain normal regression, which takes the stored fit, and
# keeps no other term for that. `log(y)` in the second plate, `log(observed[i])`
# in the loop and the branch on `trials` read bound data alone. Each kind is
# computed at binding by code of its own, which the first model with such a term
# would otherwise compile in every process: about 1 to 4 s on Julia 1.10.
const _PRECOMPILE_REGRESSION = :(_precompile_regression(
        coefficients::Vector{Float64}, effects::Vector{Float64}, scale::Float64,
        design::Matrix{Float64}, group::Vector{Int}, observed::Vector{Float64},
        trials::Int) = begin
    location = design * coefficients .+ effects[group]
    pointwise = plate(location, observed, scale) do mu, y, sigma
        z = (y - mu) / sigma
        term::Float64 = -0.5 * z * z - log(sigma)
        term
    end
    likelihood::Float64 = sum(pointwise)
    skewed = plate(observed, scale) do y, sigma
        z = log(y) / sigma
        part::Float64 = -0.5 * z * z - log(y)
        part
    end
    prior::Float64 = -0.5 * sum(abs2, effects) - scale
    jacobian::Float64 = begin
        sums = 0.0
        for i in eachindex(observed)
            sums -= scale * log(observed[i])
        end
        sums
    end
    constant::Float64 = begin
        weight = scale
        if trials > 0
            weight = weight * log(trials + 1.0)
        end
        weight
    end
    total::Float64 = likelihood + sum(skewed) + prior + jacobian + constant
    return total
end)
_precompile_regression_data() =
    (; design = [1.0 0.5; 1.0 -0.5; 1.0 1.5], group = [1, 2, 1], observed = [0.2, 0.3, 0.9], trials = 2)

function _precompile_procedure(kernel)
    P = Procedures
    forces = KernelCallee(kernel; have = (:q, :s), want = (:energy, :force))
    halved, added = P.FunctionCallee(:halved, x -> x / 2), P.FunctionCallee(:added, +)
    p = P.Procedure(:_precompile_steps;
        inputs = [:start => Matrix{Float64}, :s => Vector{Float64}, :n => Int, :flip => Bool],
        outputs = (:q, :total),
        body = [P.Literal(:total, 0.0), P.Copy(:q, :start),
            P.Repeat(:n, [P.ReadSlice(:column, :q, :k; dimension = 2), P.Call((:energy, :force), forces, (:column, :s)),
                P.If(:flip, [P.Call(:part, halved, :energy)], [P.Assign(:part, :energy)]),
                P.Call(:total, added, (:total, :part)), P.ReplaceSlice(:q, :q, :k, :force; dimension = 2)]; index = :k)])
    P.liveness(p)
    p = P.update_in_place(p)
    P.julia_function(p)
    # Whether its code compares arrays, as each method for a device is prepared.
    ProceduresDevice._compared(p, NamedTuple(), ())
    sprint(show, MIME("text/plain"), p)
    run = prepare(KernelSpec(p))
    Base.invokelatest(run, [1.0 2.0; 3.0 4.0], [1.0, 2.0], 2, true)
    nothing
end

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

        # A method in the structured form, from its kernel to its printed Julia.
        workload_forces = _kernel_eval_definition(@__MODULE__, :(_precompile_forces(
                q::Vector{Float64}, s::Vector{Float64}) = begin
            force = -s .* q
            energy = -sum(q .* force)
            return energy, force
        end))
        Base.invokelatest(_precompile_procedure, workload_forces)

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
