# Census of `@rkppl` sampling-statement forms (todo 09chm7e of
# ReactiveKernels:wren:tilde-broadcast, 2026-11-30).
#
# Each case lowers one program through the user-facing path
# `(@rkppl begin … end)(; inputs...) | (; observations...)`, and reports
#   REFUSED   with the first line of the error, or
#   ACCEPTED  with the coordinates it declared and the prior and likelihood it
#             evaluates at a fixed point, compared against hand-written
#             reference densities that name each candidate meaning.
# This records what the lowering does today. `julia_reference.jl` compares the
# results; CENSUS_CHECK=1 there fails on mismatches or missing evidence.
# A runtime sampling-argument refusal additionally records its actual point
# and requires the typed exception's exact throwing guard Method. Old logs
# without that evidence remain build/evaluation failures.
#
#   julia --project=<env with ReactiveKernelsPPL> probes.jl [GROUPS]
# GROUPS is a comma list of case-id prefixes (default: all), e.g. `A,B`.
# CENSUS_CASES optionally restricts that selection to exact comma-separated ids.

import ReactiveKernelsPPL as RKP
import ReactiveKernels as RK

module Probe
import ReactiveKernelsPPL as RKP
import ReactiveKernels as RK
using ReactiveKernelsPPL: @rkppl, build_kernel, prepare_query, constrain, LogDensity,
    coordinate_names
using ReactiveKernels: @kernel
using LinearAlgebra

include(joinpath(@__DIR__, "cases.jl"))
include(joinpath(@__DIR__, "probe_records.jl"))
RKP.sampling_logdensity(d::MyNormal, y) = ref_normal(y, d.mu, d.sigma)

errline(e) = string(nameof(typeof(e)), ": ",
    replace(sprint(showerror, e), r"\s+" => " "))

const TOTALS = Dict{String,Float64}()
const LOWER_ONLY = get(ENV, "CENSUS_LOWER_ONLY", "0") == "1"

function sampling_argument_refusal(e, bt)
    isdefined(RKP, :_one_distribution_argument) || return false
    guard = getfield(RKP, :_one_distribution_argument)
    hasmethod(guard, Tuple{Any,Symbol}) || return false
    return runtime_argument_refusal(e, bt, RKP.ContractValidationError,
        which(guard, Tuple{Any,Symbol}))
end

compact(body) = replace(string(Base.remove_linenums!(deepcopy(body))),
    r"\s*\n\s*" => " ; ", r"^quote ; " => "", r" ; end$" => "",
    r"#= [^=]* =# ?" => "")

function run_case(id, julia, body; inputs = (;), obs = (;), refs = (), same = nothing,
        jvals = (;), discrete = (;))
    println("\n### ", id, " | ", compact(body))
    println("    julia: ", julia)
    plan = try
        model = Core.eval(Probe, :(@rkppl $body))
        Base.invokelatest(|, Base.invokelatest(model; inputs...), obs)
    catch e
        println("    REFUSED (lowering) ", errline(e))
        return
    end
    if LOWER_ONLY
        # Light mode: no kernel is built and no density evaluated. Reports what
        # lowering and structural validation accept, and the declarations the
        # plan holds (their family and arguments as lowered).
        try
            Base.invokelatest(RKP.validate_plan, plan)
            println("    LOWERED (validated; no kernel built)")
        catch e
            println("    LOWERED, REFUSED (validation) ", errline(e))
        end
        for field in (:array_parameters, :parameters, :plate_parameters,
                :vector_parameters, :factors, :external_observations)
            for p in getfield(plan, field)
                println("      ", field, ": ", replace(repr(p), r"\s+" => " "))
            end
        end
        for r in plan.responses
            println("      responses: ", replace(repr(r), r"\s+" => " "))
        end
        isempty(plan.cell_latents) || println("      cell_latents: ", plan.cell_latents)
        isempty(plan.conditioned) || println("      conditioned: ", sort!(collect(plan.conditioned)))
        return
    end
    query_phase = nothing
    try
        built = Base.invokelatest(build_kernel, plan)
        n = built.layout.total
        u = Float64[0.3 + 0.17 * i * (isodd(i) ? 1 : -1) for i in 1:n]
        vals = Base.invokelatest(constrain, built.layout, u, discrete)
        # Runtime refusals must be compared at this actual point too, even
        # when no density can be produced. A truncated run is still incomplete.
        println("    VALUES ", id, " ", repr(vals))
        query_args = isempty(discrete) ? (u,) : (u, discrete)
        prior_query = Base.invokelatest(prepare_query, built, plan, :prior)
        likelihood_query = Base.invokelatest(prepare_query, built, plan, :likelihood)
        query_phase = :prior
        prior = Base.invokelatest(prior_query, query_args...)
        query_phase = :likelihood
        lik = Base.invokelatest(likelihood_query, query_args...)
        query_phase = nothing
        total = prior + lik
        TOTALS[id] = total
        println("    ACCEPTED coords=", n, " names=", collect(coordinate_names(built.layout)))
        println("    values=", vals)
        println("    prior=", prior, " likelihood=", lik, " total=", total)
        for (name, f) in refs
            r = try
                f(vals)
            catch e
                string("n/a (", nameof(typeof(e)), ")")
            end
            hit = r isa Number && isapprox(r, total; rtol = 1e-8, atol = 1e-8)
            println("    ref[", name, "] = ", r, hit ? "   <== MATCH" : "")
        end
        if same !== nothing && haskey(TOTALS, same)
            println("    same total as ", same, "? ",
                isapprox(TOTALS[same], total; rtol = 1e-8, atol = 1e-8),
                " (", TOTALS[same], ")")
        end
    catch e
        bt = catch_backtrace()
        if query_phase in (:prior, :likelihood) && sampling_argument_refusal(e, bt)
            println("    REFUSED (runtime sampling argument; query=", query_phase,
                ") ", errline(e))
        else
            println("    ACCEPTED at lowering, FAILED at build/evaluation ", errline(e))
        end
    end
    return
end

function main(groups)
    println("RKPPL ", pkgversion(RKP), " at ", pkgdir(RKP))
    println("RK    ", pkgversion(RK), " at ", pkgdir(RK))
    println("Julia ", VERSION)
    # Groups run in the order given, each case once.
    selected = selected_case_ids(CASES)
    done = Set{String}()
    for g in (isempty(groups) ? [""] : groups), (args, kw) in CASES
        id = args[1]
        id in selected || continue
        startswith(id, g) && !(id in done) || continue
        push!(done, id)
        run_case(args...; kw...)
        flush(stdout)
    end
    println("\nRAN ", length(done), " of ", length(CASES), " cases")
    println("\nDONE ", length(CASES), " cases defined")
end
end # module

Probe.main(isempty(ARGS) ? String[] : String.(split(ARGS[1], ',')))
