# What each census statement means in plain Julia with Distributions.jl.
#
# A program's statements are evaluated literally, in order, as the Julia they
# spell:
#   lhs ~ rhs     one draw:        logpdf(rhs, lhs), which must be one number
#   lhs .~ rhs    a broadcast:     sum(logpdf.(rhs, lhs))
#   a = expr      an assignment
#   @plate for …  the `for` loop it writes
# The right-hand side is evaluated by Julia itself, so `Normal(mvec, s)` is the
# `MethodError` Distributions.jl raises and `Normal.(mvec, s)` is its broadcast.
# Parameter values come from the RKPPL probe's output where it accepted the
# program (so both totals are taken at one point), from `DEFAULTS` otherwise.
#
#   julia --project=<env with Distributions> julia_reference.jl PROBE_OUTPUT [TSV_OUT]
# Set CENSUS_CHECK=1 for a nonzero exit on any mismatch or missing evidence.
# CENSUS_CASES=A01,A02 selects exact case ids for a focused check. The default
# checks the complete census, including cases missing from PROBE_OUTPUT.

module JM
using Distributions, LinearAlgebra
include(joinpath(@__DIR__, "cases.jl"))
include(joinpath(@__DIR__, "probe_records.jl"))

# Stand-ins for the RKPPL-only names a program may use.
logistic(x::Real) = 1 / (1 + exp(-x))
struct LogDensity{F,A}
    f::F
    args::A
end
LogDensity(f, args...) = LogDensity(f, args)
Distributions.logpdf(d::LogDensity, y) = d.f(y, d.args...)
Distributions.logpdf(d::MyNormal, y) = ref_normal(y, d.mu, d.sigma)
# RKPPL's `MvNormalCholesky(mean, L)` is the MvNormal with covariance `L * L'`;
# like `MvNormal`, its mean is a vector of numbers.
MvNormalCholesky(mu::AbstractVector{<:Real}, L::AbstractMatrix{<:Real}) = MvNormal(mu, L * L')
# DataAPI.levels of a plain integer column.
levels(g::AbstractVector) = sort(unique(g))

const ACC = Ref(0.0)
const TERMS = Ref(0)
function tilde(x, d)
    r = logpdf(d, x)
    r isa Real || throw(ArgumentError(string("`~` is one draw, but logpdf(::",
        nameof(typeof(d)), ", ::", typeof(x), ") is a ", typeof(r))))
    TERMS[] += 1
    return r
end
dottilde(x, d) = sum(tilde.(x, d))

function translate(ex)
    ex isa Expr || return ex
    if ex.head === :call && length(ex.args) == 3 && ex.args[1] === :~
        return :(ACC[] += tilde($(ex.args[2]), $(ex.args[3])))
    elseif ex.head === :call && length(ex.args) == 3 && ex.args[1] === :.~
        return :(ACC[] += dottilde($(ex.args[2]), $(ex.args[3])))
    elseif ex.head === :macrocall && ex.args[1] === Symbol("@plate")
        return translate(ex.args[end])
    elseif ex.head === :macrocall && ex.args[1] === Symbol("@scan")
        throw(ArgumentError("@scan is not evaluated here"))
    elseif ex.head in (:block, :for)
        return Expr(ex.head, map(translate, ex.args)...)
    end
    return ex
end

function julia_total(body, env)
    ACC[] = 0.0
    TERMS[] = 0
    bindings = Any[Expr(:(=), k, v) for (k, v) in pairs(env)]
    Core.eval(JM, Expr(:let, Expr(:block, bindings...),
        Expr(:block, translate(body), nothing)))
    return ACC[], TERMS[]
end

const DEFAULTS = (; t = 0.3, a = 0.2, b = -0.4, x = [0.47, -0.04, 0.81],
    mu = [0.1, 0.2, -0.3], z = [0.3, -0.2, 0.1],
    B = [0.47 0.81 0.13; -0.04 -0.38 1.32], w = [0.2, 0.3, 0.5], k = [1, 3, 2],
    theta = [0.47, -0.04, 0.81], v = [[0.4, -0.1], [0.8]], phi = [0.2, 0.3, 0.5],
    P = [0.2 0.5; 0.3 0.1; 0.5 0.4], sx = [0.2, 0.3, 0.5])

errline(e) = string(nameof(typeof(e)), ": ",
    replace(sprint(showerror, e), r"\s+" => " "))

# The runtime category covers invalid constructor/wrapper arguments, not
# arbitrary Julia errors (for example, a missing helper or broadcast method).
function sampling_argument_methoderror(e)
    e isa MethodError || return false
    # These are the census's number-argument constructors and wrappers.
    # UnivariateDistribution is too broad: Categorical accepts a vector.
    return any(f -> e.f === f,
        (Normal, Cauchy, Exponential, Poisson, Bernoulli, truncated, censored))
end

compact(body) = replace(string(Base.remove_linenums!(deepcopy(body))),
    r"\s*\n\s*" => " ; ", r"^quote ; " => "", r"^begin ; " => "", r" ; end$" => "",
    r"#= [^=]* =# ?" => "")

function main(probe_path, tsv_path)
    probe = isempty(probe_path) ? Dict{String,Any}() : read_probe(probe_path)
    selected = selected_case_ids(CASES)
    println("Distributions ", pkgversion(Distributions), ", Julia ", VERSION)
    rows = String[]
    failures = String[]
    push!(rows, join(("id", "program", "rkppl", "rkppl_detail", "julia",
        "julia_detail", "verdict"), '\t'))
    for (args, kw) in CASES
        id, expected, body = args
        id in selected || continue
        p = get(probe, id, Dict{Symbol,Any}(:status => "not run", :matches => String[]))
        inputs = get(kw, :inputs, (;))
        obs = get(kw, :obs, (;))
        jvals = get(kw, :jvals, (;))
        vals = (;)
        value_error = nothing
        if haskey(p, :values)
            try
                vals = parse_probe_values(p[:values], JM)
            catch e
                value_error = "could not read RKPPL's values: " * errline(e)
            end
        end
        jstatus, jdetail, jtotal = "", "", NaN
        julia_argument_refusal = false
        if value_error !== nothing
            # Do not replace an unreadable coordinate record by DEFAULTS: that
            # would compare two different parameter points and could pass.
            jstatus, jdetail = "REFERENCE FAILED", value_error
        elseif p[:status] == "RUNTIME REFUSED" && !haskey(p, :values)
            jstatus, jdetail = "REFERENCE FAILED", "runtime refusal has no recorded constrained point"
        elseif startswith(id, "G") || startswith(id, "E13")
            jstatus, jdetail = "n/a", expected
        elseif id in ("J03", "J04")
            # RKPPL serializes the LKJ factor as a matrix; Distributions uses
            # a Cholesky object. Without a representation adapter, a logpdf
            # MethodError here says nothing about the joint response below it.
            jstatus, jdetail = "n/a", "LKJ factor representation is not adapted by this reference"
        else
            # An evaluated probe supplies the actual point. Defaults are only
            # hypothetical points for admission comparisons without a value;
            # never let them fill a missing binding in an equality check.
            defaults = p[:status] in ("ACCEPTED", "RUNTIME REFUSED") ? (;) : DEFAULTS
            env = merge(defaults, jvals, inputs, obs, vals)
            try
                jtotal, terms = Base.invokelatest(julia_total, body, env)
                jstatus = "VALID"
                jdetail = string("total=", jtotal, " terms=", terms)
            catch e
                e isa LoadError && (e = e.error)
                # A missing binding is a broken reference environment, not
                # evidence that Julia rejects the author's sampling syntax.
                jstatus = e isa UndefVarError ? "REFERENCE FAILED" : "ERROR"
                jdetail = errline(e)
                julia_argument_refusal = sampling_argument_methoderror(e)
            end
        end
        rstatus = p[:status]
        rdetail = rstatus == "ACCEPTED" ?
            string("total=", get(p, :total, NaN), " coords=", get(p, :coords, -1),
                isempty(p[:matches]) ? "" : " matches=" * join(p[:matches], ",")) :
            get(p, :message, "")
        verdict = comparison(p, jstatus, jtotal; julia_argument_refusal)
        comparison_passed(verdict) || push!(failures, id * ": " * verdict)
        println("\n### ", id, " | ", compact(body))
        println("    expected: ", expected)
        println("    rkppl: ", rstatus, " ", rdetail)
        println("    julia: ", jstatus, " ", jdetail)
        println("    verdict: ", verdict)
        push!(rows, tsvrow((id, compact(body), rstatus, rdetail, jstatus, jdetail, verdict)))
    end
    tsv_path === nothing || write(tsv_path, join(rows, '\n') * "\n")
    println("\nDONE ", length(rows) - 1, " cases; ", length(failures),
        " mismatches or incomplete checks")
    if get(ENV, "CENSUS_CHECK", "0") == "1" && !isempty(failures)
        error("census check did not pass:\n" * join(failures, '\n'))
    end
end
end # module

JM.main(get(ARGS, 1, ""), length(ARGS) >= 2 ? ARGS[2] : nothing)
