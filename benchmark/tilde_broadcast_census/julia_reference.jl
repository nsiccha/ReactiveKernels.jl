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

module JM
using Distributions, LinearAlgebra
include(joinpath(@__DIR__, "cases.jl"))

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
    first(replace(sprint(showerror, e), r"\s+" => " "), 300))

# The RKPPL probe's outcome per case id.
function read_probe(path)
    out = Dict{String,Any}()
    id = ""
    for line in eachline(path)
        m = match(r"^### (\S+) \|", line)
        if m !== nothing
            id = String(m.captures[1])
            out[id] = Dict{Symbol,Any}(:status => "not run", :matches => String[])
            continue
        end
        isempty(id) && continue
        d = out[id]
        if (m = match(r"^    REFUSED \(lowering\) (.*)$", line)) !== nothing
            d[:status] = "REFUSED"
            d[:message] = String(m.captures[1])
        elseif (m = match(r"^    ACCEPTED coords=(\d+) names=(.*)$", line)) !== nothing
            d[:status] = "ACCEPTED"
            d[:coords] = parse(Int, m.captures[1])
            d[:names] = String(m.captures[2])
        elseif (m = match(r"^    ACCEPTED at lowering, FAILED at build/evaluation (.*)$", line)) !== nothing
            d[:status] = "LOWERED, FAILED LATER"
            d[:message] = String(m.captures[1])
        elseif (m = match(r"^    VALUES \S+ (.*)$", line)) !== nothing
            d[:values] = String(m.captures[1])
        elseif (m = match(r"^    prior=(\S+) likelihood=(\S+) total=(\S+)$", line)) !== nothing
            d[:prior] = parse(Float64, m.captures[1])
            d[:likelihood] = parse(Float64, m.captures[2])
            d[:total] = parse(Float64, m.captures[3])
        elseif (m = match(r"^    ref\[(.*)\] = .*<== MATCH$", line)) !== nothing
            push!(d[:matches], String(m.captures[1]))
        end
    end
    return out
end

compact(body) = replace(string(Base.remove_linenums!(deepcopy(body))),
    r"\s*\n\s*" => " ; ", r"^quote ; " => "", r"^begin ; " => "", r" ; end$" => "",
    r"#= [^=]* =# ?" => "")

function main(probe_path, tsv_path)
    probe = isfile(probe_path) ? read_probe(probe_path) : Dict{String,Any}()
    println("Distributions ", pkgversion(Distributions), ", Julia ", VERSION)
    rows = String[]
    push!(rows, join(("id", "program", "rkppl", "rkppl_detail", "julia",
        "julia_detail", "verdict"), '\t'))
    for (args, kw) in CASES
        id, expected, body = args
        p = get(probe, id, Dict{Symbol,Any}(:status => "not run", :matches => String[]))
        inputs = get(kw, :inputs, (;))
        obs = get(kw, :obs, (;))
        jvals = get(kw, :jvals, (;))
        vals = (;)
        if haskey(p, :values)
            vals = try
                Core.eval(JM, Meta.parse(p[:values]))
            catch e
                println("  (", id, ": could not read RKPPL's values: ", errline(e), ")")
                (;)
            end
        end
        env = merge(DEFAULTS, jvals, inputs, obs, vals)
        jstatus, jdetail, jtotal = "", "", NaN
        if startswith(id, "G") || startswith(id, "E13")
            jstatus, jdetail = "n/a", expected
        else
            try
                jtotal, terms = Base.invokelatest(julia_total, body, env)
                jstatus = "VALID"
                jdetail = string("total=", jtotal, " terms=", terms)
            catch e
                e isa LoadError && (e = e.error)
                jstatus = "ERROR"
                jdetail = errline(e)
            end
        end
        rstatus = p[:status]
        rdetail = rstatus == "ACCEPTED" ?
            string("total=", get(p, :total, NaN), " coords=", get(p, :coords, -1),
                isempty(p[:matches]) ? "" : " matches=" * join(p[:matches], ",")) :
            get(p, :message, "")
        verdict = if rstatus == "not run" || jstatus == "n/a"
            "-"
        elseif rstatus == "ACCEPTED" && jstatus == "VALID"
            isapprox(p[:total], jtotal; rtol = 1e-8, atol = 1e-8) ? "agree" :
                "DIFFERENT VALUE"
        elseif rstatus == "ACCEPTED" && jstatus == "ERROR"
            "RKPPL ACCEPTS WHAT JULIA REJECTS"
        elseif jstatus == "VALID"
            "RKPPL REFUSES VALID JULIA"
        else
            "both refuse"
        end
        println("\n### ", id, " | ", compact(body))
        println("    expected: ", expected)
        println("    rkppl: ", rstatus, " ", rdetail)
        println("    julia: ", jstatus, " ", jdetail)
        println("    verdict: ", verdict)
        push!(rows, join((id, compact(body), rstatus, rdetail, jstatus, jdetail,
            verdict), '\t'))
    end
    tsv_path === nothing || write(tsv_path, join(rows, '\n') * "\n")
    println("\nDONE ", length(CASES), " cases")
end
end # module

JM.main(get(ARGS, 1, ""), length(ARGS) >= 2 ? ARGS[2] : nothing)
