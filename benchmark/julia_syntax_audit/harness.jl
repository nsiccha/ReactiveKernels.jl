# Julia-syntax audit harness: a model-scope expression is evaluated by RKPPL
# and by plain Julia on the same operands, and the two outcomes are compared.
#
#   julia --project=<env> benchmark/julia_syntax_audit/run.jl <group> [limit]
#
# A row's class:
#   same        both give the same value (shape and entries)
#   DIFFERENT   both give a value and the values differ: a silent departure
#   ACCEPTS     Julia rejects the form and RKPPL gives a value: a departure
#   refuse      both reject it (the RKPPL stage is recorded)
#   unsupported Julia gives a value and RKPPL refuses: a limitation
using ReactiveKernelsPPL, LinearAlgebra, Statistics
# The package RKPPL itself loads: the probe environment need not name it.
const LogExpFunctions = ReactiveKernelsPPL.LogExpFunctions

const DATA = (;
    a = 1.5, b = -0.7, n = 3, k = 2,
    v = [0.5, 1.5, 2.5], w = [1.0, -2.0, 0.25],
    M = [2.0 0.5 0.0; 0.5 3.0 1.0; 0.0 1.0 4.0],
    X = [1.0 2.0; 3.0 4.0; 5.0 6.0], c2 = [0.3, -0.4],
    iv = [1, 2, 3], bv = [true, false, true],
)

const SAMPLED = (
    t = :(t ~ Normal(0, 1)),
    z = :(z[1:3] .~ Normal.(0, 1)),
    B = :(B[1:3, 1:3] .~ Normal.(0, 1)),
)

_mentions(ex, name::Symbol) = ex === name ||
    (ex isa Expr && any(a -> _mentions(a, name), ex.args))

function _model(ex)
    statements = Any[SAMPLED.t]
    _mentions(ex, :z) && push!(statements, SAMPLED.z)
    _mentions(ex, :B) && push!(statements, SAMPLED.B)
    push!(statements, :(out = $ex))
    return Expr(:block, statements...)
end

# Positive, distinct coordinates: `log`, `sqrt` and `^` stay in their domains.
_coordinates(n) = [0.4 + 0.3 * i + 0.05 * i^2 for i in 1:n]

struct Outcome
    ok::Bool
    value::Any
    stage::Symbol
    message::String
end

_short(e) = first(replace(sprint(showerror, e), '\n' => ' ', '\t' => ' '), 260)

function rk_outcome(ex; data = DATA, lower_with = data)
    stage = :lower
    try
        model = _model(ex)
        plan = lower_rkppl(model, lower_with; conditioned = (), mod = Main)
        stage = :bind
        bound = bind_data(plan, data)
        stage = :build
        built = build_kernel(bound)
        u = _coordinates(built.layout.total)
        stage = :query
        names = Symbol[:t]
        _mentions(ex, :z) && push!(names, :z)
        _mentions(ex, :B) && push!(names, :B)
        # A tuple of names selects their values; one name gives its value alone.
        sampled = NamedTuple{Tuple(names)}(Tuple(
            deepcopy(prepare_query(built, bound, (name,))(u)) for name in names))
        q = prepare_query(built, bound, (:out,))
        stage = :eval
        value = q(u)
        return Outcome(true, (deepcopy(value), sampled), :eval, "")
    catch e
        return Outcome(false, nothing, stage, string(nameof(typeof(e)), ": ", _short(e)))
    end
end

function julia_outcome(ex, env::NamedTuple)
    m = Module()
    Core.eval(m, :(using LinearAlgebra, Statistics))
    for f in (:logistic, :logaddexp, :log1pexp, :logsumexp, :logit)
        Core.eval(m, :(const $f = $(getfield(LogExpFunctions, f))))
    end
    for (name, value) in pairs(env)
        Core.eval(m, :(const $name = $(QuoteNode(value))))
    end
    try
        return Outcome(true, Core.eval(m, ex), :eval, "")
    catch e
        e isa LoadError && (e = e.error)
        return Outcome(false, nothing, :eval, string(nameof(typeof(e)), ": ", _short(e)))
    end
end

_shape(x::Number) = "scalar"
_shape(x::AbstractArray) = string(join(size(x), "x"), ndims(x) == 1 ? " vector" :
    ndims(x) == 2 ? " matrix" : " array")
_shape(x) = string(nameof(typeof(x)))

_show(x) = first(replace(repr(x; context = :compact => true), '\n' => ' '), 110)

function _same(x, y)
    (x isa Number) == (y isa Number) || return false
    x isa Number && return isequal(x, y) || isapprox(x, y; rtol = 1e-10, atol = 1e-12, nans = true)
    x isa AbstractArray && y isa AbstractArray || return isequal(x, y)
    size(x) == size(y) || return false
    eltype(x) <: Number && eltype(y) <: Number || return isequal(x, y)
    return isapprox(collect(x), collect(y); rtol = 1e-10, atol = 1e-12, nans = true)
end

_kind(x::Bool) = "Bool"
_kind(x::Integer) = "Int"
_kind(x::Real) = "Real"
_kind(x::AbstractArray) = _kind_el(eltype(x))
_kind(x) = "other"
_kind_el(::Type{Bool}) = "Bool"
_kind_el(::Type{<:Integer}) = "Int"
_kind_el(::Type{<:Real}) = "Real"
_kind_el(::Type) = "other"

function probe(ex; lower_with = DATA)
    rk = rk_outcome(ex; lower_with)
    env = rk.ok ? merge(DATA, rk.value[2]) :
        merge(DATA, (; t = 0.75, z = [1.2, 1.75, 2.4],
            B = [0.75 2.4 4.95; 1.2 3.15 6.0; 1.75 4.0 7.15]))
    jl = julia_outcome(ex, env)
    class, note = if rk.ok && jl.ok
        value = rk.value[1]
        if _same(value, jl.value)
            _kind(value) == _kind(jl.value) ? ("same", "") :
                ("same", "element kind $(_kind(value)) in RKPPL, $(_kind(jl.value)) in Julia")
        else
            ("DIFFERENT", "")
        end
    elseif rk.ok
        ("ACCEPTS", "")
    elseif jl.ok
        ("unsupported", "")
    else
        ("refuse", "")
    end
    return (; expr = replace(string(ex), r"\s*\n\s*" => " "), class, note,
        julia = jl.ok ? string(_shape(jl.value), " ", _show(jl.value)) : jl.message,
        rkppl = rk.ok ? string(_shape(rk.value[1]), " ", _show(rk.value[1])) :
            string("[", rk.stage, "] ", rk.message))
end

function run_group(name::AbstractString, forms; limit = typemax(Int), lower_with = DATA,
        out = joinpath(@__DIR__, "results", "$name.tsv"))
    mkpath(dirname(out))
    rows = NamedTuple[]
    started = time()
    open(out, "w") do io
        println(io, join(("class", "expr", "julia", "rkppl", "note"), '\t'))
        for (i, ex) in enumerate(forms)
            i > limit && break
            row = probe(ex isa AbstractString ? Meta.parse(ex) : ex; lower_with)
            push!(rows, row)
            println(io, join((row.class, row.expr, row.julia, row.rkppl, row.note), '\t'))
            flush(io)
            println(rpad(row.class, 12), row.expr, row.class in ("same", "refuse") ? "" :
                string("\n    julia: ", row.julia, "\n    rkppl: ", row.rkppl))
        end
    end
    counts = Dict{String,Int}()
    for row in rows
        counts[row.class] = get(counts, row.class, 0) + 1
    end
    println("GROUP ", name, " forms=", length(rows), " seconds=", round(time() - started; digits = 1),
        " ", join(("$k=$v" for (k, v) in sort!(collect(counts))), " "))
    return rows
end
