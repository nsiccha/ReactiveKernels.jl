# The forms of `run.jl` in the positions where RKPPL reads a value's shape: an
# observation's location (inline and through a named definition), a scalar and
# an array prior's location, and a `@plate` cell (inline and named).
#
#   julia --project=<env> benchmark/julia_syntax_audit/positions.jl <position>[,<position>...] [limit]
#
# Julia's meaning of each statement, with `nl` the Normal log density:
#   y .~ Normal.(e, s)       e broadcasts to exactly y's axes: sum(nl.(y, e, s))
#   q ~ Normal(e, 1)         e a number: nl(q, e, 1); anything else is a MethodError
#   q[1:3] .~ Normal.(e, 1)  e broadcasts to exactly q's axes: sum(nl.(q, e, 1))
#   y[i] ~ Normal(sum(c), s) c the cell's value for index i, whatever Julia gives
# An incompatible shape scores as `shape` on refusal, `wide` if RKPPL scores
# the expanded broadcast, and DIFFERENT for any other accepted result.
include(joinpath(@__DIR__, "harness.jl"))

const Y = [0.1, 0.4, -0.3]
const S = 0.8
const PDATA = merge(DATA, (; y = Y, s = S))
nl(x, m, s) = -0.5 * log(2π) - log(s) - 0.5 * ((x - m) / s)^2

const LEFT = (:a, :v, :M, :X, :t, :z, :B)
const RIGHT = (:b, :w, :M, :c2, :t, :z, :B)
binary(ops) = Any[Expr(:call, op, l, r) for op in ops for l in LEFT for r in RIGHT]
dotted(ops) = Any[Expr(:call, Symbol(".", op), l, r) for op in ops for l in LEFT for r in RIGHT]
unary(fns) = Any[Expr(:call, f, x) for f in fns for x in LEFT]
unary_dotted(fns) = Any[Expr(:., f, Expr(:tuple, x)) for f in fns for x in LEFT]

function special()
    text = read(joinpath(@__DIR__, "run.jl"), String)
    block = match(r"const SPECIAL = split\(\"\"\"\n(.*?)\n\"\"\", '\\n'; keepempty = false\)"s, text)
    block === nothing && error("the SPECIAL list of run.jl was not found")
    forms = Any[]
    swap(ex) = ex === :a ? :t : ex === :v ? :z : ex === :M ? :B :
        ex isa Expr ? Expr(ex.head, map(swap, ex.args)...) : ex
    for line in split(block.captures[1], '\n'; keepempty = false)
        ex = Meta.parse(replace(line, "\\\\" => "\\"))
        push!(forms, ex)
        sampled = swap(ex)
        sampled == ex || push!(forms, sampled)
    end
    forms
end

# A plate cell takes seconds to build: its forms are a subset.
const CELL_LEFT = (:a, :v, :M, :t, :z)
const CELL_RIGHT = (:b, :w, :M, :t, :z)
cell_forms() = vcat(
    Any[Expr(:call, op, l, r) for op in (:+, :-, :*, :/, :^, :(==), :<) for l in CELL_LEFT for r in CELL_RIGHT],
    Any[Expr(:call, Symbol(".", op), l, r) for op in (:+, :*, :^) for l in CELL_LEFT for r in CELL_RIGHT],
    Any[Expr(:call, f, x) for f in (:exp, :log, :sqrt, :abs, :logistic, :sum, :length, :first, :-, :cumsum)
        for x in CELL_LEFT],
    Any[Expr(:., f, Expr(:tuple, x)) for f in (:exp, :log) for x in CELL_LEFT])

forms(position::Symbol) = position in (:plate_cell, :named_plate_cell) ? cell_forms() : forms()
forms() = vcat(binary((:+, :-, :*, :/, :\, :^, :(==), :<)), dotted((:+, :*, :/, :^)),
    unary((:exp, :log, :sqrt, :abs, :log1p, :tanh, :logistic, :sin, :abs2, :inv, :-, :sum,
        :mean, :maximum, :length, :prod, :cumsum, :norm, :transpose, :adjoint, :vec, :first,
        :diff)),
    unary_dotted((:exp, :log, :sqrt, :abs, :logistic)), special())

# In a cell, a vector operand is its entry and a matrix operand its row.
function cell(ex)
    ex in (:v, :w, :z, :iv, :bv) && return :($ex[i])
    ex in (:M, :B, :X) && return :($ex[i, :])
    ex isa Expr && return Expr(ex.head, map(cell, ex.args)...)
    return ex
end

_plate(body...) = Expr(:macrocall, Symbol("@plate"), LineNumberNode(0),
    Expr(:for, :(i = 1:n), Expr(:block, body...)))

function position_model(ex, position::Symbol)
    statements = Any[SAMPLED.t]
    _mentions(ex, :z) && push!(statements, SAMPLED.z)
    _mentions(ex, :B) && push!(statements, SAMPLED.B)
    if position === :observation
        push!(statements, :(y .~ Normal.($ex, s)))
    elseif position === :named_observation
        push!(statements, :(loc = $ex), :(y .~ Normal.(loc, s)))
    elseif position === :scalar_prior
        push!(statements, :(q ~ Normal($ex, 1)))
    elseif position === :array_prior
        push!(statements, :(q[1:3] .~ Normal.($ex, 1)))
    elseif position === :plate_cell
        push!(statements, _plate(:(y[i] ~ Normal(sum($(cell(ex))), s))))
    elseif position === :named_plate_cell
        push!(statements, _plate(:(r[i] = $(cell(ex))), :(y[i] ~ Normal(sum(r[i]), s))))
    else
        error("unknown position $position")
    end
    Expr(:block, statements...)
end

_real(x) = x isa Real

# Decision 0ydpxx9 allows singleton expansion and rejects extra result axes.
function _fits_location(lhs, x)
    _real(x) && return true
    x isa AbstractArray{<:Real} || return false
    try
        return Base.Broadcast.combine_axes(lhs, x) == axes(lhs)
    catch err
        err isa DimensionMismatch || rethrow()
        return false
    end
end

_same_score(x, y) = isapprox(x, y; rtol = 1e-9, atol = 1e-10, nans = true)

# Julia's meaning: (:value, log density), (:refuse, why) or (:shape, why).
function expected(ex, position::Symbol, env)
    standard = 0.0
    for name in (:t, :z, :B)
        (name === :t || _mentions(ex, name)) || continue
        standard += sum(x -> nl(x, 0, 1), env[name])
    end
    if position in (:plate_cell, :named_plate_cell)
        total = 0.0
        for i in 1:3
            jl = julia_outcome(:(sum($(cell(ex)))), merge(env, (; i)))
            jl.ok || return (:refuse, jl.message)
            _real(jl.value) || return (:refuse, "sum of the cell is a $(typeof(jl.value)), no location")
            total += nl(Y[i], jl.value, S)
        end
        return (:value, total)
    end
    jl = julia_outcome(ex, env)
    jl.ok || return (:refuse, jl.message)
    e = jl.value
    if position in (:observation, :named_observation)
        _fits_location(Y, e) && return (:value, sum(nl.(Y, e, S)))
    elseif position === :scalar_prior
        _real(e) && return (:value, standard + nl(env.q, e, 1))
        return (:refuse, "Normal($(_shape(e)), 1) has no method")
    elseif position === :array_prior
        _fits_location(env.q, e) && return (:value, standard + sum(nl.(env.q, e, 1)))
    end
    # Keep Julia's score for identifying a broadcast that expands the left side.
    wide = try
        position === :array_prior ? standard + sum(nl.(env.q, e, 1)) : sum(nl.(Y, e, S))
    catch
        nothing
    end
    return (:shape, string("the value is a ", _shape(e), " of ", eltype(e isa AbstractArray ? e : [e]),
        wide isa Real ? string("; Julia's broadcast of the scoring sums to ", round(wide; sigdigits = 10)) : ""),
        wide)
end

function probe_position(ex, position::Symbol)
    stage = :lower
    names = Symbol[:t]
    _mentions(ex, :z) && push!(names, :z)
    _mentions(ex, :B) && push!(names, :B)
    position === :scalar_prior && push!(names, :q)
    position === :array_prior && push!(names, :q)
    env = merge(PDATA, (; t = 0.75, z = [1.2, 1.75, 2.4],
        B = [0.75 2.4 4.95; 1.2 3.15 6.0; 1.75 4.0 7.15], q = position === :array_prior ?
            [0.3, -0.2, 0.9] : 0.3))
    rk = try
        plan = lower_rkppl(position_model(ex, position), PDATA; conditioned = (:y,), mod = Main)
        stage = :bind
        bound = bind_data(plan, PDATA)
        stage = :build
        built = build_kernel(bound)
        u = _coordinates(built.layout.total)
        stage = :query
        env = merge(env, NamedTuple{Tuple(names)}(Tuple(
            deepcopy(prepare_query(built, bound, (name,))(u)) for name in names)))
        preset = position in (:scalar_prior, :array_prior) ? :prior : :likelihood
        q = prepare_query(built, bound, preset)
        stage = :eval
        (true, q(u), "")
    catch e
        (false, NaN, string("[", stage, "] ", nameof(typeof(e)), ": ", _short(e)))
    end
    verdict = expected(ex, position, env)
    kind, want = verdict[1], verdict[2]
    accepted, value, message = rk
    class = if kind === :value
        !accepted ? "unsupported" :
            _same_score(value, want) ? "same" : "DIFFERENT"
    elseif kind === :refuse
        accepted ? "ACCEPTS" : "refuse"
    elseif !accepted
        "shape"
    else
        # `wide`: RKPPL scores Julia's broadcast, wider than the left side.
        wide = verdict[3]
        wide isa Real && _same_score(value, wide) ? "wide" : "DIFFERENT"
    end
    return (; class, expr = replace(string(ex), r"\s*\n\s*" => " "),
        julia = kind === :value ? string("log density ", round(want; sigdigits = 10)) : string(want),
        rkppl = accepted ? string("log density ", round(value; sigdigits = 10)) : message)
end

function main(args)
    positions = Symbol.(split(isempty(args) ? "observation" : args[1], ','))
    limit = length(args) >= 2 ? parse(Int, args[2]) : typemax(Int)
    for position in positions
        list = forms(position)
        out = joinpath(@__DIR__, "results", "position_$position.tsv")
        mkpath(dirname(out))
        counts = Dict{String,Int}()
        started = time()
        open(out, "w") do io
            println(io, join(("class", "expr", "julia", "rkppl"), '\t'))
            for (i, ex) in enumerate(list)
                i > limit && break
                row = probe_position(ex, position)
                counts[row.class] = get(counts, row.class, 0) + 1
                println(io, join((row.class, row.expr, row.julia, row.rkppl), '\t'))
                flush(io)
                row.class in ("DIFFERENT", "ACCEPTS") && println(row.class, " ", position, " ", row.expr,
                    "\n    julia: ", row.julia, "\n    rkppl: ", row.rkppl)
            end
        end
        println("GROUP position_", position, " seconds=", round(time() - started; digits = 1), " ",
            join(("$k=$v" for (k, v) in sort!(collect(counts))), " "))
    end
end

main(ARGS)
