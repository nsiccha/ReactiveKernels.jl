"""Experimental core FlatPPL expressions for deterministic cuts of an RK plan."""
module FlatKernels

import ReactiveKernels as RK

unsupported(message) = throw(ArgumentError("FlatPPL kernel: $message"))

# Lengths validate this binding. They never supply the text of an array size.
# For integer index operands keep the range that can reach a gather.
struct Term
    code::String
    element::DataType
    n::Union{Nothing,Int}
    bounds::Union{Nothing,Tuple{Int,Int}}
    # A mapped vector denotes a scalar in the cell. An unmapped vector
    # denotes the whole array even if it happens to have the same length.
    mapped::Bool
end
Term(code, T, n=nothing, bounds=nothing) = Term(code, T, n, bounds, false)
Base.print(io::IO, x::Term) = print(io, x.code)
rename(x::Term, name) = Term(name, x.element, x.n, x.bounds, x.mapped)
mapped(x, flag) = Term(x.code, x.element, x.n, x.bounds, flag && x.n !== nothing)
function input(code, data::Union{Float64,Int,Vector{Float64},Vector{Int}})
    n = data isa Vector ? length(data) : nothing
    n == 0 && unsupported("empty input $code")
    bounds = eltype(data) == Int ? (data isa Int ? (data, data) : extrema(data)) : nothing
    Term(code, eltype(data), n, bounds)
end

struct Emitter
    name::String
    definitions::Vector{String}
    constants::Vector{Pair{String,Float64}}
end

function constant!(ctx, x::Float64)
    isfinite(x) || unsupported("nonfinite scalar")
    name = "$(ctx.name)_c$(length(ctx.constants)+1)"
    push!(ctx.constants, name => x)
    Term("bound.$name", Float64)
end

function axis(args)
    n = nothing
    for a in args
        a.n === nothing && continue
        n === nothing || a.n == n || unsupported("unequal vector lengths")
        n = a.n
    end
    n
end

function gather(x, i)
    !x.mapped && x.n !== nothing && i.bounds !== nothing || unsupported("unverified index $x[$i]")
    1 <= first(i.bounds) <= last(i.bounds) <= x.n || unsupported("index outside $x")
    Term("$x[$i]", x.element, i.n, x.bounds, i.mapped)
end

# Use RK's source reader. In particular a captured helper denotes a function
# instance with its own bindings, even when two instances share a source name.
function source!(ctx, f, args, source=RK._NO_KERNEL_SOURCE)
    # Split operations retain the complete computation in their call field,
    # just as for _cpp_source_operation. Leave splitting to the target.
    f isa Union{RK._KernelSplit,RK._KernelReduction} && (f = f.call)
    f isa RK._KernelSource && f.companion !== nothing ||
        unsupported("operation without a generated body")
    names, body, captures = RK._translation_op_body(f, source)
    length(names) == length(args) || unsupported("source arity")
    env = Dict{Symbol,Any}(zip(names, args))
    expr!(ctx, body, env, RK._kernel_endpoint_source_module(f), captures)
end

function helper!(ctx, f, args)
    types = Tuple(x.element for x in args)
    source = RK._provided_source(f, types)
    source === nothing && unsupported("no recorded source for $f")
    names, body, mod = source[1:3]
    length(names) == length(args) || unsupported("helper arity")
    length(source) >= 7 && !isempty(source[7]) && unsupported("helper keywords")
    length(source) >= 9 && !isempty(source[9]) && unsupported("helper defaults")
    formals = [Term("arg$i", x.element) for (i,x) in enumerate(args)]
    result = expr!(ctx, body, Dict{Symbol,Any}(zip(names, formals)), mod, (;))
    result.n === nothing || unsupported("vector result of scalar helper")
    id = "$(ctx.name)_helper$(length(ctx.definitions)+1)"
    push!(ctx.definitions, "$id($(join(formals, ", "))) = $result")
    n = axis(args)
    dot = n === nothing ? "" : "."
    Term("$id$dot($(join(args, ", ")))", result.element, n)
end

function call!(ctx, f, args; broadcast=false)
    f === RK._native_broadcast_materialize && return only(args)
    f === RK._native_broadcasted && return call!(ctx, first(args), args[2:end]; broadcast=true)
    f === identity && return only(args)
    broadcast && f in (getindex, view, RK._readonly_gather, vcat, RK._native_vcat,
                        (:), eachindex, length) && unsupported("broadcast of $f")
    if f in (getindex, view, RK._readonly_gather) && length(args) == 2
        f === view && args[2].n === nothing && unsupported("scalar view")
        return gather(args...)
    end
    if f === RK._native_vcat || f === vcat
        all(x -> x.n !== nothing && !x.mapped && x.element === Float64, args) ||
            unsupported("concatenation requires real vectors")
        return Term("cat($(join(args, ", ")))", Float64, sum(x -> x.n, args))
    end
    f isa RK._KernelSource && return source!(ctx, f, args)
    if f === (:) && length(args) == 2
        start, stop = args
        start.code in ("1", "2") && stop.n === nothing && stop.bounds !== nothing &&
            first(stop.bounds) == last(stop.bounds) || unsupported("range $start:$stop")
        lo, hi = first(start.bounds), last(stop.bounds)
        hi >= lo || unsupported("empty scan or plate range")
        code = lo == 1 ? "indicesof(zeros($stop))" :
                        "(indicesof(zeros($stop - 1)) .+ 1)"
        return Term(code, Int, hi-lo+1, (lo, hi))
    end
    if f === eachindex || f === length
        x = only(args)
        (x.mapped || x.n === nothing) && unsupported("scalar axis")
        f === length && return Term("lengthof($x)", Int, nothing, (x.n, x.n))
        return Term("indicesof($x)", Int, x.n, (1, x.n))
    end
    all(x -> x isa Term, args) || unsupported("non-numeric arguments to $f")
    broadcast || all(x -> x.n === nothing || x.mapped, args) ||
        unsupported("non-elementwise vector call to $f")
    result = scalar!(ctx, f, args)
    mapped(result, any(x -> x.mapped, args))
end

function scalar!(ctx, f, args)
    n = axis(args)
    dot = n === nothing ? "" : "."
    f === RK._native_mul && (f = *)
    f === RK._native_exp && (f = exp)
    if f in (+, -, *, /)
        all(x -> x.element === Float64, args) || unsupported("integer arithmetic in $f")
        f === (-) && length(args) == 1 && return Term("(-$(only(args)))", Float64, n)
        length(args) == 2 || unsupported("arity of $f")
        return Term("($(args[1]) $dot$f $(args[2]))", Float64, n)
    elseif f in (tanh, exp, expm1, sin, cos, abs) && only(args).element === Float64
        return Term("$f$dot($(only(args)))", Float64, n)
    end
    helper!(ctx, f, args)
end

function expr!(ctx, ex, env, mod, captures)
    ex isa Symbol && haskey(env, ex) && return env[ex]
    ex isa QuoteNode && return expr!(ctx, ex.value, env, mod, captures)
    ex isa Float64 && return constant!(ctx, ex)
    # Literal structural indices, e.g. a first element or a lag-one start.
    # A bound index instead comes from an integer input with checked bounds.
    ex isa Int && return Term(string(ex), Int, nothing, (ex, ex))
    ex isa Function && return ex
    field = Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode
    if field && haskey(env, ex.args[1])
        record, name = env[ex.args[1]], ex.args[2].value
        record isa NamedTuple && haskey(record, name) || unsupported("field $ex")
        return record[name]
    elseif ex isa Union{Symbol,GlobalRef} || field
        v = RK._helper_binding(ex, mod, captures)
        v === nothing && unsupported("unknown binding $ex")
        v isa Integer && unsupported("supply integer capture $ex as an index port")
        return expr!(ctx, v, env, mod, captures)
    end
    lower(x) = expr!(ctx, x, env, mod, captures)
    if Meta.isexpr(ex, :block)
        result = nothing
        for line in ex.args
            line isa LineNumberNode && continue
            result = lower(line)
        end
        return result
    elseif Meta.isexpr(ex, :(=), 2) && ex.args[1] isa Symbol
        return env[ex.args[1]] = lower(ex.args[2])
    elseif Meta.isexpr(ex, :tuple, 1) && Meta.isexpr(only(ex.args), :(=), 2)
        name, value = only(ex.args).args
        return NamedTuple{(name,)}((lower(value),))
    elseif Meta.isexpr(ex, :vect, 1)
        x = lower(only(ex.args))
        x.n === nothing || unsupported("vector of vectors")
        return Term("[$x]", x.element, 1, x.bounds)
    elseif Meta.isexpr(ex, :ref, 2)
        return gather(lower.(ex.args)...)
    elseif Meta.isexpr(ex, :call)
        return call!(ctx, lower(first(ex.args)), lower.(ex.args[2:end]))
    elseif Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)
        return call!(ctx, lower(first(ex.args)), lower.(ex.args[2].args); broadcast=true)
    end
    unsupported("expression $ex")
end

function scan!(ctx, op, step, args)
    RK._scan_has_history(op) && unsupported("scan with arbitrary history")
    shared = RK._scan_shared_parameters(op)
    iterated = setdiff(2:length(args), shared)
    length(iterated) == 1 || unsupported("scan needs one sequence")
    # RKPPL represents even a scalar lag as a one-field named tuple.
    # Preserve the field name while translating reads and the next carry.
    init, xs = args[1], args[only(iterated)]
    seed = init isa NamedTuple ? only(init) : init
    seed.n === nothing && xs.n !== nothing || unsupported("scan domain")
    # FlatPPL scan returns every new carry. Retain the seed only when RK
    # includes it. A different projection would need a separate record field.
    carry = rename(seed, "state")
    firstarg = init isa NamedTuple ? NamedTuple{keys(init)}((carry,)) : carry
    params = Any[firstarg, Term("item", xs.element, nothing, xs.bounds)]
    append!(params, [rename(args[j], "ctx.arg$j") for j in shared])
    state, output = body!(ctx, step, params)
    if init isa NamedTuple
        state isa NamedTuple && keys(state) == keys(init) || unsupported("changed scan fields")
        state = only(state)
    end
    state == output && state.n === nothing && state.element == seed.element ||
        unsupported("scan with distinct carry and output")
    name = "$(ctx.name)_step$(length(ctx.definitions)+1)"
    context = join(("arg$j = $(args[j])" for j in shared), ", ")
    formal = isempty(shared) ? "" : ", ctx"
    actual = isempty(shared) ? "" : ", record($context)"
    push!(ctx.definitions, "$name(state, item$formal) = $state")
    code = "scan($name, $seed, $xs$actual)"
    initial = RK._scan_includes_init(op)
    Term(initial ? "cat([$seed], $code)" : code, state.element, xs.n + initial)
end

function recipe!(ctx, r, args)
    op = r.op
    if RK.recipe_kind(r) === :plate
        # The scalar cell algebra lifts to the vector axis. Shared arrays
        # stay whole until a gather indexes them with a column of indices.
        any(x -> x.mapped, args) && unsupported("nested plate")
        cell = [mapped(x, !(j in RK._plate_atomic(op))) for (j,x) in enumerate(args)]
        n = axis(filter(x -> x.mapped, cell))
        y = only(body!(ctx, RK.plate_body(r), cell))
        y.mapped && y.n === n || unsupported("plate result has no matching axis")
        return mapped(y, false)
    elseif RK.recipe_kind(r) === :scan
        return scan!(ctx, op, RK.scan_body(r), args)
    elseif op isa RK._KernelSourceOp
        return source!(ctx, op.f, args, r.source)
    end
    call!(ctx, op, args)
end

function body!(ctx, plan, args)
    length(plan.have) == length(args) || unsupported("plan input count")
    key(v) = RK.canon_id(plan.graph, v.id)
    values = Dict{RK.ValueId,Any}(key(v) => a for (v,a) in zip(plan.have, args))
    for r in plan.recipes
        r.effectful && unsupported("effectful recipe")
        result = recipe!(ctx, r, [values[key(v)] for v in r.inputs])
        values[key(only(r.outputs))] = result
    end
    [values[key(v)] for v in plan.want]
end

"""
    emit(plan, inputs; name="predict")

Translate a single-output, deterministic RK plan. Supply a dictionary from
HAVE names to terms. The caller declares the returned constants as real data
fields of the FlatPPL record `bound` and inserts the definitions before use.
Reserve `name` and its `name_` prefix for this cut. Callers must validate each
binding before reuse, including the range of every index array.
"""
function emit(plan::RK.Plan, inputs; name="predict")
    occursin(r"^[A-Za-z][A-Za-z0-9_]*$", name) || unsupported("invalid name $name")
    ctx = Emitter(name, String[], Pair{String,Float64}[])
    args = [inputs[v.name] for v in plan.have]
    params = [rename(x, "port$j") for (j,x) in enumerate(args)]
    result = only(body!(ctx, plan, params))
    result isa Term || unsupported("expected one numeric result")
    push!(ctx.definitions, "$name($(join(params, ", "))) = $result")
    (; name, ctx.definitions, ctx.constants, result, call="$name($(join(args, ", ")))")
end

end
