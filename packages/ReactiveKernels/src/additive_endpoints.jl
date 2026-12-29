# Split additive terms in an authored scalar endpoint before building its
# ordinary endpoint templates. A front end supplies the names of inputs
# fixed across evaluations. Each alternative producer must yield the same
# offset. Conditions stay lazy in both projections.
_additive_stmts(x) = filter(s -> !(s isa LineNumberNode), _kernel_body_statements(x))
_additive_method(x) = _kernel_stmt_method_form(x) === nothing ? nothing :
    _kernel_peel_signature(x.args[1]).args[1]
# A statement's assignment, seen through an `@recipe` wrapper that declares it
# an alternative producer of its name.
_additive_assignment(s) = first(_kernel_recipe(s))
_additive_lhs(s) = (a = _additive_assignment(s); Meta.isexpr(a, :(=), 2) ? _kernel_arg_name(a.args[1]) : nothing)
_additive_rhs(s) = _additive_assignment(s).args[2]
# `s` with its value replaced by `x`, keeping its `@recipe` wrapper.
function _additive_reassign(s, x)
    assignment = Expr(:(=), _additive_assignment(s).args[1], x)
    s === _additive_assignment(s) && return assignment
    Expr(:macrocall, s.args[1:end-1]..., assignment)
end
_additive_reads(x, names) = Set(_kernel_free_ports(x, names))

function _additive_sum(f, args)
    if f === (-)
        left, right = args
        right === nothing && return left
        left === nothing && return Expr(:call, GlobalRef(Base, :-), right)
    end
    kept = filter(!isnothing, args)
    isempty(kept) && return nothing
    length(kept) == 1 && return only(kept)
    Expr(:call, GlobalRef(Base, nameof(f)), kept...)
end

function _additive_parts(x, names, fixed, mod, neutral)
    original = x
    x = _kernel_branch_unwrap(x)
    reads = _additive_reads(x, names)
    isempty(reads) && return (original, nothing)
    issubset(reads, fixed) && return (nothing, original)
    if Meta.isexpr(x, :call) && length(x.args) >= 3 && !(x.args[1] in names)
        f = _rw_resolve(x.args[1], mod)
        (f === (+) || (f === (-) && length(x.args) == 3)) || return (original, nothing)
        parts = [_additive_parts(arg, names, fixed, mod, neutral) for arg in x.args[2:end]]
        _all_of(part -> last(part) === nothing, parts) && return (original, nothing)
        return (_additive_sum(f, first.(parts)), _additive_sum(f, last.(parts)))
    elseif Meta.isexpr(x, :if, 3) && issubset(_additive_reads(x.args[1], names), fixed)
        t, f = (_additive_parts(arg, names, fixed, mod, neutral) for arg in x.args[2:3])
        t[2] === nothing && f[2] === nothing && return (original, nothing)
        select(a, b) = Expr(:if, x.args[1], something(a, neutral), something(b, neutral))
        return (select(t[1], f[1]), select(t[2], f[2]))
    elseif Meta.isexpr(x, :block)
        statements = _additive_stmts(x)
        prefix = statements[1:end-1]
        locals = map(_additive_lhs, prefix)
        any(isnothing, locals) && return (original, nothing)
        live, offset = _additive_parts(last(statements), union(names, locals),
                                       setdiff(fixed, locals), mod, neutral)
        offset === nothing && return (original, nothing)
        return (Expr(:block, prefix..., something(live, neutral)), offset)
    end
    (original, nothing)
end

# Endpoint locals may have multiple alternative recipes. Follow every
# producer transitively and preserve their original order for the planner.
function _additive_dependencies(defs, results, names)
    needed = union(Set{Symbol}(), (_additive_reads(x, names) for x in results)...)
    previous = -1
    while previous != length(needed)
        previous = length(needed)
        for d in defs
            _additive_lhs(d) in needed && union!(needed, _additive_reads(_additive_rhs(d), names))
        end
    end
    filter(d -> _additive_lhs(d) in needed, defs)
end

function _kernel_additive_endpoints(def, method, fixedports, live_name, offset_name, mod)
    object = deepcopy(def)
    body = object.args[end]
    statements = _additive_stmts(body)
    original = only(s for s in statements if _additive_method(s) === method)
    T = _rw_resolve(_kernel_endpoint_return_type(original.args[1]), mod)
    neutral = T isa DataType && isconcretetype(T) && T <: Union{Base.BitInteger,Base.IEEEFloat} ?
        zero(T) : 0
    function projections(live, offset)
        function endpoint(name, expr)
            e = deepcopy(original)
            _kernel_peel_signature(e.args[1]).args[1] = name
            e.args[end] = expr
            e
        end
        i = findfirst(s -> s === original, body.args)
        splice!(body.args, i:i, (endpoint(offset_name, offset), endpoint(live_name, live), original))
        object
    end
    unsplit() = projections(original.args[end], neutral)
    signature = _kernel_peel_signature(original.args[1])
    # Port declarations are part of the graph. A typed parameter in the
    # supplied fixed set stays an ordinary input to the generated endpoint.
    names = Set{Symbol}()
    for sig in (_kernel_peel_signature(object.args[1]), signature), formal in sig.args[2:end]
        n = _kernel_arg_name(formal)
        n isa Symbol || return unsplit()
        push!(names, n)
    end
    for s in statements
        n = _additive_lhs(s)
        n isa Symbol && push!(names, n)
    end
    fixed = Set{Symbol}(fixedports)
    issubset(fixed, names) || throw(ArgumentError("unknown additive input in $(fixedports)"))
    seq = _additive_stmts(original.args[end])
    isempty(seq) && return unsplit()
    ending, defs = last(seq), seq[1:end-1]
    if Meta.isexpr(ending, :return)
        length(ending.args) == 1 || return unsplit()
        ending = only(ending.args)
    end
    for s in defs
        n = _additive_lhs(s)
        n isa Symbol && !(n in fixed) || return unsplit()
        push!(names, n)
    end
    groups = Dict{Symbol,Vector{Any}}()
    for s in defs
        push!(get!(Vector{Any}, groups, _additive_lhs(s)), _additive_rhs(s))
    end
    previous = -1
    while previous != length(fixed)
        previous = length(fixed)
        for (name, exprs) in groups
            all(x -> issubset(_additive_reads(x, names), fixed), exprs) && push!(fixed, name)
        end
    end
    finals = filter(s -> _additive_lhs(s) === ending, defs)
    common = filter(s -> _additive_lhs(s) !== ending, defs)
    exprs = isempty(finals) ? Any[ending] : [_additive_rhs(s) for s in finals]
    parts = [_additive_parts(x, names, fixed, mod, neutral) for x in exprs]
    offset = last(first(parts))
    offset !== nothing && all(p -> _same_code(last(p), offset), parts) || return unsplit()
    live = [something(first(p), neutral) for p in parts]
    if isempty(finals)
        live_tail = live
    else
        live_tail = Any[_additive_reassign(s, x) for (s, x) in zip(finals, live)]
        push!(live_tail, ending)
    end
    offset_body = Expr(:block, _additive_dependencies(common, (offset,), names)..., offset)
    live_body = Expr(:block, _additive_dependencies(common, live, names)..., live_tail...)
    projections(live_body, offset_body)
end

"""
    @additive_endpoints total (live, offset) (fixed_input, ...) @kernel definition

Expose two scalar projections of a method-bearing kernel's pure `total` endpoint.
The `offset` projection reads only the listed inputs. The `live` projection
retains the other additive terms. Each projection has the endpoint's original
signature and available parameterizations. Callers may sum the two projections
separately when that is their intended reduction. If the alternatives have no
common fixed term, the projections return the original endpoint and zero.
"""
macro additive_endpoints(total, outputs, fixed, definition)
    total isa Symbol && Meta.isexpr(outputs, :tuple, 2) && all(x -> x isa Symbol, outputs.args) &&
        Meta.isexpr(fixed, :tuple) && all(x -> x isa Symbol, fixed.args) ||
        throw(ArgumentError("expected a total endpoint, (live, offset) and a tuple of fixed inputs"))
    Meta.isexpr(definition, :macrocall, 3) &&
        _rw_resolve(definition.args[1], __module__) === var"@kernel" ||
        throw(ArgumentError("expected an @kernel definition"))
    body = _kernel_additive_endpoints(definition.args[end], total, fixed.args, outputs.args..., __module__)
    esc(Expr(:macrocall, GlobalRef(@__MODULE__, Symbol("@kernel")), __source__, body))
end
