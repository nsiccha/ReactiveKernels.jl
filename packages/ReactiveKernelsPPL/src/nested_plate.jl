# A repeated submodel has an outer substitution for its arguments and values.
# Give each inner loop its own binders first, so a subject index can shadow a
# model argument (including the argument used to compute the loop's domain).
function _scope_cell_plate(st, taken, scoped)
    loop = _plate_loop(st)
    loop === nothing && return st
    index, domain = loop.args[1].args
    names = Set{Symbol}([index])
    for cell in loop.args[2].args
        Meta.isexpr(cell, :(=), 2) && cell.args[1] isa Symbol && push!(names, cell.args[1])
    end
    rename = Dict(name => _cell_scan_fresh!(taken, name) for name in sort!(collect(names)))
    union!(scoped, values(rename))
    return Expr(:macrocall, st.args[1:2]..., Expr(:for,
        Expr(:(=), rename[index::Symbol], domain), _hsubst(loop.args[2], rename)))
end

# Preserve the inner iterator when a plate cell builds an indexed column.
# Each such column holds the results of a native RK plate for that outer
# index. A dotted observation consumes the resulting columns at both levels.
function _expand_nested_plates(ast, data)
    nested = Set{Symbol}()
    observation_names = Dict{Symbol,Symbol}()
    taken = nothing
    statements = Any[]
    observed = Dict{Symbol,Any}()
    for st in ast.args
        loop = _plate_loop(st)
        if loop !== nothing && Meta.isexpr(loop.args[1], :(=), 2) &&
                any(c -> _plate_loop(c) !== nothing ||
                    _entry_observation(c, loop.args[1].args[1], data), loop.args[2].args)
            outer = loop.args[1].args[1]
            _claim_observed_entries!(observed, loop.args[2].args, outer, data)
            if any(c -> _entry_observation(c, outer, data), loop.args[2].args)
                isnothing(taken) && (taken = union(data, _expr_names(ast)))
                loop = Expr(:for, loop.args[1], Expr(:block, (_entry_observation(c, outer, data) ?
                    _entry_observation_plate(c, taken) : c for c in loop.args[2].args)...))
            end
        end
        if loop === nothing || !any(c -> _plate_loop(c) !== nothing, loop.args[2].args)
            push!(statements, st)
            continue
        end
        isnothing(taken) && (taken = union(data, _expr_names(ast)))
        outer = loop.args[1].args[1]
        cells = Any[]
        for cell in loop.args[2].args
            inner = _plate_loop(cell)
            if inner === nothing
                push!(cells, cell)
            else
                _expand_nested_cells!(cells, nested, observation_names, inner, outer, data, taken)
            end
        end
        push!(statements, Expr(:macrocall, st.args[1:2]...,
            Expr(:for, loop.args[1], Expr(:block, cells...))))
    end
    return Expr(:block, statements...), nested, observation_names
end

# One entry of the loop index's observed array, `y[i][k] ~ D(…)` or
# `y[i][k] .~ D.(…)` in a `@plate for i in …` cell (`y` bound data, `k` one
# index), observes that entry, as the Julia loop body does. It is the same
# statement as the one-iteration loop `for t in k:k; y[i][t] ~ D(…); end`
# and lowers as that inner plate (`_expand_nested_cells!`): the response
# keeps its name and each cell's other entries stay unread. Anything else
# (a latent entry, a range of entries) is refused by `_desugar_cell_sample`.
function _entry_observation(st, outer, data)
    outer isa Symbol && st isa Expr && (_is_sample(st) || _is_broadcast_sample(st)) ||
        return false
    lhs = st.args[2]
    Meta.isexpr(lhs, :ref, 2) && Meta.isexpr(lhs.args[1], :ref, 2) || return false
    group = lhs.args[1]
    return group.args[1] isa Symbol && group.args[2] === outer &&
        _symbol_in(group.args[1], data) && _entry_index(lhs.args[2], group) !== nothing
end

function _entry_observation_plate(st, taken)
    st = _entry_shared_law(st)
    lhs = st.args[2]
    group = lhs.args[1]
    index = _entry_index(lhs.args[2], group)
    entry = _cell_scan_fresh!(taken, Symbol(:_rkppl_entry_, group.args[1]))
    return Expr(:macrocall, Symbol("@plate"), LineNumberNode(0, :rkppl_entry),
        Expr(:for, Expr(:(=), entry, Expr(:call, :(:), index, index)),
            Expr(:block, Expr(:call, st.args[1], Expr(:ref, group, entry), st.args[3]))))
end

# Each response is observed by one statement (single assignment, as at
# model level): a cell's entry observation or inner plate selects a column
# of its own, all reported as the response's `:pointwise` entry, so a second
# statement on the same data would observe it twice. Names both statements.
function _claim_observed_entries!(observed, cells, outer, data)
    claim!(name, at) = if haskey(observed, name)
        _sfail("single assignment: `$name` is observed by " *
            "`$(string(observed[name]))` and again by `$(string(at))`; observe " *
            "its entries in one statement, an inner loop `@plate for t in ks; " *
            "$name[$outer][t] ~ D(…); end` whose law reads each entry's " *
            "arguments by `t`")
    else
        observed[name] = at
    end
    response(lhs) = Meta.isexpr(lhs, :ref, 2) && lhs.args[1] isa Symbol &&
        lhs.args[2] === outer && _symbol_in(lhs.args[1], data) ? lhs.args[1] : nothing
    sample(c) = c isa Expr && (_is_sample(c) || _is_broadcast_sample(c))
    for c in cells
        inner = _plate_loop(c)
        if inner !== nothing
            for s in inner.args[2].args
                sample(s) && Meta.isexpr(s.args[2], :ref, 2) || continue
                name = response(s.args[2].args[1])
                name === nothing || claim!(name, s)
            end
        elseif sample(c)
            lhs = c.args[2]
            name = response(Meta.isexpr(lhs, :ref, 2) && Meta.isexpr(lhs.args[1], :ref) ?
                lhs.args[1] : lhs)
            name === nothing || claim!(name, c)
        end
    end
    return observed
end

# `y[e][j] .~ D(args…)` with an undotted constructor scores the values of
# entry `j` under the one law `D(args…)`, shared by all of them (decision
# `07s60xs`), so `args` must be numbers. The nested broadcast evaluates
# each entry's law from that entry's arguments; with those checked numbers
# (`_one_distribution_argument`, named after the authored statement) the
# per-entry law is `D.(args…)`, the same law. Checking the selected column
# instead would read every entry's arguments as one value.
function _entry_shared_law(st)
    _is_broadcast_sample(st) && !_external_rhs(st.args[3]) || return st
    parts = _constructor_parts(st.args[3])
    (parts === nothing || parts.dotted) && return st
    checked = _check_cell_distributions(st)
    return Expr(:call, :.~, checked.args[2], _dotted_spelling(checked.args[3]))
end

# One index of the cell's array `group`: a number or an expression naming
# one (`k`, `k[i]`, `end - 1`), with `begin` and `end` indexing `group` as
# Julia does. A colon, range, vector or tuple names several entries and
# returns `nothing`; those are an inner plate over them.
function _entry_index(k, group)
    k isa Bool && return nothing
    k isa Integer && return k
    k === :(:) && return nothing
    k isa Symbol && return _entry_bounds(k, group)
    k isa Expr || return nothing
    (k.head in (:vect, :tuple, :vcat, :hcat, :ncat, :comprehension, :generator, :...) ||
        Meta.isexpr(k, :call) && k.args[1] in (:(:), :.., :UnitRange, :range)) &&
        return nothing
    return _entry_bounds(k, group)
end

# `begin`/`end` outside a nested `[]` index the cell's array.
_entry_bounds(ex, group) =
    ex === :end ? Expr(:call, GlobalRef(Base, :lastindex), group) :
    ex === :begin ? Expr(:call, GlobalRef(Base, :firstindex), group) :
    ex isa Expr && !Meta.isexpr(ex, :ref) ?
        Expr(ex.head, (_entry_bounds(a, group) for a in ex.args)...) : ex

function _expand_nested_cells!(cells, nested, observation_names, loop, outer, data, taken)
    index, domain = loop.args[1].args
    locals = Pair{Symbol,Any}[]
    outputs = Set{Symbol}()
    function column(rhs)
        needed = _needed_cell_locals(locals, rhs)
        body = Expr(:block, LineNumberNode(0, :rkppl_plate),
            (Expr(:(=), n, v) for (n, v) in needed)..., rhs)
        return Expr(:do, Expr(:call, GlobalRef(ReactiveKernels, :plate), domain), Expr(:->, Expr(:tuple, index), body))
    end
    for st in loop.args[2].args
        st isa LineNumberNode && continue
        if Meta.isexpr(st, :(=), 2)
            lhs, rhs = st.args
            if lhs isa Symbol
                push!(locals, lhs => rhs)
            elseif Meta.isexpr(lhs, :ref, 2) && lhs.args[2] === index &&
                    Meta.isexpr(lhs.args[1], :ref, 2) && lhs.args[1].args[2] === outer
                push!(cells, Expr(:(=), lhs.args[1], column(rhs)))
                push!(outputs, lhs.args[1].args[1])
            else
                _sfail("nested plate output must designate both iterations, got $(repr(lhs))")
            end
        elseif _is_sample(st) || _is_broadcast_sample(st)
            st = _entry_shared_law(st)
            lhs, law = st.args[2:3]
            (Meta.isexpr(lhs, :ref, 2) && lhs.args[2] === index &&
                Meta.isexpr(lhs.args[1], :ref, 2) && lhs.args[1].args[2] === outer &&
                _symbol_in(lhs.args[1].args[1], data)) || _sfail(
                    "nested plate draw $(repr(lhs)) has no packed parameter layout")
            group = lhs.args[1]
            # The whole subject axis can retain its existing response column.
            # Any other iterator selects the response in precisely the same
            # order as its argument columns, including repetitions and an
            # empty domain. Observing the original group here would broadcast
            # a singleton selected law onto subjects the author never read.
            if domain != Expr(:call, :eachindex, group) &&
                    domain != Expr(:call, :axes, group, 1)
                selected = _cell_scan_fresh!(taken, Symbol(group.args[1], :_selected))
                observation_names[selected] = group.args[1]
                group = Expr(:ref, selected, outer)
                push!(cells, Expr(:(=), group, column(lhs)))
            end
            response = group.args[1]
            arg(value) = begin
                value isa Union{Number,QuoteNode,GlobalRef} && return value
                if Meta.isexpr(value, :ref, 2) && value.args[2] === index &&
                        Meta.isexpr(value.args[1], :ref, 2) && value.args[1].args[2] === outer &&
                        value.args[1].args[1] in outputs
                    return value.args[1]
                end
                name = _cell_scan_fresh!(taken, Symbol(response, :_argument))
                ref = Expr(:ref, name, outer)
                push!(cells, Expr(:(=), ref, column(value)))
                return ref
            end
            lifted = if _external_rhs(law) && (_is_dotted_call(law) || Meta.isexpr(law, :call))
                args = _is_dotted_call(law) ? law.args[2].args : law.args[2:end]
                Expr(:., first(law.args), Expr(:tuple, map(arg, args)...))
            else
                _map_rhs_values(arg, law)
            end
            if _is_broadcast_sample(st)
                push!(nested, response)
            elseif Meta.isexpr(lifted, :call)
                lifted = Expr(:., lifted.args[1], Expr(:tuple, lifted.args[2:end]...))
            end
            push!(cells, Expr(:call, :.~, group, lifted))
        else
            _sfail("unsupported nested plate statement $(repr(st))")
        end
    end
end
