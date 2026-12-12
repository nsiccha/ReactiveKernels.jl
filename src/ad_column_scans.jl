# Compact column loops for prepared reverse. Validate every index on every
# call. A column can start with any number of copies of the appended scalar,
# followed by a contiguous prefix of the corresponding source column.
@inline function _column_offset(I::Matrix{Int}, m, j, pad)
    k = @inbounds I[m, j]
    k == pad ? m : m * j - k
end

@inline _shifted_columns(dest, x, pad, I) = false
@inline function _shifted_columns(dest::Matrix{T}, x::_LinearColumn{T}, pad::T,
                                  I::Matrix{Int}) where {T<:Base.IEEEFloat}
    m, n = size(I)
    # Base can reduce a single row linearly (including pairwise summation).
    m > 1 && size(x.data) == (m, n) && size(dest) == (m, 1) || return false
    sentinel = length(x) + 1
    @inbounds for j in 1:n
        offset = _column_offset(I, m, j, sentinel)
        0 <= offset <= m || return false
        good = true
        for i in 1:offset
            good &= I[i, j] == sentinel
        end
        start = (j - 1) * m - offset
        for i in (offset + 1):m
            good &= I[i, j] == start + i
        end
        good || return false
    end
    true
end

# Sum in the same column order as sum!(dest, x[I]). Keep even the padded
# additions, which can affect signed zero.
@inline function _sum_shifted_columns!(dest, x, pad, I)
    m, n = size(I)
    fill!(dest, zero(eltype(dest)))
    @inbounds for j in 1:n
        offset = _column_offset(I, m, j, length(x) + 1)
        for i in 1:offset
            dest[i, 1] += pad
        end
        for i in 1:(m - offset)
            dest[i + offset, 1] += x.data[i, j]
        end
    end
    dest
end

# Inside a plate the reverse pass also crosses the outer cell loop. Keep
# the two column loops as separate calls there. Marking the whole call
# expression noinline also prevents inlining its cache reads.
@noinline _cell_sum_shifted_columns!(dest, x, pad, I) =
    _sum_shifted_columns!(dest, x, pad, I)
@noinline _cell_fill_scan_columns!(dest, states, x) =
    _fill_scan_columns!(dest, states, x)

# Count all references, including aliases and shape queries. The temporaries
# removed on the guarded path must have no other users.
function _column_mentions!(counts, node)
    if node isa Symbol
        counts[node] = get(counts, node, 0) + 1
    elseif node isa Expr && !(node.head in (:quote, :inert))
        foreach(a -> _column_mentions!(counts, a), node.args)
    end
    counts
end

function _ad_ordered_columns!(stmts, primal, ops, inactive, cell = nothing)
    counts = _column_mentions!(Dict{Symbol,Int}(), Expr(:block, stmts...))
    if length(primal) == length(stmts)
        block = Expr(:block, stmts...)
        definitions = _nonalloc_table_definitions(block)
        _index_run_visit(block) do ex
            Meta.isexpr(ex, :(=), 2) && delete!(inactive, ex.args[1])
        end
        for (k, st) in pairs(primal)
            Meta.isexpr(st, :(=), 2) && Meta.isexpr(st.args[2], :call, 3) &&
                first(st.args[2].args) == GlobalRef(@__MODULE__, :_SweepScan) || continue
            _column_chain!(stmts, primal, k, ops, counts, inactive, definitions, cell)
        end
    end
    for k in 3:length(stmts)
        a, b, c = stmts[k-2:k]
        all(s -> Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol, (a,b,c)) || continue
        cat, gather, reduce = a.args[2], b.args[2], c.args[2]
        j, l, r = map(x -> _nonalloc_step_index(x, length(ops)), (cat, gather, reduce))
        any(isnothing, (j,l,r)) && continue
        ops[r] isa _RowReduceStep && ops[r].f === sum && ops[r].dims === 2 &&
            ops[l] isa _GatherStep && ops[j] isa _ConcatenateStep &&
            (ops[j].f === vcat || ops[j].f === _native_vcat) || continue
        length(cat.args) == length(gather.args) == 5 && length(reduce.args) == 4 &&
            gather.args[4] === a.args[1] && reduce.args[4] === b.args[1] &&
            counts[a.args[1]] == counts[b.args[1]] == 2 || continue
        x, pad, I = cat.args[4], cat.args[5], gather.args[5]
        Meta.isexpr(x, :call, 2) && first(x.args) == GlobalRef(@__MODULE__, :_LinearColumn) &&
            last(x.args) isa Symbol && pad isa Base.IEEEFloat &&
            (I isa Symbol || _constant_slot(I) !== nothing) || continue
        dest = Expr(:ref, reduce.args[2])
        args = (dest, x, pad, I)
        guard = Expr(:call, GlobalRef(@__MODULE__, :_shifted_columns), args...)
        sum_op = cell === nothing ? :_sum_shifted_columns! : :_cell_sum_shifted_columns!
        fast = Expr(:call, GlobalRef(@__MODULE__, sum_op), args...)
        stmts[k] = Expr(:(=), c.args[1], Expr(:if, guard, fast, Expr(:block, a, b, reduce)))
        stmts[k-2] = stmts[k-1] = nothing
    end
    stmts
end

# Finish each scan in its own workspace. Read the pieces of a horizontal
# concatenation directly in the consuming broadcast.
_column_storage(b::_ADScanBuffers) = b.full
_column_storage(b) = b

@generated function _fill_scan_columns!(dest, states::Tuple, x)
    code = _SweepCode(Any[], Any[], 0, Any[])
    body, result = _sweep_code!(code, x, :x, :i, :j, :own, nothing)
    length(code.columns) == length(states.parameters) || return :(false)
    tests = foldl((a, b) -> :($a && $b), code.checks; init = :(axes(dest) == axes(x)))
    quote
        Base.@_inline_meta
        $(code.prelude...)
        $tests || return false
        $(map(s -> _sweep_indices(s, :direct), code.columns)...)
        for j in axes(dest, 2), i in axes(dest, 1)
            $(map(s -> _sweep_indices(s, :direct), body)...)
            @inbounds dest[i, j] = $result
        end
        true
    end
end

# The primal planner has already proved single use, purity and the element
# types of these lazy expressions. Only move simple operands into the guard.
function _column_operand(x)
    x isa Expr || return true
    _constant_slot(x) !== nothing && return true
    _sweep_broadcasted(x) && return all(_column_operand, x.args[3:end])
    Meta.isexpr(x, :call, 3) && first(x.args) == GlobalRef(@__MODULE__, :_IndexGather) &&
        all(_column_operand, x.args[2:end])
end

# Reuse one straight-line chain already fused in the primal. Replicate
# neither its intermediates nor a singleton operand with active storage.
# Each later scan must read the one before it. Other active sources in
# later links can be independent scalar loads, never a second read of
# shared array storage. More general programs keep the ordered steps.
function _column_chain!(stmts, primal, start, ops, counts, inactive, definitions, cell)
    states, prep, guards = Any[], Any[], Any[]
    names = Dict{Symbol,Symbol}()
    current = nothing
    for k in start:length(stmts)
        a, b = stmts[k], primal[k]
        Meta.isexpr(a, :(=), 2) && Meta.isexpr(b, :(=), 2) &&
            a.args[1] isa Symbol && a.args[1] === b.args[1] || return
        name, rhs = a.args
        lazy = b.args[2]
        j = _nonalloc_step_index(rhs, length(ops))
        # Standalone AD rewrites materialization to its read-only loop.
        # Nested cells keep the original destination step to seed and resize
        # their tables when the column path cannot reuse them.
        materialize = (Meta.isexpr(rhs, :call, 3) &&
            first(rhs.args) == GlobalRef(@__MODULE__, :_ad_na_materialize_loop!)) ||
            (cell !== nothing && j !== nothing && ops[j] isa _MaterializeStep &&
             length(rhs.args) == 4)
        sink = materialize &&
            something(_nonalloc_step_index(lazy, typemax(Int)), 0) > length(ops) &&
            lazy.args[4] == last(rhs.args)
        if sink
            lazy = last(rhs.args)
            _sweep_broadcasted(lazy) || return
        elseif rhs isa Symbol && rhs === lazy && rhs === current
            names[name] = names[rhs]
            current = name
            continue
        elseif j !== nothing && ops[j] isa _FillConstructorStep
            # A leading column filled from the scan's row count.
            length(rhs.args) == 4 || return
            sizecall = rhs.args[4]
            Meta.isexpr(sizecall, :call, 3) && _nonalloc_callee(sizecall.args[1], ops) === size &&
                sizecall.args[2] === current && sizecall.args[3] === 1 || return
            j == _nonalloc_step_index(lazy, length(ops)) || return
            fresh = gensym(:column)
            push!(prep, Expr(:(=), fresh, _substitute_symbols(rhs, names)))
            names[name] = fresh
            continue
        elseif j !== nothing && ops[j] isa _AccumulateStep &&
                Meta.isexpr(lazy, :call, 3) &&
                first(lazy.args) == GlobalRef(@__MODULE__, :_SweepScan)
            lazy.args[3] == rhs.args[4] || return
            push!(states, Expr(:ref, rhs.args[2]))
        elseif j !== nothing && ops[j] isa _ConcatenateStep &&
                Meta.isexpr(lazy, :call) && first(lazy.args) == GlobalRef(@__MODULE__, :_SweepHcat)
            lazy.args[2:end] == rhs.args[4:end] || return
        else
            return
        end
        operands = sink ? (lazy,) : lazy.args[2:end]
        all(_column_operand, operands) || return
        if current !== nothing
            uses = _column_mentions!(Dict{Symbol,Int}(), lazy)
            get(uses, current, 0) == 1 || return
            for n in sort!(collect(keys(uses)))
                haskey(names, n) && continue
                n in inactive && continue
                n === _CONSTANTS_ARG && continue
                # A scalar loaded before the scans receives its own adjoint.
                # A plate can hoist the load into the enclosing program, so
                # only the single use remains in the cell.
                load = get(definitions, n, nothing)
                single_input = cell !== nothing && n in cell.ports &&
                    get(counts, n, 0) == 1
                single_load = Meta.isexpr(load, :call) &&
                    _nonalloc_callee(first(load.args), ops) === getindex &&
                    get(counts, n, 0) == 2 && uses[n] == 1
                single_input || single_load || return
                push!(guards, :($n isa Number))
            end
        end
        expr = _substitute_symbols(lazy, names)
        if sink
            block = Expr(:block, stmts[start:k-1]..., rhs)
            local_counts = _column_mentions!(Dict{Symbol,Int}(), block)
            all(n -> counts[n] == local_counts[n], keys(names)) || return
            dest = Expr(:ref, rhs.args[2])
            if cell !== nothing
                # The cell's write-back slots may still be empty. Test each
                # load before forming the tuple of concrete scan matrices.
                function ready_buffer(load)
                    buf = gensym(:buffer)
                    push!(guards, :(($buf = $load) isa Matrix))
                    buf
                end
                dest = ready_buffer(dest)
                states = map(ready_buffer, states)
            end
            args = (dest, Expr(:tuple, states...), expr)
            call = Expr(:call, GlobalRef(@__MODULE__, :_fill_scan_columns!), args...)
            if cell !== nothing
                separate = Expr(:call, GlobalRef(@__MODULE__, :_cell_fill_scan_columns!), args...)
                push!(guards, :(!$(cell.mode).shared))
                call = Expr(:if, :($(cell.mode).single), separate, call)
            end
            check = foldr((a, b) -> :($a && $b), guards; init = Expr(:block, prep..., call))
            stmts[k] = Expr(:(=), name, Expr(:if, check, dest, block))
            for p in start:k-1
                stmts[p] = nothing
            end
            return
        end
        fresh = gensym(:column)
        push!(prep, Expr(:(=), fresh, expr))
        names[name] = fresh
        current = name
    end
end
