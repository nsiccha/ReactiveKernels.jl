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
    # An entry differs from its expected value exactly when their xor is
    # nonzero. Unlike a Bool accumulator, this integer reduction vectorizes.
    @inbounds for j in 1:n
        base = (j - 1) * m
        offset = _column_offset(I, m, j, sentinel)
        0 <= offset <= m || return false
        diff = 0
        for k in (base + 1):(base + offset)
            diff |= I[k] ⊻ sentinel
        end
        # The rest of the column reads x's column j from its first row.
        for k in (base + offset + 1):(base + m)
            diff |= I[k] ⊻ (k - offset)
        end
        diff == 0 || return false
    end
    true
end

# A plate groups cells by the shapes in all their slots. If the padded
# column or gather still has another width, run the ordered steps once to
# replace those buffers too. Otherwise two cells that become equal again
# would keep separate tables just because the fast sum skips these slots.
# Pass the slots themselves. Two more possibly empty buffers as arguments
# would make Julia dispatch the guard at run time.
@inline function _shifted_columns(dest, x, pad, I, padded_slot, gathered_slot)
    padded, gathered = padded_slot[], gathered_slot[]
    padded isa Vector && gathered isa Matrix && _shifted_columns(dest, x, pad, I) &&
        size(gathered) == size(I) && length(padded) == length(x) + 1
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
# the two column loops as separate calls there, for any number of cells.
# Inlined in the cell loop, a 295 x 28 scan took more than twice the
# instructions of the separate call, and missed the cache far more at 16 cells.
# A separate call adds up one cell's contributions to a scalar that the cells
# share before adding them to its adjoint, so with several cells that adjoint
# can differ in its last bits from one accumulated entry by entry.
# Marking the whole call expression noinline also prevents inlining its
# cache reads.
@noinline _cell_sum_shifted_columns!(dest, x, pad, I) =
    _sum_shifted_columns!(dest, x, pad, I)

# A scalar that the separate scan call read from its lazy operand received
# its adjoint grouped differently from ordinary reverse over the authored
# loops. Under --check-bounds=yes a cancellation in a cell's scale adjoint
# then rounded to -0.375 instead of 0. Pass each non-integer scalar by value
# and rebuild the operand from these arguments in the callee. Its adjoint
# then rounds as in ordinary reverse, under either bounds setting.
@inline _cell_fill_scan_columns!(dest, states, x) =
    _cell_fill_scan_split!(dest, states, x, _cell_scalars(x)...)
@noinline _cell_fill_scan_split!(dest, states, x, scalars::Vararg{Any,N}) where {N} =
    _fill_scan_columns!(dest, states, first(_cell_rebuild(x, scalars)))

# The non-integer scalar leaves of a lazy scan operand, depth first.
@inline _cell_scalars(x) = ()
@inline _cell_scalars(x::Number) = (x,)
@inline _cell_scalars(::Integer) = ()
@inline _cell_scalars(x::Base.Broadcast.Broadcasted) = _cell_scalars_all(x.args)
@inline _cell_scalars(x::_SweepScan) = _cell_scalars(x.arg)
@inline _cell_scalars(x::_SweepHcat) = _cell_scalars_all(x.pieces)
@inline _cell_scalars_all(::Tuple{}) = ()
@inline _cell_scalars_all(t::Tuple) =
    (_cell_scalars(first(t))..., _cell_scalars_all(Base.tail(t))...)

# The same operand with its scalar leaves taken from `s` in the same order,
# and the unused rest of `s`. Every other leaf is reused as it is.
@inline _cell_rebuild(x, s) = (x, s)
@inline _cell_rebuild(::Number, s) = (first(s), Base.tail(s))
@inline _cell_rebuild(x::Integer, s) = (x, s)
@inline function _cell_rebuild(x::Base.Broadcast.Broadcasted, s)
    args, rest = _cell_rebuild_all(x.args, s)
    _sweep_with(x, Val(:args), args), rest
end
@inline function _cell_rebuild(x::_SweepScan, s)
    arg, rest = _cell_rebuild(x.arg, s)
    _sweep_with(x, Val(:arg), arg), rest
end
@inline function _cell_rebuild(x::_SweepHcat, s)
    pieces, rest = _cell_rebuild_all(x.pieces, s)
    _sweep_with(x, Val(:pieces), pieces), rest
end
@inline _cell_rebuild_all(::Tuple{}, s) = ((), s)
@inline function _cell_rebuild_all(t::Tuple, s)
    a, s1 = _cell_rebuild(first(t), s)
    b, s2 = _cell_rebuild_all(Base.tail(t), s1)
    (a, b...), s2
end

# `x` with one field replaced by a value of the same type. The other fields
# and the constructor's completed checks carry over unchanged.
@generated function _sweep_with(x::X, ::Val{name}, value::V) where {X,name,V}
    V === fieldtype(X, name) || return :(throw(ArgumentError(
        $("field $name of $X cannot hold a $V"))))
    Expr(:new, X, (n === name ? :value : :(getfield(x, $(QuoteNode(n))))
                   for n in fieldnames(X))...)
end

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

# This preparation pass reads the operations by index. Specializing it or
# the chain search on their tuple recompiles both for every new model.
Base.@nospecializeinfer function _ad_ordered_columns!(
        stmts, primal, @nospecialize(ops), inactive, cell = nothing)
    nops = length(ops)
    sinks = Dict{Int,NamedTuple}()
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
            sink = _column_chain!(stmts, primal, k, ops, counts, inactive, definitions, cell)
            sink === nothing || (sinks[sink.index] = sink)
        end
    end
    for k in 3:length(stmts)
        a, b, c = stmts[k-2:k]
        all(s -> Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol, (a,b,c)) || continue
        cat, gather, reduce = a.args[2], b.args[2], c.args[2]
        j, l, r = map(x -> _nonalloc_step_index(x, nops), (cat, gather, reduce))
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
        # A scan chain's only consumer here is the padded gather. Keep its
        # materialized form for fallback, and otherwise add the weighted
        # entries straight to the totals. Check both names of the result.
        if haskey(sinks, k - 4)
            w, alias = stmts[k-4:k-3]
            if Meta.isexpr(alias, :(=), 2) && alias.args[2] === w.args[1] &&
                    alias.args[1] === last(x.args) &&
                    counts[w.args[1]] == counts[alias.args[1]] == 2
                sink = sinks[k - 4]
                push!(sink.call.args, dest, pad, I)
                fallback = Expr(:block, Expr(:(=), w.args[1], sink.block), alias, a, b, reduce)
                stmts[k] = Expr(:(=), c.args[1], Expr(:if, sink.check, dest, fallback))
                for i in k-4:k-1
                    stmts[i] = nothing
                end
                continue
            end
        end
        args = (dest, x, pad, I)
        guard = Expr(:call, GlobalRef(@__MODULE__, :_shifted_columns), args...)
        if cell !== nothing
            push!(guard.args, cat.args[2], gather.args[2])
        end
        sum_op = cell === nothing ? :_sum_shifted_columns! : :_cell_sum_shifted_columns!
        fast = Expr(:call, GlobalRef(@__MODULE__, sum_op), args...)
        stmts[k] = Expr(:(=), c.args[1], Expr(:if, guard, fast, Expr(:block, a, b, reduce)))
        stmts[k-2] = stmts[k-1] = nothing
    end
    stmts
end

_column_storage(b::_ADScanBuffers) = b.full
_column_storage(b) = b

# In a broadcast with both row and column weights, index each directly.
# Use the original steps if a vector or matrix has a different shape.
function _column_weights!(checks, body)
    weights = findall(s -> Meta.isexpr(s, :sweep_weight), body)
    any(i -> body[i].args[3], weights) && any(i -> !body[i].args[3], weights) || return
    for i in weights
        value, x, vector, _ = body[i].args
        if vector
            push!(checks, :(length($x) == size(dest, 1)))
            body[i] = :($value = @inbounds $x[i])
        else
            push!(checks, :(size($x) == (1, size(dest, 2))))
            body[i] = :($value = @inbounds $x[j])
        end
    end
end

# A scan value has two readers. Compute the next column before its
# consumer reads the previous one so reverse visits the consumer first.
# A direct single use lets the producer alternate between two columns.
function _scan_schedule(code, shifted)
    if shifted && length(code.columns) == 2
        producer, consumer = code.columns
        # A read inside an hcat branch can have a shifted column index.
        # Only a top-level read is guaranteed to use the same (i, j).
        site = findfirst(s -> Meta.isexpr(s, :scan_read), consumer.body)
        if site !== nothing
            u, v = producer.buf, consumer.buf
            push!(code.checks, :(size($u) == size($v)))
            name = first(consumer.body[site].args)
            consumer.body[site] = :($name = @inbounds $u[read_column + i])
            first_setup, first_step = _scan_column_loop(code, producer; rolling = true)
            next_setup, next_step = _scan_column_loop(code, consumer)
            return quote
                $first_setup
                $next_setup
                n = size($u, 2)
                for step in 1:(n + 1)
                    if step <= n
                        j = step
                        current = isodd(j) ? 0 : rows
                        previous = rows - current
                        $first_step
                    end
                    j = step - 1
                    if 1 <= j <= n
                        read_column = isodd(j) ? 0 : rows
                        $next_step
                    end
                end
            end
        end
    end
    loops = Expr(:block)
    for scan in code.columns
        setup, body = _scan_column_loop(code, scan)
        push!(loops.args, setup, quote
            for j in axes($(scan.buf), 2)
                $body
            end
        end)
    end
    loops
end

# Use the prepared scan buffers and read hcat pieces directly.
# A trailing output, padding value and index table request a shifted sum.
@generated function _fill_scan_columns!(dest, states::Tuple, x, tail::Vararg{Any,N}) where {N}
    code = _SweepCode(Any[], Any[], 0, Any[])
    body, result = _sweep_code!(code, x, :x, :i, :j, :own, nothing)
    length(code.columns) == length(states.parameters) || return :(false)
    N == 3 && _column_weights!(code.checks, body)
    columns = _scan_schedule(code, N == 3)
    tests = foldl((a, b) -> :($a && $b), code.checks; init = :(axes(dest) == axes(x)))
    entry = map(s -> _sweep_indices(s, :direct), body)
    if N == 0
        finish = quote
            for j in axes(dest, 2), i in axes(dest, 1)
                $(entry...)
                @inbounds dest[i, j] = $result
            end
        end
    else
        N == 3 && dest <: Matrix || return :(false)
        push!(code.prelude, :((out, pad, indices) = tail))
        tests = :($tests && _shifted_columns(out, _LinearColumn(dest), pad, indices))
        # The former matrix buffer has room for a shifted column even
        # at the maximum offset. Accumulate all rows, including unselected
        # entries, so their broadcasts and ordinary derivatives still run.
        # Only the first column of totals is observable.
        tests = :($tests && size(dest, 2) >= 2)
        finish = quote
            @inbounds for i in 1:(2 * rows)
                dest[i] = zero(eltype(dest))
            end
            @inbounds for j in axes(dest, 2)
                shift = _column_offset(indices, rows, j, length(dest) + 1)
                for i in 1:shift
                    dest[i] += pad
                end
                for i in 1:rows
                    $(entry...)
                    dest[i + shift] += convert(eltype(dest), $result)
                end
            end
            @inbounds for i in 1:rows
                out[i] = dest[i]
            end
        end
    end
    quote
        Base.@_inline_meta
        $(code.prelude...)
        $tests || return false
        # All scan buffers share this leading dimension. Read it once per
        # call so the differentiated loops use a single invariant stride.
        rows = size(dest, 1)
        $(_sweep_indices(columns, :direct))
        $finish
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
Base.@nospecializeinfer function _column_chain!(
        stmts, primal, start, @nospecialize(ops), counts, inactive, definitions, cell)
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
            callee = cell === nothing ? :_fill_scan_columns! : :_cell_fill_scan_columns!
            call = Expr(:call, GlobalRef(@__MODULE__, callee), dest,
                        Expr(:tuple, states...), expr)
            check = foldr((a, b) -> :($a && $b), guards; init = Expr(:block, prep..., call))
            stmts[k] = Expr(:(=), name, Expr(:if, check, dest, block))
            for p in start:k-1
                stmts[p] = nothing
            end
            # A plate owns its output slots at runtime. Keep its separate
            # guarded sum and write-back path.
            cell === nothing || return
            return (; index = k, call, check, block)
        end
        fresh = gensym(:column)
        push!(prep, Expr(:(=), fresh, expr))
        names[name] = fresh
        current = name
    end
end
