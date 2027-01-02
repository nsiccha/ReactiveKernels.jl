# A dotted expression stays lazy until its authored materialization boundary.
# Its scalar calls share one loop, including their evaluation and error order.
struct _CppBroadcast
    f::Any
    args::Vector{Any}
end
struct _CppBroadcastScalar
    value::Any
end

function _cpp_literal_pow(ctx, f, x, ::Val{P}) where {P}
    f === (^) || _cpp_error(ctx, "a custom literal power is not translated yet")
    # Julia evaluates a negative literal power of an integer in floating point.
    if P < 0 && x isa _CppValue && x.T <: Integer
        x = _cpp_call(ctx, float, Any[x])
    end
    _cpp_call(ctx, ^, Any[x, _cpp_literal(ctx, P)])
end

_cpp_broadcast_arrays!(ctx, arrays, x) = nothing
_cpp_broadcast_arrays!(ctx, arrays, x::_CppBroadcastScalar) = nothing
function _cpp_broadcast_arrays!(ctx, arrays, x::_CppValue)
    if x.T <: Union{AbstractVector,AbstractMatrix} || _cpp_is_cube(x.T)
        push!(arrays, x)
    elseif !(x.T <: Number)
        _cpp_error(ctx, "broadcast operand representation for ", x.T, " is not translated yet")
    end
end
function _cpp_broadcast_arrays!(ctx, arrays, x::_CppBroadcast)
    _each(a -> _cpp_broadcast_arrays!(ctx, arrays, a), x.args)
end
# The rank and the runtime extent of axis `d` of an array operand. A lazily
# transposed vector or matrix (`cpp_linalg.jl`) has its own.
_cpp_broadcast_rank(x::_CppValue) = ndims(x.T)
_cpp_broadcast_extent(x::_CppValue, d) = _cpp_array_extent(x, d)

_cpp_broadcast_element(ctx, x, indices) = x
_cpp_broadcast_element(ctx, x::_CppBroadcastScalar, indices) = x.value
# The index of a broadcast loop's axis (`_cpp_broadcast_axes!`). Each operand's
# extent along it is 1 or the axis length, so its position there is in range.
# Where one stored array alone spans the axis (`sole`), that extent is the axis
# length, and the array reads at the index itself, with no repeat of a
# singleton extent to select. `spans` names the loop's flag (`_cpp_spans_flag!`),
# or is empty where the loop has none.
struct _CppAxisIndex
    name::String
    sole::Bool
    spans::String
end
_CppAxisIndex(name, sole) = _CppAxisIndex(name, sole, "")
Base.print(io::IO, i::_CppAxisIndex) = print(io, i.name)
_cpp_broadcast_position(x, d, i) = "$(_cpp_array_extent(x, d)) == 1 ? 1 : $i"
_cpp_broadcast_position(x, d, i::_CppAxisIndex) = i.sole ? i.name : "$(_cpp_array_extent(x, d)) == 1 ? 1 : $(i.name)"
function _cpp_broadcast_element(ctx, x::_CppValue, indices)
    x.T <: Union{AbstractVector,AbstractMatrix} || _cpp_is_cube(x.T) || return x
    i = first(indices)
    i isa _CppAxisIndex && _cpp_in_range_vector(x) &&
        return _cpp_in_range_read(x, i.name; repeat = !i.sole, i.spans)
    _cpp_broadcast_read(x, [_cpp_broadcast_position(x, d, indices[d]) for d in 1:ndims(x.T)])
end
# A vector (one the call owns, a `view` or a `range`) of numbers, which
# `_cpp_in_range_read` reads.
_cpp_in_range_vector(x) = x isa _CppValue && x.T <: AbstractVector && eltype(x.T) in _CPP_SCALAR_TYPES &&
    (_cpp_lazy_range(x.T) || !(x.T <: AbstractRange))
# The entry of the vector `x` at `i`, which the loop the emitter
# wrote around it keeps within `1:length(x)`, as Julia's own loops over an
# array's axes assume (`@inbounds`); with `repeat`, an extent of 1 repeats its
# entry, as a broadcast's operand does, unless the flag `spans` is set.
function _cpp_in_range_read(x::_CppValue, i; repeat = false, spans = "")
    flag = isempty(spans) ? "" : ", $spans"
    value = repeat ? "rk_cpp::broadcast_get($(x.code), $i$flag)" : "rk_cpp::in_range_get($(x.code), $i)"
    eltype(x.T) === Bool && (value = "static_cast<bool>($value)")
    _CppValue(value, eltype(x.T))
end
# The axis indices of a broadcast over `arrays`. An axis is `sole` where only
# one stored array spans it; the same array read twice spans it alone too.
function _cpp_axis_indices(arrays, indices, spans = "")
    function axis(d, i)
        spanning = _unique!(a -> a isa _CppValue ? a.code : objectid(a),
                            filter(a -> _cpp_broadcast_rank(a) >= d, arrays))
        _CppAxisIndex(i, length(spanning) == 1 && only(spanning) isa _CppValue, spans)
    end
    Any[axis(d, i) for (d, i) in enumerate(indices)]
end
# The flag of a loop over `1:n` that reads several vectors: whether each of
# them has `n` entries, so that none repeats one. It is computed once, ahead of
# the loop, which a compiler can then split in two and vectorize; a test of
# every operand's extent at every entry kept it from that. The lines of `cell`
# and its `value` are the loop's body; one that reads no flag gets none.
function _cpp_spans_flag!(ctx, spans, arrays, n, cell, value)
    isempty(spans) && return nothing
    any(line -> occursin(spans, line), cell.lines) || occursin(spans, value.code) || return nothing
    extents = ("rk_cpp::length($code) == $n" for code in _cpp_span_codes(arrays))
    _cpp_line!(ctx, "const bool $spans = $(join(extents, " && "));")
end
_cpp_spans_name!(ctx, arrays, prefix) =
    length(_cpp_span_codes(arrays)) > 1 ? _cpp_name!(ctx, Symbol(prefix, :_spans)) : ""
_cpp_span_codes(arrays) =
    unique!(_push_each!(String[], ((a::_CppValue).code for a in arrays if _cpp_in_range_vector(a))))
# The entry of the stored array `x` at the given positions.
function _cpp_broadcast_read(x::_CppValue, positions)
    value = "rk_cpp::at($(x.code), " * join(positions, ", ") * ")"
    eltype(x.T) === Bool && (value = "static_cast<bool>($value)")
    _CppValue(value, eltype(x.T))
end
function _cpp_broadcast_element(ctx, x::_CppBroadcast, indices)
    args = Any[]
    for arg in x.args
        value = _cpp_broadcast_element(ctx, arg, indices)
        if value isa _CppValue
            name = _cpp_name!(ctx, :broadcast_argument)
            kind = value.T <: AbstractArray ? "auto&& " : "auto "
            _cpp_line!(ctx, kind * name * " = " * value.code * ";")
            value = _CppValue(name, value.T, value.owned, value.literal)
        end
        push!(args, value)
    end
    _cpp_call(ctx, x.f, args)
end

_cpp_materialize(ctx, value::_CppValue; writable = ()) = value
_cpp_materialize(ctx, broadcast::_CppBroadcast; writable = ()) =
    _cpp_broadcast_array(ctx, _cpp_broadcast_cells(ctx, broadcast); writable)
# `f.(args...; k = v)`: the broadcast over the arguments alone of a function of
# their elements that captures the keywords' values (`Emission.dotted_keywords`).
# The core leaves such a call as written, so its parts are rewritten here.
function _cpp_dotted_keywords(ctx, call)
    parts = Any[(_kernel_native_broadcasts(x; in_dotted = true) for x in call.operands)...,
                (_kernel_native_broadcasts(last(k)) for k in call.keywords)...][call.order]
    order = _cpp_operand_order(parts)
    values = Any[]
    for (j, x) in enumerate(parts)
        value = _cpp_argument!(ctx, _cpp_keep!(ctx, _cpp_expr(ctx, x), order, j), false)
        _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
        push!(values, value)
    end
    _cpp_check_kept(ctx, order)
    values = Any[_cpp_current(ctx, a) for a in values[invperm(call.order)]]
    n, names = length(call.operands), first.(call.keywords)
    # A function that a call of this function's body is in may bind the same names.
    outer = [name => ctx.locals[name] for name in names if haskey(ctx.locals, name)]
    f = try
        _each(((name, value),) -> ctx.locals[name] = value, _zip(names, values[n+1:end]))
        _cpp_closure(ctx, _kernel_native_broadcasts(call.lambda))
    finally
        _each(name -> delete!(ctx.locals, name), names)
        _each(((name, value),) -> ctx.locals[name] = value, outer)
    end
    _cpp_materialize(ctx, _CppBroadcast(f, Any[_cpp_stored_entries(ctx, a) for a in values[1:n]]))
end
# The operands of the dotted expression `ex` (`f(args...)`, a materialization)
# whose storage its loop may write: the bindings of a portable local that the
# expression reads for the last time and only it holds (`_CppOwnership`'s
# `dotted`), read at the loop's index. Every other read of such a local in
# the expression runs before the loop, and none may hold its storage, so the
# loop reads each entry before it writes it. The locals' marks end here.
function _cpp_dotted_writable(ctx, ex, f, args)
    writable = Set{String}()
    f === _native_broadcast_materialize && length(args) == 1 && only(args) isa _CppBroadcast || return writable
    reads = _cpp_last_read_names(ctx)
    names = Symbol[]
    for (name, expression) in reads.dotted
        expression === ex || continue
        value = get(ctx.locals, name, nothing)
        value isa _CppValue && value.code in ctx.ownership.dotted || continue
        delete!(ctx.ownership.dotted, value.code)
        push!(names, name)
    end
    isempty(names) && return writable
    _cpp_dotted_operands!(writable, names, ex.args[2], only(args)) || empty!(writable)
    writable
end
# The broadcast tree `syn` lowered as `low`: whether no operand but a direct
# read of `names` reaches their storage, collecting those reads' bindings.
function _cpp_dotted_operands!(writable, names, syn, low)
    _cpp_is_broadcasted(syn) && low isa _CppBroadcast && length(syn.args) == length(low.args) + 2 || return false
    _cpp_mentions(syn.args[2], names) && return false
    for (x, value) in _zip(@view(syn.args[3:end]), low.args)
        if x isa Symbol && x in names
            value isa _CppValue && value.T <: Vector || return false
            push!(writable, value.code)
        elseif _cpp_is_broadcasted(x)
            _cpp_dotted_operands!(writable, names, x, value) || return false
        elseif _cpp_mentions(x, names)
            value isa _CppValue && !_cpp_has_array(value.T) || return false
        end
    end
    true
end
function _cpp_broadcast_cells(ctx, broadcast::_CppBroadcast)
    arrays = Any[]
    _cpp_broadcast_arrays!(ctx, arrays, broadcast)
    _cpp_broadcast_cells(ctx, arrays, :broadcast) do cell, indices, spans
        _cpp_value(cell, _cpp_broadcast_element(cell, broadcast, _cpp_axis_indices(arrays, indices, spans)))
    end
end

# Dotted expressions and authored plates differ in the code for one cell,
# but use the same axes, traversal order and lifetime for cell temporaries.
_cpp_broadcast_loop(emit_cell, ctx, arrays, prefix; setup = ()) =
    _cpp_broadcast_array(ctx, _cpp_broadcast_cells(emit_cell, ctx, arrays, prefix); setup)

# One cell's code and the names of the axes it runs over. Its destination is
# an array of its own (`_cpp_broadcast_array`) or a part of a larger one
# (`_cpp_cat`).
function _cpp_broadcast_cells(emit_cell, ctx, arrays, prefix)
    rank = maximum((_cpp_broadcast_rank(a) for a in arrays); init=0)
    lengths = [_cpp_name!(ctx, Symbol(prefix, :_length)) for _ in 1:rank]
    indices = [_cpp_name!(ctx, Symbol(prefix, :_index)) for _ in 1:rank]
    out = _cpp_name!(ctx, Symbol(prefix, :_output))
    cell = _cpp_subcontext(ctx)
    order = ctx.ownership.views.count
    spans = rank == 1 ? _cpp_spans_name!(ctx, arrays, prefix) : ""
    value = _cpp_repeated_once(() -> emit_cell(cell, indices, spans), ctx, arrays)
    (; arrays, prefix, rank, lengths, indices, out, cell, value, order, spans)
end
# The runtime extent of each axis, which checks that the operands' axes agree.
function _cpp_broadcast_axes!(ctx, cells)
    for (d, n) in enumerate(cells.lengths)
        _cpp_line!(ctx, "int64_t $n = 1;")
        for array in cells.arrays
            _cpp_line!(ctx, "$n = rk_cpp::broadcast_length($n, $(_cpp_broadcast_extent(array, d)));")
        end
    end
end
# The loops that compute every cell and store it in `out` at `position`.
# `in_range` is `_cpp_store!`'s: `out` is a vector that `position` stays in.
function _cpp_broadcast_fill!(ctx, cells, out, position; in_range = false)
    (; cell, value) = cells
    # Julia visits the first axis fastest. Rank fixes this nest; every extent
    # stays a runtime value, including singleton and empty axes.
    cells.rank == 1 && _cpp_spans_flag!(ctx, cells.spans, cells.arrays, only(cells.lengths), cell, value)
    for (i, n) in Iterators.reverse(collect(_zip(cells.indices, cells.lengths)))
        _cpp_line!(ctx, "for (int64_t $i = 1; $i <= $n; ++$i) {")
    end
    mark = _cpp_loop_mark!(ctx, cell.lines, value.code)
    append!(ctx.lines, cell.lines)
    held = _cpp_name!(ctx, Symbol(cells.prefix, :_value))
    _cpp_line!(ctx, "auto $held = $(value.code);")
    _cpp_store!(ctx, out, position, held; in_range)
    # Older outputs precede this iteration's mark. Keep only this cell's
    # roots to avoid scanning all previous cells on every iteration.
    mark === nothing || push!(ctx.lines, _cpp_loop_release(mark, [held]))
    _each(_ -> _cpp_line!(ctx, "}"), cells.indices)
end
# `writable` holds operands whose storage the result may take
# (`_cpp_dotted_writable`): a vector of the result's type and length.
function _cpp_broadcast_array(ctx, cells; setup = (), writable = ())
    (; rank, lengths, out, cell, value) = cells
    if isempty(cells.arrays)
        _cpp_line!(cell, "return $(value.code);")
        return _CppValue(_cpp_wrap_array(ctx, cell.lines, value.T, value.owned, [value.code], cells.order),
                         value.T, value.owned)
    end
    child = _cpp_subcontext(ctx)
    T = value.T
    rank == 3 && !(T in _CPP_SCALAR_TYPES) && _cpp_error(ctx,
        "a broadcast over three axes with elements of type ", T, " is not translated yet; with real numbers or Booleans it is")
    type = _cpp_array_element(ctx, T)
    _cpp_broadcast_axes!(child, cells)
    _cpp_give_deferred!(child, cells.arrays, rank == 1 ? only(lengths) : "")
    # The fill below writes every entry of the result.
    allocated = rank >= 2 ? "rk_cpp::$(_cpp_filled!(ctx, rank))<$type>(" * join(lengths, ", ") * ", $type{})" :
        "rk_cpp::uninitialized<$type>($(only(lengths)))"
    target = rank == 1 ? findfirst(a -> a isa _CppValue && a.code in writable && a.owned === true &&
                                        a.T === Vector{T}, cells.arrays) : nothing
    if target === nothing
        _cpp_line!(child, "auto $out = $allocated;")
    else
        a = cells.arrays[target].code
        _cpp_line!(child, "auto $out = $a.n == $(only(lengths)) ? $a : $allocated;")
    end
    # Validate all axes and allocate the result before evaluating any cell
    # work. A zero extent on either axis skips even the shared recipes.
    if !isempty(setup)
        _cpp_line!(child, "if (rk_cpp::length($out) > 0) {")
        append!(child.lines, setup)
    end
    # A vector result has an entry for each index of its one axis.
    _cpp_broadcast_fill!(child, cells, out, join(cells.indices, ", "); in_range = rank == 1)
    isempty(setup) || _cpp_line!(child, "}")
    _cpp_line!(child, "return $out;")
    R = Array{T,rank}
    built = _cpp_new_array(ctx, child.lines, R)
    _cpp_has_array(T) ? _cpp_note_elements!(ctx, built, [_cpp_trace(cell, value.code)]) : built
end

# An array a loop of its own fills (`_cpp_built`). Where its elements are
# numbers, nothing else holds any of its storage, so a call that takes
# storage (`_cpp_pass_storage!`, `cumsum`) may take it over too.
function _cpp_new_array(ctx, lines, R)
    value = _cpp_built(ctx, lines, R)
    eltype(R) in _CPP_SCALAR_TYPES && push!(ctx.ownership.fresh, value.code)
    value
end

# A scan step's split into the work its shared operands decide, which runs once
# ahead of a nonempty scan, and the rest (`_source_plate_split`): a gather
# `mu[rows]` the step reads at its index would otherwise cost the whole gather
# at every step. Storage allocated ahead of the loop outlives each step, so an
# array may leave the step as well as a number, unless the carry is an array: a
# step may return the array it made, for the next one to write into.
function _cpp_scan_split(ctx, p, args, shared)
    types = Tuple(_cpp_operand_type(a) for a in args)
    shared_types = Tuple(j in shared && a isa _CppValue && isconcretetype(T) ? T : nothing
                         for (j, (a, T)) in enumerate(_zip(args, types)))
    arrays = !_cpp_has_array(first(types))
    get!(ctx.helpers.cache, (:scan_split, _CppSame(p), shared_types, types)) do
        split = _source_plate_split(p, shared_types; all_types = types, output_allowed = T -> T in _CPP_SCALAR_TYPES ||
            arrays && T <: Union{Vector,Matrix} && eltype(T) in _CPP_SCALAR_TYPES)
        # A step that writes an array of its own needs a new one each time.
        split !== nothing && _cpp_writes_shared(split) ? nothing : split
    end
end
# Whether a recipe that stays in the step writes into a value moved ahead of the
# loop: an indexed or dotted assignment into it, or a call `f!(…)` it is passed to.
function _cpp_writes_shared(split)
    cid(v) = canon_id(split.row.graph, v.id)
    outputs = Set(cid(v) for v in split.outputs)
    any(split.row.recipes) do r
        js = [j for (j, v) in enumerate(r.inputs) if cid(v) in outputs]
        isempty(js) && return false
        source = _cpp_step_body(r)
        source === nothing && return r.op isa Function && endswith(String(nameof(r.op)), "!")
        _cpp_may_write(source.body, [source.params[j] for j in js])
    end
end
function _cpp_may_write(ex, names)
    ex isa Expr || return false
    if _kernel_assignment_head(ex.head) && length(ex.args) == 2
        target = ex.args[1]
        while Meta.isexpr(target, (:ref, :.))
            target = target.args[1]
        end
        (target !== ex.args[1] || startswith(String(ex.head), ".")) && target in names && return true
    elseif ex.head === :call
        f = ex.args[1]
        f isa QuoteNode && (f = f.value)
        f isa GlobalRef && (f = f.name)
        f isa Function && (f = nameof(f))
        f isa Symbol && endswith(String(f), "!") && any(x -> x in names, @view ex.args[2:end]) && return true
    end
    any(x -> _cpp_may_write(x, names), ex.args)
end

# Structured plan operations retain one runtime loop irrespective of input sizes.
function _cpp_scan!(ctx, op::_AuthoredScanOp{K,A,I,H}, args) where {K,A,I,H}
    last_shared = length(args) - H
    iterated = Int[i for i in 2:last_shared if !(i in A)]
    shared = Int[i for i in 2:last_shared if i in A]
    isempty(iterated) && _cpp_error(ctx, "a scan needs an iterated operand")
    any(a -> a isa _CppValue && a.T <: AbstractMatrix, args) && _cpp_error(ctx,
        "a matrix operand of a scan is not translated yet")
    # Its outputs would take the array's three axes.
    any(j -> args[j] isa _CppValue && _cpp_is_cube(args[j].T), iterated) && _cpp_error(ctx,
        "a scan over an array with three axes is not translated yet; as a shared operand it is")
    any(j -> !(j in shared) && args[j] isa _CppTransposed, eachindex(args)) && _cpp_error(ctx,
        "a scan over a transposed array is not translated yet; as a shared operand it is")
    child = _cpp_subcontext(ctx)
    !_cpp_is_portable(ctx) && _cpp_has_array(args[1].T) && _cpp_error(ctx,
        "array-valued scan carry requires reference-preserving storage, not translated yet")
    n, i, carry, out = (_cpp_name!(ctx, s) for s in (:scan_length, :scan_index, :carry, :scan_output))
    _cpp_line!(child, "const int64_t $n = rk_cpp::length($(args[first(iterated)].code));")
    for j in iterated[2:end]
        _cpp_guard!(child, "rk_cpp::length($(args[j].code)) != $n", 1,
                    "std::invalid_argument(\"RK scan lengths differ\")")
    end
    _cpp_line!(child, "auto $carry = $(args[1].code);")
    step_args = Any[_CppValue(carry, args[1].T, args[1].owned)]
    append!(step_args, (_CppValue("rk_cpp::at($(args[j].code), $i)", eltype(args[j].T)) for j in iterated))
    append!(step_args, args[shared])
    offset = I ? "int64_t(1)" : "int64_t(0)"
    if H
        h = args[end]
        h.T <: Union{Number,AbstractVector} || _cpp_error(ctx, "named-column history is not translated yet")
        T = h.T <: AbstractVector ? eltype(h.T) : h.T
        !_cpp_is_portable(ctx) && T === Bool && _cpp_error(ctx,
            "Boolean scan history is not supported by the exception runtime's packed storage")
        offset = h.T <: AbstractVector ? "rk_cpp::length($(h.code))" : "int64_t(0)"
        fill = h.T <: AbstractVector ? "0" : h.code
        _cpp_line!(child, "auto $out = rk_cpp::filled<$(_cpp_type(T))>(rk_cpp::checked_size_add($n, $offset), $fill);")
        if h.T <: AbstractVector
            seed_i = _cpp_name!(ctx, :seed_index)
            _cpp_line!(child, "for (int64_t $seed_i = 1; $seed_i <= $offset; ++$seed_i) {")
            _cpp_store!(child, out, seed_i, "rk_cpp::at($(h.code), $seed_i)")
            _cpp_line!(child, "}")
        end
        push!(step_args, _CppValue("rk_cpp::prefix($out, rk_cpp::length($out))", _ScanHistory{T,Vector{T}}))
    end
    plan, setup, first_step = op.kernel.plan, _cpp_subcontext(child; locals = Dict{Symbol,Any}()), nothing
    split = _cpp_scan_split(ctx, plan, step_args, eachindex(shared) .+ 1 .+ length(iterated))
    if split !== nothing
        # What runs ahead of the loop reads the first step's carry and elements.
        first_args = Any[args[1]; [_CppValue("rk_cpp::at($(args[j].code), int64_t(1))", eltype(args[j].T)) for j in iterated];
                         step_args[(2 + length(iterated)):end]]
        cid(v) = canon_id(plan.graph, v.id)
        read = Set(cid(v) for v in split.shared.have)
        values = Dict{ValueId,Any}(cid(v) => a for (v, a) in _zip(plan.have, first_args) if cid(v) in read)
        # Every step reads these values, so none of them passes its storage on.
        _cpp_plan_body!(setup, split.shared, values; kept = split.outputs)
        for v in split.outputs
            value = values[cid(v)]
            # Every step reads it, so no step takes over its storage.
            _cpp_end_expiry!(ctx, value)
            push!(step_args, value isa _CppValue && _cpp_has_array(value.T) ? _cpp_borrow(value) : value)
        end
        held = _source_first_cell_values(plan, split)
        isempty(held) || (first_step = (; values = held, lines = setup.lines, closed = Ref(0), test = "$i == 1"))
        plan = split.row
    end
    step = _cpp_repeated_once(() -> _cpp_plan_call(child, plan, step_args; first_cell = first_step), ctx, args)
    step.T <: Tuple && fieldcount(step.T) == 2 || _cpp_error(ctx, "scan step must return (carry, output)")
    C, T = fieldtypes(step.T)
    type = _cpp_array_element(ctx, T)
    _cpp_has_array(T) && _cpp_error(ctx, "array-valued scan outputs are not translated yet")
    C == args[1].T || _cpp_error(ctx, "a scan whose first step changes the carry type is not translated yet")
    if H
        HT = args[end].T <: AbstractVector ? eltype(args[end].T) : args[end].T
        T == HT || _cpp_error(ctx, "scan output differs from history storage element type")
    else
        I && T != args[1].T && _cpp_error(ctx, "included scan seed differs from output type")
        _cpp_line!(child, "auto $out = rk_cpp::filled<$type>(rk_cpp::checked_size_add($n, $offset), $type{});")
        I && _cpp_store!(child, out, "1", args[1].code)
    end
    value = _cpp_name!(ctx, :step)
    ahead = !isempty(setup.lines)
    ahead && append!(child.lines, ["if ($n > 0) {"; setup.lines])
    mark = _cpp_loop_mark!(child, step.code)
    _cpp_line!(child, "for (int64_t $i = 1; $i <= $n; ++$i) {")
    _cpp_line!(child, "  auto $value = $(step.code);")
    _cpp_line!(child, "  $carry = std::get<0>($value);")
    _cpp_store!(child, out, "$offset + $i", "std::get<1>($value)")
    mark === nothing || push!(child.lines, "  " * _cpp_loop_release(mark, [carry]))
    _cpp_line!(child, "}")
    ahead && _cpp_line!(child, "}")
    _cpp_line!(child, "return $out;")
    _cpp_built(ctx, child.lines, Vector{T})
end

_cpp_has_array(T) = _stored_array(T) || _cpp_is_qr_q(T) ||
    (_cpp_is_record(T) && any(_cpp_has_array, _cpp_record_types(T)))

# The elements of a tuple a plate runs over, as a vector. Its elements are
# numbers of one type, such as the coordinates of scalar parameters packed
# for one prior; other tuples would need a cell type per element.
function _cpp_plate_tuple(ctx, a)
    Ts = fieldtypes(a.T)
    !isempty(Ts) && allequal(Ts) && first(Ts) <: Number || _cpp_error(ctx, "a plate over a ", a.T,
        " is not translated yet; one over a nonempty tuple of numbers of one type is")
    name, elements = _cpp_name!(ctx, :plate_tuple), _cpp_name!(ctx, :plate_elements)
    _cpp_line!(ctx, "const auto& $name = $(a.code);")
    vector = _cpp_vector_of(ctx, Any[_CppValue("std::get<$(i - 1)>($name)", T) for (i, T) in enumerate(Ts)],
                            first(Ts))
    _cpp_line!(ctx, "auto $elements = $(vector.code);")
    _CppValue(elements, vector.T, true)
end

# Whether every cell of a plate reads the same value of an input of type `T`: a
# number, or whatever a `Ref` holds. Only a number computed from them leaves the
# cell, as storage allocated in a cell is released with it.
_cpp_plate_shares(T, atomic::Bool) = T isa Type && (atomic ? isconcretetype(T) : T in _CPP_SCALAR_TYPES)

# The invariant split of a plate reached inside a closure or a rule region,
# which has no `_HoistedPlateOp` to carry one (`plate_invariants.jl`).
function _cpp_plate_split(ctx, op::_AuthoredPlateOp{K,A}, args) where {K,A}
    p = op.kernel.plan
    arg_types = Tuple(a isa Union{_CppValue,_CppTransposed,_CppSlices} ? _cpp_operand_type(a) : Any for a in args)
    all_types = Tuple(_plate_contract_argument_type(T, j in A) for (j, T) in enumerate(arg_types))
    shared_types = Tuple(a isa _CppValue && _cpp_plate_shares(T, j in A) ? all_types[j] : nothing
                         for (j, (a, T)) in enumerate(_zip(args, arg_types)))
    get!(ctx.helpers.cache, (:plate_split, _CppSame(p), shared_types, all_types)) do
        _source_plate_split(p, shared_types; all_types,
            output_allowed = T -> T in _CPP_SCALAR_TYPES)
    end
end

# Emit the invariant scalar recipes of `split` ahead of the loop. Where the
# first cell's own statements run among them, they read its elements.
function _cpp_plate_inputs!(ctx, op::_AuthoredPlateOp{K,A}, args; split) where {K,A}
    p = op.kernel.plan
    split === nothing && return p, args
    isempty(split.shared.recipes) && return split.row, args
    shared_ids = Set(canon_id(p.graph, v.id) for v in split.shared.have)
    first_cell = ("int64_t(1)", "int64_t(1)")
    values = Dict{ValueId,Any}(canon_id(p.graph, v.id) =>
            (j in A ? a : _cpp_broadcast_element(ctx, a, first_cell))
        for (j, (v, a)) in enumerate(_zip(p.have, args)) if canon_id(p.graph, v.id) in shared_ids)
    _cpp_plan_body!(ctx, split.shared, values; kept = split.outputs)
    shared = Any[values[canon_id(p.graph, v.id)] for v in split.outputs]
    split.row, Any[args; shared]
end

function _cpp_plate!(ctx, op::_AuthoredPlateOp{K,A}, args; split = nothing) where {K,A}
    isempty(op.axis_checks) || _cpp_error(ctx, "absorbed plate axis checks are not translated yet")
    args = Any[j in A ? a : _cpp_stored_entries(ctx, a) for (j, a) in enumerate(args)]
    # A tuple contributes a vector axis. Shared arguments (Ref) contribute
    # no axes and the cell receives them whole.
    args = Any[!(j in A) && a isa _CppValue && a.T <: Tuple ? _cpp_plate_tuple(ctx, a) : a
               for (j, a) in enumerate(args)]
    arrays = Any[a for (j, a) in enumerate(args) if !(j in A) && _cpp_is_array(a)]
    if isempty(arrays)
        split === nothing && return _cpp_plan_call(ctx, op.kernel.plan, args)
        row, inputs = _cpp_plate_inputs!(ctx, op, args; split)
        return _cpp_plan_call(ctx, row, inputs)
    end
    setup = _cpp_subcontext(ctx; locals = Dict{Symbol,Any}())
    split === nothing && (split = _cpp_plate_split(ctx, op, args))
    row, inputs = _cpp_plate_inputs!(setup, op, args; split)
    held = _source_first_cell_values(op.kernel.plan, split)
    _cpp_broadcast_loop(ctx, arrays, :plate; setup = setup.lines) do cell, indices, spans
        axes = _cpp_axis_indices(arrays, indices, spans)
        # The shared work's values follow the plate's own arguments.
        cell_args = Any[j in A || j > length(args) ? a : _cpp_broadcast_element(cell, a, axes)
                        for (j, a) in enumerate(inputs)]
        isempty(held) && return _cpp_plan_call(cell, row, cell_args)
        first_cell = (; values = held, lines = setup.lines, closed = Ref(0),
                      test = join((i * " == 1" for i in indices), " && "))
        _cpp_plan_call(cell, row, cell_args; first_cell)
    end
end

# `ex`, a generator's element or its condition, with a local of its own for each
# variable of `iterators` that it assigns. The variable is an argument of Julia's
# closure: what `ex` assigns it reaches neither the sequence, nor the next step,
# nor the other of the two.
function _cpp_own_variables(ex, iterators)
    names = [x.args[1] for x in iterators if Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol &&
             _cpp_rebinds(ex, x.args[1])]
    isempty(names) ? ex : Expr(:let, Expr(:block, (Expr(:(=), name, name) for name in names)...), ex)
end

# `f(generator; init)` and `f(g, generator; init)` for a reduction `f` (`_CPP_FOLDS`), of
# which `arguments` are written in the call.
function _cpp_generator_call(ctx, f, arguments)
    keywords = _cpp_call_keywords(ctx, arguments)
    first.(keywords) in ([], [:init]) || _cpp_error(ctx, "unsupported generator reduction keyword")
    operands = filter(!_cpp_is_keyword, arguments)
    Meta.isexpr(last(operands), :generator) && length(operands) <= 2 ||
        _cpp_error(ctx, "`", f, "` over a generator takes at most a function beside it")
    generator = last(operands)
    if isempty(keywords)
        g = length(operands) == 1 ? identity : _cpp_expr(ctx, first(operands))
        initial = nothing
    else
        # Julia computes the sequences at the generator's place in the call, and
        # its elements only in the reduction. A computed `init` can come first.
        # The order matters even without common names (aliases, exceptions).
        filtered = Meta.isexpr(generator.args[2], :filter)
        iterators = filtered ? generator.args[2].args[2:end] : generator.args[2:end]
        all(x -> Meta.isexpr(x, :(=), 2), iterators) ||
            _cpp_error(ctx, "unsupported generator iterator")
        positional = Any[operands[1:end-1]..., (x.args[2] for x in iterators)...]
        steps = Int[]
        for step in Emission.call_order(arguments)
            if step == length(operands)
                append!(steps, step:length(positional))
            else
                push!(steps, step < length(operands) ? step : length(positional) + 1)
            end
        end
        values = _cpp_values_in_order!(ctx, positional, keywords, steps)
        values isa _CppValue && return _cpp_bottom!(ctx, values)
        sequences, given = values
        # An empty splat before the generator passes no function.
        g = length(sequences) == length(iterators) ? identity : popfirst!(sequences)
        length(sequences) == length(iterators) ||
            _cpp_error(ctx, "`", f, "` over a generator takes at most a function beside it")
        iterators = Any[Expr(:(=), x.args[1], _CppEvaluated(v)) for (x, v) in _zip(iterators, sequences)]
        generator = Expr(:generator, generator.args[1],
            (filtered ? (Expr(:filter, generator.args[2].args[1], iterators...),) : iterators)...)
        initial = _cpp_value(ctx, last(only(given)))
    end
    g isa _CppValue && _cpp_error(ctx, "`", f, "` of a runtime callable is not translated yet")
    _cpp_generator_reduction(ctx, f, g, generator, initial)
end

# `f(g(h(i, j)) for i in a, j in b if p; init)` for `f` one of `sum`, `prod`, `maximum` and
# `minimum`. Julia evaluates every sequence once, before any index exists, and runs the
# first index fastest: the last iterator is the outermost loop. The condition is tested in
# the innermost one.
function _cpp_generator_reduction(ctx, f, g, generator, initial)
    element, iterators, condition = generator.args[1], generator.args[2:end], nothing
    operation, combine = _CPP_FOLDS[f]
    if length(iterators) == 1 && Meta.isexpr(only(iterators), :filter)
        condition, iterators = only(iterators).args[1], only(iterators).args[2:end]
    end
    # Without `init`, only a sum or product of a generator of its own variable has a value
    # for no entries.
    total = f in (sum, prod) && length(iterators) == 1 && Meta.isexpr(only(iterators), :(=), 2) &&
        element === only(iterators).args[1] && g in (identity, abs, abs2)
    element, condition = (_cpp_own_variables(ex, iterators) for ex in (element, condition))
    g === identity || (element = Expr(:call, g, element))
    child = _cpp_subcontext(ctx)
    several = length(iterators) > 1
    assigning = Expr(:block, condition, element)
    sequences, copied = _CppValue[], _CppTakenView[]
    for iterator in iterators
        Meta.isexpr(iterator, :(=), 2) && iterator.args[1] isa Symbol ||
            _cpp_error(ctx, "a ", f === sum ? "sum" : "`$f`",
                       " over a destructured index, `for (a, b) in x`, is not translated yet")
        sequence = _cpp_stored_entries(child, _cpp_value(child, _cpp_expr(child, iterator.args[2])))
        # An inner loop runs over its sequence again, and a range's bounds
        # proof reads its ends, so both need a name.
        ranged = _cpp_is_portable(child) && _cpp_bounds_range(sequence.T)
        if ranged
            name = _cpp_name!(child, :sequence)
            _cpp_line!(child, "const auto $name = $(sequence.code);")
            sequence = _CppValue(name, sequence.T, sequence.owned)
        elseif several || _cpp_loses_array(child, sequence, assigning)
            sequence = _cpp_generator_sequence!(child, sequence, assigning, copied, _cpp_name!(child, :sequence))
        end
        push!(sequences, sequence)
    end
    setup = splice!(child.lines, eachindex(child.lines))
    # The body assigns the enclosing function's locals, as a loop's does.
    roots = _cpp_carried_roots!(child, assigning)
    # Outermost first: the index, its sequence, its name in Julia and the proof
    # that an access at it stays in range.
    loops = Tuple{String,_CppValue,Symbol,Any}[]
    for (iterator, sequence) in Iterators.reverse(collect(_zip(iterators, sequences)))
        symbol = iterator.args[1]
        index = _cpp_name!(child, symbol)
        parent = _cpp_subcontext(child)
        variable = _cpp_declare_local!(child, symbol, _CppValue(index, eltype(sequence.T)))
        _cpp_bounds_loop!(child, parent, symbol, variable, sequence.T, sequence.code, element)
        proof = length(child.bounds) > length(parent.bounds) ? last(child.bounds) : nothing
        push!(loops, (index, sequence, symbol, proof))
    end
    predicate, test, body, value = _cpp_generator_body!(ctx, child, sequences) do
        local predicate, body = _cpp_subcontext(child), _cpp_subcontext(child)
        (predicate, condition === nothing ? nothing : _cpp_boolean(predicate, _cpp_expr(predicate, condition)),
         body, _cpp_value(body, _cpp_expr(body, element)))
    end
    _cpp_check_loop_copies(child, copied)
    T = Base.promote_op(operation, initial === nothing ? value.T : initial.T, value.T)
    f === sum || T in _CPP_SCALAR_TYPES ||
        _cpp_error(ctx, "`", f, "` over a generator with result type ", T, " is not translated yet")
    name = _cpp_name!(ctx, nameof(f))
    # `false * Inf` is zero in Julia and `0.0 * Inf` is NaN: a `Bool` starts a product of
    # floats at its first term.
    if f === prod && initial !== nothing && initial.T === Bool && T <: AbstractFloat
        start = _cpp_name!(ctx, :start)
        _cpp_line!(child, "const bool $start = $(initial.code);")
        initial = _CppValue(start, Bool)
    else
        start = nothing
    end
    init = initial !== nothing ? initial.code : f === prod ? _cpp_literal(ctx, one(T)).code : "$(_cpp_type(T)){}"
    _cpp_line!(child, "$(_cpp_type(T)) $name = $init;")
    # Without init the first accepted term is the seed, even when it is negative zero.
    seeded = initial === nothing || start !== nothing ? _cpp_name!(ctx, :seeded) : nothing
    seeded === nothing || _cpp_line!(child, "bool $seeded = false;")
    append!(child.lines, setup)
    # What a step assigned to a root is freed once a later step replaces it, so
    # the mark then precedes every step.
    allocating = (predicate.lines, something(test, ""), body.lines, value.code)
    mark, head = isempty(roots) ? nothing : _cpp_loop_mark!(child, allocating...), 0
    for (k, (index, sequence, symbol, proof)) in enumerate(loops)
        proof === nothing || append!(child.lines, proof.lines)
        head = length(child.lines)
        # A record or an array is read where it is stored, a number as itself.
        type = eltype(sequence.T) <: Union{AbstractFloat,Integer} ? "auto" : "auto&"
        # A number is its one entry (`_cpp_number_entries`), which C++'s range
        # loop reads from a list of it.
        code = _cpp_is_number(sequence) ? "std::initializer_list<$(_cpp_type(sequence.T))>{$(sequence.code)}" : sequence.code
        _cpp_line!(child, "for (" * _cpp_range_element(type, index, symbol, element, condition) * " : $code) {")
        k == length(loops) && isempty(roots) && (mark = _cpp_loop_mark!(child, allocating...))
    end
    if test !== nothing
        append!(child.lines, predicate.lines)
        _cpp_line!(child, "if ($(_cpp_statement_condition(test))) {")
    end
    append!(child.lines, body.lines)
    term = value.code
    if seeded !== nothing || f !== sum
        term = _cpp_name!(child, :term)
        _cpp_line!(child, "const auto $term = $(value.code);")
    end
    if seeded !== nothing
        seed = start === nothing ? term : _cpp_value(child, _cpp_call(child, *, Any[initial, _CppValue(term, value.T)])).code
        _cpp_line!(child, "if (!$seeded) { $name = $seed; $seeded = true; } else {")
    end
    if f === sum
        _cpp_line!(child, T <: Integer ?
            "$name = $(_cpp_integer_arithmetic(child, "add", T, name, term));" :
            "$name += $term;")
    else
        entry = _CppValue(term, value.T)
        f === prod || value.T === T || (entry = _cpp_value(child, _cpp_call(child, T, Any[entry])))
        step = _cpp_value(child, _cpp_call(child, combine, Any[_CppValue(name, T), entry]))
        _cpp_line!(child, "$name = $(step.code);")
    end
    seeded === nothing || _cpp_line!(child, "}")
    test === nothing || _cpp_line!(child, "}")
    mark === nothing || push!(child.lines, _cpp_loop_release(mark, roots))
    _cpp_line!(child, "}")
    _cpp_bounds_version!(child, head, last(loops)[4], element)
    _each(_ -> _cpp_line!(child, "}"), 2:length(loops))
    if initial === nothing && !total
        _cpp_guard!(child, "!$seeded", 10, "std::runtime_error(\"$(_CPP_EMPTY_REDUCTION)\")")
    end
    _cpp_line!(child, "return $name;")
    _CppValue(_cpp_wrap(ctx, child.lines, T), T)
end

# `[f(x) for x in xs]` and `[f(x, y) for x in xs, y in ys]`, and their typed
# form `T[...]`: a fresh array filled in Julia's iteration order. One iterator
# gives an array of its sequence's shape (a vector, or a matrix for a matrix),
# two give a matrix whose first axis follows the first iterator, which runs
# fastest. Each sequence is evaluated once, before any element; the element
# type is the element expression's (converted to `T` in the typed form), as
# Julia infers it for a type-stable body, so an empty comprehension has it
# too. Every axis stays a runtime loop. A filter or nested `for` clauses give
# a length the data decide (`_cpp_grown_comprehension`); more than three
# iterators are not translated yet.
function _cpp_comprehension(ctx, generator, T)
    (Meta.isexpr(generator, :flatten) ||
     Meta.isexpr(generator, :generator) && any(x -> Meta.isexpr(x, :filter), generator.args[2:end])) &&
        return _cpp_grown_comprehension(ctx, generator, T)
    generator isa Expr && generator.head === :generator || _cpp_error(ctx,
        "a comprehension of the form `", generator, "` is not translated yet")
    generator = _cpp_destructured_generator(generator)
    iterators = generator.args[2:end]
    generator = Expr(:generator, _cpp_own_variables(generator.args[1], iterators), iterators...)
    several = length(iterators) > 1
    length(iterators) in 1:3 || _cpp_error(ctx,
        "a comprehension over more than three iterators is not translated yet")
    child = _cpp_subcontext(ctx)
    sequences, copied = _CppValue[], _CppTakenView[]
    for iterator in iterators
        iterator isa Expr && iterator.head === :(=) && iterator.args[1] isa Symbol ||
            _cpp_error(ctx, "a destructured comprehension iterator is not translated yet")
        sequence = _cpp_stored_entries(child, _cpp_value(child, _cpp_expr(child, iterator.args[2])))
        sequence.T <: AbstractArray || _cpp_error(ctx, "a comprehension over a ", sequence.T,
            " is not translated yet; one over a vector, a matrix or a unit range is")
        several && !(sequence.T <: AbstractVector) && _cpp_error(ctx, "a comprehension over ",
            length(iterators) == 2 ? "two" : "three", " iterators of which one is a matrix is not translated yet")
        push!(sequences, _cpp_generator_sequence!(child, sequence, generator.args[1], copied, _cpp_name!(ctx, :sequence)))
    end
    # The element expression assigns the enclosing function's locals, as a
    # loop's body does.
    roots = _cpp_carried_roots!(child, generator.args[1])
    start = _cpp_subcontext(child)
    _cpp_shadow_locals!(start, generator.args[1])
    elements = String[]
    for (iterator, sequence) in _zip(iterators, sequences)
        element = _cpp_name!(ctx, iterator.args[1])
        push!(elements, element)
        delete!(start.declarations, iterator.args[1])
        variable = _cpp_declare_local!(start, iterator.args[1], _CppValue(element, eltype(sequence.T)))
        # A read `x[i]` over a range that lies in `x` compares no bound, as in a
        # `for` loop.
        length(iterators) == 1 && _cpp_bounds_loop!(start, child, iterator.args[1], variable,
                                                    sequence.T, sequence.code, generator.args[1])
    end
    proof = length(start.bounds) > length(child.bounds) ? last(start.bounds) : nothing
    body, value = _cpp_generator_body!(ctx, start, sequences) do
        local body = _cpp_subcontext(start)
        body, _cpp_value(body, _cpp_expr(body, generator.args[1]))
    end
    _cpp_check_loop_copies(child, copied)
    _cpp_is_bottom(value) && _cpp_error(ctx,
        "a comprehension whose element expression never returns is not translated yet")
    if T !== nothing && value.T !== T
        value = _cpp_value(body, _cpp_call(body, T, Any[value]))
    end
    E = value.T
    type = _cpp_array_element(ctx, E)
    rank = several ? length(sequences) : ndims(only(sequences).T)
    rank == 3 && !(E in _CPP_SCALAR_TYPES) && _cpp_error(ctx,
        "a comprehension over three axes with elements of type ", E, " is not translated yet; with real numbers or Booleans it is")
    out = _cpp_name!(ctx, :comprehension)
    dims = several || rank == 1 ? ["rk_cpp::length($(s.code))" for s in sequences] :
        ["rk_cpp::size($(only(sequences).code), int64_t($d))" for d in 1:rank]
    # One loop stores every entry of a vector of numbers, each at a position
    # within it, so nothing fills it first and no store compares a bound.
    filled = rank == 1 && E in _CPP_SCALAR_TYPES
    _cpp_line!(child, filled ? "auto $out = rk_cpp::uninitialized<$type>($(only(dims)));" :
               "auto $out = rk_cpp::$(_cpp_filled!(ctx, rank))<$type>(" * join(dims, ", ") * ", $type{});")
    positions = String[_cpp_name!(ctx, :comprehension_position) for _ in sequences]
    # All sequences are held before the loops. A mark at the innermost cell
    # frees its temporaries while keeping the result stored in the output. As
    # for a sum, the mark precedes the loops where a cell assigns a root, unless
    # the output holds the cells' arrays.
    carried = !isempty(roots) && !_cpp_has_array(E)
    mark = carried ? _cpp_loop_mark!(child, body.lines, value.code) : nothing
    proof === nothing || append!(child.lines, proof.lines)
    head = length(child.lines)
    for k in reverse(eachindex(sequences))
        sequence, element, position = sequences[k], elements[k], positions[k]
        S = eltype(sequence.T)
        iterator_type = S <: Union{AbstractFloat,Integer,Bool} ? _cpp_type(S) : "auto&"
        # Every sequence is evaluated before the first element is bound.
        element_declaration = _cpp_range_element(iterator_type, element, iterators[k].args[1], generator.args[1])
        if filled && sequence.T <: AbstractUnitRange && S <: Integer && S !== Bool
            # Counted by position: the range's own iterator ends where it meets
            # the last value, which compilers do not see as a number of entries.
            count = _cpp_name!(ctx, :comprehension_length)
            _cpp_line!(child, "const int64_t $count = rk_cpp::length($(sequence.code));")
            _cpp_line!(child, "for (int64_t $position = 1; $position <= $count; ++$position) {")
            _cpp_line!(child, "$element_declaration = static_cast<$iterator_type>($(sequence.code).first + ($position - 1));")
        else
            _cpp_line!(child, "int64_t $position = 0;")
            _cpp_line!(child, "for ($element_declaration : $(sequence.code)) {")
            _cpp_line!(child, "++$position;")
        end
        k == 1 && !carried && (mark = _cpp_loop_mark!(child, body.lines, value.code))
    end
    append!(child.lines, body.lines)
    held = _cpp_name!(ctx, :comprehension_value)
    _cpp_line!(child, "auto $held = $(value.code);")
    _cpp_store!(child, out, join(positions, ", "), held; in_range = filled)
    mark === nothing || push!(child.lines, _cpp_loop_release(mark, [held; roots]))
    _each(_ -> _cpp_line!(child, "}"), sequences)
    _cpp_bounds_version!(child, head, proof, generator.args[1])
    _cpp_line!(child, "return $out;")
    built = _cpp_new_array(ctx, child.lines, Array{E,rank})
    _cpp_has_array(E) && _cpp_note_elements!(ctx, built, [_cpp_as_element(body, value, T)])
    # An element expression that allocates new storage each time it runs
    # fills the vector with arrays no name holds (`_cpp_hold_elements!`).
    rank == 1 && E <: Vector && eltype(E) in _CPP_SCALAR_TYPES && value.code in ctx.ownership.fresh &&
        _cpp_is_portable(ctx) && push!(ctx.ownership.fresh_elements, built.code)
    built
end

# A comprehension whose length the data decide: nested `for` clauses,
# `[e for a in A for b in B]`, of which each later clause runs once for every
# element of the earlier ones and may read them, and a filter on any clause,
# `[e for a in A if p]`. Julia's order is that of the loops written out, the
# first clause outermost, so it is translated as those loops, appending each
# element to a fresh vector with `push!` (`cpp_growth.jl`), each loop a
# runtime loop over its sequence, evaluated where Julia evaluates it. The
# element type is the element expression's for the clauses' element types,
# as Julia infers it (`T`'s in the typed form `T[...]`, to which each element
# is converted), so no elements give an empty vector of it. A name the
# element assigns follows the loops' scoping, which is the comprehension
# closure's: one the function already has is the function's (Julia assigns it
# through the closure), any other each element's own. A clause of several
# iterators (`for a in A, b in B`) together with a filter or a nested clause,
# and elements that are not numbers, are not translated yet.
function _cpp_grown_comprehension(ctx, generator, T)
    levels = Tuple{Any,Any}[]  # (iterator, filter or `nothing`), outermost first
    element = _cpp_comprehension_levels!(ctx, levels, generator)
    # The element type, from the element expression translated where each
    # clause's variable holds an element of its sequence; these lines are
    # not kept.
    probe = _cpp_subcontext(ctx)
    for (iterator, _) in levels
        sequence = _cpp_value(probe, _cpp_expr(probe, iterator.args[2]))
        sequence.T <: AbstractArray || _cpp_error(ctx, "a comprehension over a ", sequence.T,
            " is not translated yet; one over a vector, a matrix or a unit range is")
        for table in (probe.declarations, probe.unbound, probe.pending)
            delete!(table, iterator.args[1])
        end
        _cpp_declare_local!(probe, iterator.args[1],
                            _CppValue(_cpp_name!(ctx, iterator.args[1]), eltype(sequence.T)))
    end
    _cpp_shadow_locals!(probe, element)
    value = _cpp_value(probe, _cpp_expr(probe, element))
    _cpp_is_bottom(value) && _cpp_error(ctx,
        "a comprehension whose element expression never returns is not translated yet")
    E = T === nothing ? value.T : T
    E in _CPP_SCALAR_TYPES || _cpp_error(ctx, "a comprehension with a filter or nested `for` clauses ",
        "whose elements are of type ", E, " is not translated yet; one whose elements are numbers is")
    out = gensym(:comprehension)
    body = Expr(:call, push!, out, element)
    for (iterator, condition) in Iterators.reverse(levels)
        condition === nothing || (body = Expr(:if, condition, Expr(:block, body)))
        body = Expr(:for, iterator, Expr(:block, body))
    end
    _cpp_expr(ctx, Expr(:let, Expr(:block), Expr(:block, Expr(:(=), out, Expr(:ref, E)), body, out)))
end
# The clauses of a comprehension's generator, outermost first, into `levels`;
# returns its element expression.
function _cpp_comprehension_levels!(ctx, levels, ex)
    nested = Meta.isexpr(ex, :flatten, 1)
    generator = nested ? only(ex.args) : ex
    Meta.isexpr(generator, :generator) && length(generator.args) >= 2 || _cpp_error(ctx,
        "a comprehension of the form `", ex, "` is not translated yet")
    clauses = generator.args[2:end]
    condition = nothing
    if length(clauses) == 1 && Meta.isexpr(only(clauses), :filter)
        condition = only(clauses).args[1]
        clauses = only(clauses).args[2:end]
    end
    length(clauses) == 1 || _cpp_error(ctx, "a comprehension clause of ", length(clauses), " iterators ",
        "with a filter or a nested `for` clause is not translated yet; one iterator per clause is")
    iterator = only(clauses)
    Meta.isexpr(iterator, :(=), 2) && iterator.args[1] isa Symbol ||
        _cpp_error(ctx, "a destructured comprehension iterator is not translated yet")
    push!(levels, (iterator, _cpp_own_variables(condition, clauses)))
    nested && return _cpp_comprehension_levels!(ctx, levels, generator.args[1])
    # Each element has every clause's variable of its own. A filter has its own
    # clause's only: what it assigns an earlier clause's, the next step reads.
    _cpp_own_variables(generator.args[1], Any[level[1] for level in levels])
end

# `Tuple(f(q) for q in t)` over a tuple `t` whose length its type gives: a
# tuple of values known while translating (`fieldnames(T)`) or a tuple value.
# The element expression is translated once for each entry in order, `q`
# bound to it, so a field name it reads is known there (`getfield.(rows, q)`).
# The count is the tuple type's, fixed structure rather than data. Each
# element is held as it is computed, in Julia's order.
function _cpp_tuple_generator(ctx, generator)
    length(generator.args) == 2 && Meta.isexpr(generator.args[2], :(=), 2) &&
        generator.args[2].args[1] isa Symbol || _cpp_error(ctx, "`Tuple` of a generator with a filter, ",
            "several iterators or a destructured iterator is not translated yet")
    name, source = generator.args[2].args
    sequence = _cpp_expr(ctx, source)
    _cpp_is_bottom(sequence) && return _cpp_bottom!(ctx, sequence)
    entries = if sequence isa Tuple
        Any[x for x in sequence]
    elseif sequence isa _CppValue && sequence.T <: Tuple && isconcretetype(sequence.T)
        held = _cpp_held_record(ctx, sequence)
        Any[_cpp_record_field(ctx, held, i) for i in 1:fieldcount(sequence.T)]
    else
        _cpp_error(ctx, "`Tuple` of a generator over a ", _cpp_operand_type(sequence), " is not translated ",
                   "yet; over a tuple, whose length its type gives, it is")
    end
    element = _cpp_own_variables(generator.args[1], generator.args[2:2])
    values = _CppValue[]
    for entry in entries
        body = _cpp_subcontext(ctx)
        _cpp_shadow_locals!(body, element)
        for table in (body.declarations, body.unbound, body.pending)
            delete!(table, name)
        end
        _cpp_declare_local!(body, name, entry)
        mark = length(ctx.ownership.changes)
        value = _cpp_value(body, _cpp_expr(body, element))
        _cpp_settle_owned!(ctx, mark)
        _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
        _cpp_has_array(value.T) && _cpp_error(ctx, "`Tuple` of a generator whose elements hold arrays ",
            "(", value.T, ") is not translated yet; of numbers and records of numbers it is")
        append!(ctx.lines, body.lines)
        slot = _cpp_name!(ctx, :tuple_element)
        _cpp_line!(ctx, "auto " * slot * " = " * value.code * ";")
        push!(values, _CppValue(slot, value.T, value.owned))
    end
    _cpp_tuple(values)
end
