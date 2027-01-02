# Dense matrix operations shared by ordinary kernels and the ODE bridge.
# A matrix operand that is read more than once is bound to a name first.
function _cpp_matrix_operand!(ctx, array)
    _cpp_is_local_name(ctx, array.code) && return array
    name = _cpp_name!(ctx, :matrix)
    _cpp_line!(ctx, "auto&& $name = $(array.code);")
    _CppValue(name, array.T, array.owned)
end
# `a[i, j]` and the linear `a[k]`, with `end` the extent of its own position.
_cpp_array_extent(array, d) = d > ndims(array.T) ? "int64_t(1)" :
    array.T <: AbstractVector ? "rk_cpp::length($(array.code))" :
    "rk_cpp::size($(array.code), int64_t($d))"
_cpp_array_length(array) = "rk_cpp::length($(array.code))"
function _cpp_matrix_indices(ctx, array, indices)
    isempty(indices) && _cpp_error(ctx, "an array access needs an index")
    array = _cpp_matrix_operand!(ctx, array)
    values = Any[]
    order = _cpp_operand_order(indices)
    for (d, index) in enumerate(indices)
        child = _cpp_subcontext(ctx)
        child.locals[:begin] = _cpp_literal(ctx, Int64(1))
        child.locals[:end] = length(indices) == 1 ?
            _CppValue(_cpp_array_length(array), Int64) :
            _CppValue(_cpp_array_extent(array, d), Int64)
        value = _cpp_expr(child, index)
        append!(ctx.lines, child.lines)
        value = _cpp_keep!(ctx, value, order, d)
        # A literal index of a transposed array can decide its axis of extent
        # 1 while translating, and no C++ reads it then.
        if value isa _CppValue && !(array isa _CppTransposed && value.literal !== nothing)
            name = _cpp_name!(ctx, :array_index)
            _cpp_line!(ctx, (_cpp_is_array_index(value) ? "auto&& " : "auto ") * "$name = $(value.code);")
            value = _CppValue(name, value.T, value.owned, value.literal)
        end
        push!(values, value)
    end
    _cpp_check_kept(ctx, order)
    array, values
end
function _cpp_matrix_ref(ctx, array, indices)
    array, values = _cpp_matrix_indices(ctx, array, indices)
    _cpp_matrix_at(ctx, array, values)
end
function _cpp_matrix_at(ctx, array, indices)
    isempty(indices) && _cpp_error(ctx, "an array access needs an index")
    entries = length(indices) == 1 ? _cpp_read_at_position(ctx, array, only(indices)) : nothing
    entries === nothing || return entries
    any(_cpp_keeps_axis, indices) && return _cpp_slice(ctx, array, indices)
    indices = _cpp_scalar_indices(ctx, array, indices)
    read = "rk_cpp::at(" * array.code * ", " * join((index.code for index in indices), ", ") * ")"
    # `std::vector<bool>` gives a reference, which would follow later writes.
    eltype(array.T) === Bool && (read = "static_cast<bool>($read)")
    _CppValue(read, eltype(array.T))
end
function _cpp_scalar_indices(ctx, array, indices)
    _cpp_check_cube_positions(ctx, array, indices)
    all(index -> index isa _CppValue && index.T <: Integer && index.T !== Bool, indices) ||
        _cpp_error(ctx, "a matrix is read at integers, unit ranges, colons, integer vectors or Boolean ",
                   "vectors, and written at integers, unit ranges or colons; indexing by ",
                   Any[_cpp_operand_type(index) for index in indices], " is not translated yet")
    rank = ndims(array.T)
    for index in indices[rank+1:end]
        _cpp_guard!(ctx, "($(index.code)) != 1", 3, "std::out_of_range(\"RK trailing index\")")
    end
    indices[1:min(rank, end)]
end

# A slice index: a colon or a unit range, which keeps its axis in the result.
_cpp_is_slice_index(index) = index === Colon() || (index isa _CppValue && index.T <: AbstractUnitRange)

# `a[i, :]`, `a[:, j]`, `a[r, c]`, `a[:]` and `v[r]`, as Julia's `getindex`
# gives them: a fresh array holding a copy of the selected elements, a vector
# when one axis is kept and a matrix when two are, which writing does not
# change `a`. A vector of integer positions (`a[rows, j]`) or of Booleans
# (`a[keep, :]`) keeps its axis too, with the selected entries in order. Every
# index is checked against its extent before anything is read, as Julia's
# `checkbounds` does: an integer index must lie in it even when the kept axis
# is empty, and an empty range lies anywhere. A failing check is a bounds error
# (status 3), as an element read's is. The copy is one runtime loop per kept
# axis.
function _cpp_slice(ctx, array, indices)
    _cpp_lazy_range(array.T) && _cpp_error(ctx, "a slice of a range is not translated yet")
    E = eltype(array.T)
    E in _CPP_SCALAR_TYPES || _cpp_error(ctx, "a slice of a ", array.T, " is not translated yet; ",
        "slices of numerical vectors and matrices are")
    type = _cpp_array_element(ctx, E)
    array, firsts, lasts, kept, gathers = _cpp_slice_axes!(ctx, array, indices; gather = true)
    child = _cpp_subcontext(ctx)
    counts = String[]
    for d in kept
        n = _cpp_name!(ctx, :slice_length)
        _cpp_line!(child, "const int64_t $n = " * (haskey(gathers, d) ? "rk_cpp::length($(gathers[d]));" :
            "$(lasts[d]) < $(firsts[d]) ? int64_t(0) : $(lasts[d]) - $(firsts[d]) + 1;"))
        push!(counts, n)
    end
    out = _cpp_name!(ctx, :slice)
    array.T <: AbstractMatrix && push!(ctx.features, :matrix)
    # The loops below store every entry.
    vector = length(kept) == 1
    _cpp_line!(child, vector ? "auto $out = rk_cpp::uninitialized<$type>($(only(counts)));" :
               "auto $out = rk_cpp::$(_cpp_filled!(ctx, length(kept)))<$type>(" * join(counts, ", ") * ", $type{});")
    positions = String[]
    source = copy(firsts)
    for (k, d) in Iterators.reverse(collect(enumerate(kept)))
        position = _cpp_name!(ctx, :slice_position)
        _cpp_line!(child, "for (int64_t $position = 1; $position <= $(counts[k]); ++$position) {")
        pushfirst!(positions, position)
        source[d] = haskey(gathers, d) ? _cpp_position_at(gathers[d], position) : "$(firsts[d]) + ($position - 1)"
    end
    # `_cpp_slice_axes!` checked a vector's range against its length.
    read = isempty(gathers) && _cpp_in_range_vector(array) ?
        "rk_cpp::in_range_get($(array.code), $(first(source)))" :
        "rk_cpp::at($(array.code), " * join(source[1:min(ndims(array.T), end)], ", ") * ")"
    E === Bool && (read = "static_cast<bool>($read)")
    _cpp_store!(child, out, join(positions, ", "), read; in_range = vector)
    _each(_ -> _cpp_line!(child, "}"), kept)
    _cpp_line!(child, "return $out;")
    _cpp_built(ctx, child.lines, Array{E,length(kept)})
end

# The axes of `a[I...]` with a colon or unit range among its indices, shared by
# slice reads and writes: each index checked against its extent before
# anything is read or written (a bounds error, status 3), then the first and
# last position along each index and the indices a colon or range keeps. With
# `gather`, which a read passes, a vector of positions or Booleans is an index
# too: `gathers` names the positions it selects along its kept axis.
function _cpp_slice_axes!(ctx, array, indices; gather = false)
    _cpp_check_cube_positions(ctx, array, indices)
    array = _cpp_matrix_operand!(ctx, array)
    linear = length(indices) == 1
    firsts, lasts, kept, checks = String[], String[], Int[], String[]
    gathers = Dict{Int,String}()
    # Every position is read when its axis is the only one kept, and an element
    # read checks it. Beside another kept axis, which may be empty, and along an
    # axis past the array's rank, which no element read indexes, the positions
    # are checked on their own.
    several = count(_cpp_keeps_axis, indices) > 1
    for (d, index) in enumerate(indices)
        if gather && !several && d <= ndims(array.T) && _cpp_is_gather_index(index)
            gathers[d] = _cpp_positions!(ctx, index, "")
            push!(firsts, ""); push!(lasts, ""); push!(kept, d)
            continue
        end
        extent = _cpp_name!(ctx, :slice_extent)
        size = linear ? "rk_cpp::length($(array.code))" : _cpp_array_extent(array, d)
        _cpp_line!(ctx, "const int64_t $extent = $size;")
        if index === Colon()
            push!(firsts, "int64_t(1)"); push!(lasts, extent); push!(kept, d)
        elseif _cpp_is_slice_index(index)
            range = _cpp_name!(ctx, :slice_range)
            _cpp_line!(ctx, "const rk_cpp::range $range = $(index.code);")
            first, last = "$range.first", "$range.last"
            push!(checks, "($last >= $first && ($first < 1 || $last > $extent))")
            push!(firsts, first); push!(lasts, last); push!(kept, d)
        elseif gather && _cpp_is_array_index(index)
            gathers[d] = _cpp_positions!(ctx, index, extent)
            _cpp_is_gather_index(index) && _cpp_check_positions!(ctx, gathers[d], extent)
            push!(firsts, ""); push!(lasts, ""); push!(kept, d)
        else
            i = _cpp_name!(ctx, :slice_index)
            _cpp_line!(ctx, "const int64_t $i = $(_cpp_index(ctx, index));")
            push!(checks, "($i < 1 || $i > $extent)")
            push!(firsts, i); push!(lasts, i)
        end
    end
    length(kept) <= max(2, ndims(array.T)) || _cpp_error(ctx, "a slice of a ", array.T, " with ", length(kept),
        " axes is not translated yet")
    isempty(checks) || _cpp_guard!(ctx, join(checks, " || "), 3, "std::out_of_range(\"RK slice index\")")
    array, firsts, lasts, kept, gathers
end

# Writes into `a[I...]` with a colon or unit range among the indices, of an
# owned numerical vector or matrix: `a[I...] = x` (Julia's `setindex!`) and
# `a[I...] .= x` (`broadcast!` into `view(a, I...)`). Both check every index
# first (status 3), store into the slice's positions in column-major order and
# convert each entry to `a`'s element type as they store it (an InexactError,
# status 7, after the entries before it are stored, as in Julia). Julia reads
# a right-hand side that may share `a`'s storage as if from a copy, so one
# that is not a fresh result is copied before anything is stored.
function _cpp_slice_target!(ctx, array, indices)
    E = eltype(array.T)
    E in _CPP_SCALAR_TYPES && (array.T <: Union{AbstractVector,AbstractMatrix} || _cpp_is_cube(array.T)) &&
        !(array.T <: AbstractRange) || _cpp_error(ctx, "writing a slice of a ", array.T, " is not translated yet; ",
                   "of a numerical vector or matrix it is")
    length(indices) <= max(2, ndims(array.T)) || _cpp_error(ctx, "a slice write with more than two indices is not translated yet")
    array, firsts, lasts, kept = _cpp_slice_axes!(ctx, array, indices)
    # Each index's length: a kept axis's count, 1 for an integer index.
    lengths = fill("int64_t(1)", length(indices))
    counts = String[]
    for d in kept
        n = _cpp_name!(ctx, :slice_length)
        _cpp_line!(ctx, "const int64_t $n = $(lasts[d]) < $(firsts[d]) ? int64_t(0) : $(lasts[d]) - $(firsts[d]) + 1;")
        push!(counts, n)
        lengths[d] = n
    end
    ndims(array.T) >= 2 && _cpp_filled!(ctx, ndims(array.T))
    (; array, firsts, kept, counts, lengths)
end
# The value of `a[I...] .= x`, Julia's view of `a`'s slice, which the
# translation does not keep: only the statement is translated.
struct _CppSliceWrite end
_cpp_value(ctx, ::_CppSliceWrite) = _cpp_error(ctx,
    "the value of `a[I...] .= x`, a view of `a`, is not translated yet; read `a` or its slice after the write")
# The loops over a slice's positions; `body(cell, positions)` stores one entry,
# where `positions` are the slice's own (1-based) positions along its kept axes.
function _cpp_slice_loops!(ctx, target, body)
    (; array, firsts, kept, counts) = target
    cell = _cpp_subcontext(ctx)
    positions = [_cpp_name!(ctx, :slice_position) for _ in kept]
    destination = copy(firsts)
    for (k, d) in enumerate(kept)
        destination[d] = "$(firsts[d]) + ($(positions[k]) - 1)"
    end
    value = body(cell, positions, join(destination[1:min(ndims(array.T), end)], ", "))
    mark = _cpp_loop_mark!(ctx, cell.lines, value.code)
    for k in reverse(eachindex(kept))
        _cpp_line!(ctx, "for (int64_t $(positions[k]) = 1; $(positions[k]) <= $(counts[k]); ++$(positions[k])) {")
    end
    append!(ctx.lines, "  " .* cell.lines)
    mark === nothing || push!(ctx.lines, "  " * _cpp_loop_release(mark))
    _each(_ -> _cpp_line!(ctx, "}"), kept)
    nothing
end
# Store `value` (an entry, a number) at `index` of the target, converted.
function _cpp_slice_store_entry!(cell, target, index, value)
    E = eltype(target.array.T)
    value.T <: E || (value = _cpp_value(cell, _cpp_call(cell, E, Any[value])))
    _cpp_store!(cell, target.array.code, index, value.code)
    value
end
# A right-hand side array read from storage no write can change.
function _cpp_slice_source!(ctx, value, fresh)
    fresh || (value = _cpp_value(ctx, _cpp_call(ctx, copy, Any[value])))
    name = _cpp_name!(ctx, :slice_source)
    _cpp_line!(ctx, "auto&& $name = $(value.code);")
    _CppValue(name, value.T, value.owned)
end

# `a[I...] = x`. A number is Julia's ArgumentError (status 1): `=` stores one
# value in one place, and `.=` stores it in many. An array must have the
# slice's entries along axes that match but for axes of extent 1, from Julia
# 1.14 on only but for the last ones
# (`Base.setindex_shape_check`, a DimensionMismatch, status 1); its entries,
# in linear order, fill the slice's positions in column-major order.
function _cpp_slice_store!(ctx, array, indices, value; fresh::Bool)
    target = _cpp_slice_target!(ctx, array, indices)
    if !(value.T <: AbstractArray)
        # The indices are checked first, as in Julia; the slice's extents go unread.
        _each(n -> _cpp_line!(ctx, "static_cast<void>($n);"), target.counts)
        _cpp_guard!(ctx, "true", 1, "std::invalid_argument(\"indexed assignment with a single value to " *
                    "possibly many locations is not supported; perhaps use broadcasting `.=` instead?\")")
        return value
    end
    (value.T <: Union{AbstractVector,AbstractMatrix} || _cpp_is_cube(value.T)) && eltype(value.T) in _CPP_SCALAR_TYPES ||
        _cpp_error(ctx, "storing a ", value.T, " into a slice is not translated yet; ",
                   "a numerical vector or matrix is")
    # From 1.14 on Julia does not count the axes of integer indices.
    lengths = VERSION >= v"1.14-" ? target.counts : target.lengths
    source = _cpp_slice_source!(ctx, value, fresh)
    condition = if value.T <: AbstractVector || length(lengths) == 1
        "rk_cpp::length($(source.code)) != " * join(lengths, " * ")
    else
        "!($(_cpp_shapes_match(["rk_cpp::size($(source.code), int64_t($d))" for d in 1:ndims(source.T)], lengths)))"
    end
    _cpp_guard!(ctx, condition, 1, "std::invalid_argument(\"RK slice assignment dimensions differ\")")
    linear = _cpp_name!(ctx, :slice_entry)
    _cpp_line!(ctx, "int64_t $linear = 0;")
    _cpp_slice_loops!(ctx, target, function (cell, positions, index)
        _cpp_line!(cell, "++$linear;")
        _cpp_slice_store_entry!(cell, target, index, _cpp_broadcast_read(source, [linear]))
    end)
    value
end

# `a[I...] .= x`: `x` broadcast to the slice's shape. The slice's indices are
# checked before `x`'s operands are computed, as Julia's `dotview` checks
# them; every array operand's axes must then equal the slice's or be 1, and
# axes beyond the slice's be 1 (a DimensionMismatch, status 1), before any
# entry is computed. Numbers alone are computed for each entry. Otherwise the
# right-hand side is computed into fresh storage, then stored, so it reads
# the slice's old entries if it reads `a`, as Julia's unaliasing does.
function _cpp_slice_broadcast!(ctx, array, indices, rhs; op = nothing)
    target = _cpp_slice_target!(ctx, array, indices)
    rank = length(target.kept)
    source = _cpp_expr(ctx, _kernel_native_broadcasts(rhs; in_dotted = true))
    source isa _CppBroadcastScalar && _cpp_error(ctx, "`.=` of a `Ref` is not translated yet")
    source isa _CppBroadcast && (source = _cpp_hoist_operands(ctx, source))
    fresh = source isa _CppBroadcast
    if !(source isa _CppBroadcast)
        source = _cpp_value(ctx, source)
        _cpp_is_bottom(source) && return _cpp_bottom!(ctx, source)
        fresh = source.code in ctx.ownership.fresh
        # It is computed once, before any entry is stored.
        source = source.T <: AbstractArray ? _cpp_matrix_operand!(ctx, source) : _cpp_hoist_operands(ctx, source)
    end
    if op !== nothing
        # `a[I...] .op= x` reads the slice's old entries: `a[I...] .= a[I...] .op x`.
        # The copy is computed once, into a local the checks and the loop read.
        old = _cpp_matrix_operand!(ctx, _cpp_slice(ctx, target.array,
            Any[_cpp_slice_index_value(target, d) for d in eachindex(target.firsts)]))
        source = _CppBroadcast(op, Any[old, source])
        fresh = true
    end
    arrays = Any[]
    source isa _CppBroadcast ? _cpp_broadcast_arrays!(ctx, arrays, source) :
        source.T <: AbstractArray && push!(arrays, source)
    if isempty(arrays)
        _cpp_slice_loops!(ctx, target, function (cell, positions, index)
            value = _cpp_value(cell, _cpp_broadcast_element(cell, source, positions))
            _cpp_slice_store_entry!(cell, target, index, value)
        end)
        return _CppSliceWrite()
    end
    for array in arrays
        r = _cpp_broadcast_rank(array)
        checks = String[]
        for d in 1:max(r, rank)
            extent = _cpp_broadcast_extent(array, d)
            push!(checks, d <= rank ? "($extent != 1 && $extent != $(target.counts[d]))" : "$extent != 1")
        end
        _cpp_guard!(ctx, join(checks, " || "), 1,
                    "std::invalid_argument(\"array could not be broadcast to match destination\")")
    end
    computed = source isa _CppBroadcast ? _cpp_value(ctx, _cpp_materialize(ctx, source)) : source
    computed = _cpp_slice_source!(ctx, computed, fresh)
    _cpp_slice_loops!(ctx, target, function (cell, positions, index)
        positions = vcat(positions, fill("int64_t(1)", max(0, ndims(computed.T) - rank)))
        _cpp_slice_store_entry!(cell, target, index, _cpp_broadcast_element(cell, computed, positions))
    end)
    _CppSliceWrite()
end
# The index of the target along its `d`th index as a value: the kept range
# or the integer position, for re-reading the slice the target writes.
function _cpp_slice_index_value(target, d)
    d in target.kept || return _CppValue(target.firsts[d], Int64)
    k = findfirst(==(d), target.kept)
    _CppValue("rk_cpp::range{$(target.firsts[d]), $(target.firsts[d]) + $(target.counts[k]) - 1}", UnitRange{Int64})
end

# A gather index: a vector of integer positions, or a stepped range of them. A
# unit range is a slice (`_cpp_slice`) and a Boolean vector a mask, so neither is one.
_cpp_is_gather_index(index) = index isa _CppValue && index.T <: AbstractVector &&
    (!(index.T <: AbstractRange) || index.T === _CppStepRange) && eltype(index.T) <: Integer && eltype(index.T) !== Bool
# A gather index or a mask, a vector of Booleans selecting the entries where it
# is true.
_cpp_is_array_index(index) = _cpp_is_gather_index(index) ||
    (index isa _CppValue && index.T <: AbstractVector && eltype(index.T) === Bool)
# An index whose axis a read keeps: every one but an integer.
_cpp_keeps_axis(index) = _cpp_is_slice_index(index) || _cpp_is_array_index(index)

# The positions an array index selects along an axis of `extent` entries, as
# the name of an integer vector. A mask must have one entry per entry of the
# axis (Julia's BoundsError, status 3), so its positions lie in the axis; a
# gather index's are not checked here.
function _cpp_positions!(ctx, index, extent)
    if eltype(index.T) === Bool
        index = _cpp_matrix_operand!(ctx, index)
        _cpp_guard!(ctx, "rk_cpp::length($(index.code)) != $extent", 3, "std::out_of_range(\"RK mask length\")")
        index = _cpp_value(ctx, _cpp_call(ctx, _cpp_selected, Any[index]))
    end
    positions = _cpp_name!(ctx, :gather_positions)
    _cpp_line!(ctx, "auto&& $positions = $(index.code);")
    positions
end
_cpp_position_at(positions, k) = "static_cast<int64_t>(rk_cpp::at($positions, $k))"
function _cpp_check_positions!(ctx, positions, extent)
    k, entry = _cpp_name!(ctx, :gather_position), _cpp_name!(ctx, :gather_entry)
    _cpp_line!(ctx, "for (int64_t $k = 1; $k <= rk_cpp::length($positions); ++$k) {")
    _cpp_line!(ctx, "const int64_t $entry = $(_cpp_position_at(positions, k));")
    _cpp_guard!(ctx, "$entry < 1 || $entry > $extent", 3, "std::out_of_range(\"RK slice index\")")
    _cpp_line!(ctx, "}")
    nothing
end
# The positions where a mask is true, in order.
@_record_source function _cpp_selected(mask)
    n = 0
    for i in 1:length(mask)
        if mask[i]
            n += 1
        end
    end
    positions = zeros(Int64, n)
    k = 0
    for i in 1:length(mask)
        if mask[i]
            k += 1
            positions[k] = i
        end
    end
    return positions
end

# `v[I]` of a vector at a vector of integer positions, as Julia's `getindex`
# gives it: a fresh vector of `length(I)` holding `v[I[k]]` in order, the
# positions repeated or in any order. A position outside `v` is the bounds
# error (status 3; `out_of_range` in the exception runtime) where Julia's
# `checkbounds` throws a `BoundsError`; no output is published on an error, so
# reading up to the first such position has the same outcome as checking every
# position first. The copy is one runtime loop. `v[mask]` of a Boolean vector as
# long as `v` gathers the positions where it is true. `owned = false` is a read-only
# gather (`_readonly_gather`, `view(v, I)`), a view natively: the copy is then
# borrowed, so a write through it is refused, as one through `view(v, a:b)` is,
# and a read of it after a write to `v` or `I` gathers again (`cpp_views.jl`).
# An entry may also be a tuple or a named tuple, copied whole as Julia's
# `getindex` copies an immutable entry, or a vector or a matrix (portable
# runtime), of which the result holds a view: Julia's result holds the same
# inner array, so the alias is kept at every depth, and a write into an element
# is refused as for any element another name may hold (`_cpp_passed_element`).
function _cpp_gather(ctx, array, indices; owned = true)
    array, indices = _cpp_value(ctx, array), _cpp_value(ctx, indices)
    array.T <: AbstractVector && !(array.T <: AbstractRange) || _cpp_error(ctx,
        "a gather of a ", array.T, " is not translated yet; `v[I]` of a numerical vector is")
    E = eltype(array.T)
    _cpp_passed_element(E) || _cpp_error(ctx, "a gather of a ", array.T, " is not translated yet; of a vector of ",
        _CPP_PASSED_ELEMENTS, " it is")
    # Elements a written local alone holds (`_cpp_element_target`) would gain a
    # second holder.
    array.code in ctx.ownership.sole_elements && _cpp_error(ctx, "a gather of a ", array.T,
        " whose elements the body writes into, which only one name may hold, is not translated yet")
    type = _cpp_array_element(ctx, E)
    parent = _cpp_name!(ctx, :gather_parent)
    _cpp_line!(ctx, "auto&& $parent = $(array.code);")
    positions = _cpp_positions!(ctx, indices, "rk_cpp::length($parent)")
    child = _cpp_subcontext(ctx)
    n, k, out = _cpp_name!(ctx, :gather_length), _cpp_name!(ctx, :gather_position), _cpp_name!(ctx, :gather)
    _cpp_line!(child, "const int64_t $n = rk_cpp::length($positions);")
    _cpp_line!(child, "auto $out = rk_cpp::uninitialized<$type>($n);")
    _cpp_line!(child, "for (int64_t $k = 1; $k <= $n; ++$k) {")
    read = "rk_cpp::at($parent, $(_cpp_position_at(positions, k)))"
    E === Bool && (read = "static_cast<bool>($read)")
    _cpp_store!(child, out, k, read)
    _cpp_line!(child, "}")
    _cpp_line!(child, "return $out;")
    R = Vector{E}
    owned && return _cpp_note_elements!(ctx, _cpp_built(ctx, child.lines, R), [_cpp_trace(ctx, array.code)])
    code = _cpp_wrap(ctx, child.lines, R; owned)
    _cpp_took_view!(ctx, (code, out), _cpp_view_roots(ctx, parent, positions); copied = true,
                    source = (_CppValue(parent, array.T, array.owned), _CppValue(positions, indices.T, indices.owned)))
    _CppValue(code, R, owned)
end

# An element that a new array may hold beside the array it is read from, as
# Julia's does: a number, or vectors, matrices, tuples and named tuples of such
# elements, at any depth. The portable runtime holds each array in it as a
# read-only view of the same storage (`_cpp_array_element`); the exception
# runtime, whose element would be a copy, refuses it there.
_cpp_passed_element(E) = E in _CPP_SCALAR_TYPES || E isa DataType && isconcretetype(E) &&
    (E <: Union{Vector,Matrix} ? _cpp_passed_element(eltype(E)) :
     E <: Union{Tuple,NamedTuple} && fieldcount(E) > 0 && all(_cpp_passed_element, fieldtypes(E)))
const _CPP_PASSED_ELEMENTS = "numbers, or of vectors, matrices, tuples and named tuples of them,"
# `reduce(vcat, rows)` of vectors whose elements are no numbers
# (`_cpp_passed_element`): their elements, one vector after another, in one fresh
# vector, which holds the same inner arrays as Julia's. Each is stored once, in
# its place. Of numbers it is `_cpp_concatenated`.
function _cpp_joined(ctx, rows)
    E = eltype(eltype(rows.T))
    type = _cpp_array_element(ctx, E)
    child = _cpp_subcontext(ctx)
    input, n, i, j, k, row, out = (_cpp_name!(ctx, s) for s in
        (:join_input, :join_length, :join_row, :join_entry, :join_position, :join_vector, :join))
    _cpp_line!(child, "const auto& $input = $(rows.code);")
    _cpp_guard!(child, "rk_cpp::length($input) == 0", 10, "std::runtime_error(\"$(_CPP_EMPTY_REDUCTION)\")")
    _cpp_line!(child, "int64_t $n = 0;")
    _cpp_line!(child, "for (int64_t $i = 1; $i <= rk_cpp::length($input); ++$i) {")
    _cpp_line!(child, "$n += rk_cpp::length(rk_cpp::at($input, $i));")
    _cpp_line!(child, "}")
    _cpp_line!(child, "auto $out = rk_cpp::uninitialized<$type>($n);")
    _cpp_line!(child, "int64_t $k = 0;")
    _cpp_line!(child, "for (int64_t $i = 1; $i <= rk_cpp::length($input); ++$i) {")
    _cpp_line!(child, "const auto $row = rk_cpp::at($input, $i);")
    _cpp_line!(child, "for (int64_t $j = 1; $j <= rk_cpp::length($row); ++$j) {")
    _cpp_line!(child, "++$k;")
    _cpp_store!(child, out, k, "rk_cpp::at($row, $j)"; in_range = true)
    _cpp_line!(child, "}")
    _cpp_line!(child, "}")
    _cpp_line!(child, "return $out;")
    _cpp_note_elements!(ctx, _cpp_built(ctx, child.lines, Vector{E}), [_cpp_trace(ctx, rows.code)])
end

# A gathered row sum (`_GatheredRowSum`, lane_sources.jl) of `a`, `table` and
# `index`: `Flatten(sum(a .* table[index, :]; dims=2))`, the operands in their
# authored order. The plan rewrite (`_lane_fuse_gathered_sums`) recognizes the
# expression for every target; this is its C++ lowering, one runtime loop over
# the result's rows whose inner loop reads row `index[i]` of `table` in place,
# so nothing rows × columns is allocated. As the literal operations do, it
# first checks every entry of `index` against the table's rows (the bounds
# error, status 3, also when there are no columns), then broadcasts `a`
# against the gathered rows: equal extents, or an extent of 1, which repeats
# (a `DimensionMismatch`, status 1, otherwise). Each row adds its products in
# column order from zero, as the native loop and Base's `sum(P; dims=2)` do,
# so a result of two or more rows has the native values bit for bit; Base may
# reassociate a one-row sum. Operands of `Float32` and `Float64`, the native
# loop's, translate; integers, whose products wrap in Julia, do not yet.
function _cpp_call(ctx, ::_GatheredRowSum{First,Flatten}, args) where {First,Flatten}
    a, table, index = (_cpp_value(ctx, x) for x in args)
    float(T) = T isa Type && T <: AbstractMatrix && eltype(T) in (Float32, Float64)
    float(a.T) && float(table.T) || _cpp_error(ctx, "a row sum of ", a.T, " and rows of ", table.T,
        " gathered at an index is not translated yet; Float32 and Float64 matrices are")
    _cpp_is_gather_index(index) || _cpp_error(ctx, "a row sum of rows gathered at a ", index.T,
        " is not translated yet; a vector of integer positions is")
    E = promote_type(eltype(a.T), eltype(table.T))
    type = _cpp_array_element(ctx, E)
    push!(ctx.features, :matrix)
    A, W, K = (_cpp_name!(ctx, name) for name in (:row_sum_operand, :row_sum_table, :row_sum_index))
    _cpp_line!(ctx, "auto&& $A = $(a.code);")
    _cpp_line!(ctx, "auto&& $W = $(table.code);")
    _cpp_line!(ctx, "auto&& $K = $(index.code);")
    child = _cpp_subcontext(ctx)
    n, k, m, rows, kw = (_cpp_name!(ctx, name) for name in (:row_sum_rows, :row_sum_columns,
        :row_sum_gathered, :row_sum_table_rows, :row_sum_table_columns))
    _cpp_line!(child, "const int64_t $n = rk_cpp::size($A, int64_t(1));")
    _cpp_line!(child, "const int64_t $k = rk_cpp::size($A, int64_t(2));")
    _cpp_line!(child, "const int64_t $m = rk_cpp::length($K);")
    _cpp_line!(child, "const int64_t $rows = rk_cpp::size($W, int64_t(1));")
    _cpp_line!(child, "const int64_t $kw = rk_cpp::size($W, int64_t(2));")
    # `table[index, :]` checks every entry before anything is read.
    i, entry = _cpp_name!(ctx, :row_sum_position), _cpp_name!(ctx, :row_sum_entry)
    _cpp_line!(child, "for (int64_t $i = 1; $i <= $m; ++$i) {")
    _cpp_line!(child, "  const int64_t $entry = static_cast<int64_t>(rk_cpp::at($K, $i));")
    _cpp_guard!(child, "$entry < 1 || $entry > $rows", 3, "std::out_of_range(\"RK gathered row index\")")
    _cpp_line!(child, "}")
    _cpp_guard!(child, "($n != $m && $n != 1 && $m != 1) || ($k != $kw && $k != 1 && $kw != 1)", 1,
                "std::invalid_argument(\"RK gathered row sum dimensions\")")
    R, C = _cpp_name!(ctx, :row_sum_length), _cpp_name!(ctx, :row_sum_width)
    _cpp_line!(child, "const int64_t $R = $n == 1 ? $m : $n;")
    _cpp_line!(child, "const int64_t $C = $k == 1 ? $kw : $k;")
    out = _cpp_name!(ctx, :row_sum)
    matrix = Flatten === identity
    _cpp_line!(child, "auto $out = rk_cpp::" * (matrix ? "filled_matrix<$type>($R, int64_t(1), $type{})" :
                                                         "filled<$type>($R, $type{})") * ";")
    r, j, total, row = (_cpp_name!(ctx, name) for name in
                        (:row_sum_row, :row_sum_column, :row_sum_total, :row_sum_table_row))
    _cpp_line!(child, "for (int64_t $r = 1; $r <= $R; ++$r) {")
    _cpp_line!(child, "  const int64_t $row = static_cast<int64_t>(rk_cpp::at($K, $m == 1 ? int64_t(1) : $r));")
    _cpp_line!(child, "  $type $total = $type{};")
    _cpp_line!(child, "  for (int64_t $j = 1; $j <= $C; ++$j) {")
    x = "rk_cpp::at($A, $n == 1 ? int64_t(1) : $r, $k == 1 ? int64_t(1) : $j)"
    w = "rk_cpp::at($W, $row, $kw == 1 ? int64_t(1) : $j)"
    _cpp_line!(child, "    $total += " * (First ? "$w * $x" : "$x * $w") * ";")
    _cpp_line!(child, "  }")
    _cpp_store!(child, out, matrix ? "$r, int64_t(1)" : r, total)
    _cpp_line!(child, "}")
    _cpp_line!(child, "return $out;")
    S = matrix ? Matrix{E} : Vector{E}
    _cpp_built(ctx, child.lines, S)
end

# Stack a vector of equally sized vectors. The inserted dimension is runtime
# data; both supported choices have a matrix result. An empty outer collection
# has no element axes to stack, just as in Julia; empty inner vectors are valid.
function _cpp_stack(ctx, args, kw)
    length(args) == 1 && (isempty(kw) || length(kw) == 1 && first(only(kw)) === :dims) ||
        _cpp_error(ctx, "stack expects one collection and an optional dims keyword")
    a = _cpp_value(ctx, only(args))
    a.T <: AbstractVector && eltype(a.T) <: AbstractVector ||
        _cpp_error(ctx, "stack of ", a.T, " is not translated yet; expected a vector of vectors")
    d = isempty(kw) || last(only(kw)) === Colon() ? _cpp_literal(ctx, Int64(2)) : last(only(kw))
    d isa _CppValue && d.T <: Integer && d.T !== Bool ||
        _cpp_error(ctx, "stack dims must be an integer or colon")
    E = eltype(eltype(a.T))
    type = _cpp_array_element(ctx, E)
    push!(ctx.features, :matrix)
    child = _cpp_subcontext(ctx)
    input, dim, n, width, row, i, j, out = (_cpp_name!(ctx, s) for s in
        (:stack_input, :stack_dim, :stack_count, :stack_width, :stack_row, :stack_index, :stack_element, :stack_output))
    _cpp_line!(child, "const auto& $input = $(a.code);")
    _cpp_line!(child, "const int64_t $dim = $(d.code);")
    _cpp_guard!(child, "$dim != 1 && $dim != 2", 1, "std::invalid_argument(\"RK stack dimension\")")
    _cpp_line!(child, "const int64_t $n = rk_cpp::length($input);")
    _cpp_guard!(child, "$n == 0", 1, "std::invalid_argument(\"RK stack of empty collection\")")
    _cpp_line!(child, "const int64_t $width = rk_cpp::length(rk_cpp::at($input, int64_t(1)));")
    _cpp_line!(child, "auto $out = rk_cpp::filled_matrix<$type>($dim == 1 ? $n : $width, $dim == 1 ? $width : $n, $type{});")
    _cpp_line!(child, "for (int64_t $i = 1; $i <= $n; ++$i) {")
    _cpp_line!(child, "const auto& $row = rk_cpp::at($input, $i);")
    _cpp_guard!(child, "rk_cpp::length($row) != $width", 1, "std::invalid_argument(\"RK stack element sizes differ\")")
    _cpp_line!(child, "for (int64_t $j = 1; $j <= $width; ++$j) {")
    _cpp_store!(child, out, "$dim == 1 ? $i : $j, $dim == 1 ? $j : $i", "rk_cpp::at($row, $j)")
    _cpp_line!(child, "}")
    _cpp_line!(child, "}")
    _cpp_line!(child, "return $out;")
    _cpp_built(ctx, child.lines, Matrix{E})
end

# A vector vcat and a column-major hcat both append each operand as one
# contiguous block. Only the shape check and allocation differ. A vcat with a
# matrix operand is a matrix: each of its columns appends that column of every
# operand, where a vector is one column and a number one entry.
# A transposed operand is read in place from its parent, so it needs no array
# of its own: a transposed vector as one row, a transposed matrix column by
# column.
# A vector vcat computes a dotted operand that is still lazy here
# (`_cpp_lazy_operand`) into its block, with no array of its own. Its cells
# run first, so their errors come before any of the other operands'
# conversions, as in Julia. One whose cells are no vector of the result's
# element type is computed on its own. A dotted operand that reads a step
# vector computes it in its loop where it can (`_cpp_cat_steps`); `fused`
# then carries that loop's cells, its length's name and its setup lines, and
# `nothing` is returned where the loop cannot fill the block.
function _cpp_cat(ctx, op, args; fused = nothing)
    isempty(args) && _cpp_error(ctx, "`", op, "` of no operands has no element type; it is not translated")
    horizontal = op === :hcat
    horizontal && _cpp_is_row_hcat(args) && return _cpp_row_hcat(ctx, args)
    child = _cpp_subcontext(ctx)
    operands = Union{_CppValue,_CppTransposed}[]
    lazy = findfirst(a -> a isa _CppBroadcast, args)
    fused === nothing && lazy !== nothing && _cpp_has_step(args[lazy]) &&
        return _cpp_cat_steps(ctx, op, args, lazy)
    cells = nothing
    if lazy !== nothing
        cells = fused === nothing ? _cpp_broadcast_cells(ctx, args[lazy]) : fused.cells
        others = Any[a isa _CppTransposed ? _cpp_transposed_type(a) : _cpp_value(ctx, a).T
                     for (i, a) in enumerate(args) if i != lazy]
        T = cells.value.T
        if horizontal || cells.rank != 1 || !(T in _CPP_SCALAR_TYPES) || any(S -> S <: AbstractMatrix, others) ||
           promote_type(T, (S <: AbstractArray ? eltype(S) : S for S in others)...) !== T
            fused === nothing || return nothing
            args = Any[args...]
            args[lazy] = _cpp_broadcast_array(ctx, cells)
            cells = nothing
        end
    end
    for (i, a) in enumerate(args)
        if cells !== nothing && i == lazy
            if fused === nothing
                _cpp_broadcast_axes!(child, cells)
            else
                _cpp_line!(child, "const int64_t $(only(cells.lengths)) = $(fused.n);")
            end
            push!(operands, _CppValue("", Vector{cells.value.T}))
            continue
        end
        v = a isa _CppTransposed ? _cpp_transposed_parent(a) : _cpp_value(ctx, a)
        array = v.T <: Union{AbstractVector,AbstractMatrix}
        (array ? eltype(v.T) : v.T) in _CPP_SCALAR_TYPES ||
            _cpp_error(ctx, "`", op, "` of a ", _cpp_operand_type(a), " is not translated yet")
        name = _cpp_name!(ctx, Symbol(op, :_operand))
        _cpp_line!(child, (array ? "const auto& " : "const auto ") * "$name = $(v.code);")
        operand = _CppValue(name, v.T)
        push!(operands, a isa _CppTransposed ? _cpp_transposed_of(a, operand) : operand)
    end
    types = map(_cpp_operand_type, operands)
    E = promote_type(map(eltype, types)...)
    E in _CPP_SCALAR_TYPES || _cpp_error(ctx, "`", op, "` with the promoted element type ", E,
                                         " is not translated yet")
    type = _cpp_array_element(ctx, E)
    out, position = _cpp_name!(ctx, op), _cpp_name!(ctx, Symbol(op, :_position))
    axis = horizontal ? 2 : 1
    stacked = !horizontal && any(T -> T <: AbstractMatrix, types)
    column = stacked ? _cpp_name!(ctx, :vcat_column) : ""
    # A vector result has an entry for each position the operands fill, so
    # each store stays in it (`_cpp_store!`'s `in_range`).
    in_range = !horizontal && !stacked
    extent(i) = cells !== nothing && i == lazy ? only(cells.lengths) : _cpp_array_extent(operands[i], axis)
    sizes(range) = reduce((a, b) -> "rk_cpp::checked_size_add($a, $b)", (extent(i) for i in range))
    total = sizes(eachindex(operands))
    if horizontal
        push!(ctx.features, :matrix)
        rows = _cpp_name!(ctx, :hcat_rows)
        _cpp_line!(child, "const int64_t $rows = $(_cpp_array_extent(first(operands), 1));")
        for v in Iterators.drop(operands, 1)
            _cpp_guard!(child, "$rows != $(_cpp_array_extent(v, 1))", 1,
                        "std::invalid_argument(\"RK hcat row counts differ\")")
        end
        _cpp_line!(child, "auto $out = rk_cpp::filled_matrix<$type>($rows, $total, $type{});")
    elseif stacked
        push!(ctx.features, :matrix)
        cols = _cpp_name!(ctx, :vcat_columns)
        _cpp_line!(child, "const int64_t $cols = $(_cpp_array_extent(first(operands), 2));")
        for v in Iterators.drop(operands, 1)
            _cpp_guard!(child, "$cols != $(_cpp_array_extent(v, 2))", 1,
                        "std::invalid_argument(\"RK vcat column counts differ\")")
        end
        _cpp_line!(child, "auto $out = rk_cpp::filled_matrix<$type>($total, $cols, $type{});")
        _cpp_line!(child, "for (int64_t $column = 1; $column <= $cols; ++$column) {")
    else
        # The operands' loops below write each of its positions.
        _cpp_line!(child, "auto $out = rk_cpp::uninitialized<$type>($total);")
    end
    if cells !== nothing
        before = _cpp_name!(ctx, :vcat_before)
        _cpp_line!(child, "const int64_t $before = $(lazy == 1 ? "0" : sizes(1:lazy-1));")
        _cpp_give_deferred!(child, cells.arrays, only(cells.lengths), out, before, type)
        fused === nothing || append!(child.lines, fused.setup)
        _cpp_broadcast_fill!(child, cells, out, "$before + $(only(cells.indices))"; in_range)
    end
    _cpp_line!(child, "int64_t $position = 0;")
    for (i, v) in enumerate(operands)
        if cells !== nothing && i == lazy
            i == lastindex(operands) || _cpp_line!(child, "$position += $(only(cells.lengths));")
            continue
        end
        # The loops around the operand's entries, and the entry they read.
        loops = 0
        function each(name, n)
            k = _cpp_name!(ctx, Symbol(op, name))
            _cpp_line!(child, "for (int64_t $k = 1; $k <= $n; ++$k) {")
            loops += 1
            k
        end
        element = if v isa _CppRowVector
            # One entry of each column, and `hcat` has no other loop over them.
            _cpp_cat_entry(child, v.vector, stacked ? column : each(:_index, _cpp_array_extent(v, 2)))
        elseif v isa _CppTransposedMatrix
            j = stacked ? column : each(:_column, _cpp_array_extent(v, 2))
            _cpp_broadcast_read(v.matrix, (j, each(:_index, _cpp_array_extent(v, 1))))
        elseif v.T <: AbstractMatrix && stacked
            _cpp_broadcast_read(v, (each(:_index, _cpp_array_extent(v, 1)), column))
        elseif v.T <: AbstractArray
            _cpp_cat_entry(child, v, each(:_index, stacked ? _cpp_array_extent(v, 1) : _cpp_array_length(v)))
        else
            v
        end
        element.T === E || (element = _cpp_value(child, _cpp_call(child, E, Any[element])))
        _cpp_line!(child, "++$position;")
        _cpp_store!(child, out, stacked ? "$position, $column" : position, element.code; in_range)
        _each(_ -> _cpp_line!(child, "}"), 1:loops)
    end
    stacked && _cpp_line!(child, "}")
    _cpp_line!(child, "return $out;")
    T = horizontal || stacked ? Matrix{E} : Vector{E}
    _cpp_new_array(ctx, child.lines, T)
end
# The entry at `k` of an operand whose extent bounds the loop over `k`.
_cpp_cat_entry(ctx, v, k) = _cpp_is_portable(ctx) && _cpp_in_range_vector(v) ?
    _cpp_in_range_read(v, k) : _cpp_broadcast_read(v, (k,))
# `hcat` of transposed vectors, or of them and numbers, is a transposed vector
# in Julia (`hcat(::Union{Number,TransposeAbsVec}...)`, and the same of
# `adjoint`): the transposed `vcat` of their parents. One that mixes the two
# wrappers, or holds any other array, is a dense matrix.
function _cpp_is_row_hcat(args)
    rows = filter(a -> a isa _CppRowVector, args)
    !isempty(rows) && all(a -> a.wrapper === first(rows).wrapper, rows) &&
        all(a -> a isa _CppRowVector || _cpp_is_number(a), args)
end
function _cpp_row_hcat(ctx, args)
    row = args[findfirst(a -> a isa _CppRowVector, args)]
    parents = Any[a isa _CppRowVector ? a.vector : a for a in args]
    _cpp_held_transposed(ctx, _cpp_transposed_of(row, _cpp_cat(ctx, :vcat, parents)))
end
# The position in `xs`, the operands of a call of `f`, of the one `_cpp_cat`
# computes into its block, or 0: the last dotted call, where only names and
# literals follow it. Reading those runs no code, so all of Julia's operand
# evaluation still precedes the cells.
function _cpp_lazy_operand(f, xs)
    f === vcat || f === _native_vcat || return 0
    i = findlast(x -> x isa Expr, xs)
    i !== nothing && _cpp_is_materialized(xs[i]) ? i : 0
end
_cpp_is_materialized(x) = Meta.isexpr(x, :call, 2) &&
    x.args[1] == GlobalRef(ReactiveKernels, :_native_broadcast_materialize)
_cpp_is_broadcasted(x) = Meta.isexpr(x, :call) && length(x.args) >= 2 &&
    x.args[1] == GlobalRef(ReactiveKernels, :_native_broadcasted)
# Marks the slices `v[a:b]` among the operands of the dotted expression `ex`, a
# broadcast tree whose loop runs as soon as its operands are computed. Julia
# copies each slice. Where no operand can write an array, the loop reads the
# same entries from the array itself, and the copy is left out. So every operand
# must be a name, a number, an entry or slice of a name, plain arithmetic on
# those, or an expression that names no local. Portable only.
function _cpp_read_in_place!(ctx, ex)
    _cpp_is_portable(ctx) && _cpp_is_broadcasted(ex) || return nothing
    slices = Any[]
    function writes_nothing(x)
        Meta.isexpr(x, :ref) && return x.args[1] isa Symbol && all(writes_nothing, @view x.args[2:end])
        Meta.isexpr(x, :call) || return !(x isa Expr)
        f = x.args[1]
        name = f isa GlobalRef ? f.name : f
        name isa Symbol && name in (:+, :-, :*, :/, :÷, :div, :(:), :length, :min, :max) && !haskey(ctx.locals, name) &&
            _cpp_module_value(ctx, f) === getglobal(Base, name) && all(writes_nothing, @view x.args[2:end])
    end
    function walk(x)
        if _cpp_is_broadcasted(x)
            _cpp_plain_function(ctx, x.args[2]) && all(walk, @view x.args[3:end])
        else
            Meta.isexpr(x, :ref, 2) && push!(slices, x)
            writes_nothing(x) || !_cpp_mentions(x, keys(ctx.locals))
        end
    end
    walk(ex) && union!(ctx.ownership.read_in_place, slices)
    nothing
end
# The function that a source name of the body's module or a `GlobalRef` names,
# or `nothing`; and whether `f`, written as a dotted call's function, carries no
# values, so that no local array reaches a cell through it.
_cpp_module_value(ctx, f::GlobalRef) = isdefined(f.mod, f.name) ? getglobal(f.mod, f.name) : nothing
_cpp_module_value(ctx, f::Symbol) = _cpp_module_value(ctx, GlobalRef(ctx.source_module, f))
_cpp_module_value(ctx, f) = f isa Expr ? nothing : f
function _cpp_plain_function(ctx, f)
    f isa Symbol && haskey(ctx.locals, f) && return false
    value = _cpp_module_value(ctx, f)
    value isa Type || value isa Function && Base.issingletontype(typeof(value))
end
# Marks the one-argument calls of a name that the broadcast tree of `ex`, a
# lazy `vcat` operand's materialization, reads directly: a `cumsum` among them
# computes into `vcat`'s block (`_cpp_cumsum_deferred`). Portable only; the
# exception runtime's vectors own their storage. Returns the marks.
function _cpp_deferrable!(ctx, ex)
    marked = Any[]
    _cpp_is_portable(ctx) && _cpp_is_materialized(ex) || return marked
    function walk(x)
        _cpp_is_broadcasted(x) || return
        for a in @view x.args[3:end]
            if _cpp_is_broadcasted(a)
                walk(a)
            elseif Meta.isexpr(a, :call, 2) && a.args[2] isa Symbol
                push!(ctx.ownership.deferrable, a)
                push!(marked, a)
            end
        end
    end
    walk(ex.args[2])
    marked
end

# A unit range as a dense vector of its elements, as `collect` gives it. The
# record ABI publishes a vector from its storage, and a range has none: a
# range-valued output is published as the vector a binding holds for it (an
# index `1:n` RKPPL computes from the data).
function _cpp_range_vector(ctx, value)
    E = eltype(value.T)
    type = _cpp_array_element(ctx, E)
    child = _cpp_subcontext(ctx)
    r, n, k, out = _cpp_name!(ctx, :range), _cpp_name!(ctx, :range_length),
        _cpp_name!(ctx, :range_position), _cpp_name!(ctx, :range_values)
    _cpp_line!(child, "const rk_cpp::range $r = $(value.code);")
    _cpp_line!(child, "const int64_t $n = rk_cpp::length($r);")
    _cpp_line!(child, "auto $out = rk_cpp::uninitialized<$type>($n);")
    _cpp_line!(child, "for (int64_t $k = 1; $k <= $n; ++$k) {")
    _cpp_store!(child, out, k, "static_cast<$type>(rk_cpp::at($r, $k))")
    _cpp_line!(child, "}")
    _cpp_line!(child, "return $out;")
    _cpp_built(ctx, child.lines, Vector{E})
end

# `all(v)` and `any(v)` of a Boolean vector, as Julia's: `true` and `false`
# for an empty vector, and no entry read after the first that decides the
# value (ReactiveKernelsPPL's Dirichlet prior checks its concentration so).
function _cpp_all_any(ctx, f, x)
    v = _cpp_value(ctx, x)
    v.T <: AbstractVector{Bool} || _cpp_error(ctx, "`", f, "` of a ", v.T,
        " is not translated yet; of a Boolean vector it is")
    values = _cpp_name!(ctx, :truth_values)
    _cpp_line!(ctx, "auto&& $values = $(v.code);")
    child = _cpp_subcontext(ctx)
    n, k, out = _cpp_name!(ctx, :truth_length), _cpp_name!(ctx, :truth_position), _cpp_name!(ctx, :truth)
    entry = "static_cast<bool>(rk_cpp::at($values, $k))"
    _cpp_line!(child, "const int64_t $n = rk_cpp::length($values);")
    _cpp_line!(child, "bool $out = $(f === all);")
    _cpp_line!(child, "for (int64_t $k = 1; $k <= $n && $out == $(f === all); ++$k) {")
    _cpp_line!(child, "  $out = $entry;")
    _cpp_line!(child, "}")
    _cpp_line!(child, "return $out;")
    _CppValue(_cpp_wrap(ctx, child.lines, Bool), Bool)
end

# `zero(a)` of a numerical array: a fresh array of `a`'s shape and element
# type, filled with zeros, as Julia's `zero` gives it (a range's is a vector).
function _cpp_zero_array(ctx, value)
    E = eltype(value.T)
    E in _CPP_SCALAR_TYPES || _cpp_error(ctx, "zero of a ", value.T, " is not translated yet; ",
        "zero of a numerical vector or matrix is")
    _cpp_call(ctx, zeros, Any[E, _cpp_shape!(ctx, value)...])
end
# The extents of a vector or matrix, each a runtime value, for an allocation.
function _cpp_shape!(ctx, value)
    value = _cpp_matrix_operand!(ctx, value)
    Any[_CppValue(_cpp_array_extent(value, d), Int64) for d in 1:ndims(value.T)]
end

# `view(v, a:b)` of a vector: its contiguous elements `a` to `b`, read in
# place, so a later write to `v` is seen through it (`cpp_views.jl`). An index
# outside `v` is the bounds error (status 3; `out_of_range` in the exception
# runtime) where native `view` throws a `BoundsError`; an empty range reads
# nothing. The slice is borrowed: a write through it is refused as writing an
# input is.
function _cpp_view(ctx, args)
    length(args) == 3 && return _cpp_matrix_view(ctx, args)
    length(args) == 2 || _cpp_error(ctx, "a view of ", length(args) - 1, " indices is not translated yet; ",
        "`view(v, a:b)` of a vector and `view(A, i, j)` of a matrix are")
    array = _cpp_value(ctx, args[1])
    array.T <: AbstractVector && !(array.T <: AbstractRange) || _cpp_error(ctx,
        "a view of a ", array.T, " is not translated yet; `view(v, a:b)` of a vector is")
    index = args[2]
    # `view(v, :)` is the view at the vector's own range, `1:length(v)`.
    if index === Colon()
        array = _cpp_matrix_operand!(ctx, array)
        index = _CppValue("rk_cpp::range{1, $(_cpp_array_length(array))}", UnitRange{Int64})
    end
    range = _cpp_value(ctx, index)
    # `view(v, I)` at integer positions reads `v[I]` without writing it.
    _cpp_is_gather_index(range) && return _cpp_gather(ctx, array, range; owned = false)
    range.T <: AbstractUnitRange{<:Integer} || _cpp_error(ctx,
        "a view by a ", range.T, " index is not translated yet; a unit range `a:b` ",
        "or a vector of integer positions is")
    E = eltype(array.T)
    type = _cpp_array_element(ctx, E)
    parent, r, n = _cpp_name!(ctx, :view_parent), _cpp_name!(ctx, :view_range), _cpp_name!(ctx, :view_length)
    _cpp_line!(ctx, "auto&& $parent = $(array.code);")
    _cpp_line!(ctx, "const rk_cpp::range $r = $(range.code);")
    _cpp_line!(ctx, "const int64_t $n = rk_cpp::length($r);")
    _cpp_guard!(ctx, "$n > 0 && ($r.first < 1 || $r.last > rk_cpp::length($parent))", 3,
                "std::out_of_range(\"RK view index\")")
    code = "rk_cpp::view<$type>{rk_cpp::data_of($parent) + ($n == 0 ? 0 : $r.first - 1), $n}"
    _cpp_took_view!(ctx, (code, n), _cpp_view_roots(ctx, parent); copied = false,
                    source = (_CppValue(parent, array.T, array.owned), _CppValue(r, range.T)))
    _cpp_is_portable(ctx) || push!(ctx.ownership.views.pointers, code)
    _CppValue(code, Vector{E}, false)
end
# `view(A, :, j)` and `view(A, a:b, j)` of a matrix: a column or a run of one,
# contiguous in column-major storage, read in place and read-only as
# `view(v, a:b)` reads a vector.
# Every index is checked before anything is read, as Julia's `checkbounds`
# does: the column must lie in the matrix even when the run is empty (status 3,
# or `std::out_of_range`). A view across columns (a row, a block, positions or
# a mask) has no contiguous storage to read in place, so it is refused.
function _cpp_matrix_view(ctx, args)
    array = _cpp_value(ctx, args[1])
    E = eltype(array.T)
    array.T <: AbstractMatrix && E in _CPP_SCALAR_TYPES || _cpp_error(ctx,
        "a view of a ", array.T, " at two indices is not translated yet; of a numerical matrix it is")
    # The exception runtime stores a Boolean matrix's entries as bits.
    E === Bool && !_cpp_is_portable(ctx) && _cpp_error(ctx,
        "a view of a Boolean matrix is not translated yet in the exception runtime; in the portable runtime it is")
    indices = Any[index === Colon() ? index : _cpp_value(ctx, index) for index in args[2:3]]
    rows, column = indices
    _cpp_is_slice_index(rows) && column isa _CppValue && column.T <: Integer && column.T !== Bool ||
        _cpp_error(ctx, "a view of a matrix at ", Any[_cpp_operand_type(index) for index in indices],
                   " is not translated yet; a column or a run of one, `view(A, :, j)` or `view(A, a:b, j)`, ",
                   "is, and so is the copy `A[I, J]`")
    type = _cpp_array_element(ctx, E)
    push!(ctx.features, :matrix)
    array, firsts, lasts, _ = _cpp_slice_axes!(ctx, array, indices)
    n = _cpp_name!(ctx, :view_length)
    _cpp_line!(ctx, "const int64_t $n = $(lasts[1]) < $(firsts[1]) ? int64_t(0) : $(lasts[1]) - $(firsts[1]) + 1;")
    offset = "($(firsts[2]) - 1) * $(_cpp_array_extent(array, 1)) + $(firsts[1]) - 1"
    code = "rk_cpp::view<$type>{rk_cpp::data_of($(array.code)) + ($n == 0 ? 0 : $offset), $n}"
    _cpp_took_view!(ctx, (code, n), _cpp_view_roots(ctx, array.code); copied = false)
    _cpp_is_portable(ctx) || push!(ctx.ownership.views.pointers, code)
    _CppValue(code, Vector{E}, false)
end

function _cpp_matrix_size(ctx, args)
    length(args) in (1, 2) || _cpp_error(ctx, "size takes an array and at most one dimension")
    array = _cpp_value(ctx, first(args))
    if array.T <: AbstractVector
        # A vector's size is its length along the first dimension and 1 along
        # every later one; a dimension below 1 is an error (Julia's
        # ErrorException through 1.12, BoundsError from 1.13), status 3 as
        # for a matrix.
        array = _cpp_matrix_operand!(ctx, array)
        n = "rk_cpp::length($(array.code))"
        length(args) == 1 && return _CppValue("std::make_tuple($n)", Tuple{Int64})
        d = _cpp_name!(ctx, :size_dimension)
        _cpp_line!(ctx, "const int64_t $d = $(_cpp_index(ctx, args[2]));")
        _cpp_guard!(ctx, "$d < 1", 3, "std::out_of_range(\"RK array dimension\")")
        return _CppValue("($d == 1 ? $n : int64_t(1))", Int64)
    end
    array.T <: AbstractMatrix || _cpp_is_cube(array.T) || _cpp_error(ctx, "size of a ", array.T, " is not translated yet")
    if length(args) == 2
        return _CppValue("rk_cpp::size(" * array.code * ", " * _cpp_index(ctx, args[2]) * ")", Int64)
    end
    array = _cpp_matrix_operand!(ctx, array)
    rank = ndims(array.T)
    _CppValue("std::make_tuple(" * join(("rk_cpp::size($(array.code), int64_t($d))" for d in 1:rank), ", ") * ")",
              NTuple{rank,Int64})
end
# `axes(x, d)` is `Base.OneTo(size(x, d))`, the range `1:size(x, d)`: its
# extent is `size`'s, read at run time, and a dimension below 1 is `size`'s
# bounds error. `axes(x)` is the tuple of those ranges, one per dimension. A
# number's are `_cpp_number_call`'s.
function _cpp_axes(ctx, args)
    length(args) in (1, 2) || _cpp_error(ctx, "axes takes a value and at most one dimension")
    array = _cpp_value(ctx, first(args))
    rank = array.T <: AbstractVector ? 1 : array.T <: AbstractMatrix ? 2 : _cpp_is_cube(array.T) ? 3 :
        _cpp_error(ctx, "axes of a ", array.T, " is not translated yet")
    if length(args) == 2
        extent = _cpp_matrix_size(ctx, Any[array, args[2]])
        return _CppValue("rk_cpp::range{1, " * extent.code * "}", UnitRange{Int64})
    end
    array = _cpp_matrix_operand!(ctx, array)
    ranges = [_cpp_axes(ctx, Any[array, _cpp_literal(ctx, Int64(d))]).code for d in 1:rank]
    _CppValue("std::make_tuple(" * join(ranges, ", ") * ")", NTuple{rank,UnitRange{Int64}})
end
# `Base.OneTo(n)` is the range `1:n`, whose stop is 0 for a negative `n`, as
# Julia's constructor stores it. It keeps its own type, so a call of it
# selects the method Julia does.
function _cpp_oneto(ctx, args)
    length(args) == 1 || _cpp_error(ctx, "`Base.OneTo` takes one count")
    n = _cpp_value(ctx, only(args))
    n.T === Int64 || _cpp_error(ctx, "`Base.OneTo` of a ", n.T, " is not translated yet; of an `Int64` it is")
    stop = _cpp_call(ctx, max, Any[_cpp_literal(ctx, Int64(0)), n])
    _CppValue("rk_cpp::range{1, " * stop.code * "}", Base.OneTo{Int64})
end

function _cpp_broadcast_shape(ctx, args)
    isempty(args) && _cpp_error(ctx, "broadcast_shape needs at least one tuple of axes")
    shapes = map(args) do arg
        shape = _cpp_value(ctx, arg)
        shape.T <: Tuple{Vararg{AbstractUnitRange{<:Integer}}} || _cpp_error(ctx,
            "broadcast_shape expects tuples of integer unit ranges, got ", shape.T)
        _cpp_held_record(ctx, shape)
    end
    result = _CppValue[]
    for shape in shapes, dim in 1:fieldcount(shape.T)
        axis = _cpp_record_field(ctx, shape, dim)
        if dim > length(result)
            push!(result, axis)
        else
            result[dim] = _cpp_broadcast_axis(ctx, result[dim].code, axis.code)
        end
    end
    _cpp_tuple(result)
end

function _cpp_broadcast_axis(ctx, left, right)
    take_right = _cpp_name!(ctx, :take_right)
    axis = _cpp_name!(ctx, :broadcast_axis)
    equal = "($left.first == $right.first && $left.last == $right.last)"
    empty = "($left.last < $left.first && $right.last < $right.first)"
    _cpp_line!(ctx, "const bool $take_right = $left.first == $left.last || $equal || $empty;")
    _cpp_guard!(ctx, "!$take_right && $right.first != $right.last", 1,
                "std::invalid_argument(\"RK broadcast axes differ\")")
    _cpp_line!(ctx, "const auto $axis = $take_right ? $right : $left;")
    _CppValue(axis, UnitRange{Int64})
end


_cpp_matrix_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_MATRIX_HPP
#define REACTIVEKERNELS_CPP_MATRIX_HPP
namespace rk_cpp {
template<class T> struct matrix {
  std::vector<T> data;
  int64_t rows, cols;
  auto begin() const { return data.begin(); }
  auto end() const { return data.end(); }
};
template<class T> int64_t length(const matrix<T>& a) { return static_cast<int64_t>(a.data.size()); }
template<class T> const T* data_of(const matrix<T>& a) { return a.data.data(); }
template<class T> decltype(auto) at(const matrix<T>& a, int64_t i) {
  if (i < 1 || i > length(a)) throw std::out_of_range("RK matrix index");
  return a.data[static_cast<size_t>(i - 1)];
}
template<class T> decltype(auto) at(const matrix<T>& a, int64_t i, int64_t j) {
  if (i < 1 || i > a.rows || j < 1 || j > a.cols) throw std::out_of_range("RK matrix index");
  return a.data[static_cast<size_t>((j - 1) * a.rows + (i - 1))];
}
template<class T> int64_t size(const matrix<T>& a, int64_t d) {
  if (d < 1) throw std::out_of_range("RK matrix dimension");
  return d == 1 ? a.rows : d == 2 ? a.cols : 1;
}
template<class T> decltype(auto) at(matrix<T>& a, int64_t i) {
  if (i < 1 || i > length(a)) throw std::out_of_range("RK matrix index");
  return a.data[static_cast<size_t>(i - 1)];
}
template<class T> decltype(auto) at(matrix<T>& a, int64_t i, int64_t j) {
  if (i < 1 || i > a.rows || j < 1 || j > a.cols) throw std::out_of_range("RK matrix index");
  return a.data[static_cast<size_t>((j - 1) * a.rows + i - 1)];
}
template<class T> matrix<T> filled_matrix(int64_t rows, int64_t cols, T value) {
  if (rows < 0 || cols < 0 || (rows && cols > INT64_MAX / rows))
    throw std::length_error("RK matrix dimensions");
  return {filled<T>(rows * cols, value), rows, cols};
}
template<class T> matrix<T> copy(const matrix<T>& a) { return a; }
// Whether an array of `n` elements has these extents, decided before their
// product can overflow.
inline bool reshape_fits(int64_t n, int64_t rows, int64_t cols) {
  return rows >= 0 && cols >= 0 && (rows == 0 || cols <= INT64_MAX / rows) && rows * cols == n;
}
// The array comes by reference: a caller may read an extent from the array it
// moves here, and C++ leaves open which argument is evaluated first. Taken by
// value, the array would be empty before clang reads its length.
template<class T> std::vector<T> reshaped(std::vector<T>&& data, int64_t n) {
  if (!reshape_fits(length(data), n, 1)) throw std::invalid_argument("RK reshape dimensions");
  return std::move(data);
}
template<class T> matrix<T> reshaped_matrix(std::vector<T>&& data, int64_t rows, int64_t cols) {
  if (!reshape_fits(length(data), rows, cols)) throw std::invalid_argument("RK reshape dimensions");
  return {std::move(data), rows, cols};
}
}
#endif
"""

_cpp_portable_matrix_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_PORTABLE_MATRIX_HPP
#define REACTIVEKERNELS_CPP_PORTABLE_MATRIX_HPP
namespace rk_cpp {
// Column-major, with borrowed and call-owned handles sharing read operations.
template<class T> struct matrix;
template<class T> struct matrix_view {
  const T* data; int64_t rows, cols;
  matrix_view() : data(nullptr), rows(0), cols(0) {}
  matrix_view(const T* p, int64_t r, int64_t c) : data(p), rows(r), cols(c) {}
  matrix_view(const matrix<T>& a);
  const T* begin() const { return data; }
  const T* end() const { return rows * cols == 0 ? data : data + rows * cols; }
};
template<class T> struct matrix {
  T* data; int64_t rows, cols;
  T* begin() const { return data; }
  T* end() const { return rows * cols == 0 ? data : data + rows * cols; }
};
template<class T> matrix_view<T>::matrix_view(const matrix<T>& a) : data(a.data), rows(a.rows), cols(a.cols) {}
template<class T> RK_CPP_ALWAYS_INLINE const T* data_of(const matrix_view<T>& a) { return a.data; }
template<class T> RK_CPP_ALWAYS_INLINE const T* data_of(const matrix<T>& a) { return a.data; }
template<class T> RK_CPP_ALWAYS_INLINE int64_t length(context&, const matrix_view<T>& a) { return a.rows * a.cols; }
template<class T> RK_CPP_ALWAYS_INLINE int64_t length(context&, const matrix<T>& a) { return a.rows * a.cols; }
template<class T> RK_CPP_ALWAYS_INLINE T get(context& ctx, const matrix_view<T>& a, int64_t i) {
  if (RK_CPP_UNLIKELY(ctx.error)) return T{};
  if (RK_CPP_UNLIKELY(i < 1 || i > a.rows * a.cols)) { ctx.error = 3; return T{}; }
  return a.data[i - 1];
}
template<class T> RK_CPP_ALWAYS_INLINE T get(context& ctx, const matrix_view<T>& a, int64_t i, int64_t j) {
  if (RK_CPP_UNLIKELY(ctx.error)) return T{};
  if (RK_CPP_UNLIKELY(i < 1 || i > a.rows || j < 1 || j > a.cols)) { ctx.error = 3; return T{}; }
  return a.data[(j - 1) * a.rows + i - 1];
}
template<class T, class... I> RK_CPP_ALWAYS_INLINE T get(context& ctx, const matrix<T>& a, I... i) {
  return get(ctx, matrix_view<T>{a}, i...);
}
template<class T> RK_CPP_ALWAYS_INLINE int64_t size(context& ctx, const matrix_view<T>& a, int64_t d) {
  if (RK_CPP_UNLIKELY(ctx.error)) return 0;
  if (RK_CPP_UNLIKELY(d < 1)) { ctx.error = 3; return 0; }
  return d == 1 ? a.rows : d == 2 ? a.cols : 1;
}
template<class T> RK_CPP_ALWAYS_INLINE int64_t size(context& ctx, const matrix<T>& a, int64_t d) {
  return size(ctx, matrix_view<T>{a}, d);
}
template<class T> matrix<T> filled_matrix(context& ctx, int64_t rows, int64_t cols, T value) {
  if (RK_CPP_UNLIKELY(ctx.error)) return {};
  if (RK_CPP_UNLIKELY(rows < 0 || cols < 0 || (rows && cols > INT64_MAX / rows))) { ctx.error = 2; return {}; }
  auto storage = filled<T>(ctx, rows * cols, value);
  return ctx.error ? matrix<T>{} : matrix<T>{storage.data, rows, cols};
}
template<class T> matrix<T> copy(context& ctx, const matrix_view<T>& a) {
  auto result = filled_matrix<T>(ctx, a.rows, a.cols, T{});
  if (!ctx.error) for (int64_t i = 0; i < a.rows * a.cols; ++i) result.data[i] = a.data[i];
  return result;
}
template<class T> matrix<T> copy(context& ctx, const matrix<T>& a) {
  return copy(ctx, matrix_view<T>{a});
}
template<class T, class U> RK_CPP_ALWAYS_INLINE void store(context& ctx, const matrix<T>& a, int64_t i, U value) {
  if (RK_CPP_UNLIKELY(ctx.error)) return;
  if (RK_CPP_UNLIKELY(i < 1 || i > a.rows * a.cols)) { ctx.error = 3; return; }
  a.data[i - 1] = value;
}
template<class T, class U> RK_CPP_ALWAYS_INLINE void store(context& ctx, const matrix<T>& a, int64_t i, int64_t j, U value) {
  if (RK_CPP_UNLIKELY(ctx.error)) return;
  if (RK_CPP_UNLIKELY(i < 1 || i > a.rows || j < 1 || j > a.cols)) { ctx.error = 3; return; }
  a.data[(j - 1) * a.rows + i - 1] = value;
}
// Whether an array of `n` elements has these extents, decided before their
// product can overflow.
inline bool reshape_fits(int64_t n, int64_t rows, int64_t cols) {
  return rows >= 0 && cols >= 0 && (rows == 0 || cols <= INT64_MAX / rows) && rows * cols == n;
}
// The array's own storage as a vector or a matrix, written through either name.
template<class T, class A> auto reshaped(context& ctx, const A& a, int64_t n) {
  using handle = typename std::conditional<std::is_same<decltype(a.data), T*>::value, array<T>, view<T>>::type;
  if (RK_CPP_UNLIKELY(!ctx.error && !reshape_fits(length(ctx, a), n, 1))) ctx.error = 1;
  return ctx.error ? handle{nullptr, 0} : handle{a.data, n};
}
template<class T, class A> auto reshaped_matrix(context& ctx, const A& a, int64_t rows, int64_t cols) {
  using handle = typename std::conditional<std::is_same<decltype(a.data), T*>::value, matrix<T>, matrix_view<T>>::type;
  if (RK_CPP_UNLIKELY(!ctx.error && !reshape_fits(length(ctx, a), rows, cols))) ctx.error = 1;
  return ctx.error ? handle{nullptr, 0, 0} : handle{a.data, rows, cols};
}
// `m * x` as LinearAlgebra's generic matrix-vector product: entry i is
// ((zero + m[i,1] x[1]) + m[i,2] x[2]) + ..., the columns in order. One shape
// check (status 1, Julia's DimensionMismatch), then the loops read storage
// directly. Four columns share a pass over the result, so each entry is loaded
// and stored once per four products, and the pass takes two rows a step, whose
// identical statements GCC's -O2 vectorizer pairs (it vectorizes no loop whose
// count is unknown). Every entry keeps its order of additions, and each product
// is its own statement, so no multiply-add is contracted that the per-element
// form did not allow. T is the product's element type: integer arithmetic
// wraps, as Julia's does.
template<class T, class A, class X> RK_CPP_ALWAYS_INLINE T matrix_vector_term(A a, X x) {
  if constexpr (std::is_integral<T>::value) return multiply<T>(a, x);
  else return static_cast<T>(a * x);
}
template<class T> RK_CPP_ALWAYS_INLINE T matrix_vector_add(T total, T term) {
  if constexpr (std::is_integral<T>::value) return add<T>(total, term);
  else return total + term;
}
template<class T, class C, class X>
RK_CPP_ALWAYS_INLINE T matrix_vector_four(T total, const C* c0, const C* c1, const C* c2, const C* c3,
                                          int64_t i, X x0, X x1, X x2, X x3) {
  const T t0 = matrix_vector_term<T>(c0[i], x0); total = matrix_vector_add<T>(total, t0);
  const T t1 = matrix_vector_term<T>(c1[i], x1); total = matrix_vector_add<T>(total, t1);
  const T t2 = matrix_vector_term<T>(c2[i], x2); total = matrix_vector_add<T>(total, t2);
  const T t3 = matrix_vector_term<T>(c3[i], x3); total = matrix_vector_add<T>(total, t3);
  return total;
}
template<class T, class M, class V> array<T> matrix_vector(context& ctx, const M& m, const V& x) {
  if (RK_CPP_UNLIKELY(ctx.error)) return {nullptr, 0};
  if (RK_CPP_UNLIKELY(m.cols != x.n)) { ctx.error = 1; return {nullptr, 0}; }
  auto result = filled<T>(ctx, m.rows, T{});
  if (RK_CPP_UNLIKELY(ctx.error)) return {nullptr, 0};
  T* r = result.data;
  const auto* a = m.data;
  const auto* v = x.data;
  const int64_t rows = m.rows, cols = m.cols;
  int64_t j = 0;
  for (; j + 4 <= cols; j += 4) {
    const auto* c0 = a + j * rows; const auto* c1 = c0 + rows;
    const auto* c2 = c1 + rows; const auto* c3 = c2 + rows;
    const auto x0 = v[j], x1 = v[j + 1], x2 = v[j + 2], x3 = v[j + 3];
    int64_t i = 0;
    for (; i + 2 <= rows; i += 2) {
      const T first = matrix_vector_four<T>(r[i], c0, c1, c2, c3, i, x0, x1, x2, x3);
      const T second = matrix_vector_four<T>(r[i + 1], c0, c1, c2, c3, i + 1, x0, x1, x2, x3);
      r[i] = first;
      r[i + 1] = second;
    }
    for (; i < rows; ++i) r[i] = matrix_vector_four<T>(r[i], c0, c1, c2, c3, i, x0, x1, x2, x3);
  }
  for (; j < cols; ++j) {
    const auto* c = a + j * rows;
    const auto xj = v[j];
    for (int64_t i = 0; i < rows; ++i) {
      const T t = matrix_vector_term<T>(c[i], xj);
      r[i] = matrix_vector_add<T>(r[i], t);
    }
  }
  return result;
}
}
#endif
"""
