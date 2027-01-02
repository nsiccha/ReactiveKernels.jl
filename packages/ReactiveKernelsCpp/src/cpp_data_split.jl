# The data-versus-varying split of one cut for C++ export. The search is
# `data_split`'s (`data_split.jl`); here the C++ translation of a value's
# producer judges it: what crosses the portable C ABI, and what the emitted code
# computes.

# What the translation of its producer says about one data-only value.
# `value` is its operand for later recipes (a `_CppValue` whose code is never
# emitted, or a function).
struct _CppDataValue
    value::Any
    loops::Bool     # computing it runs a loop
    allocates::Bool # computing it makes a new array
    dependent::Bool # it reads a data input, not only literals
end

# The translation that classifies data-only values: its context, the value of
# each data-only id seen so far, the values each one was translated from, and
# the functions among the context's first `scanned` helper definitions that run
# a loop.
mutable struct _CppDataScan <: Emission.SplitJudge
    ctx::_CppContext
    known::Dict{ValueId,_CppDataValue}
    read::Dict{ValueId,Vector{_CppDataValue}}
    looping::Set{String}
    scanned::Int
end
function _CppDataScan()
    ctx = _CppContext()
    ctx.locals[_CPP_MODE_KEY] = :portable
    push!(ctx.taken, "rk_context")
    _CppDataScan(ctx, Dict{ValueId,_CppDataValue}(), Dict{ValueId,Vector{_CppDataValue}}(), Set{String}(), 0)
end
Emission.split_input!(s::_CppDataScan, id, name, T) =
    (s.known[id] = _CppDataValue(_CppValue(_cpp_name!(s.ctx, name), T), false, false, true); nothing)

# The runtime functions whose work grows with an array or a solve. Every other
# one reads a fixed number of scalars or entries, or a length.
const _CPP_LOOPING_CALLS = ("rk_cpp::sum", "rk_cpp::prod", "rk_cpp::filled", "rk_cpp::copy",
                            "rk_cpp::cumsum_into", "rk_cpp::search_first", "rk_cpp::is_sorted", "rk_cpp::order_indices",
                            "rk_cpp::gather_ordered", "rk_cpp::matrix_vector", "rk_cpp::linalg_",
                            "rk_cpp::ode_", "rk_cpp::fft_")
# Whether `code` runs a loop, itself or in a function it calls. The text of an
# error message is no code.
function _cpp_runs_loop(s::_CppDataScan, code::AbstractString)
    code = replace(code, r"\"(?:[^\"\\]|\\.)*\"" => "\"\"")
    occursin(r"\b(for|while) \(", code) || any(f -> occursin(f, code), _CPP_LOOPING_CALLS) ||
        (!isempty(s.looping) && any(m -> m.match in s.looping, eachmatch(r"\brk_\w+(?=\()", code)))
end
# Add the looping functions defined since the last scan. A function is defined
# after the ones it calls.
function _cpp_scan_helpers!(s::_CppDataScan)
    helpers = s.ctx.helpers
    for index in (s.scanned + 1):length(helpers.definitions)
        name = get(helpers.functions, index, nothing)
        name !== nothing && _cpp_runs_loop(s, helpers.definitions[index]) && push!(s.looping, name)
    end
    s.scanned = length(helpers.definitions)
    s
end

# Whether the portable C ABI takes and returns a value of type `T`.
function _cpp_crosses_abi(T)
    T isa Type && T !== Union{} && isconcretetype(T) || return false
    # A published range is a vector, another type, and `nothing` holds no number.
    T <: Union{AbstractRange,Nothing} && return false
    try
        _cpp_abi_layout(_CppContext(), _cpp_abi_wire_type(T), "value"; input = false)
        true
    catch err
        err isa CppEmissionError || rethrow()
        false
    end
end

# A value the data entry computes: one the C ABI carries that is a new array, or
# no array but computed by a loop. A scalar of a few operations is recomputed
# where it is read. So is an array that only borrows an input's storage (a
# view, or a check returning its argument): the data entry would copy it, and
# the varying entry reads it in place.
function Emission.split_prepares(s::_CppDataScan, id)
    v = s.known[id]
    v.dependent && v.value isa _CppValue && _cpp_crosses_abi(v.value.T) || return false
    _stored_array(v.value.T) ? v.allocates || v.value.owned === true : v.loops
end

# Translate the recipes of `p` that read `bound` values alone, one at a time,
# and record their values. The lines are read and dropped. A recipe with no C++
# translation keeps the type native inference gives it and counts as a loop
# that makes a new array: `cpp_entry` refuses it wherever it runs, and a native
# kernel of the split computes it once. A recipe is translated again when a
# value it read has changed since, such as one that has become an input of the
# varying cut (`Emission.split_bind!`): what it computes there may only borrow it.
function Emission.split_read!(s::_CppDataScan, p::Plan, bound::Set{ValueId})
    g, ctx, known = p.graph, s.ctx, s.known
    prefix, _, _ = _partial_split(p, bound)
    for r in prefix
        outputs = [canon_id(g, v.id) for v in r.outputs]
        inputs = [known[canon_id(g, v.id)] for v in r.inputs]
        all(id -> id in bound || haskey(known, id) && _cpp_same_values(s.read[id], inputs), outputs) && continue
        values = Dict{ValueId,Any}(canon_id(g, v.id) => x.value for (v, x) in _zip(r.inputs, inputs))
        ctx.ownership = _CppOwnership()
        child, depth = _cpp_subcontext(ctx; locals = Dict{Symbol,Any}()), length(ctx.stack)
        translated = try
            _cpp_plan_body!(child, _partial_subplan(p, collect(Value, r.inputs), Value[], Recipe[r]), values)
            all(id -> haskey(values, id), outputs)
        catch err
            err isa InterruptException && rethrow()
            false
        end
        resize!(ctx.stack, depth)
        _cpp_scan_helpers!(s)
        types = translated ? nothing : _split_native_types(r, Any[_cpp_operand_type(x.value) for x in inputs])
        loops = !translated || any(l -> _cpp_runs_loop(s, l), child.lines)
        allocates = !translated || _cpp_may_allocate(child, child.lines)
        dependent = any(x -> x.dependent, inputs)
        for (i, (v, id)) in enumerate(_zip(r.outputs, outputs))
            id in bound && continue
            value = translated ? values[id] : _CppValue("", types[i], true)
            # Later recipes read it under a name, as an entry reads its inputs.
            value isa _CppValue &&
                (value = _CppValue(_cpp_name!(ctx, v.name), value.T, value.owned, value.literal))
            known[id] = _CppDataValue(value, loops, allocates, dependent)
            s.read[id] = inputs
        end
    end
    s
end
_cpp_same_values(a, b) = length(a) == length(b) && all(((x, y),) -> x === y, _zip(a, b))

# Make a data-only value an input of the varying cut. Later recipes read it as
# an entry reads its inputs, borrowed, so an array that only passes it on (an
# `identity` at a called kernel's declared boundary, a check returning its
# argument) is no new storage and is not prepared a second time.
function Emission.split_bind!(s::_CppDataScan, id)
    v = s.known[id]
    x = v.value
    x isa _CppValue && x.T isa Type || return nothing
    s.known[id] = _CppDataValue(_CppValue(x.code, x.T, _cpp_borrowed(x.T), x.literal),
                                v.loops, v.allocates, v.dependent)
    nothing
end

# The data entry publishes a unit range as the vector of its elements.
function Emission.split_type(s::_CppDataScan, id)
    x = s.known[id].value
    x isa _CppValue && x.T isa Type ? _split_input_type(x.T) : nothing
end

"""
    cpp_data_split(spec; data, have, want, types=nothing, keep=(), compact_rows=true) -> DataSplit

Split the cut `have => want` of `spec` around its data inputs `data` (names
from `have`), so that a compiled program computes what depends on the data
alone once per data set instead of at every call:

    split = cpp_data_split(model; data = (:x, :y), want = :lp,
        types = (; q = Vector{Float64}, x = Vector{Float64}, y = Vector{Float64}))
    prepare_data = cpp_entry(split.data; types = split.types, name = :model_data)
    density = cpp_entry(split.varying; types = split.types, name = :model, gradient = :q)

`split.data` computes the values `split.prepared` from the data inputs, and
`split.varying` computes `want` from `have` followed by `split.prepared`. Both
are ordinary kernels: `cpp_source`, `cpp_header`, `cpp_entry` and its R and
WebAssembly bindings, `prepare`, [`extract`](@ref ReactiveKernels.extract) and
`ReactiveKernels.record_input` take them. `split.data` is `nothing` when there
is nothing to prepare.

A value is prepared when the varying part reads it, it depends on a data
input, the portable C ABI carries its type, and it is

- an array in storage of its own, or
- any other value whose computation runs a loop, such as a sum over the data.

Values inside called kernels count, named by their path (`Symbol("f.PHI")`;
the result itself is `f`). A scalar of a few operations, a range, a value of literals alone, and an array
that only borrows an input or a prepared value (a view, or a check returning
its argument) are computed by the varying kernel, from the data or from
prepared values. A
data-only part inside one statement that also reads a varying input, such as
`sum(log.(w))` in `lp = q * sum(log.(w))`, is computed with that statement:
name it to prepare it.

`types` are the inputs' types, as for [`cpp_source`](@ref). `split.prepared`
follows from the program and these types, never from a data set's values or
sizes, so one pair of entries serves every data set. `keep` names ports the
data determine which `prepared` lists first whether or not they qualify, in
the order given: an authored definition a caller wants to read, or a value
another cut of `split.varying` takes. `want` may list several ports; a value
any of them needs is prepared.

With `compact_rows=true`, an eligible data-only matrix read by a varying
product is prepared on distinct inputs, with indices for restoring the
requested rows. Request the matrix in `want` or `keep` to retain its full
shape. Use `compact_rows=false` for the previous prepared field layout.
"""
cpp_data_split

Emission.emission(::CppTarget, ::typeof(cpp_data_split), spec::KernelSpec; data, have = _KERNEL_DEFAULT_BOUNDARY,
               want = _KERNEL_DEFAULT_BOUNDARY, types = nothing, keep = (), compact_rows::Bool = true) =
    Emission.in_latest_world(() -> _data_split(_CppDataScan(), "cpp_data_split", spec, data, have, want,
                                               types, keep, compact_rows; declared = _export_type), DataSplit)

# Compare numeric entries by representation. A numerical equality test
# would merge -0.0 with 0.0, or two NaNs whose payloads the cell can see.
function _cpp_row_compare(key, matrix)
    col = matrix ? ", column" : ""
    body = """
        const auto x = rk_cpp::at($key, first$col);
        const auto y = rk_cpp::at($key, second$col);
        const int cmp = std::memcmp(&x, &y, sizeof(x));
        if (cmp != 0) return cmp;"""
    header = matrix ? "for (int64_t column = 1; column <= rk_cpp::size($key, int64_t(2)); ++column) " : ""
    header * "{\n" * body * "\n}"
end

# The groups of `n` positions under a comparison: the lambda body `compare`
# returns the order of positions `i` and `j`. A stable index sort needs linear
# scratch space in both runtimes, including WebAssembly. Map each position to
# the first of its run (`ids`), of which there are `count`. The caller numbers
# these representatives in observation order (the native _bound_row_groups order).
function _cpp_group_rows!(ctx, compare)
    emit(line) = _cpp_line!(ctx, line)
    emit("auto order = rk_cpp::filled<int64_t>(n, 0);")
    emit("auto ids = rk_cpp::filled<int64_t>(n, 0);")
    emit("for (int64_t i = 1; i <= n; ++i) {")
    _cpp_store!(ctx, "order", "i", "i")
    emit("}")
    push!(ctx.lines, """
    const auto compare = [&](int64_t i, int64_t j) {
        $compare
        return 0;
    };
    if (n > 1) std::sort(order.begin(), order.end(), [&](int64_t i, int64_t j) RK_CPP_INLINE_LAMBDA {
        const int cmp = compare(i, j);
        return cmp < 0 || (cmp == 0 && i < j);
    });""")
    emit("int64_t count = 0, leader = 0;")
    emit("for (int64_t i = 1; i <= n; ++i) {")
    emit("  const int64_t row = rk_cpp::at(order, i);")
    emit("  if (!leader || compare(leader, row)) { leader = row; ++count; }")
    _cpp_store!(ctx, "ids", "row", "leader")
    emit("}")
end

function _cpp_call(ctx, ::_DistinctRows{Kind}, args) where {Kind}
    child = _cpp_subcontext(ctx)
    arrays = [_cpp_value(ctx, a) for a in args]
    inputs = [_cpp_name!(ctx, :row_key) for a in arrays]
    emit(line) = _cpp_line!(child, line)
    for (x, a) in zip(inputs, arrays)
        emit("const auto& $x = $(a.code);")
    end
    domain = first(inputs)
    emit("const int64_t n = rk_cpp::length($domain);")
    pairs = Kind === :pairs
    if pairs
        group = inputs[2]
        emit("const int64_t m = rk_cpp::length($group);")
        emit("if (m != n) {")
        emit("  auto ids = rk_cpp::filled<int64_t>(n == 1 ? m : n, 0);")
        emit("  for (int64_t i = 1; i <= rk_cpp::length(ids); ++i) {")
        _cpp_store!(child, "ids", "i", "i")
        emit("  }")
        emit("  return std::make_tuple(rk_cpp::copy($domain), rk_cpp::copy($group), ids);")
        emit("}")
    end
    indices = Kind === :indices
    keys = indices ? (2:length(inputs)) : eachindex(inputs)
    if indices
        # An invalid domain keeps the original order; only the authored
        # cells decide which accesses are required.
        emit("bool valid = true;")
        emit("for (int64_t i = 1; i <= n; ++i) {")
        emit("  const auto pos = rk_cpp::at($domain, i);")
        for j in keys
            extent = arrays[j].T <: AbstractMatrix ? "rk_cpp::size($(inputs[j]), int64_t(1))" :
                "rk_cpp::length($(inputs[j]))"
            emit("  if (pos < 1 || pos > $extent) valid = false;")
        end
        emit("}")
    end
    # The comparator has its own return type. Its accesses are within the
    # validated domain and do not leave the enclosing function.
    compare = join((_cpp_row_compare(inputs[j], arrays[j].T <: AbstractMatrix) for j in keys), "\n")
    positions = indices ? """
        if (!valid) return i < j ? -1 : (i > j ? 1 : 0);
        const auto first = rk_cpp::at($domain, i), second = rk_cpp::at($domain, j);""" :
        "const auto first = i, second = j;"
    _cpp_group_rows!(child, positions * "\n" * compare)
    kept = pairs ? (1, 2) : (1,)
    outputs = _CppValue[]
    for j in kept
        T = eltype(arrays[j].T)
        type = _cpp_array_element(ctx, T)
        emit("auto selected$j = rk_cpp::filled<$type>(count, $type{});")
        push!(outputs, _CppValue("selected$j", Vector{T}, true))
    end
    emit("count = 0;")
    emit("for (int64_t i = 1; i <= n; ++i) {")
    emit("  const int64_t row = rk_cpp::at(ids, i);")
    emit("  if (row == i) {")
    emit("    ++count;")
    for j in kept
        _cpp_store!(child, "selected$j", "count", "rk_cpp::at($(inputs[j]), i)")
    end
    emit("  }")
    _cpp_store!(child, "ids", "i", "row == i ? count : rk_cpp::at(ids, row)")
    emit("}")
    result = _cpp_tuple(push!(outputs, _CppValue("ids", Vector{Int64}, true)))
    emit("return $(result.code);")
    _CppValue(_cpp_wrap(ctx, child.lines, result.T; owned = result.owned), result.T, result.owned)
end

function _cpp_call(ctx, ::_JoinedRows, args)
    child = _cpp_subcontext(ctx)
    arrays = [_cpp_value(ctx, a) for a in args]
    inputs = [_cpp_name!(ctx, :row_key) for a in arrays]
    emit(line) = _cpp_line!(child, line)
    for (x, a) in zip(inputs, arrays)
        emit("const auto& $x = $(a.code);")
    end
    lanes, index = inputs
    operands = 3:length(inputs)
    matrix(j) = arrays[j].T <: AbstractMatrix
    any(matrix, operands) && push!(ctx.features, :matrix)
    function filled(j, n)
        E = _cpp_array_element(ctx, eltype(arrays[j].T))
        matrix(j) ? "rk_cpp::filled_matrix<$E>($n, rk_cpp::size($(inputs[j]), int64_t(2)), $E{})" :
            "rk_cpp::filled<$E>($n, $E{})"
    end
    # Row `to` of the result is row `i` of the operand.
    function take!(j, to)
        matrix(j) && emit("for (int64_t column = 1; column <= rk_cpp::size($(inputs[j]), int64_t(2)); ++column) {")
        col = matrix(j) ? ", column" : ""
        _cpp_store!(child, "selected$j", to * col, "rk_cpp::at($(inputs[j]), i$col)")
        matrix(j) && emit("}")
    end
    emit("const int64_t n = rk_cpp::length($index);")
    for j in operands
        emit("const int64_t rows$j = " *
             (matrix(j) ? "rk_cpp::size($(inputs[j]), int64_t(1));" : "rk_cpp::length($(inputs[j]));"))
    end
    emit("const bool joined = " * join(["n > 1"; ["(rows$j == 1 || rows$j == n)" for j in operands]], " && ") * ";")
    compare = join(("if (rows$j != 1) " * _cpp_row_compare(inputs[j], matrix(j)) for j in operands), "\n")
    _cpp_group_rows!(child, """
        if (!joined) return i < j ? -1 : (i > j ? 1 : 0);
        const auto first = i, second = j;
        if (rk_cpp::at($index, i) != rk_cpp::at($index, j)) return rk_cpp::at($index, i) < rk_cpp::at($index, j) ? -1 : 1;
        $compare""")
    emit("auto selected1 = $(filled(1, "count"));")
    emit("auto selected2 = rk_cpp::filled<int64_t>(joined ? n : 0, 0);")
    for j in operands
        # An operand without a row for each position is copied as it is.
        emit("const bool every$j = !joined || rows$j == 1;")
        emit("auto selected$j = $(filled(j, "every$j ? rows$j : count"));")
        emit("if (every$j) for (int64_t i = 1; i <= rows$j; ++i) {")
        take!(j, "i")
        emit("}")
    end
    emit("count = 0;")
    emit("for (int64_t i = 1; i <= n; ++i) {")
    emit("  const int64_t row = rk_cpp::at(ids, i);")
    emit("  if (row == i) {")
    emit("    ++count;")
    _cpp_store!(child, "selected1", "count", "rk_cpp::at($lanes, rk_cpp::at($index, i))")
    for j in operands
        emit("if (!every$j) {")
        take!(j, "count")
        emit("}")
    end
    emit("  }")
    _cpp_store!(child, "ids", "i", "row == i ? count : rk_cpp::at(ids, row)")
    emit("if (joined) {")
    _cpp_store!(child, "selected2", "i", "rk_cpp::at(ids, i)")
    emit("}")
    emit("}")
    kept(j) = _CppValue("selected$j", Array{eltype(arrays[j].T),ndims(arrays[j].T)}, true)
    result = _cpp_tuple([kept(1); _CppValue("selected2", Vector{Int64}, true); [kept(j) for j in operands]])
    emit("return $(result.code);")
    _CppValue(_cpp_wrap(ctx, child.lines, result.T; owned = result.owned), result.T, result.owned)
end

function _cpp_call(ctx, ::_RowDots, args)
    a, w, rows, groups = (_cpp_value(ctx, x) for x in args)
    for (matrix, index) in ((w, groups), (a, rows))
        _cpp_check_positions!(ctx, index.code, "rk_cpp::size($(matrix.code), int64_t(1))")
    end
    initial = _cpp_literal(ctx, zero(promote_type(eltype(a.T), eltype(w.T))))
    _cpp_call(ctx, _row_dots, Any[a, w, rows, groups, initial])
end
