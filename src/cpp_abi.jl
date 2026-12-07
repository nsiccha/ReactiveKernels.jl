# One structural layout drives C declarations, runtime input reconstruction and
# output validation/publication. No shape or numerical data enters this layout.
struct _CppABI
    T::Any
    cname::String
    fields::Vector{Pair{String,_CppABI}}
end
_cpp_abi_scalar(T) = T in _CPP_SCALAR_TYPES
_cpp_abi_legacy(T) = _cpp_abi_scalar(T) || (T <: Vector && _cpp_abi_scalar(eltype(T)))
function _cpp_abi_fields(names)
    taken = Set{String}()
    map(names) do name
        base = "rk_" * replace(String(name), r"[^A-Za-z0-9_]" => "_")
        candidate, n = base, 1
        while candidate in taken
            n += 1
            candidate = base * "_" * string(n)
        end
        push!(taken, candidate)
        candidate
    end
end
# `label` names the record field the type belongs to, for the refusal.
function _cpp_abi_layout(ctx, T, cname, label = cname)
    if _cpp_abi_scalar(T)
        return _CppABI(T, _cpp_type(T), Pair{String,_CppABI}[])
    elseif T <: Union{Tuple,NamedTuple}
        names = T <: NamedTuple ? _cpp_abi_fields(fieldnames(T)) : ["item_$i" for i in 1:fieldcount(T)]
        fields = [n => _cpp_abi_layout(ctx, fieldtype(T, i), cname * "_" * n, label * "." * n)
                  for (i, n) in enumerate(names)]
        return _CppABI(T, cname, fields)
    elseif T <: Union{Vector,Matrix} && _cpp_abi_scalar(eltype(T))
        T <: Matrix && push!(ctx.features, :matrix)
        return _CppABI(T, cname, Pair{String,_CppABI}[])
    end
    _cpp_error(ctx, "unsupported aggregate ABI type ", T, " of `", label,
        "`; use numerical scalars, dense vectors/matrices, or concrete numerical tuples")
end
function _cpp_abi_record(ctx, names, types, cname)
    fields = [n => _cpp_abi_layout(ctx, T, cname * "_" * n, String(name))
              for (n, name, T) in zip(_cpp_abi_fields(names), names, types)]
    _CppABI(Tuple{types...}, cname, fields)
end
function _cpp_abi_declarations!(lines, layout, output)
    _cpp_abi_scalar(layout.T) && return
    foreach(f -> _cpp_abi_declarations!(lines, last(f), output), layout.fields)
    push!(lines, "typedef struct $(layout.cname) {")
    if layout.T <: AbstractArray
        element = _cpp_type(eltype(layout.T))
        push!(lines, "  " * (output ? "" : "const ") * "$element* data;")
        output && push!(lines, "  int64_t capacity;")
        append!(lines, layout.T <: Matrix ? ["  int64_t rows;", "  int64_t cols;"] : ["  int64_t length;"])
    else
        append!(lines, ["  $(f.cname) $n;" for (n, f) in layout.fields])
        # C has no empty structs. This byte carries no Julia value.
        isempty(layout.fields) && push!(lines, "  uint8_t reserved;")
    end
    push!(lines, "} $(layout.cname);")
end
function _cpp_c_header(declarations, prototype, name)
    guard = "RK_CPP_C_HEADER_$(name)_INCLUDED"
    "#ifndef $guard\n#define $guard\n#include <stdint.h>\n#include <stdbool.h>\n" *
        declarations * "\n#ifdef __cplusplus\nextern \"C\" {\n#endif\n" * prototype * ";\n" *
        "#ifdef __cplusplus\n}\n#endif\n#endif\n"
end
_cpp_header_source(header) = "/* RK_CPP_C_HEADER\n" * header * "*/\n" * header

"""
    cpp_header(source::AbstractString)
    cpp_header(spec::Union{KernelSpec,Plan}; kwargs...)

Return the C declaration header generated with `cpp_source`. The second form
accepts the same keywords as `cpp_source`. Portable aggregate exports use
pointer arguments to generated input/output records; array extents and output
capacities are runtime fields. The header is also retained by the maintained
C exporter as `kernel.h`.
"""
function cpp_header(source::AbstractString)
    header = match(r"/\* RK_CPP_C_HEADER\n(.*?)\*/"s, source)
    header === nothing && throw(ArgumentError("source has no generated C header"))
    String(header.captures[1])
end
cpp_header(spec::Union{KernelSpec,Plan}; kwargs...) = cpp_header(cpp_source(spec; kwargs...))

function _cpp_source_portable(ctx, p, input_types, name, ports = ())
    # These entry-point bindings are referenced while reconstructing inputs.
    # A user port called `inputs` must not shadow the record pointer.
    union!(ctx.taken, ("rk_inputs", "rk_outputs", "rk_pending", "rk_result_value", "rk_spans"))
    inputs = _cpp_abi_record(ctx, getproperty.(p.have, :name), input_types, "$(name)_inputs")
    values = Dict{ValueId,Any}()
    names = String[]
    for (v, T, (field, layout)) in zip(p.have, input_types, inputs.fields)
        isconcretetype(T) || _cpp_error(ctx, "HAVE `", v.name, "` requires a concrete type")
        n = _cpp_name!(ctx, v.name)
        push!(names, n)
        expression = _cpp_abi_input!(ctx, layout, "rk_inputs->$field")
        _cpp_line!(ctx, "auto $n = $expression;")
        values[canon_id(p.graph, v.id)] = _CppValue(n, T)
    end
    input_end = length(ctx.lines)
    outs = _cpp_plan_body!(ctx, p, values)
    any(_cpp_is_bottom, outs) && _cpp_error(ctx, "the C ABI output has no returning numerical type")
    legacy_output = length(outs) == 1 && (_cpp_abi_scalar(only(outs).T) ||
        (only(outs).T <: AbstractVector && _cpp_abi_scalar(eltype(only(outs).T))))
    if all(_cpp_abi_legacy, input_types) && legacy_output
        # Preserve the established scalar/vector ABI, using the same body.
        child = _cpp_subcontext(ctx)
        entry_inputs = [_CppEntryInput(v.name, n, T) for (v, n, T) in zip(p.have, names, input_types)]
        for input in entry_inputs
            cname, T = input.cname, input.T
            T <: Vector || continue
            _cpp_guard!(child, "$(cname)_size < 0 || ($(cname)_size != 0 && $(cname)_data == nullptr)", 1, "")
            _cpp_line!(child, "rk_cpp::view<$(_cpp_type(eltype(T)))> $cname{$(cname)_data, $(cname)_size};")
        end
        splice!(ctx.lines, 1:input_end, child.lines)
        return _cpp_portable_export(ctx, entry_inputs, only(outs), name, only(p.want).name, ports)
    end
    isempty(ports) || length(outs) == 1 || _cpp_error(ctx, "a gradient entry needs one scalar WANT; ",
        "this cut has ", length(outs), " WANTs")
    # A unit range of integers crosses as the vector of its elements, as the
    # one-output ABI above publishes it.
    outs = Any[out.T <: AbstractUnitRange{<:Integer} ? _cpp_range_vector(ctx, out) : out for out in outs]
    outputs = _cpp_abi_record(ctx, getproperty.(p.want, :name), [v.T for v in outs], "$(name)_outputs")
    have = Symbol[v.name for v in p.have]
    record = (inputs = inputs, outputs = outputs, have = have, want = Symbol[v.name for v in p.want])
    isempty(ports) && return CppEntry(Symbol(name), _cpp_aggregate_export(ctx, inputs, outputs, outs, name),
        _CppEntryInput[], :_, nothing, ("", "", ""), Pair{Symbol,String}[], record)
    # The gradient entry takes the input record, as the primal does, and its
    # one scalar WANT as `T* value`.
    _cpp_gradient_nested_check(ctx)
    result_T = only(outs).T
    value = _cpp_name!(ctx, :result_data)
    derivatives, prototype, definition =
        _cpp_record_gradient_entry(ctx, name, inputs, outputs, have, ports, result_T, value)
    _cpp_enzyme_digamma!(ctx)
    source = _cpp_aggregate_export(ctx, inputs, outputs, outs, name; gradient = (prototype, definition))
    CppEntry(Symbol(name), source, _CppEntryInput[], only(p.want).name, result_T, (value, "", ""),
             derivatives, record)
end

function _cpp_abi_input!(ctx, layout, code)
    T = layout.T
    _cpp_abi_scalar(T) && return code
    if T <: AbstractArray
        matrix = T <: Matrix
        dims = matrix ? ["$code.rows", "$code.cols"] : ["$code.length"]
        negative = join(("$d < 0" for d in dims), " || ")
        matrix && (negative *= " || ($(dims[1]) != 0 && $(dims[2]) > INT64_MAX / $(dims[1]))")
        _cpp_guard!(ctx, negative, 1, "")
        n = join(dims, " * ")
        _cpp_guard!(ctx, "static_cast<uint64_t>($n) > SIZE_MAX / sizeof($(_cpp_type(eltype(T)))) || (($n) != 0 && $code.data == nullptr)", 1, "")
        kind = matrix ? "matrix_view" : "view"
        return "rk_cpp::$kind<$(_cpp_type(eltype(T)))>{$code.data, " * join(dims, ", ") * "}"
    end
    "std::make_tuple(" * join((_cpp_abi_input!(ctx, f, "$code.$n") for (n, f) in layout.fields), ", ") * ")"
end

function _cpp_abi_leaves!(leaves, layout, destination, source)
    if _cpp_abi_scalar(layout.T) || layout.T <: AbstractArray
        push!(leaves, (layout, destination, source))
    else
        for (i, (n, field)) in enumerate(layout.fields)
            _cpp_abi_leaves!(leaves, field, "$destination.$n", "std::get<$(i-1)>($source)")
        end
    end
end

# Output ranges must not conflict with each other or the output record itself.
# Integer range comparisons avoid pointer arithmetic outside caller objects.
# `abi_stage` readies an array result for publication. A borrowed handle
# (`view`, `matrix_view`: `const T*` data) may read an input buffer that an
# output reuses, so it is copied before any output is written. An owned handle
# (`array`, `matrix`) is this call's own storage, which no caller buffer can
# overlap, so it is published from where it is, without a second copy.
_cpp_abi_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_ABI_RUNTIME_HPP
#define REACTIVEKERNELS_CPP_ABI_RUNTIME_HPP
namespace rk_cpp {
struct abi_span { uintptr_t start; size_t bytes; };
inline bool abi_span_valid(abi_span a) { return a.bytes <= UINTPTR_MAX - a.start; }
inline bool abi_overlap(abi_span a, abi_span b) {
  return a.bytes && b.bytes && a.start < b.start + b.bytes && b.start < a.start + a.bytes;
}
template<class A> auto abi_stage(context& ctx, const A& a) {
  if constexpr (std::is_const<typename std::remove_pointer<decltype(a.data)>::type>::value)
    return copy(ctx, a);
  else
    return a;
}
}
#endif
"""

# `gradient`: the prototype and definitions of the gradient entry, if any,
# which the header declares and the source defines after the primal.
function _cpp_aggregate_export(ctx, inputs, outputs, outs, name; gradient = nothing)
    declarations = String[]
    _cpp_abi_declarations!(declarations, inputs, false)
    _cpp_abi_declarations!(declarations, outputs, true)
    prototype = "int $name(const $(inputs.cname)* rk_inputs, $(outputs.cname)* rk_outputs)"
    prototypes = gradient === nothing ? prototype : prototype * ";\n" * first(gradient)
    header = _cpp_c_header(join(declarations, "\n"), prototypes, name)
    result = _cpp_tuple(outs)
    _cpp_line!(ctx, "return $(result.code);")
    value = _cpp_portable_body(_cpp_wrap(ctx, ctx.lines, result.T; owned = result.owned))
    leaves = Any[]
    _cpp_abi_leaves!(leaves, outputs, "rk_pending", "rk_result_value")
    lines = ["if (rk_inputs == nullptr || rk_outputs == nullptr) return 1;",
             "rk_cpp::context rk_context{0, nullptr};", "auto rk_result_value = $value;",
             "$(outputs.cname) rk_pending{};"]
    # First preflight every destination. No public field changes on any error.
    spans = String["{reinterpret_cast<uintptr_t>(rk_outputs), sizeof(*rk_outputs)}"]
    arrays = Any[]
    for (i, (layout, dest, source)) in enumerate(leaves)
        T = layout.T
        if _cpp_abi_scalar(T)
            push!(lines, "$dest = $source;")
            continue
        end
        n, query, stage = "rk_count_$i", "rk_query_$i", "rk_stage_$i"
        public = replace(dest, "rk_pending" => "rk_outputs->"; count = 1)
        public = replace(public, "->." => "->")
        push!(lines, "$dest.data = $public.data;", "$dest.capacity = $public.capacity;")
        push!(lines, "const int64_t $n = rk_cpp::length(rk_context, $source);")
        push!(lines, "const bool $query = $dest.data == nullptr && $dest.capacity == 0;")
        push!(lines, "if (!rk_context.error && !$query && ($dest.capacity < $n || ($n != 0 && $dest.data == nullptr))) rk_context.error = 6;")
        push!(lines, "if (!rk_context.error && static_cast<uint64_t>($n) > SIZE_MAX / sizeof(*$dest.data)) rk_context.error = 8;")
        push!(spans, "{reinterpret_cast<uintptr_t>($dest.data), $query ? 0 : static_cast<size_t>($n) * sizeof(*$dest.data)}")
        push!(arrays, (dest, source, n, query, stage))
        if T <: Matrix
            push!(lines, "$dest.rows = $source.rows;", "$dest.cols = $source.cols;")
        else
            push!(lines, "$dest.length = $n;")
        end
    end
    push!(lines, "const rk_cpp::abi_span rk_spans[] = {" * join(spans, ", ") * "};")
    push!(lines, "if (!rk_context.error) for (size_t i = 0; i < sizeof(rk_spans) / sizeof(*rk_spans); ++i) {")
    push!(lines, "  if (!rk_cpp::abi_span_valid(rk_spans[i])) rk_context.error = 1;")
    push!(lines, "  for (size_t j = 0; j < i; ++j) if (rk_cpp::abi_overlap(rk_spans[i], rk_spans[j])) rk_context.error = 1;", "}")
    # Snapshot every borrowed array result before publication, so a caller may
    # reuse its input buffers for the next checkpoint; an owned result is
    # published from the call's own storage (`rk_cpp::abi_stage`).
    for (dest, source, n, query, stage) in arrays
        push!(lines, "auto $stage = (!$query && !rk_context.error) ? rk_cpp::abi_stage(rk_context, $source) : decltype(rk_cpp::abi_stage(rk_context, $source)){};")
    end
    push!(lines, "if (!rk_context.error) {")
    for (dest, source, n, query, stage) in arrays
        push!(lines, "  if (!$query) for (int64_t i = 0; i < $n; ++i) $dest.data[i] = $stage.data[i];")
    end
    push!(lines, "  *rk_outputs = rk_pending;", "}", "rk_cpp::release(rk_context);", "return rk_context.error;")
    "// Generated by ReactiveKernels.cpp_source(runtime=:portable).\n" * _cpp_header_source(header) *
        _cpp_portable_runtime() * _cpp_feature_runtime(ctx) * _cpp_abi_runtime() *
        _cpp_portable_body(_cpp_helper_text(ctx)) * "\nextern \"C\" $prototype {\n" *
        join("  " .* _cpp_with_rule_slots(lines), "\n") * "\n}\n" *
        (gradient === nothing ? "" : last(gradient))
end
