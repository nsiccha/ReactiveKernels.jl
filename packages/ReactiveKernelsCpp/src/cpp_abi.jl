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
function _cpp_abi_layout(ctx, T, cname, label = cname; input = false)
    _cpp_int128_port(ctx, T, label)
    if _cpp_abi_scalar(T)
        return _CppABI(T, _cpp_type(T), Pair{String,_CppABI}[])
    elseif T <: Union{Tuple,NamedTuple}
        names = T <: NamedTuple ? _cpp_abi_fields(fieldnames(T)) : ["item_$i" for i in 1:fieldcount(T)]
        fields = [n => _cpp_abi_layout(ctx, fieldtype(T, i), cname * "_" * n, label * "." * n; input)
                  for (i, n) in enumerate(names)]
        return _CppABI(T, cname, fields)
    elseif T <: Union{Vector,Matrix} || (input && T <: Union{StepRange,StepRangeLen,LinRange})
        T <: Matrix && push!(ctx.features, :matrix)
        fields = Pair{String,_CppABI}[]
        if input && T === Vector{String}
            # A label is a byte span, never a NUL-terminated C string.
            push!(fields, "element" => _CppABI(String, cname * "_element", Pair{String,_CppABI}[]))
        elseif !_cpp_abi_scalar(eltype(T))
            push!(fields, "element" => _cpp_abi_layout(ctx, eltype(T), cname * "_element", label * "[]"; input))
        end
        return _CppABI(T, cname, fields)
    end
    _cpp_error(ctx, "unsupported aggregate ABI type ", T, " of `", label,
        "`; use numerical scalars, dense vectors/matrices, numerical stepped ranges, or concrete numerical tuples")
end
function _cpp_abi_record(ctx, names, types, cname; input = false)
    fields = [n => _cpp_abi_layout(ctx, _cpp_abi_wire_type(T), cname * "_" * n, String(name); input)
              for (n, name, T) in _zip(_cpp_abi_fields(names), names, types)]
    _CppABI(Tuple{(layout.T for (_,layout) in fields)...}, cname, fields)
end
_cpp_abi_nested(layout) = layout.T <: AbstractArray && !isempty(layout.fields)
_cpp_abi_span(layout) = layout.T <: AbstractArray || layout.T === String
_cpp_abi_element(layout) = _cpp_abi_nested(layout) ? last(only(layout.fields)).cname : _cpp_type(eltype(layout.T))

# A nested output's elements are read-only descriptors, as on input. Each
# array field below the root draws consecutive slices from one extra buffer.
# Its length is the total element count, even for an array of matrices.
function _cpp_abi_pools(layout)
    pools = Pair{String,_CppABI}[]
    function visit(node)
        if node.T <: AbstractArray
            name = isempty(pools) ? "values" : "values_$(length(pools) + 1)"
            push!(pools, name => node)
        end
        _each(f -> visit(last(f)), node.fields)
    end
    _cpp_abi_nested(layout) && visit(last(only(layout.fields)))
    pools
end
function _cpp_abi_declarations!(lines, layout, output)
    _cpp_abi_scalar(layout.T) && return
    _each(f -> _cpp_abi_declarations!(lines, last(f), output && !(layout.T <: AbstractArray)), layout.fields)
    push!(lines, "typedef struct $(layout.cname) {")
    if _cpp_abi_span(layout)
        element = layout.T === String ? "uint8_t" : _cpp_abi_element(layout)
        push!(lines, "  " * (output ? "" : "const ") * "$element* data;")
        output && push!(lines, "  int64_t capacity;")
        append!(lines, layout.T <: Matrix ? ["  int64_t rows;", "  int64_t cols;"] : ["  int64_t length;"])
        if output
            for (name, node) in _cpp_abi_pools(layout)
                push!(lines, "  struct { $(_cpp_abi_element(node))* data; int64_t capacity; int64_t length; } $name;")
            end
        end
    else
        append!(lines, ["  $(f.cname) $n;" for (n, f) in layout.fields])
        # C has no empty structs. This byte carries no Julia value.
        isempty(layout.fields) && push!(lines, "  uint8_t reserved;")
    end
    push!(lines, "} $(layout.cname);")
end
# A portable entry's caller-owned workspace is opaque to the caller
# (`cpp_entry.jl`); the header of every entry declares the one type.
const _CPP_WORKSPACE_TYPEDEF = "#ifndef RK_CPP_WORKSPACE_TYPEDEF\n#define RK_CPP_WORKSPACE_TYPEDEF\n" *
    "typedef struct rk_cpp_workspace rk_cpp_workspace;\n#endif\n"
function _cpp_c_header(declarations, prototype, name)
    guard = "RK_CPP_C_HEADER_$(name)_INCLUDED"
    "#ifndef $guard\n#define $guard\n#include <stdint.h>\n#include <stdbool.h>\n" *
        (occursin("rk_cpp_workspace", prototype) ? _CPP_WORKSPACE_TYPEDEF : "") *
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
cpp_header

function Emission.emission(::CppTarget, ::typeof(cpp_header), source::AbstractString)
    header = match(r"/\* RK_CPP_C_HEADER\n(.*?)\*/"s, source)
    header === nothing && throw(ArgumentError("source has no generated C header"))
    String(header.captures[1])
end
Emission.emission(::CppTarget, ::typeof(cpp_header), spec::Union{KernelSpec,Plan}; kwargs...) = cpp_header(cpp_source(spec; kwargs...))

function _cpp_source_portable(ctx, p, input_types, name, ports = ())
    # These entry-point bindings are referenced while reconstructing inputs.
    # A user port called `inputs` must not shadow the record pointer.
    union!(ctx.taken, ("rk_inputs", "rk_outputs", "rk_pending", "rk_result_value", "rk_spans",
                       "rk_workspace", _cpp_abi_body_name(name), _cpp_array_entry_names(name)...))
    for (v, T) in _zip(p.have, input_types)
        refusal = _cpp_label_refusal(T)
        refusal === nothing || _cpp_error(ctx, "HAVE `", v.name, "`: ", refusal)
    end
    inputs = _cpp_abi_record(ctx, getproperty.(p.have, :name), input_types, "$(name)_inputs"; input = true)
    values = Dict{ValueId,Any}()
    names = String[]
    leaves = _CppGradientArgument[] # the record body's parameters
    for (v, T, (field, layout)) in _zip(p.have, input_types, inputs.fields)
        isconcretetype(T) || _cpp_error(ctx, "HAVE `", v.name, "` requires a concrete type")
        n = _cpp_name!(ctx, v.name)
        push!(names, n)
        expression = _cpp_abi_input!(ctx, leaves, layout, field, v.name, v.name)
        value = _cpp_abi_decode(ctx, T, _CppValue(expression, layout.T))
        _cpp_line!(ctx, "auto $n = $(value.code);")
        T <: Array && (ctx.ownership.views.origins[n] = _CppArrayOrigin(n, false))
        values[canon_id(p.graph, v.id)] = _CppValue(n, T, value.owned)
    end
    input_end = length(ctx.lines)
    outs = _cpp_plan_body!(ctx, p, values)
    any(_cpp_is_bottom, outs) && _cpp_error(ctx, "the C ABI output has no returning numerical type")
    # A categorical label or column crosses as its labels, also as an output.
    outs = Any[_cpp_unlabelled(out) for out in outs]
    outs = Any[out.T === _CppStepRange ? _cpp_abi_encode(ctx, out) : out for out in outs]
    legacy_output = length(outs) == 1 && (_cpp_abi_scalar(only(outs).T) ||
        (_stored_array(only(outs).T) && only(outs).T <: AbstractVector && _cpp_abi_scalar(eltype(only(outs).T))))
    wire_types = Any[_cpp_abi_wire_type(T) for T in input_types]
    labels = Symbol[v.name for (v, T) in _zip(p.have, input_types) if _cpp_label(T) || _cpp_label_column(T)]
    if all(_cpp_abi_legacy, wire_types) && legacy_output
        # Preserve the established scalar/vector ABI, using the same body.
        child = _cpp_subcontext(ctx)
        entry_inputs = [_CppEntryInput(v.name, n, T) for (v, n, T) in _zip(p.have, names, wire_types)]
        for input in entry_inputs
            cname, T = input.cname, input.T
            T <: Vector || continue
            _cpp_guard!(child, "$(cname)_size < 0 || ($(cname)_size != 0 && $(cname)_data == nullptr)", 1, "")
            _cpp_line!(child, "rk_cpp::view<$(_cpp_type(eltype(T)))> $cname{$(cname)_data, $(cname)_size};")
        end
        splice!(ctx.lines, 1:input_end, child.lines)
        return _cpp_portable_export(ctx, entry_inputs, only(outs), name, only(p.want).name, ports; labels)
    end
    isempty(ports) || length(outs) == 1 || _cpp_error(ctx, "a gradient entry needs one scalar WANT; ",
        "this cut has ", length(outs), " WANTs")
    # A unit range of integers crosses as the vector of its elements, as the
    # one-output ABI above publishes it.
    outs = Any[out.T <: AbstractUnitRange{<:Integer} ? _cpp_range_vector(ctx, out) : out for out in outs]
    outs = Any[_cpp_abi_encode(ctx, out) for out in outs]
    outputs = _cpp_abi_record(ctx, getproperty.(p.want, :name), [v.T for v in outs], "$(name)_outputs")
    have = Symbol[v.name for v in p.have]
    record = (inputs = inputs, outputs = outputs, have = have, want = Symbol[v.name for v in p.want])
    isempty(ports) && return CppEntry(Symbol(name), _cpp_aggregate_export(ctx, inputs, outputs, outs, name, leaves),
        _CppEntryInput[], :_, nothing, ("", "", ""), Pair{Symbol,String}[], record, labels)
    # The gradient entry takes the input record, as the primal does, and its
    # one scalar WANT as `T* value`.
    _cpp_gradient_nested_check(ctx)
    result_T = only(outs).T
    value = _cpp_name!(ctx, :result_data)
    derivatives, prototype, definition =
        _cpp_record_gradient_entry(ctx, name, inputs, outputs, have, leaves, ports, result_T, value)
    _cpp_enzyme_digamma!(ctx)
    source = _cpp_aggregate_export(ctx, inputs, outputs, outs, name, leaves; gradient = (prototype, definition))
    CppEntry(Symbol(name), source, _CppEntryInput[], only(p.want).name, result_T, (value, "", ""),
             derivatives, record, labels)
end

# The record entry's body, `static int rk_name_body(<leaves>, name_outputs*
# rk_outputs)`, takes each numerical leaf of the input record as a parameter
# of its own: a scalar, or an array's data pointer and extents. The public
# entry passes it the fields of the caller's record, and the gradient helper
# (`cpp_gradient.jl`) its own arguments, so the code static Enzyme
# differentiates builds no input record. A record would hold the active
# port's pointer beside the constant data's, and Enzyme can prove such a slot
# constant only for a small record whose every use it follows; past that it
# stops with a mixed-activity error, or with the error off adds derivatives
# into the constant data (snag `record-gradient-709eb418`).
_cpp_abi_body_name(name) = "rk_$(name)_body"

# The C++ value of the input record's field at `path` (its `layout`), read
# from the record body's parameters, which it adds to `leaves` in ABI order:
# `entry` is the field the public entry reads (`rk_inputs->path`), `helper`
# the body's parameter names. `port` is the HAVE port of a top-level field and
# `nothing` inside one; `label` names the parameters.
function _cpp_abi_input!(ctx, leaves, layout, path, label, port)
    T = layout.T
    if _cpp_abi_nested(layout)
        # A dynamically sized tree of descriptors is one constant input to
        # ordinary reverse. Its numerical leaves stay borrowed; only the
        # internal array of handles is reconstructed in this call's storage.
        h = _cpp_name!(ctx, Symbol(label, :_record))
        push!(leaves, _CppGradientArgument(port, label, T, layout.cname, ["&rk_inputs->$path"], [h]))
        return _cpp_abi_read!(ctx, layout, "(*$h)")
    elseif _cpp_abi_scalar(T)
        h = _cpp_name!(ctx, Symbol(label, :_value))
        push!(leaves, _CppGradientArgument(port, label, T, nothing, ["rk_inputs->$path"], [h]))
        return h
    elseif T <: AbstractArray
        matrix = T <: Matrix
        fields = matrix ? ["data", "rows", "cols"] : ["data", "length"]
        h = [_cpp_name!(ctx, Symbol(label, :_, f)) for f in fields]
        push!(leaves, _CppGradientArgument(port, label, T, nothing, ["rk_inputs->$path.$f" for f in fields], h))
        data, dims = h[1], h[2:end]
        negative = join(("$d < 0" for d in dims), " || ")
        matrix && (negative *= " || ($(dims[1]) != 0 && $(dims[2]) > INT64_MAX / $(dims[1]))")
        _cpp_guard!(ctx, negative, 1, "")
        n = join(dims, " * ")
        _cpp_guard!(ctx, "static_cast<uint64_t>($n) > SIZE_MAX / sizeof($(_cpp_type(eltype(T)))) || (($n) != 0 && $data == nullptr)", 1, "")
        kind = matrix ? "matrix_view" : "view"
        return "rk_cpp::$kind<$(_cpp_type(eltype(T)))>{$data, " * join(dims, ", ") * "}"
    end
    "std::make_tuple(" * join((_cpp_abi_input!(ctx, leaves, f, "$path.$n", Symbol(label, :_, chopprefix(n, "rk_")), nothing)
                               for (n, f) in layout.fields), ", ") * ")"
end

# Reconstruct recursive input descriptors without specializing on an extent.
# Arrays contain read-only handles at every inner level. Their descriptors
# live for the whole call, and numerical storage remains the caller's.
function _cpp_abi_read!(ctx, layout, source)
    T = layout.T
    _cpp_abi_scalar(T) && return source
    if !_cpp_abi_span(layout)
        return "std::make_tuple(" * join((_cpp_abi_read!(ctx, f, "$source.$n")
            for (n, f) in layout.fields), ", ") * ")"
    end
    dims = T <: Matrix ? ["$source.rows", "$source.cols"] : ["$source.length"]
    invalid = join(("$d < 0" for d in dims), " || ")
    T <: Matrix && (invalid *= " || ($(dims[1]) != 0 && $(dims[2]) > INT64_MAX / $(dims[1]))")
    _cpp_guard!(ctx, invalid, 1, "")
    count = "(" * join(dims, " * ") * ")"
    _cpp_guard!(ctx, "static_cast<uint64_t>($count) > SIZE_MAX / sizeof(*$source.data) || ($count != 0 && $source.data == nullptr)", 1, "")
    if T === String
        # A null pointer is valid for an empty label. Keep it out of the
        # pointer/count constructor, which expects a valid range.
        return "($count == 0 ? std::string_view{} : std::string_view(reinterpret_cast<const char*>($source.data), static_cast<size_t>($count)))"
    end
    kind = T <: Matrix ? "matrix_view" : "view"
    element = _cpp_portable_type(eltype(T), false)
    data = "$source.data"
    if _cpp_abi_nested(layout)
        handles, i = _cpp_name!(ctx, :input_handles), _cpp_name!(ctx, :input_index)
        _cpp_line!(ctx, "auto $handles = rk_cpp::filled<$element>($count, $element{});")
        _cpp_line!(ctx, "for (int64_t $i = 0; $i < $count && !rk_context.error; ++$i) {")
        value = _cpp_abi_read!(ctx, last(only(layout.fields)), "$source.data[$i]")
        _cpp_line!(ctx, "  $handles.data[$i] = $value;")
        _cpp_line!(ctx, "}")
        data = "$handles.data"
    end
    "rk_cpp::$kind<$element>{$data, " * join(dims, ", ") * "}"
end

# The record body's parameters, `const T* data` and `int64_t` extents for an
# array and a scalar by value, and the arguments a caller passes them by: `at`
# maps each leaf to its C expressions.
_cpp_abi_body_params(leaves) = reduce(vcat, (a.pointer !== nothing ? ["const $(a.pointer)* $(only(a.helper))"] :
    _cpp_abi_scalar(a.T) ? ["$(_cpp_type(a.T)) $(only(a.helper))"] :
    ["const $(_cpp_type(eltype(a.T)))* $(a.helper[1])"; "int64_t " .* a.helper[2:end]] for a in leaves); init = String[])
_cpp_abi_body_arguments(at, leaves) = reduce(vcat, (at(a) for a in leaves); init = String[])

function _cpp_abi_leaves!(leaves, layout, destination, source)
    if _cpp_abi_scalar(layout.T) || layout.T <: AbstractArray
        push!(leaves, (layout, destination, source))
    else
        for (i, (n, field)) in enumerate(layout.fields)
            _cpp_abi_leaves!(leaves, field, "$destination.$n", "std::get<$(i-1)>($source)")
        end
    end
end

# The output record is restrict-qualified. Check every reachable input array,
# including descriptor storage, before entering the body that writes it.
function _cpp_abi_overlap_helpers(layout)
    _cpp_abi_scalar(layout.T) && return ""
    lines = String[]
    for (_, child) in layout.fields
        push!(lines, _cpp_abi_overlap_helpers(child))
    end
    name = "rk_abi_overlap_" * layout.cname
    push!(lines, "template<class R> bool $name(const R* output, const $(layout.cname)& input) {")
    if _cpp_abi_span(layout)
        dims = layout.T <: Matrix ? ["input.rows", "input.cols"] : ["input.length"]
        push!(lines, "  if (rk_cpp::abi_input_overlap(output, input.data, " * join(dims, ", ") * ")) return true;")
        if _cpp_abi_nested(layout)
            valid = join(("$d >= 0" for d in dims), " && ")
            layout.T <: Matrix && (valid *= " && (input.rows == 0 || input.cols <= INT64_MAX / input.rows)")
            n = "(" * join(dims, " * ") * ")"
            child = last(only(layout.fields))
            push!(lines, "  if ($valid && input.data != nullptr && static_cast<uint64_t>($n) <= SIZE_MAX / sizeof(*input.data))",
                "    for (int64_t i = 0; i < $n; ++i) if (rk_abi_overlap_$(child.cname)(output, input.data[i])) return true;")
        end
    else
        for (field, child) in layout.fields
            _cpp_abi_scalar(child.T) && continue
            push!(lines, "  if (rk_abi_overlap_$(child.cname)(output, input.$field)) return true;")
        end
    end
    push!(lines, "  return false;", "}")
    join(lines, "\n") * "\n"
end

# Output ranges must not conflict with each other or the output record itself.
# Integer range comparisons avoid pointer arithmetic outside caller objects.
# `abi_stage` readies an array result for publication and answers where its
# elements are read from. An owned handle (`array`, `matrix`) is this call's
# own storage, which no caller buffer can overlap, so it is published from
# where it is. A borrowed handle (`view`, `matrix_view`: `const T*` data) reads
# caller memory: an input buffer, or bound data. It is copied before any
# output is written only when an output buffer overlaps it, so a caller may
# reuse its input buffers for outputs (an input that overlaps the output
# record itself is refused before the body runs). Otherwise it is published
# straight from the memory it reads: no write touches that memory first. A
# borrowed result of the destination's element type that starts at its own
# destination already is its contents (the caller passed an input's buffer
# for the output that returns that input), and no other output buffer
# overlaps it, so it is neither copied nor written. The exception runtime's
# record entry publishes vectors of its own only (`_cpp_record_export`), so it
# has no such stage.
_cpp_abi_runtime(portable) = raw"""
#ifndef REACTIVEKERNELS_CPP_ABI_RUNTIME_HPP
#define REACTIVEKERNELS_CPP_ABI_RUNTIME_HPP
namespace rk_cpp {
struct abi_span { uintptr_t start; size_t bytes; };
inline bool abi_span_valid(abi_span a) { return a.bytes <= UINTPTR_MAX - a.start; }
inline bool abi_overlap(abi_span a, abi_span b) {
  return a.bytes && b.bytes && a.start < b.start + b.bytes && b.start < a.start + a.bytes;
}
""" * (portable ? raw"""
template<class E> struct abi_staged { const E* data; bool in_place; };
template<class A, class D> auto abi_stage(context& ctx, const A& a, const D* destination,
                                          const abi_span* spans, size_t n_spans) {
  using E = typename std::remove_const<typename std::remove_pointer<decltype(a.data)>::type>::type;
  if constexpr (std::is_const<typename std::remove_pointer<decltype(a.data)>::type>::value) {
    if (std::is_same<E, D>::value && static_cast<const void*>(a.data) == static_cast<const void*>(destination))
      return abi_staged<E>{a.data, true};
    const abi_span read{reinterpret_cast<uintptr_t>(a.data), static_cast<size_t>(length(ctx, a)) * sizeof(E)};
    for (size_t i = 0; i < n_spans; ++i)
      if (abi_overlap(read, spans[i])) return abi_staged<E>{copy(ctx, a).data, false};
  }
  return abi_staged<E>{a.data, false};
}
""" : "") * raw"""
// Whether an input array of `rows * cols` elements at `data` overlaps the
// output record. Invalid extents answer false: the body refuses them before
// it writes anything.
template<class R, class T> bool abi_input_overlap(const R* record, const T* data, int64_t rows, int64_t cols = 1) {
  if (rows < 0 || cols < 0 || (rows != 0 && cols > INT64_MAX / rows)) return false;
  const uint64_t n = static_cast<uint64_t>(rows) * static_cast<uint64_t>(cols);
  if (n > SIZE_MAX / sizeof(T)) return false;
  const abi_span input{reinterpret_cast<uintptr_t>(data), static_cast<size_t>(n) * sizeof(T)};
  return abi_span_valid(input) && abi_overlap({reinterpret_cast<uintptr_t>(record), sizeof(R)}, input);
}
}
#endif
"""

_cpp_abi_pack_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_ABI_PACK_HPP
#define REACTIVEKERNELS_CPP_ABI_PACK_HPP
namespace rk_cpp {
// A cursor per packed field, never per row. Only a source threatened by
// another write needs a snapshot. Allocate the row index lazily as well.
enum class abi_pass { measure, stage, publish };
template<class T> struct abi_cursor {
  int64_t offset = 0, index = 0, rows = 0;
  const T** snapshots = nullptr;
  void rewind() { offset = index = 0; }
  T* slice(context& ctx, abi_pass pass, T* data, int64_t n) {
    if (pass == abi_pass::measure) {
      offset = checked_size_add(ctx, offset, n);
      ++rows;
      return nullptr;
    }
    T* start = n ? data + offset : nullptr;
    offset += n;
    return start;
  }
  template<class A> void transfer(context& ctx, abi_pass pass, const A& a, T* dest,
                                  const abi_span* spans, size_t count) {
    if (pass == abi_pass::measure) return;
    const int64_t row = index++;
    if (!dest || dest == a.data) return;
    if (pass == abi_pass::stage) {
      const auto staged = abi_stage(ctx, a, dest, spans, count);
      if (!ctx.error && staged.data != a.data) {
        if (!snapshots) snapshots = filled<const T*>(ctx, rows, nullptr).data;
        if (!ctx.error) snapshots[row] = staged.data;
      }
    } else {
      const T* src = snapshots && snapshots[row] ? snapshots[row] : a.data;
      for (int64_t i = 0; i < length(ctx, a); ++i) dest[i] = src[i];
    }
  }
};
}
#endif
"""

# Emit one traversal of the element type. Only the publication pass can
# dereference a destination. Internal descriptor arrays are always call-owned
# (including reconstructed inputs), so only numerical leaves need staging.
function _cpp_abi_walk!(lines, node, source, dest, cursors, indent)
    if _cpp_abi_scalar(node.T)
        push!(lines, indent * "if (publish) $dest = $source;")
    elseif node.T <: AbstractArray
        cursor, pool = popfirst!(cursors)
        data, n = "$(cursor)_data", "$(cursor)_n"
        push!(lines, indent * "const int64_t $n = rk_cpp::length(rk_context, $source);",
            indent * "auto* $data = $cursor.slice(rk_context, pass, $pool.data, $n);",
            indent * "if (publish) {", indent * "  $dest.data = $data;")
        if node.T <: Matrix
            push!(lines, indent * "  $dest.rows = $source.rows;", indent * "  $dest.cols = $source.cols;")
        else
            push!(lines, indent * "  $dest.length = $n;")
        end
        push!(lines, indent * "}")
        if _cpp_abi_nested(node)
            _cpp_abi_walk_elements!(lines, node, source, data, n, cursors, indent)
        else
            push!(lines, indent * "$cursor.transfer(rk_context, pass, $source, $data, spans, count);")
        end
    elseif isempty(node.fields)
        push!(lines, indent * "if (publish) $dest.reserved = 0;")
    else
        for (i, (name, child)) in enumerate(node.fields)
            _cpp_abi_walk!(lines, child, "std::get<$(i-1)>($source)", "$dest.$name", cursors, indent)
        end
    end
end
function _cpp_abi_walk_elements!(lines, layout, source, data, n, cursors, indent)
    i = "index_$(length(indent))"
    push!(lines, indent * "for (int64_t $i = 0; $i < $n && !rk_context.error; ++$i) {")
    _cpp_abi_walk!(lines, last(only(layout.fields)), "$source.data[$i]", "$data[$i]", cursors, indent * "  ")
    push!(lines, indent * "}")
end

function _cpp_abi_walk_definition!(lines, layout, dest, source, n, id, pools)
    walk = "rk_walk_$id"
    cursors = [("rk_cursor_$(id)_$j", "$dest.$field") for (j, (field, _)) in enumerate(pools)]
    for ((cursor, _), (_, child)) in _zip(cursors, pools)
        push!(lines, "rk_cpp::abi_cursor<$(_cpp_abi_element(child))> $cursor;")
    end
    push!(lines, "auto $walk = [&](rk_cpp::abi_pass pass, const rk_cpp::abi_span* spans, size_t count) {",
        "  const bool publish = pass == rk_cpp::abi_pass::publish;", "  (void)spans; (void)count;")
    for (cursor, _) in cursors
        push!(lines, "  $cursor.rewind();")
    end
    _cpp_abi_walk_elements!(lines, layout, source, "$dest.data", n, copy(cursors), "  ")
    push!(lines, "};", "$walk(rk_cpp::abi_pass::measure, nullptr, 0);")
    for (cursor, pool) in cursors
        push!(lines, "$pool.length = $cursor.offset;")
    end
    walk
end

function _cpp_abi_destination!(lines, spans, dest, n, query)
    push!(lines, "if (RK_CPP_UNLIKELY(!rk_context.error && !$query && ($dest.capacity < $n || ($n != 0 && $dest.data == nullptr)))) rk_context.error = 6;")
    push!(lines, "if (RK_CPP_UNLIKELY(!rk_context.error && static_cast<uint64_t>($n) > SIZE_MAX / sizeof(*$dest.data))) rk_context.error = 8;")
    push!(spans, "{reinterpret_cast<uintptr_t>($dest.data), $query ? 0 : static_cast<size_t>($n) * sizeof(*$dest.data)}")
end

# `input_leaves`: the record body's parameters (`_cpp_abi_input!`).
# `gradient`: the prototype and definitions of the gradient entry, if any,
# which the header declares and the source defines after the primal.
function _cpp_aggregate_export(ctx, inputs, outputs, outs, name, input_leaves; gradient = nothing)
    declarations = String[]
    _cpp_abi_declarations!(declarations, inputs, false)
    _cpp_abi_declarations!(declarations, outputs, true)
    # The entry is `name_ws`, which takes the caller's workspace, and `name`
    # passes it none (`cpp_entry.jl`).
    params = ["const $(inputs.cname)* rk_inputs", "$(outputs.cname)* rk_outputs"]
    prototype = _cpp_ws_prototype(name, params)
    result = _cpp_tuple(outs)
    _cpp_line!(ctx, "return $(result.code);")
    value = _cpp_portable_body(_cpp_finished(ctx, _cpp_wrap(ctx, ctx.lines, result.T; owned = result.owned)))
    leaves = Any[]
    _cpp_abi_leaves!(leaves, outputs, "rk_pending", "rk_result_value")
    # What writes the result: its callers pass a non-null output record.
    lines = ["$(outputs.cname) rk_pending{};"]
    # First preflight every destination. No public field changes on any error.
    spans = String["{reinterpret_cast<uintptr_t>(rk_outputs), sizeof(*rk_outputs)}"]
    arrays = Any[]
    walks = Pair{String,String}[]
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
        pools = _cpp_abi_pools(layout)
        buffers = [dest]
        for (field, _) in pools
            push!(lines, "$dest.$field.data = $public.$field.data;", "$dest.$field.capacity = $public.$field.capacity;")
            push!(buffers, "$dest.$field")
        end
        empty_buffers = join(("$b.data == nullptr && $b.capacity == 0" for b in buffers), " && ")
        push!(lines, "const bool $query = $empty_buffers;")
        _cpp_abi_destination!(lines, spans, dest, n, query)
        if _cpp_abi_nested(layout)
            walk = _cpp_abi_walk_definition!(lines, layout, dest, source, n, i, pools)
            push!(walks, walk => query)
            for (field, _) in pools
                _cpp_abi_destination!(lines, spans, "$dest.$field", "$dest.$field.length", query)
            end
        else
            push!(arrays, (dest, source, n, query, stage))
        end
        if T <: Matrix
            push!(lines, "$dest.rows = $source.rows;", "$dest.cols = $source.cols;")
        else
            push!(lines, "$dest.length = $n;")
        end
    end
    push!(lines, "const rk_cpp::abi_span rk_spans[] = {" * join(spans, ", ") * "};")
    push!(lines, "if (!rk_context.error) for (size_t i = 0; i < sizeof(rk_spans) / sizeof(*rk_spans); ++i) {")
    push!(lines, "  if (RK_CPP_UNLIKELY(!rk_cpp::abi_span_valid(rk_spans[i]))) rk_context.error = 1;")
    push!(lines, "  for (size_t j = 0; j < i; ++j) if (RK_CPP_UNLIKELY(rk_cpp::abi_overlap(rk_spans[i], rk_spans[j]))) rk_context.error = 1;", "}")
    # Snapshot each borrowed array result an output buffer overlaps before
    # publication, so a caller may reuse its input buffers for the next
    # checkpoint; every other result is published from the memory it reads
    # (`rk_cpp::abi_stage`), and one already at its destination is not written.
    for (dest, source, n, query, stage) in arrays
        staged = "rk_cpp::abi_stage(rk_context, $source, $dest.data, rk_spans, sizeof(rk_spans) / sizeof(*rk_spans))"
        push!(lines, "auto $stage = (!$query && !rk_context.error) ? $staged : decltype($staged){};")
    end
    for (walk, query) in walks
        push!(lines, "if (!$query && !rk_context.error) $walk(rk_cpp::abi_pass::stage, rk_spans, sizeof(rk_spans) / sizeof(*rk_spans));")
    end
    push!(lines, "if (!rk_context.error) {")
    for (walk, query) in walks
        push!(lines, "  if (!$query) $walk(rk_cpp::abi_pass::publish, nullptr, 0);")
    end
    for (dest, source, n, query, stage) in arrays
        push!(lines, "  if (!$query && !$stage.in_place) for (int64_t i = 0; i < $n; ++i) $dest.data[i] = $stage.data[i];")
    end
    push!(lines, "  *rk_outputs = rk_pending;", "}")
    # The body's output record is `__restrict`: during the body nothing else
    # reaches it. The gradient helper passes a local of its own. The public
    # entry passes the caller's record, so it refuses an input array that
    # overlaps it (status 1); the body refuses an output buffer that does.
    # Enzyme cannot tell from the code that the store of the result misses a
    # constant input, so without the qualifier it keeps a copy of a constant
    # matrix the body read before (EpiNow2's GP basis; todo `0hj4rgk`).
    body = _cpp_abi_body_name(name)
    body_params = [_CPP_WORKSPACE; _cpp_abi_body_params(input_leaves); "$(outputs.cname)* __restrict rk_outputs"]
    checks = ["if (rk_inputs == nullptr || rk_outputs == nullptr) return 1;",
              "if (rk_abi_overlap_$(inputs.cname)(rk_outputs, *rk_inputs)) return 1;"]
    if any(leaf -> !_cpp_abi_scalar(first(leaf).T), leaves)
        (; functions, call, hold_prototypes, hold_definitions) = _cpp_array_entry(name,
            _cpp_portable_body(_cpp_result_type(ctx, result.T, result.owned)), value, lines;
            inputs = _cpp_abi_body_params(input_leaves), arguments = _cpp_abi_body_arguments(a -> a.entry, input_leaves),
            body_arguments = _cpp_abi_body_arguments(a -> a.helper, input_leaves), outs = [last(params)],
            hold_inputs = [first(params)], hold_outs = [last(params)], hold_published = ["rk_outputs"],
            checks, take_checks = ["if (rk_outputs == nullptr) return 1;"])
        lines = call
        runtime = _cpp_hold_runtime()
    else
        # Only a number or numbers: the code Enzyme differentiates.
        lines = ["rk_cpp::context rk_context{0, nullptr, rk_workspace};"; "auto rk_result_value = $value;"; lines;
                 "rk_cpp::release(rk_context);"; "return rk_context.error;"]
        functions, hold_prototypes, hold_definitions, runtime = "", String[], "", ""
    end
    prototypes = join(["int $name(" * join(params, ", ") * ")"; prototype; _cpp_workspace_prototypes(name); hold_prototypes;
                       gradient === nothing ? String[] : [first(gradient)]], ";\n")
    header = _cpp_c_header(join(declarations, "\n"), prototypes, name)
    call = "return $body(" * join(["rk_workspace"; _cpp_abi_body_arguments(a -> a.entry, input_leaves); "rk_outputs"], ", ") * ");"
    "// Generated by ReactiveKernels.cpp_source(runtime=:portable).\n" * _cpp_header_source(header) * _cpp_separately_rounded(
        _cpp_portable_runtime() * _cpp_feature_runtime(ctx) * _cpp_abi_runtime(true) *
        (isempty(walks) ? "" : _cpp_abi_pack_runtime()) * runtime * _cpp_abi_overlap_helpers(inputs) *
        _cpp_portable_body(_cpp_helper_text(ctx, functions, lines..., (gradient === nothing ? () : (last(gradient),))...)) *
        "\n" * functions * "static int $body(" * join(body_params, ", ") * ") {\n" *
        join("  " .* _cpp_with_rule_slots(lines), "\n") * "\n}\n" * "extern \"C\" $prototype {\n" *
        join("  " .* checks .* "\n") * "  $call\n}\n" *
        _cpp_forward_definition(name, params) * _cpp_workspace_definitions(name) * hold_definitions *
        (gradient === nothing ? "" : last(gradient)))
end

# The exception runtime's entry for one tuple of numbers and arrays:
# `void name(const name_inputs* inputs, name_outputs* outputs)`, with the record
# layouts of the portable entry. The first `input_end` lines, which declare the
# inputs `names` from plain arguments, make way for those that read the record.
# As there, a null `data` with a `capacity` of 0 asks for a length, and every
# buffer is checked before anything is written. It throws where the portable
# entry returns a status. The tuple holds its arrays as vectors of its own
# (`_cpp_held_tuple!`), which no caller buffer overlaps.
function _cpp_record_export(ctx, plan, input_types, names, input_end, result, name)
    inputs = _cpp_abi_record(ctx, getproperty.(plan.have, :name), input_types, "$(name)_inputs"; input = true)
    want = only(plan.want).name
    result = _cpp_abi_encode(ctx, result)
    outputs = _cpp_abi_record(ctx, [want], [result.T], "$(name)_outputs")
    source, target, pending, value, spans = (_cpp_name!(ctx, n) for n in (:inputs, :outputs, :pending, :result_value, :spans))
    child = _cpp_subcontext(ctx)
    _cpp_guard!(child, "$source == nullptr || $target == nullptr", 1, "std::invalid_argument(\"RK record pointer\")")
    _cpp_guard!(child, "rk_abi_overlap_$(inputs.cname)($target, *$source)", 1,
                "std::invalid_argument(\"RK input overlaps the output record\")")
    for (n, (field, layout)) in _zip(names, inputs.fields)
        T = layout.T
        if _cpp_abi_scalar(T)
            _cpp_line!(child, "[[maybe_unused]] const $(layout.cname) $n = $source->$field;")
        else
            _cpp_vector_input!(child, n, eltype(T), "$source->$field.data", "$source->$field.length", "[[maybe_unused]] ")
        end
    end
    splice!(ctx.lines, 1:input_end, child.lines)
    line!(s) = _cpp_line!(ctx, s)
    line!("const auto& $value = $(result.code);")
    line!("$(outputs.cname) $pending{};")
    leaves, arrays = Any[], Any[]
    (field, layout) = only(outputs.fields)
    _cpp_abi_leaves!(leaves, layout, ".$field", value)
    ranges = ["{reinterpret_cast<uintptr_t>($target), sizeof(*$target)}"]
    for (layout, path, code) in leaves
        T = layout.T
        if _cpp_abi_scalar(T)
            line!("$pending$path = $code;")
            continue
        end
        _cpp_abi_nested(layout) && _cpp_error(ctx, "the tuple `", want, "` holds a ", T,
            ", which the exception runtime does not return; `runtime = :portable` does")
        dest, n, query = "$pending$path", _cpp_name!(ctx, :count), _cpp_name!(ctx, :query)
        public = "$target->$(chopprefix(path, "."))"
        line!("$dest.data = $public.data;")
        line!("$dest.capacity = $public.capacity;")
        line!("const int64_t $n = rk_cpp::length($code);")
        line!("const bool $query = $dest.data == nullptr && $dest.capacity == 0;")
        _cpp_guard!(ctx, "!$query && ($dest.capacity < $n || ($n != 0 && $dest.data == nullptr))", 6,
                    "std::length_error(\"RK result capacity\")")
        push!(ranges, "{reinterpret_cast<uintptr_t>($dest.data), $query ? 0 : static_cast<size_t>($n) * sizeof(*$dest.data)}")
        if T <: Matrix
            line!("$dest.rows = $code.rows;")
            line!("$dest.cols = $code.cols;")
        else
            line!("$dest.length = $n;")
        end
        push!(arrays, (dest, T <: Matrix ? "$code.data" : code, n, query))
    end
    line!("const rk_cpp::abi_span $spans[] = {" * join(ranges, ", ") * "};")
    line!("for (size_t i = 0; i < sizeof($spans) / sizeof(*$spans); ++i) {")
    _cpp_guard!(ctx, "!rk_cpp::abi_span_valid($spans[i])", 1, "std::invalid_argument(\"RK result buffer\")")
    line!("for (size_t j = 0; j < i; ++j) {")
    _cpp_guard!(ctx, "rk_cpp::abi_overlap($spans[i], $spans[j])", 1, "std::invalid_argument(\"RK result buffers overlap\")")
    line!("}")
    line!("}")
    for (dest, code, n, query) in arrays
        line!("if (!$query) for (int64_t i = 0; i < $n; ++i) $dest.data[i] = $code[static_cast<size_t>(i)];")
    end
    line!("*$target = $pending;")
    declarations = String[]
    _cpp_abi_declarations!(declarations, inputs, false)
    _cpp_abi_declarations!(declarations, outputs, true)
    (declarations = join(declarations, "\n"), args = ["const $(inputs.cname)* $source", "$(outputs.cname)* $target"],
     runtime = _cpp_abi_runtime(false) * _cpp_abi_overlap_helpers(inputs))
end
# An input vector of the exception runtime, borrowed as the view `name`.
function _cpp_vector_input!(ctx, name, E, data, size, attribute = "")
    _cpp_guard!(ctx, "$size < 0 || ($size != 0 && $data == nullptr)", 1, "std::invalid_argument(\"RK input vector\")")
    _cpp_line!(ctx, attribute * "rk_cpp::view<$(_cpp_type(E))> $name{$data, $size};")
end
