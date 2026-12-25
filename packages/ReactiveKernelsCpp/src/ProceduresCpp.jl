"""
    ReactiveKernelsCpp.ProceduresCpp

A [`Procedure`](@ref ReactiveKernels.Procedures.Procedure) as one C++17
function: [`cpp_function`](@ref). The walk over the steps is the shared one of
the targets that run one statement after another; this file is syntax.

The function works on the types and in the storage of ReactiveKernels'
portable C++ runtime (`cpp_source(…; runtime = :portable)`), so a kernel
emitted there and a procedure printed here read each other's values as they
are. This module names those C++ types and nothing else of ReactiveKernels.

- **Values.** `Bool`, `Int`, `Float64` and their 32-bit and unsigned kin are
  C++'s own numbers. A `Vector` is an `rk_cpp::view` and a `Matrix` an
  `rk_cpp::matrix_view`: a handle to storage, so an assignment shares the
  array, as in Julia. A tuple or named tuple is a `std::tuple` of its fields.
- **Storage.** New arrays belong to the caller's `rk_cpp::context`. Each pass
  of a loop ends by freeing what it made and no name holds any more, so the
  storage in use does not grow with the number of passes.
- **Failures.** A failure sets `rk_context.error` to its status and returns at
  once: 1 for `ArgumentError` and `DimensionMismatch`, 10 for
  `ErrorException`. Nothing is thrown. The result is then to be ignored.
- **Open calls.** Each callee is one function parameter, in the order of
  `callees(procedure)`. It takes the context and the arguments, returns its
  result (several as a `std::tuple`), and fails by setting the context's error,
  which the printed function passes on.
"""
module ProceduresCpp

using ReactiveKernels.Procedures
import ..ReactiveKernels: _each, _zip
import ReactiveKernels.Procedures: spelling, reserved_names, variable, temporary, literal, shifted, extent, within,
    at_least, more_than, at_most, negated, successor, fits, call_of, slice_of, copied, placeholder,
    block, assign!, assign_all!, check!, store!, branch!, counted!, forever!, leave_unless!, choose!

export CppTarget, cpp_function, cpp_prelude

# --- types --------------------------------------------------------------------------

# The numbers the portable runtime represents.
const NUMBERS = Dict{Type,String}(Float64 => "double", Float32 => "float", Int64 => "int64_t",
    Int32 => "int32_t", UInt64 => "uint64_t", UInt32 => "uint32_t", Bool => "bool")

function cpp_type(@nospecialize(T))
    haskey(NUMBERS, T) && return NUMBERS[T]
    if T <: Union{Vector,Matrix,Array{<:Any,3}} && haskey(NUMBERS, eltype(T))
        return string("rk_cpp::", ("view", "matrix_view", "cube_view")[ndims(T)], "<", NUMBERS[eltype(T)], ">")
    end
    T <: Union{Tuple,NamedTuple} && return string("std::tuple<", join(map(cpp_type, fieldtypes(T)), ", "), ">")
    throw(ProcedureError("no C++ type for ", T, ": there are ", join(sort!(string.(keys(NUMBERS))), ", "),
        ", arrays of these with up to three axes, and tuples of all of them"))
end

holds_array(@nospecialize(T)) = T <: AbstractArray || (T <: Union{Tuple,NamedTuple} && any(holds_array, fieldtypes(T)))

# --- fragments ----------------------------------------------------------------------

# An expression is a string, or one of these two.

# A condition, and its opposite spelled out for the statements that leave.
struct Condition
    holds::String
    fails::String
end
# An expression that may allocate in the context or set its error.
struct Fallible
    code::String
end
code(x::String) = x
code(x::Condition) = x.holds
code(x::Fallible) = x.code
fails(x::Condition) = x.fails
fails(x::String) = "!" * x

# Statements, the names of the procedure they assign that hold arrays, and
# whether they may leave storage in the context. Both include nested blocks.
mutable struct CppBlock
    const lines::Vector{String}
    const arrays::Vector{String}
    allocates::Bool
end

"""
    CppTarget(procedure)

The C++ target of the shared walk over statements, for one procedure:
the parameter name of each callee, the temporaries that have no declaration
yet, and the number of loops that free their storage.
"""
mutable struct CppTarget <: StatementTarget
    const functions::Vector{Symbol}
    const undeclared::Set{String}
    marks::Int
end
function CppTarget(p::Procedure)
    _each(callees(p)) do c
        c isa External || throw(ProcedureError("the callee `", callee_name(c), "` of `", p.name, "` is a ",
            nameof(typeof(c)), "; C++ is printed for open calls (`External`)"))
    end
    CppTarget(distinct(map(c -> cpp_spelling(callee_name(c)), callees(p))), Set{String}(), 0)
end

# --- names --------------------------------------------------------------------------

const KEYWORDS = Set{String}(split("""
    alignas alignof and and_eq asm auto bitand bitor bool break case catch char char8_t char16_t char32_t class
    compl concept const consteval constexpr constinit const_cast continue co_await co_return co_yield decltype
    default delete do double dynamic_cast else enum explicit export extern false float for friend goto if inline
    int long mutable namespace new noexcept not not_eq nullptr operator or or_eq private protected public register
    reinterpret_cast requires return short signed sizeof static static_assert static_cast struct switch template
    this thread_local throw true try typedef typeid typename typeof union unsigned using virtual void volatile wchar_t
    while xor xor_eq
    std int64_t int32_t uint64_t uint32_t
    NULL NAN INFINITY HUGE_VAL EOF errno assert INT64_MIN INT64_MAX SIZE_MAX linux unix"""))
# What the printed function itself names: temporaries, marks, the types of
# the callees, and everything of the runtime.
const OWN_NAMES = r"^(t[0-9]+|mark[0-9]+|F[0-9]+|rk_.*|RK_.*)$"

# A name's own spelling where that is a free C++ identifier. Other characters
# become their code points, and what is taken gets a prefix.
function cpp_spelling(name::Symbol)
    text = replace(String(name), r"[^A-Za-z0-9_]" => c -> string("u", string(codepoint(only(c)); base = 16)))
    text = replace(text, r"__+" => "_")
    free = occursin(r"^[A-Za-z]", text) && !(text in KEYWORDS) && !occursin(OWN_NAMES, text)
    Symbol(free ? text : "v_" * lstrip(text, '_'))
end
spelling(::CppTarget, name::Symbol) = cpp_spelling(name)
reserved_names(t::CppTarget) = t.functions

# The names, numbered where one repeats.
function distinct(names)
    found = Symbol[]
    for name in names
        candidate, k = name, 1
        while candidate in found
            k += 1
            candidate = Symbol(name, "_", k)
        end
        push!(found, candidate)
    end
    found
end

# --- operands -----------------------------------------------------------------------

variable(::CppTarget, identifier::Symbol, @nospecialize(T)) = String(identifier)
function temporary(t::CppTarget, k::Int, @nospecialize(T))
    name = "t$k"
    push!(t.undeclared, name)
    name
end

literal(::CppTarget, value::Bool) = string(value)
literal(::CppTarget, value::Integer) = value == typemin(Int64) ? "INT64_MIN" : string(value)
literal(::CppTarget, value::Unsigned) = string(value, "u")
function literal(::CppTarget, value::AbstractFloat)
    type = cpp_type(typeof(value))
    isnan(value) && return "std::numeric_limits<$type>::quiet_NaN()"
    isinf(value) && return (value < 0 ? "-" : "") * "std::numeric_limits<$type>::infinity()"
    string(Float64(value), value isa Float32 ? "f" : "")
end

# The runtime's integer sum wraps, as Julia's does: an index of `typemax(Int)`
# must fail its range check, not overflow before it.
shifted(::CppTarget, x, offset::Int) = "rk_cpp::add<int64_t>($x, $offset)"
successor(::CppTarget, x, @nospecialize(T)) = "rk_cpp::add<$(cpp_type(T))>($x, 1)"
extent(::CppTarget, array, @nospecialize(T), dimension::Int) =
    string(array, ".", ndims(T) == 1 ? "n" : ("rows", "cols", "slices")[dimension])
within(::CppTarget, x, extent) = Condition("1 <= $x && $x <= $extent", "$x < 1 || $x > $extent")
at_least(::CppTarget, x, bound) = Condition("$x >= $bound", "$x < $bound")
more_than(::CppTarget, x, bound) = Condition("$x > $bound", "$x <= $bound")
at_most(::CppTarget, x, y) = Condition("$x <= $y", "$x > $y")
negated(::CppTarget, x) = Condition(fails(x), code(x))
function fits(t::CppTarget, array, @nospecialize(T), value, dimension::Int)
    others = [extent(t, array, T, d) for d in 1:ndims(T) if d != dimension]
    own = ndims(T) == 2 ? ["$value.n"] : ["$value.rows", "$value.cols"]
    Condition(join(own .* " == " .* others, " && "), join(own .* " != " .* others, " || "))
end
call_of(t::CppTarget, position::Int, ::Callee, arguments, number) =
    Fallible(string(t.functions[position], "(", join(["rk_context"; arguments], ", "), ")"))
slice_of(::CppTarget, array, @nospecialize(T), dimension::Int, position) = ndims(T) == 1 ?
    "$array.data[$position - 1]" :
    Fallible("rk_procedure::$(slice_name(T, dimension))(rk_context, $array, $position)")
slice_name(@nospecialize(T), dimension::Int) = ndims(T) == 3 ? "plane<$dimension>" : dimension == 1 ? "row" : "column"

copied(::CppTarget, x, @nospecialize(T)) = holds_array(T) ? Fallible(copy_code(x, T)) : x
copy_code(x, @nospecialize(T)) = !holds_array(T) ? x :
    T <: AbstractArray ? "rk_cpp::copy(rk_context, $x)" :
    "std::make_tuple(" * join((copy_code("std::get<$(i - 1)>($x)", F) for (i, F) in enumerate(fieldtypes(T))), ", ") * ")"
placeholder(::CppTarget, @nospecialize(T)) = cpp_type(T) * "{}"

# --- statements ---------------------------------------------------------------------

block(::CppTarget) = CppBlock(String[], String[], false)
line!(out::CppBlock, text) = push!(out.lines, text)
# The lines of a nested block, and what it says about its storage.
function nested!(out::CppBlock, inner::CppBlock, indent = "  ")
    append!(out.lines, indent .* inner.lines)
    union!(out.arrays, inner.arrays)
    out.allocates |= inner.allocates
    out
end

assigned!(out::CppBlock, name, @nospecialize(T)) = holds_array(T) && !(name in out.arrays) && push!(out.arrays, name)
checked!(out::CppBlock, value) = nothing
function checked!(out::CppBlock, ::Fallible)
    out.allocates = true
    line!(out, "if (rk_context.error) return {};")
end

# A temporary is first assigned in the block that holds all its uses, so that
# is its declaration.
function assign!(t::CppTarget, out, destination, value, @nospecialize(T))
    if destination in t.undeclared
        delete!(t.undeclared, destination)
        line!(out, "$(cpp_type(T)) $destination = $(code(value));")
    else
        line!(out, "$destination = $(code(value));")
        assigned!(out, destination, T)
    end
    checked!(out, value)
end
function assign_all!(::CppTarget, out, destinations, call, types)
    line!(out, "std::tie($(join(destinations, ", "))) = $(code(call));")
    _each(((n, T),) -> assigned!(out, n, T), _zip(destinations, types))
    checked!(out, call)
end

# The portable runtime's status of each kind of failure (`src/cpp_errors.jl`).
const STATUS = (argument = 1, dimension = 1, failure = 10)
failure(site::ErrorSite) = "rk_context.error = $(STATUS[site.kind]); return {};"
# The message has no other place in a function that returns a status.
remark(site::ErrorSite) = "  // " * rstrip(replace(site.message, r"[[:cntrl:]]+" => " "), ['\\', ' '])
check!(::CppTarget, out, condition, site::ErrorSite, number) =
    line!(out, "if ($(fails(condition))) { $(failure(site)) }$(remark(site))")

# The walk writes an array only where one name holds its storage, which a call
# of this function allocated.
function store!(::CppTarget, out, array, @nospecialize(T), dimension::Int, position, value, add::Bool)
    entry = "rk_cpp::writable($array).data[$position - 1]"
    line!(out, ndims(T) > 1 ? "rk_procedure::$(add ? "add_to" : "store")_$(slice_name(T, dimension))($array, $position, $value);" :
        add ? "$entry = rk_procedure::sum($entry, $value);" : "$entry = $value;")
end

function branch!(::CppTarget, out, condition, yes, no)
    line!(out, "if ($(code(condition))) {")
    nested!(out, yes)
    no === nothing || nested!(push_line(out, "} else {"), no)
    line!(out, "}")
end
push_line(out, text) = (line!(out, text); out)

# A pass that may have allocated ends by freeing what the loop has left in the
# context so far but the arrays that the names assigned in it hold. The mark is
# set before the loop: a pass also drops what earlier passes made.
function loop!(t::CppTarget, out, head, body)
    if body.allocates
        mark = "mark$(t.marks += 1)"
        line!(out, "rk_cpp::owner* $mark = rk_context.first;")
        line!(body, "rk_cpp::release_to($(join(["rk_context"; mark; body.arrays], ", ")));")
    end
    line!(out, head)
    nested!(out, body)
    line!(out, "}")
end
function counted!(t::CppTarget, out, pass, first, last, @nospecialize(T), body)
    T === UInt64 && throw(ProcedureError("a counted loop over UInt64 is not printed as C++: ",
        "the runtime's ranges are of Int64"))
    delete!(t.undeclared, pass)
    loop!(t, out, "for ($(cpp_type(T)) $pass : rk_cpp::range{$first, $last}) {", body)
end
forever!(t::CppTarget, out, body) = loop!(t, out, "for (;;) {", body)
leave_unless!(::CppTarget, body, condition) = line!(body, "if ($(fails(condition))) break;")

function choose!(::CppTarget, out, selector, cases, site::ErrorSite, number)
    line!(out, "switch ($selector) {")
    for (k, case) in enumerate(cases)
        line!(out, "  case $k: {")
        nested!(out, case, "    ")
        line!(out, "    break;")
        line!(out, "  }")
    end
    line!(out, "  default: $(failure(site))$(remark(site))")
    line!(out, "}")
end

# --- the function -------------------------------------------------------------------

# `head(first, second, …) {`, broken between parameters where a line is full.
function signature(head, parameters; width = 100)
    lines, indent = [head * "("], " "^(length(head) + 1)
    for (k, parameter) in enumerate(parameters)
        piece = parameter * (k == length(parameters) ? ") {" : ",")
        if k > 1 && length(lines[end]) + 1 + length(piece) > width
            push!(lines, indent * piece)
        else
            lines[end] *= (k > 1 ? " " : "") * piece
        end
    end
    lines
end

"""
    cpp_function(procedure; name = procedure.name) -> String

The procedure as one C++17 function `name(rk_context, callees..., inputs...)`
that returns its output. Several outputs are the fields of a struct
`name_result`, which is printed before it. The conventions are those of this
module's docstring.

The text needs the portable runtime before it, with its matrices and its arrays
with three axes if the procedure has any, and [`cpp_prelude`](@ref). A caller makes a context, calls,
copies the results out and releases the context:

```cpp
rk_cpp::context context{0, nullptr, nullptr};
auto result = leapfrog(context, gradient, kick, drift, {q, n}, {p, n}, 0.1, 7);
int status = context.error;
if (status == 0) std::copy(result.q.begin(), result.q.end(), q);
rk_cpp::release(context);
```

A `ProcedureError` says what has no C++ form: a value of another type, a
callee that is not an open call.
"""
function cpp_function(p::Procedure; name::Union{Symbol,AbstractString} = cpp_spelling(p.name))
    occursin(r"^[A-Za-z][A-Za-z0-9_]*$", String(name)) && !(String(name) in KEYWORDS) ||
        throw(ProcedureError("`", name, "` is not a name for a C++ function"))
    types = Dict(v.name => cpp_type(v.type) for v in p.variables)
    t = CppTarget(p)
    w = statements(t, p)
    lines = String[]
    if length(p.outputs) == 1
        result, value = types[only(p.outputs)], String(w.names[only(p.outputs)])
    else
        result, value = "$(name)_result", "{" * join((w.names[n] for n in p.outputs), ", ") * "}"
        push!(lines, "struct $result {")
        for (n, field) in _zip(p.outputs, distinct(map(cpp_spelling, p.output_names)))
            push!(lines, "  $(types[n]) $field;")
        end
        push!(lines, "};")
    end
    functions = ["F$k&& $f" for (k, f) in enumerate(t.functions)]
    isempty(functions) || push!(lines, "template <" * join(("class F$k" for k in eachindex(functions)), ", ") * ">")
    append!(lines, signature((isempty(functions) ? "inline " : "") * "$result $name",
        ["rk_cpp::context& rk_context"; functions; ["$(types[n]) $(w.names[n])" for n in p.inputs]]))
    for v in p.variables
        v.name in p.inputs || push!(lines, "  $(types[v.name]) $(w.names[v.name]){};")
    end
    append!(lines, "  " .* w.body.lines)
    push!(lines, "  return $value;", "}")
    join(lines, "\n") * "\n"
end

"""
    cpp_prelude() -> String

The C++ functions on the rows and columns of a matrix, and on the planes of an
array with three axes, that printed functions call and the portable runtime
does not have. It goes after the
runtime and before the first printed function, any number of times.
"""
cpp_prelude() = PRELUDE

const PRELUDE = """
#ifndef RK_PROCEDURE_SLICES_HPP
#define RK_PROCEDURE_SLICES_HPP
// Rows and columns of a column-major matrix, at a position the caller has
// checked. A slice read has storage of its own. A slice is written only into
// storage that the call allocated and one name holds.
namespace rk_procedure {
template <class T>
rk_cpp::array<T> column(rk_cpp::context& context, const rk_cpp::matrix_view<T>& a, int64_t j) {
  return rk_cpp::copy(context, rk_cpp::view<T>{a.data + (j - 1) * a.rows, a.rows});
}
template <class T>
rk_cpp::array<T> row(rk_cpp::context& context, const rk_cpp::matrix_view<T>& a, int64_t i) {
  rk_cpp::array<T> out = rk_cpp::uninitialized<T>(context, a.cols);
  for (int64_t j = 0; j < out.n; ++j) out.data[j] = a.data[j * a.rows + i - 1];
  return out;
}
template <class T>
void store_column(const rk_cpp::matrix_view<T>& a, int64_t j, const rk_cpp::view<T>& value) {
  T* out = const_cast<T*>(a.data) + (j - 1) * a.rows;
  for (int64_t i = 0; i < a.rows; ++i) out[i] = value.data[i];
}
template <class T>
void store_row(const rk_cpp::matrix_view<T>& a, int64_t i, const rk_cpp::view<T>& value) {
  T* out = const_cast<T*>(a.data) + i - 1;
  for (int64_t j = 0; j < a.cols; ++j) out[j * a.rows] = value.data[j];
}
// Integers wrap, as Julia's do.
template <class T>
T sum(T a, T b) {
  if constexpr (std::is_integral<T>::value) return rk_cpp::add<T>(a, b);
  else return a + b;
}
template <class T>
void add_to_column(const rk_cpp::matrix_view<T>& a, int64_t j, const rk_cpp::view<T>& value) {
  T* out = const_cast<T*>(a.data) + (j - 1) * a.rows;
  for (int64_t i = 0; i < a.rows; ++i) out[i] = sum<T>(out[i], value.data[i]);
}
template <class T>
void add_to_row(const rk_cpp::matrix_view<T>& a, int64_t i, const rk_cpp::view<T>& value) {
  T* out = const_cast<T*>(a.data) + i - 1;
  for (int64_t j = 0; j < a.cols; ++j) out[j * a.rows] = sum<T>(out[j * a.rows], value.data[j]);
}
}
#endif
#if defined(REACTIVEKERNELS_CPP_CUBE_HPP) && !defined(RK_PROCEDURE_PLANES_HPP)
#define RK_PROCEDURE_PLANES_HPP
// The same of the matrix an array with three axes has at one position along
// axis `D`: where it starts, the steps between its rows and between its columns.
namespace rk_procedure {
struct steps { int64_t first, row, column, rows, columns; };
template <int D, class T>
steps plane_steps(const rk_cpp::cube_view<T>& a, int64_t k) {
  if constexpr (D == 1) return {k - 1, a.rows, a.rows * a.cols, a.cols, a.slices};
  else if constexpr (D == 2) return {(k - 1) * a.rows, 1, a.rows * a.cols, a.rows, a.slices};
  else return {(k - 1) * a.rows * a.cols, 1, a.rows, a.rows, a.cols};
}
template <int D, class T>
rk_cpp::matrix<T> plane(rk_cpp::context& context, const rk_cpp::cube_view<T>& a, int64_t k) {
  const steps s = plane_steps<D>(a, k);
  rk_cpp::matrix<T> out = rk_cpp::filled_matrix<T>(context, s.rows, s.columns, T{});
  if (context.error) return out;
  for (int64_t j = 0; j < s.columns; ++j)
    for (int64_t i = 0; i < s.rows; ++i) out.data[j * s.rows + i] = a.data[s.first + j * s.column + i * s.row];
  return out;
}
template <int D, class T>
void store_plane(const rk_cpp::cube_view<T>& a, int64_t k, const rk_cpp::matrix_view<T>& value) {
  const steps s = plane_steps<D>(a, k);
  if (s.rows == 0 || s.columns == 0) return;
  T* out = const_cast<T*>(a.data) + s.first;
  for (int64_t j = 0; j < s.columns; ++j)
    for (int64_t i = 0; i < s.rows; ++i) out[j * s.column + i * s.row] = value.data[j * s.rows + i];
}
template <int D, class T>
void add_to_plane(const rk_cpp::cube_view<T>& a, int64_t k, const rk_cpp::matrix_view<T>& value) {
  const steps s = plane_steps<D>(a, k);
  if (s.rows == 0 || s.columns == 0) return;
  T* out = const_cast<T*>(a.data) + s.first;
  for (int64_t j = 0; j < s.columns; ++j)
    for (int64_t i = 0; i < s.rows; ++i) {
      T& entry = out[j * s.column + i * s.row];
      entry = sum<T>(entry, value.data[j * s.rows + i]);
    }
}
}
#endif
"""

end
