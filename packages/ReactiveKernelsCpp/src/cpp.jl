# C++ source emission from RK plans. This first target deliberately emits ordinary
# source, with runtime lengths and lazy control flow, for an external AOT compiler.

# The target C++ requests are answered by (`Emission.emit`).
struct CppTarget <: Emission.Target end
Emission.register_target!(:cpp, CppTarget())

# Portable exceptions use only a status. Their interpolated message keeps
# the source template, whose bytes cannot stand in for the computed text.
# A template's `literal` is that text where it is known
# (`_cpp_interpolation`, `_cpp_string_product`, `_cpp_join`).
struct _CppMessageTemplate end
_cpp_julia_type(T) = T === _CppMessageTemplate ? String : T === _CppStepRange ? StepRange{Int64,Int64} : T
# Whether a value of type `T` is a range that both runtimes hold by its ends, not by its entries.
_cpp_lazy_range(T) = T <: AbstractUnitRange || T === _CppStepRange
# A value held as text: a string, an authored message, or a `Symbol` that a
# translation reads at run time (`_cpp_value`), which is its name.
_cpp_textual(T) = _cpp_julia_type(T) === String || T === Symbol

struct _CppValue
    code::String
    T::Any
    # A tuple keeps ownership per field: an owned array beside a scalar or a
    # borrowed array must neither lose write access nor acquire it by accident.
    owned::Union{Bool,Tuple}
    literal::Any
end
_CppValue(code, T, owned = false) = _CppValue(code, T, owned, nothing)
_cpp_char_literal(value) = value isa _CppValue && value.literal isa Char ? value.literal : nothing
_cpp_field_owned(owned::Bool, i) = owned
_cpp_field_owned(owned::Tuple, i) = owned[i]
_cpp_common_owned(T, values) = _cpp_is_record(T) ?
    ntuple(i -> _cpp_common_owned(_cpp_record_type(T, i), [_cpp_field_owned(v, i) for v in values]),
           length(_cpp_record_types(T))) :
    all(values)
# A value held as a `std::tuple`: a tuple or named tuple, its own fields; a
# kernel object's value, its parameters (`_cpp_kernel_object_value`); or a
# factorization or an immutable struct, its factors or fields
# (`_cpp_factor_types`, cpp_linalg.jl); or a position in an array, its integers.
_cpp_is_record(T) = T <: Union{Tuple,NamedTuple} || T <: KernelObjectValue || _cpp_position(T) ||
    _cpp_factor_types(T) !== nothing
_cpp_record_types(T) = T <: Union{Tuple,NamedTuple} ? fieldtypes(T) :
    T <: KernelObjectValue ? fieldtypes(T.parameters[2]) :
    _cpp_position(T) ? ntuple(_ -> Int64, length(T)) : _cpp_factor_types(T)
_cpp_record_type(T, i) = _cpp_record_types(T)[i]
_cpp_tuple(values) = _CppValue("std::make_tuple(" * join((v.T === Nothing ? "nullptr" : v.code for v in values), ", ") * ")",
    Tuple{(v.T for v in values)...}, Tuple(v.owned for v in values))
# `nothing` holds no bits, and the only readings of it that translate test its
# type (`isa`, `===`, `==`, `isnothing`; `_cpp_type_test`), which translation
# decides. A name bound to it, whether a parameter, a keyword's default or a
# local, therefore keeps this empty value and no C++ storage, as a call's
# argument does (`_cpp_argument!`).
_cpp_is_nothing(v) = v isa _CppValue && v.T === Nothing

# Namespace-scope definitions one emission shares across all its contexts: the
# generated functions of derivative-rule adapters (`cpp_rules.jl`), emitted once
# per rule and argument types, and the function of each called source body,
# emitted once per argument signature (`_cpp_function_call`), before the
# exported function. A definition follows every definition it calls.
# `functions` maps the index of a called body's definition to its C++ name, and
# `allocating` holds the names of those whose calls may allocate call storage
# (`_cpp_loop_mark!`). `bodies` numbers each distinct body: by the object
# itself first, so a body called again costs no structural hash.
mutable struct _CppHelpers
    definitions::Vector{String}
    cache::Dict{Any,Any}
    prefix::String
    functions::Dict{Int,String}
    allocating::Set{String}
    bodies::IdDict{Any,Int}
    shapes::Dict{Any,Int}
end
_CppHelpers() = _CppHelpers(String[], Dict{Any,Any}(), "kernel", Dict{Int,String}(), Set{String}(),
                            IdDict{Any,Int}(), Dict{Any,Int}())

include("cpp_views.jl")

# A local's C++ storage keeps the ownership of the value that declared it, while
# its `_CppValue.owned` says whether its current value may be written
# (`_cpp_set_owned!`). One emission shares the storage ownership of each local
# whose value's ownership departed from it, and the C++ names of the locals
# whose ownership changed, in order.
# The portable runtime also tracks storage that only one name holds:
# `fresh` is the code of each expression that allocates new storage every
# time it runs, and `expiring` names a C++ local whose storage no other name
# holds and whose next read is its last (`_cpp_pass_storage!`). That read may
# take the storage instead of copying it, or write its result there
# (`cumsum`). `loops` holds the loops being lowered, the outermost first
# (`_cpp_loop!`).
# `temporaries`, of the exception runtime, names the call arguments that hold
# an array their call just computed (`_cpp_argument!`): no source name reads
# one, so the call may take over its storage.
# `dotted` names a portable local whose storage no other name holds and whose
# every remaining read lies in one dotted expression (`_CppLastReads`): that
# expression's loop may write its result there (`_cpp_dotted_writable`). No
# other read takes this storage, as it would an expiring local's.
# `deferrable` holds, by expression, the one-argument calls a lazy `vcat`
# operand's broadcast reads directly (`_cpp_deferrable!`): a `cumsum` among
# them becomes a name that `_cpp_cat` gives storage, part of its block
# (`_cpp_cumsum_deferred`). `deferred` maps each name that holds such a result
# to its record until that storage is given.
# `read_in_place` holds, by expression, the slices that the dotted expression
# around them reads before anything can write their array
# (`_cpp_read_in_place!`); lowering one takes its mark.
# `alone` names the C++ locals first given storage that no other name held
# (`_cpp_pass_new_local!`), whatever came to hold it since.
# `views` follows views and what they are read from (`cpp_views.jl`).
struct _CppOwnership
    storage::Dict{String,Any}
    changes::Vector{String}
    fresh::Set{String}
    expiring::Set{String}
    loops::Vector{Any}
    # Marks a call's arguments hold for their callee's recorded source
    # (`_cpp_hold_pending!`).
    pending::Vector{Any}
    temporaries::Set{String}
    # Expressions that fill an array of their own (`_cpp_built`).
    built::Set{String}
    # The portable runtime's comprehensions that fill a fresh vector with
    # fresh vectors (`_cpp_comprehension`), and the C++ locals holding one,
    # assigned once, whose elements no other name can hold
    # (`_cpp_hold_elements!`).
    fresh_elements::Set{String}
    sole_elements::Set{String}
    dotted::Set{String}
    deferrable::Base.IdSet{Any}
    deferred::Dict{String,Any}
    read_in_place::Base.IdSet{Any}
    alone::Set{String}
    views::_CppViews
end
_CppOwnership() = _CppOwnership(Dict{String,Any}(), String[], Set{String}(), Set{String}(), Any[], Any[], Set{String}(),
                                  Set{String}(), Set{String}(), Set{String}(), Set{String}(), Base.IdSet{Any}(),
                                  Dict{String,Any}(), Base.IdSet{Any}(), Set{String}(), _CppViews())

mutable struct _CppContext
    locals::Dict{Symbol,Any}
    source_module::Module
    captures::Any
    lines::Vector{String}
    taken::Set{String}
    # The number `_cpp_name!` last gave each base, shared with `taken`: the
    # next fresh name of a base starts its search there.
    numbers::Dict{String,Int}
    stack::Vector{String}
    returns::Vector{Any}
    declarations::Dict{Symbol,Any}
    # The optional runtime parts the emitted body uses (`:ode`), shared by
    # every subcontext of one emission: only those parts join the runtime text.
    features::Set{Symbol}
    helpers::_CppHelpers
    # Locals a branch leaves without one storage on every path (`_cpp_branch_close!`),
    # with the reason a read of them after the branch refuses.
    unbound::Dict{Symbol,String}
    ownership::_CppOwnership
    # Locals the arms of an enclosing conditional assign first and this path
    # has not assigned yet, with that conditional's `_CppBranchLocal`.
    pending::Dict{Symbol,Any}
    # Range proofs owned by enclosing runtime loops. Helpers start afresh;
    # lexical subcontexts share a loop's collected, pure pre-loop checks.
    bounds::Vector{Any}
    # The locals a later `push!` may still lengthen (`cpp_growth.jl`).
    growing::Set{Symbol}
end
_CppContext(mod::Module = Main) = _CppContext(Dict{Symbol,Any}(), mod, nothing,
    String[], Set{String}(), Dict{String,Int}(), String[], Any[], Dict{Symbol,Any}(), Set{Symbol}(), _CppHelpers(),
    Dict{Symbol,String}(), _CppOwnership(), Dict{Symbol,Any}(), Any[], Set{Symbol}())

_cpp_error_text(ctx, parts...) = string((p === _CppStepRange ? _cpp_julia_type(p) : p for p in parts)...) *
    (isempty(ctx.stack) ? "" : " (in " * join(reverse(ctx.stack), ", called from ") * ")")
_cpp_error(ctx, parts...) = throw(CppEmissionError(_cpp_error_text(ctx, parts...)))
# `_cpp_error` in the form the readers shared by all targets take (`Emission.operation_body`).
_cpp_refusal(ctx) = (parts...) -> _cpp_error(ctx, parts...)
# The portable runtime reports an error through `rk_context.error`. A statement
# that may set it is followed by a check that leaves the function or lambda, so
# nothing after it runs on an invalid value. Only a statement that reaches the
# context can set it (`_cpp_may_set_error`): a copy, a literal or arithmetic
# cannot, and a `return` leaves anyway. A block's header is checked inside the
# block; a path that enters no block after a header that may set the error (an
# `if` not taken, a loop not entered) is checked where the block closes.
function _cpp_line!(ctx, s)
    push!(ctx.lines, s)
    _cpp_note_line!(ctx, s)
    _cpp_is_portable(ctx) || return nothing
    statement = strip(s)
    check = if startswith(statement, "return ")
        false
    elseif (endswith(statement, ";") || endswith(statement, "{")) && _cpp_may_set_error(statement)
        true
    else
        startswith(statement, "}") && _cpp_closes_unchecked(ctx.lines, statement)
    end
    check && push!(ctx.lines, _cpp_error_check())
    nothing
end
# The check after a statement that may set the portable runtime's error: it
# leaves with `returned`, or the enclosing function's value.
_cpp_error_check(returned = "__RK_CPP_ERROR_RETURN__") =
    "if (RK_CPP_UNLIKELY(rk_context.error)) return $returned;"
# Whether a path reaches `closing` (a line starting with `}`, the last of
# `lines`) past a header that may set the error without a check since: the
# headers of its `if`/`else if` chain or loop, back to the first. Every path
# into an `else` block is checked at its start, so the end of a chain with an
# `else` needs no check.
function _cpp_closes_unchecked(lines, closing)
    j, first = length(lines) - 1, true
    while true
        j = _cpp_block_opener(lines, j)
        j == 0 && return false
        header = strip(lines[j])
        first && !endswith(closing, "{") && header == "} else {" && return false
        first = false
        _cpp_may_set_error(header) && return true
        startswith(header, "}") || return false
        j -= 1
    end
end
# The line that opens the block a closing line after `lines[j]` closes.
function _cpp_block_opener(lines, j)
    depth = 1
    while j > 0
        line = strip(lines[j])
        endswith(line, "{") && (depth -= 1) == 0 && return j
        startswith(line, "}") && (depth += 1)
        j -= 1
    end
    0
end
# A fresh C++ identifier for `name`. A generated name drops its process-wide
# gensym counter (`_stable_generated_name`): one plan emits one source text in
# any process, and a repeated name is numbered in emission order instead.
# The name is `base` or `base_n` for the least `n` not yet taken. `taken` only
# grows, so every number below the one this base last got is still taken and
# the search starts there: minting k names of one base takes k lookups, not
# k^2/2 (snag `cpp-name-quadrat-6ee3ae1a`). It still steps past a name taken
# otherwise, such as another base's `base_2` or a name the entry reserves.
function _cpp_name!(ctx, name)
    base = replace(_stable_generated_name(name), r"[^a-zA-Z0-9_]" => "_")
    base = "rk_" * base
    n = get(ctx.numbers, base, 1)
    candidate = n == 1 ? base : base * "_" * string(n)
    while candidate in ctx.taken
        n += 1
        candidate = base * "_" * string(n)
    end
    ctx.numbers[base] = n
    push!(ctx.taken, candidate)
    candidate
end
# The integer and scalar types both C++ runtimes represent. Unsigned integers
# are C++'s fixed-width unsigned types, whose arithmetic wraps as Julia's does.
const _CPP_INTEGER_TYPES = (Int64, Int32, UInt64, UInt32)
const _CPP_SCALAR_TYPES = (Float64, Float32, _CPP_INTEGER_TYPES..., Bool)
function _cpp_type(T)
    T === Union{} && return "void"
    exception = _cpp_exception_info(T)
    exception === nothing || return exception[2]
    T === Float64 && return "double"
    T === Float32 && return "float"
    T === Int64 && return "int64_t"
    T === Int32 && return "int32_t"
    T === UInt64 && return "uint64_t"
    T === UInt32 && return "uint32_t"
    T === Int128 && return "rk_cpp::int128"
    T === Bool && return "bool"
    T === Char && return "rk_cpp::character"
    T === ComplexF64 && return "std::complex<double>"
    T === ComplexF32 && return "std::complex<float>"
    T === Nothing && return "void"
    # A categorical label is its number or text (`cpp_labels.jl`).
    _cpp_label(T) && return _cpp_type(_cpp_label_level(T))
    # A position `findfirst` gives, 0 for `nothing` (`cpp_optional_index.jl`).
    _cpp_is_optional_index(T) && return "int64_t"
    # The portable runtime borrows strings (labels and literals) as views.
    _cpp_textual(T) && return "std::string"
    (_cpp_is_table(T) ? any(_cpp_int128_contained, (_cpp_table_key(T), _cpp_table_value(T))) :
        T isa DataType && T <: AbstractArray && _cpp_int128_contained(eltype(T))) && _cpp_int128_element(T)
    T <: AbstractUnitRange && return "rk_cpp::range"
    T === _CppStepRange && return "rk_cpp::step_range"
    _cpp_is_table(T) && return _cpp_table_type(T)
    (_stored_array(T) && T <: AbstractMatrix || _cpp_is_qr_q(T)) && return "rk_cpp::matrix<" * _cpp_type(eltype(T)) * ">"
    _stored_array(T) && T <: AbstractVector && return "std::vector<" * _cpp_type(eltype(T)) * ">"
    _cpp_is_cube(T) && return "rk_cpp::cube<" * _cpp_type(eltype(T)) * ">"
    _cpp_is_record(T) && return "std::tuple<" * join(
        (F === Nothing ? "std::nullptr_t" : _cpp_type(F) for F in _cpp_record_types(T)), ", ") * ">"
    throw(CppEmissionError("no C++ representation of `$T` yet"))
end
# C++ has no literal for a NaN with another sign or payload than `NaN`, and
# `===` compares both: such a constant is written by its bits.
_cpp_is_other_nan(x) = x isa Union{Float64,Float32} && isnan(x) && x !== oftype(x, NaN)
function _cpp_float_of_bits(x::Union{Float64,Float32})
    bits = reinterpret(x isa Float64 ? UInt64 : UInt32, x)
    "rk_cpp::from_bits<$(_cpp_type(typeof(x)))>($(_cpp_type(typeof(bits)))(0x$(string(bits; base = 16))))"
end
_cpp_float_bits_runtime() = raw"""
#ifndef REACTIVEKERNELS_CPP_FLOAT_BITS_HPP
#define REACTIVEKERNELS_CPP_FLOAT_BITS_HPP
#include <cstring>
namespace rk_cpp {
// The floating-point number with these bits.
template<class T, class U> T from_bits(U bits) {
  static_assert(sizeof(T) == sizeof(U), "as many bits as the number has");
  T value;
  std::memcpy(&value, &bits, sizeof(T));
  return value;
}
}
#endif
"""
function _cpp_literal(ctx, x)
    x isa Bool && return _CppValue(x ? "true" : "false", Bool)
    x isa Char && return _cpp_character(ctx, x)
    x isa Int128 && return _cpp_int128_literal(ctx, x)
    if x isa Integer
        typeof(x) in _CPP_INTEGER_TYPES || _cpp_error(ctx, "integer literal type ", typeof(x), " is not translated yet")
        # An unsigned literal keeps its value: its decimal digits with the
        # unsigned suffix, whatever the width of C++'s `long`.
        digits = x isa Unsigned ? string(x; base = 10) * (x isa UInt64 ? "ULL" : "U") : string(x)
        return _CppValue(_cpp_type(typeof(x)) * "(" * digits * ")", typeof(x), false, x)
    end
    if _cpp_is_other_nan(x)
        get!(ctx.helpers.cache, :float_bits_runtime) do
            push!(ctx.helpers.definitions, _cpp_float_bits_runtime())
            true
        end
        return _CppValue(_cpp_float_of_bits(x), typeof(x))
    end
    if x isa AbstractFloat
        code = isnan(x) ? "std::numeric_limits<double>::quiet_NaN()" :
               isinf(x) ? (x > 0 ? "" : "-") * "std::numeric_limits<double>::infinity()" : repr(Float64(x))
        x isa Float32 && (code = "static_cast<float>(" * code * ")")
        return _CppValue(code, typeof(x))
    end
    x isa Complex && return _cpp_complex_literal(ctx, x)
    x === nothing && return _CppValue("", Nothing)
    if x isa String
        literal = _cpp_string_literal(x)
        code = "$(_cpp_backend_type(ctx, String))($literal, $(ncodeunits(x)))"
        # The text is known while translating: `*` joins literals there.
        return _CppValue(code, String, false, x)
    end
    return x
end
function _cpp_lookup(ctx, x::Symbol)
    if haskey(ctx.locals, x)
        value = ctx.locals[x]
        value isa _CppFirstPositions && _cpp_error(ctx,
            "only get(table, key, default) reads of a first-position dictionary are translated")
        return _cpp_current(ctx, value, x)
    end
    haskey(ctx.unbound, x) && _cpp_error(ctx, "local `$x` ", ctx.unbound[x])
    # A name an enclosing conditional's arms assign first is local there too.
    (haskey(ctx.declarations, x) || haskey(ctx.pending, x)) && _cpp_error(ctx, "local `$x` is read before assignment")
    if ctx.captures !== nothing && hasproperty(ctx.captures, x)
        value = getproperty(ctx.captures, x)
        value isa Union{Number,AbstractArray} && _cpp_error(ctx,
            "captured numerical value `$x` must remain a runtime HAVE input")
        return value
    end
    isdefined(ctx.source_module, x) || _cpp_error(ctx, "unresolved name `$x`")
    v = getglobal(ctx.source_module, x)
    x in (:Inf, :NaN, :Inf32, :NaN32) && return _cpp_literal(ctx, v)
    # A `const` integer code (`const NORTH = 1`) is one value for the session,
    # which Julia compiles as a literal too; a number a model may vary stays an
    # input.
    _cpp_constant_code(ctx.source_module, x, v) && return _cpp_literal(ctx, v)
    v isa Union{Number,AbstractArray} && !(v isa AbstractIrrational) &&
        _cpp_error(ctx, "global numerical value `$x` must remain a runtime HAVE input")
    _cpp_literal(ctx, v)
end
_cpp_value(ctx, x::_CppValue) = x
_cpp_value(ctx, constant::AbstractIrrational) = _cpp_literal(ctx, Float64(constant))
# A `Symbol` that a run-time operation reads (an element of `[:x, :g]`, an
# argument interpolated into a message) is its name, as Julia prints it.
function _cpp_value(ctx, x::Symbol)
    text = _cpp_literal(ctx, String(x))
    _CppValue(text.code, Symbol)
end
_cpp_value(ctx, x) = _cpp_error(ctx, "a compile-time value `$x` reached a numerical operand")
_cpp_code(ctx, x) = _cpp_value(ctx, x).code

_cpp_is_bottom(value) = value isa _CppValue && value.T === Union{}
function _cpp_bottom!(ctx, value)
    isempty(value.code) || _cpp_line!(ctx, value.code * ";")
    _CppValue("", Union{})
end

# A never-returning arm has no Julia value. The portable runtime represents
# its exit with the shared error channel; contextualize only the unreachable
# C++ return slot, so a lazy conditional can retain its other arm's type.
function _cpp_bottom_as(ctx, value, T; owned = false, like = nothing)
    _cpp_is_bottom(value) || return value
    child = _cpp_subcontext(ctx)
    _cpp_bottom!(child, value)
    type = _cpp_result_type(ctx, T, owned)
    if !_cpp_is_portable(ctx)
        # An explicit result type lets a throwing arm inhabit the other arm's
        # type without requiring that type to have a default constructor.
        _cpp_line!(child, "std::terminate(); // the authored throw cannot return")
        body = join("  " .* child.lines, "\n")
        if _cpp_is_shared(ctx, like)
            # So a conditional with this arm stays a reference to the other's array.
            code = "([&]() RK_CPP_INLINE_LAMBDA -> $type& {\n$body\n}())"
            _cpp_note_reference!(ctx, code, _cpp_object(ctx, like.code))
            return _CppValue(code, T, owned)
        end
        return _CppValue("([&]() RK_CPP_INLINE_LAMBDA -> $type {\n$body\n}())", T, owned)
    end
    _cpp_line!(child, "return $type{};")
    _CppValue(_cpp_wrap(ctx, child.lines, T; owned), T, owned)
end
function _cpp_conditional(ctx, condition, left, right)
    if _cpp_is_bottom(left) && !_cpp_is_bottom(right)
        left = _cpp_bottom_as(ctx, left, right.T; owned = right.owned, like = right)
    elseif _cpp_is_bottom(right) && !_cpp_is_bottom(left)
        right = _cpp_bottom_as(ctx, right, left.T; owned = left.owned, like = left)
    end
    if left.T !== right.T && _cpp_julia_type(left.T) === _cpp_julia_type(right.T) === String
        return _CppValue("($condition ? $(left.code) : $(right.code))", _CppMessageTemplate)
    end
    left.T == right.T || _cpp_error(ctx, "conditional arms have different types: ", left.T, " and ", right.T)
    code = "($condition ? $(left.code) : $(right.code))"
    _cpp_note_conditional!(ctx, code, left, right)
    _cpp_note_conditional_alias!(ctx, code, left, right)
    _CppValue(code, left.T, _cpp_common_owned(left.T, (left.owned, right.owned)))
end

function _cpp_subcontext(ctx::_CppContext; mod = ctx.source_module, captures = ctx.captures,
                         locals = nothing)
    declarations = locals === nothing ? copy(ctx.declarations) : Dict{Symbol,Any}()
    unbound = locals === nothing ? copy(ctx.unbound) : Dict{Symbol,String}()
    pending = locals === nothing ? copy(ctx.pending) : Dict{Symbol,Any}()
    growing = locals === nothing ? copy(ctx.growing) : Set{Symbol}()
    locals === nothing && (locals = copy(ctx.locals))
    locals[_CPP_MODE_KEY] = get(ctx.locals, _CPP_MODE_KEY, :exceptions)
    _CppContext(locals, mod, captures, String[], ctx.taken, ctx.numbers, ctx.stack, Any[], declarations,
                ctx.features, ctx.helpers, unbound, ctx.ownership, pending, copy(ctx.bounds), growing)
end

# A namespace-scope helper has no locals or storage from its caller. Its name
# allocator is local too: translating another entry, or a call before this
# one, must not change its definition. (A gradient helper after a derivative rule
# checks for that rule's errors too.) Nested lambdas still share this scope.
function _cpp_helper_context(ctx; mod = ctx.source_module, captures = ctx.captures)
    sub = _cpp_subcontext(ctx; locals = Dict{Symbol,Any}(), mod, captures)
    sub.taken = Set(["rk_context", "rk_rk_helper_gradient_call"])
    union!(sub.taken, ("rk_helper" * suffix for suffix in
        ("", "_gradient", "_tape", "_augment", "_reverse", "_emit", "_emit_augment", "_emit_reverse")))
    union!(sub.taken, _cpp_rule_slot.(_CPP_RULE_SCALAR))
    sub.numbers = Dict{String,Int}()
    sub.ownership = _CppOwnership()
    empty!(sub.bounds)
    sub
end

# Only generated identifiers are renamed, never string/character literals or
# comments. In particular, a program may print a string naming a helper.
const _CPP_IDENTIFIER_TOKENS = r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'|//[^\n]*|/\*[\s\S]*?\*/|\b[A-Za-z_][A-Za-z0-9_]*\b"
_cpp_rename_identifiers(source, names) =
    replace(source, _CPP_IDENTIFIER_TOKENS => token -> get(names, token, token))

# One private definition unit: a function, or a primal together with its AD
# adapter, tape type and registrations. Callees already have content-derived
# names. Hashing the complete resolved C++ therefore includes the signature,
# ownership operations, constants and AD activity, without using Julia object
# identity or runtime inputs. Guards let independently emitted sources repeat
# the unit in one translation unit, and keep each source usable by itself.
function _cpp_shared_helper!(ctx, definition, symbols = ("rk_helper",))
    definition = _cpp_finished(ctx, definition)
    digest = bytes2hex(SHA.sha256(definition))
    name = "rk_shared_" * digest
    names = Dict(s => replace(s, "rk_helper" => name) for s in symbols)
    definition = _cpp_rename_identifiers(definition, names)
    guard = "RK_CPP_HELPER_" * uppercase(digest)
    push!(ctx.helpers.definitions, "#ifndef $guard\n#define $guard\n" * definition * "#endif\n")
    name
end
# `completed(child)` runs where the body completes, before it returns its value
# (`_cpp_body!`). A body that returns `nothing` runs for its effects: its call
# is a statement here, and its value the `nothing` that holds no C++ storage
# (`_cpp_is_nothing`), unless the body is `lazy`, an arm a conditional runs
# only on its path, which keeps its call as the value's code.
function _cpp_lambda(ctx, body; locals = nothing, mod = ctx.source_module,
                     captures = ctx.captures, arguments = Symbol[], completed = nothing,
                     lazy = false, final = false)
    if locals !== nothing
        locals = copy(locals)
        for name in arguments
            locals[name] = _cpp_current(ctx, locals[name], name)
        end
    end
    if locals !== nothing && completed === nothing && _cpp_is_portable(ctx)
        called = _cpp_function_call(ctx, body, locals, mod, captures, arguments)
        called === nothing || return called
    end
    body = _cpp_source_body(body)
    child = _cpp_subcontext(ctx; locals, mod, captures)
    order = ctx.ownership.views.count
    # A new source body (its own locals) reads its names once or more; a block
    # or an arm keeps the analysis of the body around it.
    locals === nothing ||
        (child.locals[_CPP_LAST_READS_KEY] = _cpp_last_reads(body, arguments, _cpp_callee_fields(ctx, mod, captures)))
    reads = _cpp_last_read_names(child)
    for name in arguments
        operand = child.locals[name]
        operand isa _CppValue && !_cpp_is_nothing(operand) || continue
        # A parameter the body rebinds needs storage of its own: assigning a
        # reference would rebind the caller's local, which Julia leaves alone.
        rebound = _cpp_rebinds(body, name)
        _cpp_constant_exception(operand) && !rebound && continue
        binding = _cpp_name!(child, name)
        declaration = rebound ? "auto " : _cpp_reference(ctx, operand.T)
        _cpp_line!(child, declaration * binding * " = " * operand.code * ";")
        # A callee only reads a table (`cpp_tables.jl`).
        child.locals[name] = _CppValue(binding, operand.T, _cpp_is_table(operand.T) ? false : operand.owned,
                                       rebound ? nothing : _cpp_char_literal(operand))
        _cpp_reads_dotted(reads, name, operand.T) && _cpp_pass_dotted!(child, operand.code, binding)
        _cpp_pass_storage!(child, operand.code, binding, _cpp_reads_last(reads, name, operand.T),
                           _cpp_field_indices(reads, name, operand.T))
        haskey(reads.fields, name) || _cpp_end_field_expiry!(child, operand)
        # The exception runtime's own storage copies an owned vector, which Julia
        # shares with the caller: writing the copy refuses, as for a copied input.
        rebound && !_cpp_is_portable(ctx) && _cpp_set_owned!(child, name, _cpp_borrowed(operand.T))
    end
    mark = length(ctx.ownership.changes)
    levels = length(_cpp_branch_locals(ctx))
    _cpp_begin_body!(child, locals !== nothing, final)
    value = _cpp_body!(child, body; result = true, completed, functions = !lazy)
    _cpp_settle_owned!(ctx, mark)
    if _cpp_unstored(value)
        # A function or a transposed array has no C++ value (`_CppClosure`,
        # `_CppTransposed`): the body's statements run here, where the locals
        # it captures or reads stay in scope.
        append!(ctx.lines, child.lines)
        return value
    end
    escaping = Any[child.returns...; value]
    alias = _cpp_returned_alias!(ctx, child.lines, escaping, order; lazy, what = "a source helper")
    alias === nothing || return alias
    if !_cpp_is_portable(ctx)
        for v in escaping
            # A throwing arm has no result whose storage can escape.
            _cpp_is_bottom(v) && continue
            _cpp_owns_array(v) || continue
            # A local of an enclosing conditional's arms may live in storage
            # declared outside this body; that is known once the source is.
            level = _cpp_branch_level(ctx, v.code)
            level === nothing || push!(_cpp_branch_escapes(ctx), (level, levels, CppEmissionError(_cpp_error_text(ctx,
                "returning an existing owned-array alias from a source helper is not translated yet"))))
        end
    end
    types = Any[v.T for v in child.returns if v.T !== Union{}]
    value isa _CppValue && value.T !== Nothing && value.T !== Union{} && push!(types, value.T)
    if isempty(types) && (_cpp_is_bottom(value) || any(_cpp_is_bottom, child.returns))
        return _CppValue(_cpp_wrap(ctx, child.lines, Union{}), Union{})
    end
    # A body that returns `nothing` (a helper that only checks its arguments).
    isempty(types) && _cpp_returns_nothing(value) &&
        return _cpp_effects!(ctx, _CppValue(_cpp_wrap(ctx, child.lines, Nothing), Nothing); lazy)
    isempty(types) && _cpp_error(ctx, "source body returns no numerical value")
    T = first(types)
    all(==(T), types) || _cpp_error(ctx, "source body returns incompatible types ", types)
    owned = _cpp_common_owned(T, [v.owned for v in escaping if v isa _CppValue && v.T == T])
    code = _cpp_wrap_array(ctx, child.lines, T, owned, String[v.code for v in escaping if v isa _CppValue && v.T == T], order)
    # Returning an allocation that no local holds returns new storage too. A
    # local's storage may also be held by a name outside the lambda.
    isempty(child.returns) && value isa _CppValue && value.code in ctx.ownership.fresh &&
        push!(ctx.ownership.fresh, code)
    isempty(child.returns) && value isa _CppValue && value.code in ctx.ownership.built &&
        push!(ctx.ownership.built, code)
    isempty(child.returns) && value isa _CppValue && _cpp_is_new_array(ctx, value.code) &&
        _cpp_note_elements!(ctx, _CppValue(code, T, owned), [_cpp_trace(child, value.code)])
    if T <: Array && isempty(child.returns)
        origin = _cpp_array_origin(child, value.code)
        origin === nothing || (ctx.ownership.views.origins[code] = origin)
    end
    _CppValue(code, T, owned, isempty(child.returns) ? _cpp_char_literal(value) : nothing)
end

_cpp_returns_nothing(value) = value isa _CppValue && value.T === Nothing
# A `nothing` value whose code has effects (a call, a conditional of calls),
# as a statement, then the `nothing` that holds no storage; or, when `lazy`,
# the value itself, which its conditional runs on its path.
function _cpp_effects!(ctx, value; lazy = false)
    (lazy || isempty(value.code)) && return value
    _cpp_line!(ctx, value.code * ";")
    _CppValue("", Nothing)
end

# A called source body (a source record's generated body, a recipe source or a
# captured method body, which a call lowers with its arguments as its only
# locals) becomes, in the portable runtime, one C++ function per argument
# signature, which every call of the body calls. The emitted C++ then follows
# the size of the source rather than the number of places that call it (snag
# `cpp-inlines-ever-b479821e`), and a body called again is not lowered again.
# The function takes the call's context and each numerical argument by value.
# A portable array is a handle to the call's storage, so the function writes
# the caller's elements as an inline lambda did, while its own rebinding of a
# parameter stays its own, as in Julia. The signature is each argument's type
# and ownership, and whether the call passes storage only it holds to a
# parameter the body reads last (`_cpp_pass_storage!`); a compile-time
# argument is part of it by value, and so is a `nothing` (`_cpp_is_nothing`).
# A function that writes into an argument is one per which arguments only its
# call holds too (`_cpp_called_function!`).
# A function the source writes is part of it by its source, and what it
# captures becomes further parameters (`_cpp_lift`).
# A call with an argument the portable runtime has no parameter for keeps its
# inline lambda (`_cpp_parameter_type`).
function _cpp_function_call(ctx, body, locals, mod, captures, arguments)
    length(locals) == length(arguments) && all(name -> haskey(locals, name), arguments) || return nothing
    any(name -> locals[name] isa _CppCellRows, arguments) && return nothing
    native = _cpp_source_body(body)
    reads = _cpp_last_reads(native, arguments, _cpp_callee_fields(ctx, mod, captures))
    signature = Any[]
    sole = Bool[]
    parameters = _CppValue[]
    captured = Pair{Symbol,_CppValue}[]
    for name in arguments
        operand = locals[name]
        if !(operand isa _CppValue) || _cpp_is_nothing(operand)
            push!(signature, (name, :constant, _cpp_is_nothing(operand) ? nothing : _cpp_lift(operand, captured)))
            push!(sole, false)
            continue
        end
        _cpp_parameter_type(ctx, operand) === nothing && return nothing
        alone = _cpp_holds_alone(ctx, operand)
        push!(sole, alone)
        last = _cpp_reads_last(reads, name, operand.T) && alone
        fields = _cpp_held_fields(ctx, operand, _cpp_field_indices(reads, name, operand.T))
        dotted = _cpp_reads_dotted(reads, name, operand.T) && alone
        push!(signature, (name, operand.T, operand.owned, last, fields, dotted))
        push!(parameters, operand)
    end
    map!(c -> first(c) => _cpp_current(ctx, last(c)), captured, captured)
    all(c -> _cpp_parameter_type(ctx, last(c)) !== nothing, captured) || return nothing
    append!(signature, ((:captured, v.T, v.owned) for (_, v) in captured))
    append!(parameters, last.(captured))
    # The function takes the fields it reads one by one; a whole read takes all.
    for (name, entry) in _zip(arguments, signature)
        entry[2] === :constant && continue
        _cpp_take_fields!(ctx, locals[name], haskey(reads.fields, name) ? entry[5] : nothing)
    end
    key = (:function, _cpp_body_id!(ctx, body), mod, _CppEqual(captures), _CppEqual(Tuple(signature)))
    called = _cpp_called_function!(ctx, key, sole) do
        _cpp_function!(ctx, native, reads, mod, captures, arguments, locals, signature, sole, captured)
    end
    # A body whose value is a function or a transposed array is translated in
    # its caller.
    called === :function && return nothing
    _cpp_called(ctx, called, parameters)
end
# The function that `define` translates for the signature `key`. Which arguments
# only the call holds (`sole`) matters to a body that writes into one: no other
# parameter sees that write (`_cpp_wrote!`). Every other body is translated once.
function _cpp_called_function!(define, ctx, key, sole)
    cache = ctx.helpers.cache
    called = get(cache, key, nothing)
    called === nothing || return called
    called = get!(define, cache, (key, sole))
    (called === :function || isempty(called.writes)) && (cache[key] = called)
    called
end
function _cpp_function!(ctx, body, reads, mod, captures, arguments, locals, signature, sole, captured)
    sub = _cpp_helper_context(ctx; mod, captures)
    params = String["rk_cpp::context& rk_context"]
    for (argument, entry, alone) in _zip(arguments, signature, sole)
        operand = locals[argument]
        entry[2] === :constant && continue
        binding = _cpp_name!(sub, argument)
        push!(params, _cpp_parameter_type(ctx, operand) * " " * binding)
        _cpp_note_parameter!(sub, binding, operand.T; sole = alone, fields = entry[5])
        sub.locals[argument] = _CppValue(binding, operand.T, operand.owned)
        entry[4] && push!(sub.ownership.expiring, binding)
        _each(i -> push!(sub.ownership.expiring, _cpp_field_code(binding, i)), entry[5])
        entry[6] && push!(sub.ownership.dotted, binding)
    end
    bound = _cpp_captured_parameters!(sub, params, captured)
    for (argument, entry) in _zip(arguments, signature)
        entry[2] === :constant || continue
        sub.locals[argument] = _cpp_is_nothing(locals[argument]) ? locals[argument] : _cpp_unlift(entry[3], bound)
    end
    sub.locals[_CPP_LAST_READS_KEY] = reads
    value = _cpp_body!(sub, body; result = true, functions = true)
    _cpp_unstored(value) && return :function
    isempty(sub.returns) && _cpp_char_literal(value) !== nothing && return :function
    types = Any[v.T for v in sub.returns if v.T !== Union{}]
    value isa _CppValue && value.T !== Nothing && value.T !== Union{} && push!(types, value.T)
    if isempty(types)
        _cpp_returns_nothing(value) && !_cpp_is_bottom(value) && !any(_cpp_is_bottom, sub.returns) &&
            return _cpp_define_function!(sub, Nothing, true, params, sub.lines)
        _cpp_is_bottom(value) || any(_cpp_is_bottom, sub.returns) ||
            _cpp_error(ctx, "source body returns no numerical value")
        return _cpp_define_function!(sub, Union{}, true, params, sub.lines)
    end
    T = first(types)
    all(==(T), types) || _cpp_error(ctx, "source body returns incompatible types ", types)
    escaping = Any[sub.returns...; value]
    owned = _cpp_common_owned(T, [v.owned for v in escaping if v isa _CppValue && v.T == T])
    # Returning an allocation that no local holds returns new storage on every call.
    returned = isempty(sub.returns) && value isa _CppValue
    fresh = returned && value.code in sub.ownership.fresh
    built = returned && value.code in sub.ownership.built
    _cpp_define_function!(sub, T, owned, params, sub.lines; fresh, built, returned = escaping)
end
# A prepared plan called as a value (a prepared kernel, a kernel, a scan's step
# or a plate's cell) becomes a function the same way, its HAVE inputs the
# parameters.
function _cpp_plan_function_call(ctx, p, args)
    length(args) == length(p.have) || return nothing
    any(a -> a isa _CppCellRows, args) && return nothing
    # The reads of the plan `_cpp_plan_body!` lowers.
    reads = get!(() -> _cpp_plan_reads(_gathered_sum_plan(p)).counts, ctx.helpers.cache, (:plan_reads, _CppSame(p)))
    keys = _cpp_plan_field_keys(ctx, p)
    signature = Any[]
    sole = Bool[]
    captured = Pair{Symbol,_CppValue}[]
    for (v, a) in _zip(p.have, args)
        if _cpp_unstored(a)
            push!(signature, (:constant, _cpp_lift(a, captured)))
            push!(sole, false)
            continue
        end
        a isa _CppValue && _cpp_parameter_type(ctx, a) !== nothing || return nothing
        id = canon_id(p.graph, v.id)
        once = get(reads, id, 0) == 1
        fields = _cpp_held_fields(ctx, a, _cpp_field_indices(a.T, get(keys, id, nothing)))
        push!(sole, _cpp_holds_alone(ctx, a))
        push!(signature, (a.T, a.owned, once && last(sole), fields))
    end
    map!(c -> first(c) => _cpp_current(ctx, last(c)), captured, captured)
    all(c -> _cpp_parameter_type(ctx, last(c)) !== nothing, captured) || return nothing
    append!(signature, ((:captured, v.T, v.owned) for (_, v) in captured))
    for (v, a, entry) in _zip(p.have, args, signature)
        a isa _CppValue || continue
        _cpp_take_fields!(ctx, a, get(keys, canon_id(p.graph, v.id), nothing) === nothing ? nothing : entry[4])
    end
    key = (:plan, _CppSame(p), _CppEqual(Tuple(signature)))
    called = _cpp_called_function!(ctx, key, sole) do
        sub = _cpp_helper_context(ctx)
        params = String["rk_cpp::context& rk_context"]
        values = Dict{ValueId,Any}()
        for (v, a, entry, alone) in _zip(p.have, args, signature, sole)
            a isa _CppValue || continue
            binding = _cpp_name!(sub, v.name)
            push!(params, _cpp_parameter_type(ctx, a) * " " * binding)
            _cpp_note_parameter!(sub, binding, a.T; sole = alone, fields = entry[4])
            entry[3] && push!(sub.ownership.expiring, binding)
            _each(i -> push!(sub.ownership.expiring, _cpp_field_code(binding, i)), entry[4])
            values[canon_id(p.graph, v.id)] = _CppValue(binding, a.T, a.owned)
        end
        bound = _cpp_captured_parameters!(sub, params, captured)
        for (v, a, entry) in _zip(p.have, args, signature)
            a isa _CppValue || (values[canon_id(p.graph, v.id)] = _cpp_unlift(entry[2], bound))
        end
        outs = _cpp_plan_body!(sub, p, values)
        any(_cpp_is_bottom, outs) && return _cpp_define_function!(sub, Union{}, true, params, sub.lines)
        result = length(outs) == 1 ? only(outs) : _cpp_tuple(outs)
        _cpp_line!(sub, "return " * result.code * ";")
        _cpp_define_function!(sub, result.T, result.owned, params, sub.lines; returned = outs)
    end
    _cpp_called(ctx, called, _CppValue[(a for a in args if a isa _CppValue)..., last.(captured)...])
end
# The function's definition among the helpers. Its error returns are its
# result type's default value, as an inline lambda's are.
function _cpp_define_function!(ctx, T, owned, params, lines; fresh = false, built = false, returned = ())
    (; writes, copies, shares, forwarded) = _cpp_function_views(ctx, params, returned)
    type = _cpp_result_type(ctx, T, owned)
    returned = type == "void" ? "" : type * "{}"
    body = join("  " .* _cpp_with_rule_slots([_cpp_error_check(returned); lines]), "\n")
    body = replace(body, "__RK_CPP_ERROR_RETURN__" => returned)
    helpers = ctx.helpers
    name = _cpp_shared_helper!(ctx, "static $type rk_helper(" * join(params, ", ") * ") {\n" * body * "\n}\n")
    helpers.functions[length(helpers.definitions)] = name
    _cpp_may_allocate(ctx, lines) && push!(helpers.allocating, name)
    (; name, T, owned, fresh, built, writes, copies, shares, forwarded)
end
# A call reads each argument once: a local holding storage alone stops
# expiring there (`_cpp_pass_storage!`), and the function the signature chose
# may take that storage. C++ leaves the order of a call's arguments open, and
# Julia evaluates them in order: where two or more of them reach the context
# (they may allocate, store or set the error), a lambda evaluates them in
# order first. The call stays an expression, so it stays lazy in a
# conditional's arm.
function _cpp_called(ctx, called, parameters)
    _each(p -> delete!(ctx.ownership.expiring, p.code), parameters)
    _cpp_check_written_arguments(ctx, called, parameters)
    codes = String[p.code for p in parameters]
    effects = findall(_cpp_may_set_error, codes)
    child = nothing
    if length(effects) > 1
        child = _cpp_subcontext(ctx)
        for i in effects
            name = _cpp_name!(child, :argument)
            _cpp_line!(child, "auto " * name * " = " * codes[i] * ";")
            codes[i] = name
        end
    end
    code = called.name * "(" * join(["rk_context"; codes], ", ") * ")"
    if child !== nothing
        _cpp_line!(child, called.T === Union{} ? code * ";" : "return " * code * ";")
        code = _cpp_wrap(ctx, child.lines, called.T; owned = called.owned)
    end
    _cpp_note_called!(ctx, called, parameters, code)
    # A function returning `nothing` runs for its effects (`_cpp_lambda`).
    called.T === Nothing && return _cpp_effects!(ctx, _CppValue(code, Nothing))
    called.fresh && push!(ctx.ownership.fresh, code)
    called.built && push!(ctx.ownership.built, code)
    if called.forwarded !== nothing
        # Forward a known binding only. Repeating the same call text with
        # an allocating argument evaluates that argument afresh each time.
        origin = _cpp_array_origin(ctx, parameters[called.forwarded].code)
        origin === nothing || (ctx.ownership.views.origins[code] = origin)
    end
    _CppValue(code, called.T, called.owned)
end
# Only storage passes, so a scalar's call is one signature however it is read.
_cpp_holds_alone(ctx, v::_CppValue) = _cpp_has_array(v.T) && !_cpp_lazy_range(v.T) &&
    (v.code in ctx.ownership.fresh || v.code in ctx.ownership.expiring)
# The C++ parameter of a numerical argument: its portable storage type. A
# value whose C++ code is no ordinary value of that type (a scan's history
# prefix, a view of a slice, an empty `nothing`) has none.
function _cpp_parameter_type(ctx, v::_CppValue)
    isempty(v.code) && return nothing
    _cpp_textual(v.T) && return _cpp_backend_type(ctx, String)
    _cpp_parameter_representable(v.T) || return nothing
    _cpp_result_type(ctx, v.T, v.owned)
end
_cpp_parameter_representable(T) =
    (_cpp_label(T) || _cpp_label_column(T)) && _cpp_parameter_representable(_cpp_label_storage(T)) ||
    T in _CPP_SCALAR_TYPES || T === Vector{String} || T === Vector{Symbol} ||
    T === UnitRange{Int64} || T === Base.OneTo{Int64} || T === _CppStepRange || _cpp_exception_info(T) !== nothing ||
    ((T <: Vector || T <: Matrix) && isconcretetype(T) && eltype(T) in _CPP_SCALAR_TYPES) || _cpp_is_cube(T) ||
    (T <: Union{Tuple,NamedTuple} && isconcretetype(T) && all(_cpp_parameter_representable, fieldtypes(T))) ||
    (_record_struct(T) && all(F -> F === Nothing || _cpp_parameter_representable(F), _cpp_record_types(T)))
# One number per distinct body, found by the body object first; bodies equal
# in value and in the type of every literal (`_CppEqual`) share it.
_cpp_body_id!(ctx, body) = get!(ctx.helpers.bodies, body) do
    get!(ctx.helpers.shapes, _CppEqual(body), length(ctx.helpers.shapes) + 1)
end
# A plan or kernel keyed by the object itself.
struct _CppSame
    x::Any
end
Base.:(==)(a::_CppSame, b::_CppSame) = a.x === b.x
Base.hash(a::_CppSame, h::UInt) = hash(objectid(a.x), h)
# Bodies, captures and constant arguments keyed by value, the same object found
# without comparing its contents (bound data is compared once per new object).
# Equal values must also have equal types, element by element: `isequal` holds
# for `0`, `false` and `0.0`, in an expression's literals and in a tuple's
# elements too, but each lowers to a C++ value of its own type, so a body or
# constant argument that differs only so must not reuse another's function
# (snag `cpp-conditional-9ae31fcc`: the normal law's `0.0` arm took the
# function of a body `0` and its `Int64` result). Values equal so are
# `isequal`, so their hashes agree.
struct _CppEqual
    x::Any
end
Base.:(==)(a::_CppEqual, b::_CppEqual) = a.x === b.x || _cpp_same_value(a.x, b.x)
Base.hash(a::_CppEqual, h::UInt) = _cpp_hash(a.x, h)
# The hash that agrees with `_cpp_same_value`, over the same parts. A function
# written in source hashes here by its body, not through a `Base.hash` method:
# such a method on a subtype of `Function` answers some calls of `hash` with a
# `Function` or an untyped value, so loading RK would invalidate every package's
# cached code with such a call, Enzyme's and GPUCompiler's above all.
_cpp_hash(x, h::UInt) = hash(x, h)
_cpp_hash(x::Expr, h::UInt) = _cpp_hash_each(x.args, hash(x.head, h))
_cpp_hash(x::QuoteNode, h::UInt) = _cpp_hash(x.value, hash(:quote, h))
_cpp_hash(x::Union{Tuple,NamedTuple}, h::UInt) = _cpp_hash_each(x, h)
_cpp_hash(x::AbstractArray, h::UInt) = isbitstype(eltype(x)) ? hash(x, h) : _cpp_hash_each(x, hash(size(x), h))
function _cpp_hash_each(xs, h::UInt)
    for x in xs
        h = _cpp_hash(x, h)::UInt
    end
    h
end
_cpp_same_value(a, b) = typeof(a) === typeof(b) && _cpp_same_typed(a, b)
_cpp_same_typed(a::Expr, b::Expr) = a.head === b.head && length(a.args) == length(b.args) &&
    all(i -> _cpp_same_value(a.args[i], b.args[i]), eachindex(a.args))
_cpp_same_typed(a::QuoteNode, b::QuoteNode) = _cpp_same_value(a.value, b.value)
_cpp_same_typed(a::Union{Tuple,NamedTuple}, b) = all(i -> _cpp_same_value(a[i], b[i]), 1:length(a))
# An array of one bits type holds only that type: bound data compares as before.
_cpp_same_typed(a::AbstractArray, b) = isbitstype(eltype(a)) ? isequal(a, b) :
    size(a) == size(b) && all(i -> _cpp_same_value(a[i], b[i]), eachindex(a, b))
_cpp_same_typed(a, b) = isequal(a, b)
# Storage that only one name holds passes from name to name. Where `from` is
# a fresh allocation, or an expiring local read for the last time, and `to` is
# read once (`last`), `to` takes the storage; a later `copy` of it is then the
# storage itself (`_cpp_call`). Any read of an expiring local ends its
# expiry, so a stale mark cannot outlive the read the analysis counted.
# A record's field `i` can expire on its own: its code `std::get<i-1>(name)`
# (`_cpp_field_code`) is then marked, while the record is read field by field
# (`_CppLastReads`). `fields` are the fields of `to` read once each: each
# takes its storage where `from` holds the whole record alone or that field
# of it expires. Other fields of `from` keep their marks for their own reads.
function _cpp_pass_storage!(ctx, from, to, last, fields = ())
    _cpp_is_portable(ctx) || return nothing
    marks = ctx.ownership
    passed = from in marks.fresh || from in marks.expiring
    delete!(marks.expiring, from)
    passed && last && push!(marks.expiring, to)
    for i in fields
        field = _cpp_field_code(from, i)
        (passed || field in marks.expiring) && push!(marks.expiring, _cpp_field_code(to, i))
        delete!(marks.expiring, field)
    end
    nothing
end
_cpp_end_expiry!(ctx, value) = (value isa _CppValue && delete!(ctx.ownership.expiring, value.code); nothing)
# Storage that only `from` holds passes to `to`, whose every remaining read
# lies in one dotted expression (`_CppLastReads`): that expression alone may
# write it (`_cpp_dotted_writable`).
function _cpp_pass_dotted!(ctx, from, to)
    _cpp_is_portable(ctx) || return nothing
    marks = ctx.ownership
    passed = from in marks.fresh || from in marks.expiring
    delete!(marks.expiring, from)
    passed && push!(marks.dotted, to)
    nothing
end
_cpp_field_code(code, i) = "std::get<$(i-1)>($code)"
# A read of a whole record by a reader that does not say which fields it reads
# ends every field's expiry.
function _cpp_end_field_expiry!(ctx, value)
    value isa _CppValue && _cpp_is_record(value.T) || return nothing
    for i in eachindex(_cpp_record_types(value.T))
        delete!(ctx.ownership.expiring, _cpp_field_code(value.code, i))
    end
    nothing
end
# The fields at `indices` of `value` whose storage it hands over: all of them
# where it holds the record alone, otherwise those whose own mark expires.
_cpp_held_fields(ctx, value::_CppValue, indices) =
    Tuple(i for i in indices if _cpp_holds_alone(ctx, value) ||
                                _cpp_field_code(value.code, i) in ctx.ownership.expiring)
# Consumes the marks of the fields of `value` a reader takes (`taken`, or
# every field when the reader reads it whole, `taken === nothing`).
function _cpp_take_fields!(ctx, value, taken)
    taken === nothing && return _cpp_end_field_expiry!(ctx, value)
    _each(i -> delete!(ctx.ownership.expiring, _cpp_field_code(value.code, i)), taken)
    nothing
end

# How a body reads each of its names, as far as storage only that name holds
# may pass on at a read (`_cpp_last_reads`):
# - `whole`: a parameter read once and outside any loop or function, or a
#   local assigned once, as a statement, then read once in the same loop body
#   or function as that assignment.
# - `elements`: the same, except that element accesses `x[…]` (reads, or the
#   targets of writes) come between the assignment and that read, outside any
#   nested function, generator or comprehension. An element access of an
#   array of numbers copies what it reads (an element, a slice `_cpp_slice` or
#   a gather `_cpp_gather`), so no other name holds its storage then
#   (`_cpp_reads_last`).
# - `fields`: a parameter, or a local assigned once, read only field by field
#   in its own loop body or function, each field once, its fields: `x[k]` with
#   a literal `k`, `x.name`, or the argument of a call whose callee reads only
#   known fields of it (`_cpp_callee_field_keys`).
# - `sole`: the names no other name can come to hold an element of before their
#   last read (`_cpp_sole_elements`), each with the callees of its header reads.
# - `dotted`: a parameter, or a local assigned once, whose every read (after
#   that assignment) lies in one dotted expression of its own loop body or
#   function, outside any nested function, generator or comprehension, at
#   least one of them an operand of the expression's loop: `z` in
#   `z .- logsumexp(z)`. Its other reads run before that loop. The expression,
#   by identity (`_cpp_dotted_writable`).
# - `stores`: the dotted assignments into a name that no other name can have
#   come to share its storage with (`_cpp_alone_stores`), by identity, each
#   with the callees whose calls read that name whole.
# - `rounds`: the names that a `while true` loop assigns and that are read after
#   it (`_cpp_read_after_rounds`).
struct _CppLastReads
    whole::Set{Symbol}
    elements::Set{Symbol}
    fields::Dict{Symbol,Vector{Any}}
    sole::Dict{Symbol,Vector{Any}}
    assigned_once::Set{Symbol}
    dotted::Dict{Symbol,Any}
    stores::IdDict{Any,Vector{Any}}
    rounds::Set{Symbol}
end
_CppLastReads(sole = Dict{Symbol,Vector{Any}}(), stores = IdDict{Any,Vector{Any}}(), rounds = Set{Symbol}()) =
    _CppLastReads(Set{Symbol}(), Set{Symbol}(), Dict{Symbol,Vector{Any}}(), sole, Set{Symbol}(), Dict{Symbol,Any}(), stores,
                  rounds)
const _CPP_NO_LAST_READS = _CppLastReads()
const _CPP_LAST_READS_KEY = gensym(:cpp_last_reads)
_cpp_last_read_names(ctx) = get(ctx.locals, _CPP_LAST_READS_KEY, _CPP_NO_LAST_READS)
# Whether the one read of `name`, a value of type `T`, is the last use of its
# storage. A vector its dotted expression may write instead keeps it for that
# expression (`_cpp_reads_dotted`).
_cpp_reads_last(reads::_CppLastReads, name, T) = !_cpp_reads_dotted(reads, name, T) &&
    (name in reads.whole || (name in reads.elements && _cpp_elements_copy(T)))
# Whether `name`, a value of type `T`, ends in a dotted expression whose loop
# may write its result over it: a vector of numbers.
_cpp_reads_dotted(reads::_CppLastReads, name, T) = haskey(reads.dotted, name) &&
    T isa Type && T <: Vector && eltype(T) in _CPP_SCALAR_TYPES
_cpp_elements_copy(T) = T isa Type && T <: AbstractArray && !(T <: AbstractRange) &&
    eltype(T) in _CPP_SCALAR_TYPES
# The positions of the fields of a `T` that `keys` name and that hold storage,
# or none where a key names no field of it.
function _cpp_field_indices(T, keys)
    (keys === nothing || isempty(keys) || !(T isa Type && T <: Union{Tuple,NamedTuple})) && return ()
    indices = Int[]
    for key in keys
        i = key isa Integer ? Int(key) : T <: NamedTuple ? findfirst(==(key), fieldnames(T)) : nothing
        i isa Int && 1 <= i <= fieldcount(T) || return ()
        F = fieldtype(T, i)
        _cpp_has_array(F) && !_cpp_lazy_range(F) && push!(indices, i)
    end
    Tuple(indices)
end
_cpp_field_indices(reads::_CppLastReads, name, T) = _cpp_field_indices(T, get(reads.fields, name, nothing))
# Constructs whose body may run more than once for one value of a name read in it.
const _CPP_REPEATED_HEADS = (:for, :while, :function, :(->), :do, :generator, :comprehension,
                             :typed_comprehension, :flatten)
# How `body` reads its names (`_CppLastReads`). Every occurrence of a name
# but its assignments and the accesses above counts as a read. A declaration
# (`local buf`, as a called kernel's spliced body declares its names before it
# assigns them: `_kernel_own_locals`) reads nothing. A declared-type check (`_cpp_type_check`) reads no runtime value,
# and a keyword's or named tuple field's name is no read of a local: neither
# is counted. `callee_fields(f, j)` names the fields of its `j`-th argument a
# call of `f` reads, or `nothing`.
function _cpp_last_reads(body, params, callee_fields = nothing)
    # Each use of a name, in the body's order: its kind (`:assign`, `:read`,
    # `:element` or `:call`), its loop body or function, whether a nested
    # function, generator or comprehension holds it, and its key (a field, or
    # the call's callee and argument position).
    seen = Dict{Symbol,Vector{Tuple{Symbol,Any,Bool,Any}}}()
    # Alongside each use: the outermost dotted expression holding it, or
    # `nothing`, and whether it is an operand of that expression's loop.
    dotted_uses = Dict{Symbol,Vector{Tuple{Any,Bool}}}()
    dotted = Ref{Any}(nothing)
    operand = Ref(false)
    # How often each dotted expression is visited: one that the body holds
    # twice, as the same object, is not one read.
    visits = IdDict{Any,Int}()
    function note!(name, kind, region, nested, key = nothing)
        push!(get!(Vector{Tuple{Symbol,Any,Bool,Any}}, seen, name), (kind, region, nested, key))
        push!(get!(Vector{Tuple{Any,Bool}}, dotted_uses, name), (dotted[], operand[]))
    end
    # The operands of a broadcast tree: a name is read at the loop's index, a
    # nested broadcast is part of the same loop, and anything else runs first.
    function operands(ex, region, nested)
        if _cpp_is_broadcasted(ex)
            visit(ex.args[2], region, nested)
            for x in @view ex.args[3:end]
                if x isa Symbol
                    operand[] = true
                    note!(x, :read, region, nested)
                    operand[] = false
                else
                    operands(x, region, nested)
                end
            end
        else
            visit(ex, region, nested)
        end
    end
    function statement(ex, region, nested)
        if ex isa Expr && ex.head === :(=)
            target = ex.args[1]
            target isa Expr && target.head === :(::) && (visit(target.args[2], region, nested); target = target.args[1])
            if target isa Symbol
                visit(ex.args[2], region, nested)
                return note!(target, :assign, region, nested)
            end
            # Destructuring `(a, b) = x` assigns each name a field of `x`.
            if target isa Expr && target.head === :tuple && all(x -> x isa Symbol, target.args)
                visit(ex.args[2], region, nested)
                return _each(x -> note!(x, :assign, region, nested), target.args)
            end
        end
        visit(ex, region, nested)
    end
    function visit(ex, region, nested)
        ex isa Symbol && return note!(ex, :read, region, nested)
        ex isa Expr && !_cpp_type_check(ex) || return
        if dotted[] === nothing && _cpp_is_materialized(ex)
            visits[ex] = get(visits, ex, 0) + 1
            dotted[] = ex
            try
                operands(ex.args[2], region, nested)
            finally
                dotted[] = nothing
            end
            return
        end
        if ex.head in _CPP_REPEATED_HEADS
            region = ex
            nested |= !(ex.head in (:for, :while))
        end
        if ex.head === :block
            _each(x -> statement(x, region, nested), ex.args)
        elseif ex.head === :local
            for x in ex.args
                x isa Symbol || (Meta.isexpr(x, :(::)) ? visit(x.args[2], region, nested) : statement(x, region, nested))
            end
        elseif ex.head === :let
            header = ex.args[1]
            header isa Expr && header.head === :block ?
                _each(x -> statement(x, region, nested), header.args) : statement(header, region, nested)
            _each(x -> visit(x, region, nested), ex.args[2:end])
        elseif ex.head === :kw
            # A keyword's name is not a read of a local of that name.
            _each(x -> visit(x, region, nested), ex.args[2:end])
        elseif ex.head === :tuple
            # Nor is a named tuple's field name: `(positions = p,)` reads `p`.
            for x in ex.args
                x isa Expr && x.head === :(=) && x.args[1] isa Symbol ?
                    visit(x.args[2], region, nested) : visit(x, region, nested)
            end
        elseif ex.head === :ref && length(ex.args) >= 2 && ex.args[1] isa Symbol
            key = length(ex.args) == 2 && ex.args[2] isa Integer ? Int(ex.args[2]) : nothing
            note!(ex.args[1], :element, region, nested, key)
            _each(x -> visit(x, region, nested), ex.args[2:end])
        elseif ex.head === :. && length(ex.args) == 2 && ex.args[1] isa Symbol &&
               ex.args[2] isa QuoteNode && ex.args[2].value isa Symbol
            note!(ex.args[1], :element, region, nested, ex.args[2].value)
        elseif callee_fields !== nothing && ex.head === :call && length(ex.args) >= 2 &&
               !any(x -> x isa Expr && x.head in (:parameters, :kw, :...), ex.args[2:end])
            visit(ex.args[1], region, nested)
            for (j, x) in enumerate(ex.args[2:end])
                x isa Symbol ? note!(x, :call, region, nested, (ex.args[1], j)) : visit(x, region, nested)
            end
        else
            _each(x -> visit(x, region, nested), ex.args)
        end
    end
    statement(body, nothing, false)
    # A callee is a name no parameter or assignment of the body rebinds.
    shadowed(f) = f isa Symbol && (f in params || any(u -> u[1] === :assign, get(seen, f, ())))
    keys_of(use) = use[1] === :element ? (use[4] === nothing ? nothing : Any[use[4]]) :
        shadowed(use[4][1]) ? nothing : callee_fields(use[4]...)
    reads = _CppLastReads(_cpp_sole_elements(body, params), _cpp_alone_stores(body, params), _cpp_read_after_rounds(body))
    for (name, uses) in seen
        marks = dotted_uses[name]
        if name in params
            region = nothing
            any(u -> u[1] === :assign, uses) && continue
        else
            length(uses) >= 2 && uses[1][1] === :assign && count(u -> u[1] === :assign, uses) == 1 || continue
            push!(reads.assigned_once, name)
            region = uses[1][2]
            uses = uses[2:end]
            marks = marks[2:end]
        end
        expression = first(marks)[1]
        if expression !== nothing && visits[expression] == 1 && all(m -> m[1] === expression, marks) &&
           any(m -> m[2], marks) && all(u -> u[2] === region && !u[3], uses)
            reads.dotted[name] = expression
        end
        last = uses[end]
        if last[1] in (:read, :call) && last[2] === region
            length(uses) == 1 ? push!(reads.whole, name) :
                all(u -> u[1] === :element && !u[3], @view(uses[1:end-1])) && push!(reads.elements, name)
        end
        all(u -> u[1] in (:element, :call) && u[2] === region, uses) || continue
        fields = Any[]
        for use in uses
            keys = keys_of(use)
            keys === nothing && (fields = nothing; break)
            append!(fields, keys)
        end
        fields !== nothing && allunique(fields) &&
            (all(k -> k isa Integer, fields) || all(k -> k isa Symbol, fields)) &&
            (reads.fields[name] = fields)
    end
    reads
end
# Whether `ex` is a `while true` loop: its body runs at least once, and nothing
# but a `break`, a `return` or an error ends it.
_cpp_is_endless(ex) = Meta.isexpr(ex, :while, 2) && ex.args[1] === true
_cpp_has_endless(ex) = ex isa Expr && (_cpp_is_endless(ex) || any(_cpp_has_endless, ex.args))
# The names that a `while true` loop of `body` assigns and that `body` may read
# after that loop, before a statement of the same block assigns them anew. A name
# that merely shadows one counts too.
function _cpp_read_after_rounds(body)
    found = Set{Symbol}()
    _cpp_has_endless(body) || return found
    # The names that the loops so far assigned.
    made = Set{Symbol}()
    function visit(ex)
        ex isa Symbol && (ex in made && push!(found, ex); return)
        ex isa Expr && !(ex.head in (:quote, :inert)) || return
        if ex.head === :block
            _each(visit, ex.args)
        elseif ex.head === :local
            _each(x -> x isa Symbol || visit(x), ex.args)
        elseif ex.head === :(=)
            target = ex.args[1]
            visit(ex.args[2])
            target isa Symbol || Meta.isexpr(target, :(::)) || Meta.isexpr(target, :tuple) &&
                all(x -> x isa Symbol, target.args) ? setdiff!(made, _cpp_local_names(target)) : visit(target)
        else
            # Each part may run on some paths only, or any number of times.
            for x in ex.args
                before = copy(made)
                visit(x)
                union!(made, before)
            end
            _cpp_is_endless(ex) && _cpp_bound_names!(made, ex.args[2])
        end
        nothing
    end
    visit(body)
    found
end
# The callees of a header read: each reads an array's extents, never an entry
# or an element of it.
const _CPP_HEADER_CALLEES = (length, isempty, eachindex, firstindex, lastindex, axes, size)
_cpp_header_name(f, callees = _CPP_HEADER_CALLEES) = f isa Symbol ? any(g -> nameof(g) === f, callees) :
    f isa GlobalRef ? _cpp_header_name(f.name, callees) : f isa QuoteNode ? _cpp_header_name(f.value, callees) :
    any(g -> g === f, callees)
# Whether a header callee as a source names it (`_cpp_header_name`) is one of
# those functions where `ctx` translates it: a local or a capture may shadow it.
function _cpp_header_callee(ctx, f, callees = _CPP_HEADER_CALLEES)
    f isa QuoteNode && (f = f.value)
    callee = if f isa GlobalRef
        isdefined(f.mod, f.name) ? getglobal(f.mod, f.name) : nothing
    elseif f isa Symbol
        haskey(ctx.locals, f) ? nothing :
            ctx.captures !== nothing && hasproperty(ctx.captures, f) ? getproperty(ctx.captures, f) :
            isdefined(ctx.source_module, f) ? getglobal(ctx.source_module, f) : nothing
    else
        f
    end
    any(g -> g === callee, callees)
end
_cpp_assignment_head(head) = head isa Symbol && endswith(String(head), "=")
_cpp_dotted_assignment_head(head) = _cpp_assignment_head(head) && startswith(String(head), ".")
# The names of `body`, a source body with parameters `params`, that no other
# name can come to hold an element of before their last read, so that a write
# into one of their elements reaches no other name (`_cpp_element_target`).
# Each maps to the callees its header reads name, which translation resolves
# (`_cpp_header_callee`). Such a name is assigned once, as a statement, and
# its body writes into one of its elements, outside any nested function,
# generator or comprehension: an entry, `x[i][J...] = v` (or `op=`, `.=`,
# `.op=`), or a whole element, `x[i] .= v`. Its other uses read an entry
# `x[i][J...]`, or the extents of `x` or `x[i]` (`length(x[i])`, the callees
# of `_CPP_HEADER_CALLEES`), anywhere; and its last use may read it whole, in
# the loop body or function of its assignment. No use reads an element `x[i]`
# as a value, which a name could then hold: Julia's would be the element
# itself, where the translation may store a copy (`_cpp_stored`).
function _cpp_sole_elements(body, params)
    # Each use of a name, in the body's order: its kind (`:assign`, `:write`,
    # `:entry`, `:header`, `:whole` or `:other`) and its loop body or function.
    seen = Dict{Symbol,Vector{Tuple{Symbol,Any}}}()
    callees = Dict{Symbol,Vector{Any}}()
    note!(name, kind, region) = push!(get!(Vector{Tuple{Symbol,Any}}, seen, name), (kind, region))
    element(ex) = Meta.isexpr(ex, :ref, 2) && ex.args[1] isa Symbol
    entry(ex) = Meta.isexpr(ex, :ref) && length(ex.args) >= 2 && element(ex.args[1])
    # The index expressions of an element or an entry, read in order.
    indices(ex, region, nested) = _each(x -> visit(x, region, nested), @view ex.args[2:end])
    function statement(ex, region, nested)
        ex = _cpp_unwrapped(ex)
        if Meta.isexpr(ex, :local)
            return _each(x -> x isa Symbol || statement(x, region, nested), ex.args)
        elseif Meta.isexpr(ex, :(=)) && !Meta.isexpr(ex.args[1], (:call, :where))
            target = ex.args[1]
            Meta.isexpr(target, :(::)) && (visit(target.args[2], region, nested); target = target.args[1])
            if target isa Symbol
                visit(ex.args[2], region, nested)
                return note!(target, :assign, region)
            end
        end
        visit(ex, region, nested)
    end
    function visit(ex, region, nested)
        ex = _cpp_unwrapped(ex)
        ex isa Symbol && return note!(ex, :whole, region)
        ex isa Expr && !_cpp_type_check(ex) || return
        head = ex.head
        # A function a body defines may run after any later statement.
        if head in _CPP_REPEATED_HEADS || head === :(=) && Meta.isexpr(ex.args[1], (:call, :where))
            region = ex
            nested |= !(head in (:for, :while))
        end
        if head === :block
            _each(x -> statement(x, region, nested), ex.args)
        elseif head === :let
            header = ex.args[1]
            Meta.isexpr(header, :block) ? _each(x -> statement(x, region, nested), header.args) :
                statement(header, region, nested)
            _each(x -> visit(x, region, nested), @view ex.args[2:end])
        elseif head === :kw
            _each(x -> visit(x, region, nested), @view ex.args[2:end])
        elseif head === :tuple
            for x in ex.args
                Meta.isexpr(x, :(=)) && x.args[1] isa Symbol ? visit(x.args[2], region, nested) :
                    visit(x, region, nested)
            end
        elseif _cpp_assignment_head(head) && length(ex.args) == 2 &&
               (entry(ex.args[1]) || _cpp_dotted_assignment_head(head) && element(ex.args[1]))
            # A write into an element, after its right-hand side, as Julia
            # evaluates it.
            target = ex.args[1]
            visit(ex.args[2], region, nested)
            whole = entry(target) ? target.args[1] : target
            note!(whole.args[1], nested ? :other : :write, region)
            indices(whole, region, nested)
            target === whole || indices(target, region, nested)
        elseif entry(ex)
            note!(ex.args[1].args[1], :entry, region)
            indices(ex.args[1], region, nested)
            indices(ex, region, nested)
        elseif head === :call && length(ex.args) in (2, 3) && _cpp_header_name(ex.args[1]) &&
               (ex.args[2] isa Symbol || element(ex.args[2]))
            x = ex.args[2]
            name = x isa Symbol ? x : x.args[1]
            note!(name, :header, region)
            push!(get!(Vector{Any}, callees, name), ex.args[1])
            x isa Symbol || indices(x, region, nested)
            length(ex.args) == 3 && visit(ex.args[3], region, nested)
        elseif element(ex)
            note!(ex.args[1], :other, region)
            indices(ex, region, nested)
        else
            _each(x -> visit(x, region, nested), ex.args)
        end
    end
    statement(body, nothing, false)
    sole = Dict{Symbol,Vector{Any}}()
    for (name, uses) in seen
        name in params && continue
        first(uses)[1] === :assign && count(u -> u[1] === :assign, uses) == 1 || continue
        region = first(uses)[2]
        rest = @view uses[2:end]
        any(u -> u[1] === :write, rest) || continue
        kept = u -> u[1] in (:write, :entry, :header)
        last = rest[end]
        all(kept, @view rest[1:end-1]) && (kept(last) || last[1] === :whole && last[2] === region) || continue
        sole[name] = get(callees, name, Any[])
    end
    sole
end
# The callees whose call `f(y)` reads an array of numbers and keeps none of its
# storage: it gives a number or extents.
const _CPP_NUMBER_CALLEES = (_CPP_HEADER_CALLEES..., sum, prod, maximum, minimum)
# The dotted assignments `y .= x` and `y .op= x` of `body`, a source body with
# parameters `params`, that find the storage of `y` held by `y` alone if `y` was
# given it alone: a parameter never assigned, or a local assigned once, as a
# statement. Before such a store, and anywhere in a loop that repeats it for the
# same `y`, the body uses `y` only in ways that hand its storage to nothing:
# entries and slices `y[…]`, which copy numbers, other dotted assignments into
# it, operands of a dotted expression's loop, and calls of
# `_CPP_NUMBER_CALLEES`. Every other use, one in a nested function too, may.
# Each store maps to those callees, which translation resolves
# (`_cpp_header_callee`).
function _cpp_alone_stores(body, params)
    # Each use of a name, in the body's order: its kind (`:assign`, `:keep`,
    # `:share`, or the store), its loops, the outermost first, and its callee.
    seen = Dict{Symbol,Vector{Tuple{Any,Vector{Any},Any}}}()
    visits = IdDict{Any,Int}()
    # The loops around a name's own declaration, `local y`.
    declared = Dict{Symbol,Vector{Any}}()
    note!(name, kind, loops, callee = nothing) = push!(get!(Vector{Tuple{Any,Vector{Any},Any}}, seen, name), (kind, loops, callee))
    function operands(ex, loops, nested)
        _cpp_is_broadcasted(ex) || return visit(ex, loops, nested)
        visit(ex.args[2], loops, nested)
        for x in @view ex.args[3:end]
            x isa Symbol ? note!(x, :keep, loops) : operands(x, loops, nested)
        end
    end
    # `used` tells whether anything can read the value of `ex`, which for a
    # dotted assignment is the array itself.
    function statement(ex, loops, nested, used)
        ex = _cpp_unwrapped(ex)
        if Meta.isexpr(ex, :local)
            for x in ex.args
                name = Meta.isexpr(x, :(::)) ? x.args[1] : x
                name isa Symbol ? get!(declared, name, loops) : statement(x, loops, nested, false)
            end
            return
        elseif Meta.isexpr(ex, :(=)) && !Meta.isexpr(ex.args[1], (:call, :where))
            target = ex.args[1]
            Meta.isexpr(target, :(::)) && (visit(target.args[2], loops, nested); target = target.args[1])
            if target isa Symbol
                visit(ex.args[2], loops, nested)
                return note!(target, nested ? :share : :assign, loops)
            end
        end
        visit(ex, loops, nested, used)
    end
    function visit(ex, loops, nested, used = true)
        ex = _cpp_unwrapped(ex)
        ex isa Symbol && return note!(ex, :share, loops)
        ex isa Expr && !_cpp_type_check(ex) || return
        head = ex.head
        if _cpp_is_materialized(ex)
            return operands(ex.args[2], loops, nested)
        elseif _cpp_is_broadcast_assignment(ex) && ex.args[1] isa Symbol
            visits[ex] = get(visits, ex, 0) + 1
            operands(_cpp_unwrapped(_kernel_native_broadcasts(ex.args[2]; in_dotted = true)), loops, nested)
            note!(ex.args[1], nested ? :keep : ex, loops)
            return used && note!(ex.args[1], :share, loops)
        end
        if head in _CPP_REPEATED_HEADS || head === :(=) && Meta.isexpr(ex.args[1], (:call, :where))
            loops = Any[loops; ex]
            nested |= !(head in (:for, :while))
        end
        if head === :block
            _each(((i, x),) -> statement(x, loops, nested, used && i == lastindex(ex.args)), enumerate(ex.args))
        elseif head in (:for, :while)
            visit(ex.args[1], loops, nested)
            visit(ex.args[2], loops, nested, false)
        elseif head in (:if, :elseif)
            visit(ex.args[1], loops, nested)
            _each(x -> visit(x, loops, nested, used), @view ex.args[2:end])
        elseif head === :let
            header = ex.args[1]
            Meta.isexpr(header, :block) ? _each(x -> statement(x, loops, nested, false), header.args) :
                statement(header, loops, nested, false)
            _each(x -> visit(x, loops, nested, used), @view ex.args[2:end])
        elseif head === :kw
            _each(x -> visit(x, loops, nested), @view ex.args[2:end])
        elseif head === :tuple
            for x in ex.args
                Meta.isexpr(x, :(=)) && x.args[1] isa Symbol ? visit(x.args[2], loops, nested) :
                    visit(x, loops, nested)
            end
        elseif _cpp_dotted_assignment_head(head) && Meta.isexpr(ex.args[1], :ref) && ex.args[1].args[1] isa Symbol
            # Its value is a view of the array.
            _each(x -> visit(x, loops, nested), ex.args)
            used && note!(ex.args[1].args[1], :share, loops)
        elseif head === :ref && length(ex.args) >= 2 && ex.args[1] isa Symbol
            note!(ex.args[1], :keep, loops)
            _each(x -> visit(x, loops, nested), @view ex.args[2:end])
        elseif head === :call && length(ex.args) == 2 && ex.args[2] isa Symbol &&
               _cpp_header_name(ex.args[1], _CPP_NUMBER_CALLEES)
            note!(ex.args[2], :keep, loops, ex.args[1])
        else
            _each(x -> visit(x, loops, nested), ex.args)
        end
    end
    statement(body, Any[], false, true)
    stores = IdDict{Any,Vector{Any}}()
    for (name, uses) in seen
        # The loops around the one assignment give each pass a new array, unless
        # the name is declared outside them and keeps its array from pass to pass.
        around = Any[]
        if name in params
            any(u -> u[1] === :assign, uses) && continue
        else
            uses[1][1] === :assign && count(u -> u[1] === :assign, uses) == 1 || continue
            around = get(declared, name, uses[1][2])
        end
        for (i, (store, loops, _)) in enumerate(uses)
            store isa Expr && visits[store] == 1 || continue
            length(loops) >= length(around) && all(k -> loops[k] === around[k], eachindex(around)) || continue
            repeats = length(loops) > length(around) ? loops[length(around)+1] : nothing
            before = [u for (j, u) in enumerate(uses) if j < i || repeats !== nothing && any(l -> l === repeats, u[2])]
            any(u -> u[1] === :share, before) && continue
            stores[store] = Any[u[3] for u in before if u[3] !== nothing]
        end
    end
    stores
end
# A call of an authored type check, as a source holds it (`_input_check(check,
# x)` or the check object itself), which the C++ backend proves from types.
function _cpp_type_check(ex)
    ex.head === :call && !isempty(ex.args) || return false
    f = ex.args[1]
    f isa QuoteNode && (f = f.value)
    f isa GlobalRef && (f = isdefined(f.mod, f.name) ? getfield(f.mod, f.name) : nothing)
    f === _input_check || _authored_check(f)
end
# Whether `body` may assign `name` itself rather than an element, at any depth
# but a nested function's: a loop or conditional assigns an enclosing local.
function _cpp_rebinds(body, name)
    body isa Expr || return false
    body.head in (:function, :(->)) && return false
    body.head in (:(=), :(+=), :(-=), :(*=), :(/=)) && name in _cpp_local_names(body.args[1]) && return true
    any(x -> _cpp_rebinds(x, name), _assignment_children(body))
end
# Whether ownerships `a` and `b` of a `T` differ for an array it holds; a scalar's
# ownership means nothing.
_cpp_owned_differs(T, a, b) = _cpp_is_record(T) ?
    any(i -> _cpp_owned_differs(_cpp_record_type(T, i), _cpp_field_owned(a, i), _cpp_field_owned(b, i)),
        eachindex(_cpp_record_types(T))) :
    _cpp_has_array(T) && !_cpp_lazy_range(T) && a != b
_cpp_borrowed(T) = _cpp_common_owned(T, [false])
_cpp_storage_owned(ctx, v::_CppValue) = get(ctx.ownership.storage, v.code, v.owned)
function _cpp_set_owned!(ctx, name, owned)
    v = ctx.locals[name]
    _cpp_owned_differs(v.T, v.owned, owned) || return v
    get!(ctx.ownership.storage, v.code, v.owned)
    push!(ctx.ownership.changes, v.code)
    ctx.locals[name] = _CppValue(v.code, v.T, owned)
end
# The code storing `value` in the existing local `name`, whose storage has
# ownership `storage`. Owned storage receives a copy of a borrowed array, so no
# input is written through the local; the local's value is then borrowed, and
# writing it refuses as writing the input does. A borrowed local of the
# exception runtime, a view, cannot keep an owned array alive.
function _cpp_stored(ctx, name, storage, value)
    _cpp_owned_differs(value.T, storage, value.owned) || return value.code
    if _cpp_is_record(value.T)
        held = _cpp_name!(ctx, :stored)
        _cpp_line!(ctx, "auto " * held * " = " * value.code * ";")
        fields = (_cpp_stored(ctx, name, _cpp_field_owned(storage, i),
                              _CppValue("std::get<$(i-1)>($held)", _cpp_record_type(value.T, i), _cpp_field_owned(value.owned, i)))
                  for i in eachindex(_cpp_record_types(value.T)))
        return "std::make_tuple(" * join(fields, ", ") * ")"
    end
    if storage !== true
        _cpp_is_portable(ctx) && return value.code
        _cpp_error(ctx, "local `$name` holds a borrowed array and is assigned an owned one; ",
                   "the exception runtime has no C++ local for both yet")
    end
    (value.T <: AbstractMatrix || _cpp_is_qr_q(value.T)) && push!(ctx.features, :matrix)
    _cpp_is_cube(value.T) && push!(ctx.features, :matrix, :cube)
    "rk_cpp::copy(" * value.code * ")"
end
# Paths not merged one by one (a lambda's body, a let, a loop's iterations) may
# have changed the ownership of an existing local since `mark`: its value is
# borrowed after them. Returns whether any local was demoted, and pushes each
# one's name to `found`.
function _cpp_settle_owned!(ctx, mark, found = nothing)
    changed = Set(@view ctx.ownership.changes[mark+1:end])
    isempty(changed) && return false
    demoted = false
    for name in collect(keys(ctx.locals))
        v = ctx.locals[name]
        v isa _CppValue && v.code in changed || continue
        _cpp_owned_differs(v.T, v.owned, _cpp_borrowed(v.T)) || continue
        _cpp_set_owned!(ctx, name, _cpp_borrowed(v.T))
        found === nothing || push!(found, name)
        demoted = true
    end
    demoted
end
# After a conditional an existing local's value may be written only where every
# path that completes (`paths`, their locals) leaves it writable.
function _cpp_merge_owned!(ctx, paths)
    isempty(paths) && return
    for name in collect(keys(ctx.locals))
        v = ctx.locals[name]
        v isa _CppValue || continue
        values = [get(path, name, nothing) for path in paths]
        all(x -> x isa _CppValue && x.code == v.code, values) || continue
        _cpp_set_owned!(ctx, name, _cpp_common_owned(v.T, [x.owned for x in values]))
    end
end
function _cpp_bind!(ctx, name::Symbol, value::_CppValue)
    _cpp_check_grown_bind(ctx, name, value)
    if haskey(ctx.locals, name)
        old = _cpp_value(ctx, ctx.locals[name])
        old.T == value.T || _cpp_error(ctx, "local `$name` changes type from ", old.T, " to ", value.T)
        _cpp_is_nothing(value) && return old
        ctx.locals[name] isa _CppValue || (_cpp_line!(ctx, old.code * " = " * value.code * ";"); return old)
        storage = _cpp_storage_owned(ctx, old)
        stored = _cpp_note_assigned!(ctx, name, old, value, _cpp_stored(ctx, name, storage, value))
        _cpp_line!(ctx, old.code * " = " * stored * ";")
        _cpp_pass_storage!(ctx, value.code, old.code, false)
        return _cpp_set_owned!(ctx, name, _cpp_common_owned(old.T, (storage, value.owned)))
    end
    pending = get(ctx.pending, name, nothing)
    # A local holding `nothing` has no storage, in a conditional's arm too
    # (`_cpp_branch_close!`).
    if _cpp_is_nothing(value)
        delete!(ctx.pending, name)
        return ctx.locals[name] = value
    end
    if pending !== nothing
        # The first assignment on this path of a local the arms of an
        # enclosing conditional assign first: its storage, declared before
        # that conditional or here, is known once the conditional's arms are.
        value = _cpp_reassigned_view(ctx, name, value)
        local level = _cpp_branch_local!(ctx, name, pending; T = value.T, owned = value.owned)
        code = _cpp_branch_code(level)
        _cpp_line!(ctx, _cpp_branch_token('a', level) * code * " = " * value.code * ";")
        _cpp_note_arm!(ctx, code, value)
        delete!(ctx.pending, name)
        _cpp_pass_new_local!(ctx, name, value, code)
        return ctx.locals[name] = _CppValue(code, value.T, value.owned)
    end
    value = _cpp_reassigned_view(ctx, name, value)
    code = _cpp_name!(ctx, name)
    shared = _cpp_is_shared(ctx, value)
    _cpp_line!(ctx, (shared ? "auto& " : "auto ") * code * " = " * value.code * ";")
    shared || _cpp_note_own!(ctx, code, value)
    _cpp_pass_new_local!(ctx, name, value, code)
    _cpp_hold_elements!(ctx, name, value, code)
    ctx.locals[name] = _CppValue(code, value.T, value.owned)
end
# A new local `name` (C++ `code`) holding a fresh vector of fresh vectors,
# where its body's uses of it keep any other name from holding one of its
# elements (`_CppLastReads.sole`), is the only holder of those elements: a
# write into one reaches no other name (`_cpp_element_target`). It is assigned
# once, so no later assignment changes what it holds.
function _cpp_hold_elements!(ctx, name, value, code)
    value.owned === true && value.code in ctx.ownership.fresh_elements || return nothing
    callees = get(_cpp_last_read_names(ctx).sole, name, nothing)
    callees !== nothing && all(f -> _cpp_header_callee(ctx, f), callees) && push!(ctx.ownership.sole_elements, code)
    nothing
end
# An element `x[i]` of an owned local vector of numerical vectors, as the
# target of a write into it: where `x` is such a local, a handle that writes
# the element's entries; otherwise a refusal, as another name may hold the
# element, or the caller (an input's row, or a local's array kept as an
# element). `nothing` for any other target. The element is read as Julia
# reads it, before the write's indices; its storage is the call's own, held by
# no other name, which the runtime stores as a read-only view
# (`rk_cpp::writable`).
function _cpp_element_target(ctx, ex)
    _cpp_is_portable(ctx) && Meta.isexpr(ex, :ref, 2) && ex.args[1] isa Symbol || return nothing
    name = ex.args[1]
    held = get(ctx.locals, name, nothing)
    held isa _CppValue && held.owned === true && held.T <: Vector || return nothing
    E = eltype(held.T)
    E <: Vector && eltype(E) in _CPP_SCALAR_TYPES || return nothing
    held.code in ctx.ownership.sole_elements && haskey(_cpp_last_read_names(ctx).sole, name) ||
        _cpp_error(ctx, "writing into an element of `", _cpp_authored_name(name), "`, which another name may ",
                   "hold, is not translated yet; it is where `", _cpp_authored_name(name), "` is assigned once a ",
                   "comprehension of new vectors and no element is read whole, nor `", _cpp_authored_name(name),
                   "` before its last use")
    element = _cpp_value(ctx, _cpp_expr(ctx, ex))
    _cpp_is_bottom(element) && return element
    element.T === E || _cpp_error(ctx, "writing into `", _cpp_authored_name(name), "[…]`, a ", element.T,
                                  " rather than one of its elements, is not translated yet")
    handle = _cpp_name!(ctx, :element)
    _cpp_line!(ctx, "auto " * handle * " = rk_cpp::writable(" * element.code * ");")
    _CppValue(handle, E, true)
end
# A new local takes the storage its value holds alone where the body reads it
# last (`_CppLastReads`): whole, or field by field.
function _cpp_pass_new_local!(ctx, name, value, code)
    _cpp_holds_alone(ctx, value) && push!(ctx.ownership.alone, code)
    reads = _cpp_last_read_names(ctx)
    _cpp_reads_dotted(reads, name, value.T) && _cpp_pass_dotted!(ctx, value.code, code)
    _cpp_pass_storage!(ctx, value.code, code, _cpp_reads_last(reads, name, value.T),
                       _cpp_field_indices(reads, name, value.T))
end
# `value` once assigned to a local of type `T`, which converts it (`x::T = value`).
_cpp_assigned(ctx, @nospecialize(T), value) =
    _cpp_operand_type(value) <: T ? value : _cpp_call(ctx, T, Any[value])
# The target of `a[i] += v`, which is read and then written. Julia evaluates each
# index once, so one that calls a function is held in a local. Names, entries and
# plain arithmetic of them stay as written, which the bounds proof reads.
function _cpp_update_target!(ctx, lhs)
    Meta.isexpr(lhs, :ref) || return lhs
    indices = lhs.args[2:end]
    held = map(enumerate(indices)) do (d, index)
        _cpp_plain_index(ctx, index) && return index
        child = _cpp_subcontext(ctx)
        if _cpp_mentions(index, (:begin, :end))
            array = _cpp_value(ctx, _cpp_expr(ctx, lhs.args[1]))
            child.locals[:begin] = _cpp_literal(ctx, Int64(1))
            child.locals[:end] = _CppValue(length(indices) == 1 ? _cpp_array_length(array) :
                _cpp_array_extent(array, d), Int64)
        end
        value = _cpp_expr(child, index)
        append!(ctx.lines, child.lines)
        value isa _CppValue ? _cpp_argument!(ctx, value, false) : value
    end
    Expr(:ref, _cpp_update_target!(ctx, lhs.args[1]), held...)
end
_cpp_plain_index(ctx, ex) = !(ex isa Expr) || ex.head in (:ref, :.) && all(x -> _cpp_plain_index(ctx, x), ex.args) ||
    ex.head === :call && _cpp_global_operation(ctx, ex.args[1]) in (+, -, *, :, min, max, length, lastindex) &&
    all(x -> _cpp_plain_index(ctx, x), @view ex.args[2:end])

function _cpp_assign!(ctx, lhs, value)
    # A name bound to a type (`T = _rw_float(a, b)`, a stable form's float
    # type) is known while translating: later reads see the type, as they see
    # `eltype`'s, and no C++ local holds it. Keep a decided test through
    # a single assignment too. Julia lowers `test || x` to a temporary
    # read both as the condition and as the result when true.
    if lhs isa Symbol && !haskey(ctx.declarations, lhs) &&
       (value isa Type || ((value isa AbstractIrrational || _cpp_static_condition(value) !== nothing) &&
                           lhs in _cpp_last_read_names(ctx).assigned_once))
        ctx.locals[lhs] = value
        return value
    end
    lhs isa Symbol && value isa Function && return _cpp_bind_closure!(ctx, lhs, value)
    lhs isa Symbol && value isa _CppTransposed && return _cpp_bind_transposed!(ctx, lhs, value)
    lhs isa Symbol && value isa _CppSlices && return _cpp_bind_slices!(ctx, lhs, value)
    value = _cpp_value(ctx, value)
    _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
    if lhs isa Expr && lhs.head === :(::)
        T = _cpp_expr(ctx, lhs.args[2])
        T isa Type || _cpp_error(ctx, "local type annotation must resolve to a type")
        lhs = lhs.args[1]
        lhs isa Symbol || _cpp_error(ctx, "typed local target must be a name")
        _cpp_declare!(ctx, lhs, T)
    end
    if lhs isa Symbol && haskey(ctx.declarations, lhs)
        value = _cpp_assigned(ctx, ctx.declarations[lhs], value)
    end
    if !_cpp_is_portable(ctx) && lhs isa Symbol && _cpp_holds_array(value.T)
        held = _cpp_check_aliases(ctx, lhs, value)
        held === nothing || return held
    end
    lhs isa Symbol && _cpp_is_table(value.T) && any(pair -> first(pair) != lhs && last(pair) isa _CppValue &&
            last(pair).code == value.code, ctx.locals) && _cpp_error(ctx, "`", _cpp_authored_name(lhs),
        "` would be a second name of a `", value.T, "`, which only one name may hold; build a table of its own")
    lhs isa Symbol && return _cpp_bind!(ctx, lhs, value)
    if lhs isa Expr && lhs.head === :ref
        array = _cpp_element_target(ctx, lhs.args[1])
        if array === nothing
            array = _cpp_value(ctx, _cpp_expr(ctx, lhs.args[1]))
            array = _cpp_keep!(ctx, array, _cpp_operand_order(lhs.args), 1; read = true, written = true)
        elseif _cpp_is_bottom(array)
            return _cpp_bottom!(ctx, array)
        end
        _cpp_is_table(array.T) && length(lhs.args) == 2 &&
            return _cpp_table_set!(ctx, array, _cpp_expr(ctx, lhs.args[2]), value)
        _record_struct(array.T) && _cpp_error(ctx, "writing an entry of a `", array.T, "`, an immutable ",
                                             "record of its fields, is not translated")
        array.owned || _cpp_refuse_write(ctx, array)
        # A newly allocated element could escape through this store from an
        # inner loop or callee. Until those mutation roots are tracked, do
        # not emit a store whose element would be freed at that scope's end.
        _cpp_element_needs_alias(eltype(array.T)) && _cpp_error(ctx,
            "replacing an array element that contains arrays needs storage-escape tracking; not translated yet")
        _cpp_wrapper_write!(ctx, array)
        # A right-hand side in storage nothing else holds needs no copy before
        # a slice write (`_cpp_slice_store!`).
        fresh = value.code in ctx.ownership.fresh
        if array.T <: AbstractMatrix || _cpp_is_cube(array.T) || array.T <: AbstractVector && length(lhs.args) > 2
            array, indices = _cpp_matrix_indices(ctx, array, lhs.args[2:end])
            any(_cpp_is_slice_index, indices) && return _cpp_slice_store!(ctx, array, indices, value; fresh)
            indices = _cpp_scalar_indices(ctx, array, indices)
            value.T <: eltype(array.T) || (value = _cpp_call(ctx, eltype(array.T), Any[value]))
            _cpp_store!(ctx, array.code, join((_cpp_index(ctx, i) for i in indices), ", "), value.code)
            return value
        end
        length(lhs.args) == 2 || _cpp_error(ctx, "only vector indexed writes are translated yet")
        child = _cpp_subcontext(ctx)
        child.locals[:begin] = _cpp_literal(ctx, Int64(1))
        child.locals[:end] = _CppValue("rk_cpp::length(" * array.code * ")", Int64)
        position = _cpp_expr(child, lhs.args[2])
        if _cpp_is_slice_index(position)
            append!(ctx.lines, child.lines)
            return _cpp_slice_store!(ctx, array, Any[position], value; fresh)
        end
        # Julia's `setindex!` checks the index (`to_indices`) before it converts the value.
        if _cpp_is_optional_index(position)
            append!(ctx.lines, child.lines)
            empty!(child.lines)
            position = _cpp_present_index(ctx, position)
        end
        # The conversion is emitted before the index's code, as before slices.
        value.T <: eltype(array.T) || (value = _cpp_call(ctx, eltype(array.T), Any[value]))
        index = _cpp_index(child, position)
        append!(ctx.lines, child.lines)
        proof = _cpp_bounds_proof!(ctx, array, lhs.args[1], lhs.args[2])
        _cpp_store!(ctx, array.code, index, value.code; proof)
        return value
    elseif lhs isa Expr && lhs.head === :tuple
        name = _cpp_name!(ctx, :unpack)
        _cpp_line!(ctx, (_cpp_is_shared(ctx, value) ? "auto& " : "auto ") * name * " = " * value.code * ";")
        if !_cpp_is_record(value.T) && value.T <: AbstractVector
            # Each target binds its entry in order (`_cpp_destructure_element`).
            _cpp_pass_storage!(ctx, value.code, name, false)
            held = _CppValue(name, value.T, value.owned)
            for (i, target) in enumerate(lhs.args)
                _cpp_assign!(ctx, target, _cpp_destructure_element(ctx, held, i))
            end
            return held
        end
        _cpp_is_record(value.T) && !_record_struct(value.T) && length(lhs.args) <= length(_cpp_record_types(value.T)) ||
            _cpp_error(ctx, "destructuring ", length(lhs.args), " values from a ", value.T, " is not translated")
        # Each target reads its field once: a record held alone hands each
        # field's storage to its target (`_cpp_bind!`).
        _cpp_pass_storage!(ctx, value.code, name, false,
                           _cpp_field_indices(value.T, collect(1:length(lhs.args))))
        for (i, target) in enumerate(lhs.args)
            _cpp_assign!(ctx, target, _CppValue("std::get<$(i-1)>($name)", _cpp_record_type(value.T, i), _cpp_field_owned(value.owned, i)))
        end
        return value
    end
    _cpp_error(ctx, "unsupported assignment target `$lhs`")
end
function _cpp_declare!(ctx, name::Symbol, T)
    if haskey(ctx.declarations, name)
        T === Any && return nothing
        ctx.declarations[name] in (Any, T) || _cpp_error(ctx, "conflicting local declarations for `$name`")
    end
    ctx.declarations[name] = T
    nothing
end
function _cpp_local_names(body)
    names = Symbol[]
    function visit(ex)
        ex isa Symbol && (push!(names, ex); return)
        ex isa Expr || return
        if ex.head in (:(::), :(=))
            visit(ex.args[1])
        elseif ex.head === :tuple
            _each(visit, ex.args)
        end
    end
    visit(body)
    names
end
# The source constructs whose bodies have their own local scope.
const _CPP_SCOPE_HEADS = (:let, :for, :while, :function, :(->), :quote, :generator, :comprehension)
function _cpp_shadow_locals!(ctx, body; keep = Set{Symbol}())
    body isa Expr || return
    body.head in _CPP_SCOPE_HEADS && return
    if body.head === :local
        for declaration in body.args, name in _cpp_local_names(declaration)
            name in keep && continue
            _cpp_shadow!(ctx, name)
            delete!(ctx.declarations, name)
            delete!(ctx.unbound, name)
            delete!(ctx.pending, name)
        end
    end
    _each(x -> _cpp_shadow_locals!(ctx, x; keep), body.args)
    nothing
end
function _cpp_local_declaration!(ctx, declaration)
    if declaration isa Symbol
        _cpp_declare!(ctx, declaration, Any)
    elseif declaration isa Expr && declaration.head === :(::) && declaration.args[1] isa Symbol
        T = _cpp_expr(ctx, declaration.args[2])
        T isa Type || _cpp_error(ctx, "local type annotation must resolve to a type")
        _cpp_declare!(ctx, declaration.args[1], T)
    elseif declaration isa Expr && declaration.head === :(=)
        _cpp_local_declaration!(ctx, declaration.args[1])
    else
        _cpp_error(ctx, "unsupported local declaration `$declaration`")
    end
end
function _cpp_collect_declarations!(ctx, body)
    body isa Expr || return
    body.head in _CPP_SCOPE_HEADS && return
    if body.head === :local
        _each(x -> _cpp_local_declaration!(ctx, x), body.args)
    elseif body.head === :(=) && body.args[1] isa Expr && body.args[1].head === :(::)
        _cpp_local_declaration!(ctx, body.args[1])
    end
    _each(x -> _cpp_collect_declarations!(ctx, x), body.args)
    nothing
end
# The names a body assigns in its own scope, in source order. A conditional's
# arms open no scope, so Julia defines these after it; loop, let and function
# bodies keep theirs.
function _cpp_assigned_names!(names, ex)
    ex isa Expr || return names
    ex.head in _CPP_SCOPE_HEADS && return names
    targets = ex.head === :local ? ex.args :
        ex.head in (:(=), :(+=), :(-=), :(*=), :(/=)) ? ex.args[1:1] : ()
    for target in targets, name in _cpp_local_names(target)
        name in names || push!(names, name)
    end
    _each(x -> _cpp_assigned_names!(names, x), _assignment_children(ex))
    names
end
# The names that `ex` assigns and that are locals after it: those of its own
# scope, and those of the scopes around it that a `while true` loop in it assigns.
function _cpp_defined_names!(ctx, names, ex)
    _cpp_assigned_names!(names, ex)
    _cpp_round_names!(ctx, names, ex)
end
function _cpp_round_names!(ctx, names, ex)
    ex isa Expr || return names
    if _cpp_is_endless(ex)
        # A loop's body is a scope: what it assigns is its own unless a scope
        # around it has that local. One that nothing reads after the loop stays
        # in the body.
        own, read = _cpp_declared_locals!(Symbol[], ex.args[2]), _cpp_last_read_names(ctx).rounds
        for name in _cpp_defined_names!(ctx, Symbol[], ex.args[2])
            name in read && !(name in own) && !(name in names) &&
                any(table -> haskey(table, name), (ctx.locals, ctx.declarations, ctx.pending, ctx.unbound)) &&
                push!(names, name)
        end
    elseif !(ex.head in _CPP_SCOPE_HEADS)
        _each(x -> _cpp_round_names!(ctx, names, x), _assignment_children(ex))
    end
    names
end
# Whether a statement arm always leaves its block by `return`, `break` or
# `continue`; lowering finds the arms that always throw.
function _cpp_exits(ex)
    ex isa Expr || return false
    ex.head in (:return, :break, :continue) && return true
    ex.head === :block && return any(_cpp_exits, ex.args)
    ex.head in (:if, :elseif) && return length(ex.args) == 3 && _cpp_exits(ex.args[2]) && _cpp_exits(ex.args[3])
    false
end
# The storage of a local holding `T`. Portable values carry their ownership in
# their type, as a lambda's declared result does; the exception runtime has no
# recorded type for a borrowed array or a default value for an exception.
function _cpp_local_type(ctx, T, owned)
    T === Nothing && return nothing
    _cpp_is_portable(ctx) && return _cpp_portable_type(T, owned)
    _cpp_exception_info(T) === nothing || return nothing
    _cpp_has_array(T) && !_cpp_lazy_range(T) && owned !== true && return nothing
    _cpp_type(T)
end
# Julia's conditional opens no scope: a local first assigned in its arms is
# defined after it wherever an arm assigned it. When every completing arm of a
# conditional with two arms assigns such a local one type, the local is declared
# before the conditional, and the arms assign that storage as they assign an
# existing local. A local some completing path leaves unassigned (Julia's
# UndefVarError there) or types differently refuses where it is read after the
# conditional.
#
# Each arm is lowered once. Lowering the arms a first time only to learn these
# types lowered a conditional nested d deep 2^d times, and minted 50 names for
# every name the source kept (snag `cpp-name-quadrat-6ee3ae1a`). So the arms
# are lowered before the local's type is known, and its C++ name, its
# declaration and each first assignment of it are tokens that the finished
# source resolves in one pass (`_cpp_resolve_branch_locals`). A
# `_CppBranchLocal` is a conditional's local (`slot`), or one first assignment
# of it on a path through an arm; `parent` is the local of the nearest
# enclosing conditional whose arms assign it first. Each lives in the storage
# of the nearest enclosing one that has storage, when the two agree on type and
# ownership, so a declared local is assigned in place. Otherwise it has
# storage of its own: an `auto` local for an assignment, and a declaration
# before the conditional for a conditional's local that every completing arm
# assigns. When the arms disagree on an array's ownership, the declared local
# borrows, as before; an arm that assigned an owned array keeps it in a local of
# its own, writable there, and stores it in the declared one where it completes.
#
# A `while true` loop is such a conditional for the locals of the scopes around
# it that its body assigns first: its body runs at least once, and each `break`
# is where a path completes. So a local that every path to a `break` assigns in
# its last round is defined after the loop.
mutable struct _CppBranchLocal
    name::Symbol
    id::Int
    parent::Any
    slot::Bool
    T::Any
    owned::Any
    # A conditional's local: its C++ declaration type, once every completing
    # arm assigns it one type this runtime has a local for.
    type::Union{Nothing,String}
    # Once resolved: `nothing` or the storage's code, type, ownership and
    # the id of the branch local declaring it, whether that is this one, and
    # the storage the branch locals under this one may live in.
    resolved::Bool
    storage::Any
    own::Bool
    visible::Any
end
_cpp_branch_locals(ctx) = get!(() -> _CppBranchLocal[], ctx.helpers.cache, :branch_locals)::Vector{_CppBranchLocal}
# The branch locals a lambda returns, with the number of branch locals before
# its body: one whose storage an earlier one declared is an existing local.
_cpp_branch_escapes(ctx) = get!(() -> Any[], ctx.helpers.cache, :branch_escapes)::Vector{Any}
function _cpp_branch_local!(ctx, name, parent; slot = false, T = nothing, owned = nothing)
    levels = _cpp_branch_locals(ctx)
    level = _CppBranchLocal(name, length(levels) + 1, parent, slot, T, owned, nothing, false, nothing, false, nothing)
    push!(levels, level)
    level
end
# `n`: the C++ name; `a`: an assignment's `auto`; `d`: a conditional's
# declaration line; `e`: the line storing the value `level` holds in the
# conditional's local `slot`, where a path completes. Paths that complete in
# several places, such as the `break`s of a loop in an arm, may each store one.
_cpp_branch_token(kind, level) = string('\x01', kind, level.id, '\x02')
_cpp_branch_store(level, slot) = string("\x01e", level.id, ',', slot.id, '\x02')
_cpp_branch_code(level) = _cpp_branch_token('n', level)
# The branch local whose C++ name `code` is, if it is one.
function _cpp_branch_level(ctx, code)
    m = match(r"^\x01n(\d+)\x02$", code)
    m === nothing ? nothing : _cpp_branch_locals(ctx)[parse(Int, m[1])]
end
# Whether `code` names a C++ local, a branch local's included.
_cpp_is_local_name(ctx, code) = occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", code) || _cpp_branch_level(ctx, code) !== nothing

const _CPP_ARMS = "in the arms of a conditional"
const _CPP_ROUNDS = "in a `while true` loop"
const _CPP_SOME_BREAKS = "is read after a `while true` loop that can reach a `break` before it assigns it, " *
    "where it may have no value yet and Julia raises UndefVarError; C++ emission does not translate that yet"
const _CPP_SOME_PATHS = "is assigned on only some paths through a conditional and read after it, " *
    "where Julia raises UndefVarError on the others; C++ emission does not translate that yet"
# The locals the arms of a conditional with two arms may assign first, each with
# its declaration's token before the conditional; the arms see them pending.
function _cpp_branch_open!(ctx, arms)
    names = Symbol[]
    _each(arm -> _cpp_defined_names!(ctx, names, arm), arms)
    _cpp_branch_slots!(ctx, names)
end
function _cpp_branch_slots!(ctx, names)
    slots = _CppBranchLocal[]
    for name in names
        haskey(ctx.locals, name) && continue
        slot = _cpp_branch_local!(ctx, name, get(ctx.pending, name, nothing); slot = true)
        push!(ctx.lines, _cpp_branch_token('d', slot))
        push!(slots, slot)
    end
    _each(slot -> ctx.pending[slot.name] = slot, slots)
    slots
end
# Where an arm completes, each of the conditional's locals it assigned is stored
# in the local's storage, if the arm kept it apart.
function _cpp_branch_epilogue!(ctx, slots)
    for slot in slots
        value = get(ctx.locals, slot.name, nothing)
        level = value isa _CppValue ? _cpp_branch_level(ctx, value.code) : nothing
        level === nothing || push!(ctx.lines, _cpp_branch_store(level, slot))
    end
end
# After the arms: `completing` holds the locals of each arm that completes. A
# local every completing arm assigned one type that this runtime has a C++
# local for is defined after the conditional; any other stays unassigned, and a
# read of it refuses with the reason. `place` tells where they are assigned.
function _cpp_branch_close!(ctx, slots, completing, place = _CPP_ARMS)
    for slot in slots
        name = slot.name
        slot.parent === nothing ? delete!(ctx.pending, name) : (ctx.pending[name] = slot.parent)
        values = Any[get(locals, name, missing) for locals in completing]
        isempty(values) && continue
        delete!(ctx.unbound, name)
        if any(ismissing, values)
            ctx.unbound[name] = place === _CPP_ARMS ? _CPP_SOME_PATHS : _CPP_SOME_BREAKS
            continue
        end
        if any(v -> v isa _CppTransposed, values)
            ctx.unbound[name] = "is assigned a transposed array $place and read after " *
                "it; copy it there, with `permutedims(x)` or `Matrix(transpose(M))`, to keep it"
            continue
        end
        if any(v -> v isa _CppSlices, values)
            ctx.unbound[name] = "is assigned a matrix slice or collection of slices $place " *
                "and read after it; a C++ local cannot store this view"
            continue
        end
        # `_cpp_assign!` binds only numerical values otherwise.
        values = _CppValue[values...]
        T = first(values).T
        if !all(v -> v.T == T, values)
            ctx.unbound[name] = "is assigned different types $place (" *
                join(unique(String[string(v.T) for v in values]), ", ") * "); a C++ local keeps one type"
            continue
        end
        if T === Nothing
            delete!(ctx.pending, name)
            ctx.locals[name] = first(values)
            continue
        end
        owned = _cpp_common_owned(T, [v.owned for v in values])
        type = try
            _cpp_local_type(ctx, T, owned)
        catch e
            e isa CppEmissionError || rethrow()
            nothing
        end
        if type === nothing
            ctx.unbound[name] = "holds a $T that is assigned $place; " *
                "this runtime has no C++ local for it yet"
            continue
        end
        slot.T, slot.owned, slot.type = T, owned, type
        delete!(ctx.pending, name)
        ctx.locals[name] = _CppValue(_cpp_branch_code(slot), T, owned)
        _cpp_note_arms!(ctx, _cpp_branch_code(slot), values, ctx.locals[name])
    end
end
# A conditional with one arm (`if` without `else`, `&&`, `||`) leaves the locals
# its arm assigns first unassigned on the path that skips the arm.
function _cpp_branch_unbound!(ctx, arm)
    for name in _cpp_defined_names!(ctx, Symbol[], arm)
        haskey(ctx.locals, name) || (ctx.unbound[name] = _CPP_SOME_PATHS)
    end
end

# The storage a branch local lives in: that of the nearest enclosing one with
# storage when they agree on type and ownership, else its own. A conditional's
# local that no storage holds passes on what its own parent offers.
function _cpp_branch_resolve!(ctx, level)
    level.resolved && return level
    inherited = level.parent === nothing ? nothing : _cpp_branch_resolve!(ctx, level.parent).visible
    if level.slot && level.type === nothing
        level.storage, level.visible = nothing, inherited
    elseif inherited !== nothing && inherited[2] == level.T && !_cpp_owned_differs(level.T, inherited[3], level.owned)
        level.storage = level.visible = inherited
    else
        level.storage = level.visible = (_cpp_name!(ctx, level.name), level.T, level.owned, level.id)
        level.own = true
    end
    level.resolved = true
    level
end
_cpp_branch_storage(ctx, level) = _cpp_branch_resolve!(ctx, level).storage
function _cpp_branch_text(ctx, kind, level, into = nothing)
    storage = _cpp_branch_storage(ctx, level)
    kind == 'a' && return level.own ? "auto " : ""
    kind == 'd' && return level.own ? level.type * " " * storage[1] * "{};" : ""
    storage === nothing && throw(CppEmissionError("C++ local `$(level.name)` has no storage"))
    kind == 'n' && return storage[1]
    # An arm's local kept apart from the conditional's declared one.
    into = _cpp_branch_storage(ctx, into)
    into === nothing || into[1] == storage[1] ? "" : into[1] * " = " * storage[1] * ";"
end
# The finished text of a function body: its branch locals resolved, then each
# local that nothing reads declared `[[maybe_unused]]`, which -Wall's
# -Wunused-variable and -Wunused-but-set-variable report otherwise. Julia code
# leaves one where it never reads a name, where a translation reads only a
# value's type (`zero(x)`, a test for `nothing`), and where a stable rewrite
# reads a producer's operand instead and the producer stays (`_cpp_plan_reads`).
_cpp_finished(ctx, body::String) = _cpp_mark_unread(_cpp_resolve_branch_locals(ctx, body))
# `auto x = …;`, `auto&& x = …;` and a conditional's `T x{};`, each on a line of
# its own, as a store `x = …;` is.
const _CPP_LOCAL_DECLARATION =
    r"(?m)^ *(?:auto(?:&&)? (rk_[A-Za-z0-9_]*)(?= = )|(?!return )[^=;(){}\n]+ (rk_[A-Za-z0-9_]*)(?=\{\};$))"
const _CPP_LOCAL_STORE = r"(?m)^ *(rk_[A-Za-z0-9_]*) = "
# Counts each name's occurrences. One that only its declaration and stores hold
# is unread. Every other occurrence counts as a read, so a name two scopes
# declare, or one inside a string, can only keep a warning.
function _cpp_mark_unread(code::String)
    declarations = [(m, something(m[1], m[2])) for m in eachmatch(_CPP_LOCAL_DECLARATION, code)]
    isempty(declarations) && return code
    reads = Dict{SubString{String},Int}()
    for m in eachmatch(r"(?<![A-Za-z0-9_])rk_[A-Za-z0-9_]*", code)
        reads[m.match] = get(reads, m.match, 0) + 1
    end
    _each(d -> reads[last(d)] -= 1, declarations)
    _each(m -> reads[m[1]] -= 1, eachmatch(_CPP_LOCAL_STORE, code))
    out = IOBuffer(; sizehint = ncodeunits(code))
    i = 1
    for (m, name) in declarations
        reads[name] == 0 || continue
        stop = name.offset + ncodeunits(name)
        write(out, SubString(code, i, stop), " [[maybe_unused]]")
        i = stop + 1
    end
    write(out, SubString(code, i))
    String(take!(out))
end
# The finished source with every branch local's token resolved. A declaration or
# store that resolves to nothing drops its line.
function _cpp_resolve_branch_locals(ctx, source::String)
    bytes = codeunits(source)
    findfirst(==(0x01), bytes) === nothing && return source
    levels = _cpp_branch_locals(ctx)
    out = IOBuffer(; sizehint = length(bytes))
    i = 1
    while (j = findnext(==(0x01), bytes, i)) !== nothing
        k = findnext(==(0x02), bytes, j)
        kind = Char(bytes[j+1])
        ids = eachsplit(String(bytes[j+2:k-1]), ',')
        text = _cpp_branch_text(ctx, kind, (levels[parse(Int, id)] for id in ids)...)
        stop = j - 1
        if isempty(text) && kind in ('d', 'e')
            s = stop
            while s >= i && bytes[s] == UInt8(' ')
                s -= 1
            end
            s >= i && bytes[s] == UInt8('\n') && (stop = s - 1)
        end
        write(out, SubString(source, i, stop), text)
        i = k + 1
    end
    write(out, SubString(source, i))
    for (level, before, error) in _cpp_branch_escapes(ctx)
        level.resolved && level.storage !== nothing && level.storage[4] <= before && throw(error)
    end
    String(take!(out))
end
# Lower a loop `ex` by `lower` until the ownership of the existing locals at its
# head is stable. A local whose value an iteration may leave borrowed, or owned
# again, is borrowed at the head and after the loop, so no statement writes
# what a later iteration may have made an input.
#
# A loop nest settles in passes of its outermost loop. A loop that settled on
# its own would be lowered again on every pass of each loop around it, and
# settle again each time, so a nest d deep whose every level carries such a
# local lowered its innermost loop 2^d times (todo `06s4lpg`). Instead a loop
# inside another is lowered once per pass of the outermost loop: it first
# demotes at its head the locals its earlier passes demoted (`_CppLoopNode`),
# and a local it demotes anew makes the outermost loop lower the nest again.
# Each pass lowers each loop of the nest once, and the nest takes one pass more
# than its longest chain of demotions that cause one another. A demotion found
# in an earlier pass holds in a later one, whose locals are no less borrowed,
# so the nest settles as it did loop by loop. A loop is the same loop in a later
# pass when it is the same child, in order, of the same loop, with the same
# signature (`_cpp_loop_signature`); should a later pass lower other loops,
# every loop of the nest settles on its own again (`alone`). What a run leaves
# for the next in the views the nest reads settles with it (`_cpp_lower_run`).
mutable struct _CppLoopNode
    signature::Any
    # The locals at its head that its passes demoted, by name, in order.
    demoted::Vector{Symbol}
    views::_CppLoopViews
    children::Vector{_CppLoopNode}
    # How many children its current pass has lowered.
    next::Int
    # The outermost loop's: its pass, whether a loop inside demoted a local
    # anew in it, and whether every loop of the nest settles on its own.
    pass::Int
    dirty::Bool
    alone::Bool
end
_CppLoopNode(signature) = _CppLoopNode(signature, Symbol[], _CppLoopViews(), _CppLoopNode[], 0, 0, false, false)
# What tells a loop from its siblings in every pass: its kind, its iterator or
# condition, and the first source line of its body.
function _cpp_loop_signature(ex)
    body = ex.args[end]
    line = body isa Expr && body.head === :block ? findfirst(x -> x isa LineNumberNode, body.args) : nothing
    (ex.head, ex.args[1], line === nothing ? nothing : body.args[line])
end
function _cpp_loop!(lower_once, ctx, ex)
    _cpp_carried_roots!(ctx, ex)
    loops = ctx.ownership.loops
    block(lowered) = (lowered isa Tuple ? last(lowered) : lowered).lines
    leaves = _cpp_leaves_loop(ex.args[2])
    lower(found, stable) = _cpp_lower_run(lower_once, ctx, found, stable, block, leaves)
    signature = _cpp_loop_signature(ex)
    if isempty(loops)
        root = _CppLoopNode(signature)
        push!(loops, root)
        try
            while true
                root.pass += 1
                root.next, root.dirty = 0, false
                mark, entry = length(ctx.ownership.changes), _cpp_views_mark(ctx)
                lowered, new = lower(root.views, true)
                demoted = _cpp_settle_owned!(ctx, mark)
                demoted || root.dirty || new !== false || return lowered
                _cpp_restore_views!(ctx, entry)
            end
        finally
            pop!(loops)
        end
    end
    root = first(loops)::_CppLoopNode
    node = root.alone ? nothing : _cpp_loop_node!(root, last(loops)::_CppLoopNode, signature)
    if node === nothing
        root.alone = true
        found = _CppLoopViews()
        while true
            mark, entry = length(ctx.ownership.changes), _cpp_views_mark(ctx)
            lowered, new = lower(found, true)
            _cpp_settle_owned!(ctx, mark) || new !== false || return lowered
            _cpp_restore_views!(ctx, entry)
        end
    end
    for name in node.demoted
        v = get(ctx.locals, name, nothing)
        v isa _CppValue && _cpp_set_owned!(ctx, name, _cpp_borrowed(v.T))
    end
    node.next = 0
    mark = length(ctx.ownership.changes)
    push!(loops, node)
    lowered, new = try
        lower(node.views, false)
    finally
        pop!(loops)
    end
    # A local without a name that lasts: the nest's loops settle one by one.
    new === nothing && (root.alone = true)
    new === false || (root.dirty = true)
    _cpp_settle_owned!(ctx, mark, node.demoted) && (root.dirty = true)
    lowered
end
# The node of the next loop `parent`'s pass lowers: the child of that place in
# the first pass, or nothing when the nest's loops changed.
function _cpp_loop_node!(root, parent, signature)
    parent.next += 1
    if parent.next <= length(parent.children)
        node = parent.children[parent.next]
        return node.signature == signature ? node : nothing
    end
    root.pass == 1 || return nothing
    node = _CppLoopNode(signature)
    push!(parent.children, node)
    node
end
# `completed(ctx)` runs where the body completes, before it returns its value.
# With `functions`, a body whose value is a function or a transposed array
# (`_cpp_unstored`) on its one path returns it.
function _cpp_body!(ctx, body; result = false, completed = nothing, functions = false)
    body = _cpp_unwrapped(body)
    _cpp_collect_declarations!(ctx, body)
    statements = body isa Expr && body.head === :block ?
        Any[_cpp_unwrapped(x) for x in body.args if !(x isa LineNumberNode)] : Any[body]
    grown = _cpp_grown_locals(ctx, statements)
    union!(ctx.growing, keys(grown))
    i = 1
    while i < length(statements)
        _each(p -> p[2] < i && delete!(ctx.growing, p[1]), grown)
        if _cpp_first_positions!(ctx, statements[i], statements[i + 1])
            i += 2
            continue
        end
        value = _cpp_statement!(ctx, statements[i])
        _cpp_is_bottom(value) && return value
        i += 1
    end
    if i > length(statements)
        completed === nothing || completed(ctx)
        return _CppValue("", Nothing)
    end
    _each(p -> p[2] < i && delete!(ctx.growing, p[1]), grown)
    last = statements[i]
    if result && !(last isa Expr && last.head in (:return, :for, :while, :break, :continue))
        value = _cpp_result_expr(ctx, last)
        if functions && _cpp_unstored(value) && isempty(ctx.returns)
            completed === nothing || completed(ctx)
            return value
        end
        value = _cpp_value(ctx, value)
        _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
        completed === nothing || completed(ctx)
        value.T !== Nothing && _cpp_line!(ctx, "return " * value.code * ";")
        return value
    end
    value = if result && Meta.isexpr(last, :return, 1)
        returned = _cpp_result_expr(ctx, only(last.args))
        functions && _cpp_unstored(returned) && isempty(ctx.returns) && return returned
        _cpp_return!(ctx, returned)
    else
        _cpp_statement!(ctx, last)
    end
    _cpp_is_bottom(value) && return value
    completed === nothing || completed(ctx)
    _CppValue("", Nothing)
end
function _cpp_return!(ctx, value)
    value = _cpp_value(ctx, value)
    push!(ctx.returns, value)
    _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
    _cpp_line!(ctx, "return " * value.code * ";")
    nothing
end
# Whether `ex` is a statement that only runs: it leaves the body or loop, or
# assigns or lengthens a vector, or is a block that ends in such a statement, as a
# `break` of nested loops is (`_nest_breaks`). `a && ex` then is `if a; ex; end`, not a
# Boolean.
_cpp_only_runs(ex) = _cpp_transparent_macro(ex) ? _cpp_only_runs(ex.args[end]) :
    ex isa Expr && (ex.head in (:return, :break, :continue, :(=), :(+=), :(-=), :(*=), :(/=)) ||
    _cpp_is_push(ex) || ex.head in (:&&, :||) && _cpp_only_runs(ex.args[2]) ||
    ex.head === :block && !isempty(ex.args) && _cpp_only_runs(ex.args[end]))
# Macros that change no value the translation computes: `@inbounds` and
# `@boundscheck` decide only whether Julia checks indices, which the
# translation always checks, and `@simd` lets Julia reorder a loop's
# iterations, which the translation runs in their order. A call of one is
# translated as what it wraps, as a statement (`@inbounds for …`) and as a
# value (`@inbounds x[i]`); a body's statements are read unwrapped, so its
# analyses see the loop itself.
const _CPP_TRANSPARENT_MACROS = (Symbol("@inbounds"), Symbol("@simd"), Symbol("@boundscheck"))
function _cpp_transparent_macro(ex)
    Meta.isexpr(ex, :macrocall) && length(ex.args) >= 3 || return false
    name = ex.args[1]
    name isa GlobalRef && (name = name.name)
    Meta.isexpr(name, :., 2) && name.args[2] isa QuoteNode && (name = name.args[2].value)
    name in _CPP_TRANSPARENT_MACROS
end
_cpp_unwrapped(ex) = _cpp_transparent_macro(ex) ? _cpp_unwrapped(ex.args[end]) : ex

# The scope of `let bindings; body end`: a subcontext of `ctx` in which each
# binding is bound, in order, and the body's own locals are not yet, with
# `nothing`; or, where a binding's value always throws, the subcontext that
# throws it and that value. Its lines are the bindings' code.
function _cpp_let_scope(ctx, bindings, body)
    child = _cpp_subcontext(ctx)
    bound = Set{Symbol}()
    declared = _cpp_subcontext(ctx)
    empty!(declared.declarations)
    _cpp_collect_declarations!(declared, body)
    for binding in bindings
        binding isa LineNumberNode && continue
        value = binding isa Expr && binding.head === :(=) ? _cpp_expr(child, binding.args[2]) : nothing
        value === nothing || _cpp_check_grown_alias(child, binding.args[1], binding.args[2], value)
        if _cpp_is_bottom(value)
            _cpp_bottom!(child, value)
            return child, value
        end
        for name in _cpp_local_names(binding)
            push!(bound, name)
            _cpp_shadow!(child, name)
            delete!(child.declarations, name)
            delete!(child.pending, name)
            haskey(declared.declarations, name) &&
                (child.declarations[name] = declared.declarations[name])
        end
        if value === nothing
            _cpp_local_declaration!(child, binding)
        else
            _cpp_assign!(child, binding.args[1], value)
        end
    end
    _cpp_shadow_locals!(child, body; keep = bound)
    child, nothing
end

function _cpp_statement!(ctx, ex)
    ex isa LineNumberNode && return
    # What `@simd` leaves in its loop, as generated source writes it: a hint like the macro.
    Meta.isexpr(ex, :loopinfo) && return
    _cpp_transparent_macro(ex) && return _cpp_statement!(ctx, ex.args[end])
    if ex isa Expr && ex.head in (:&&, :||) && _cpp_only_runs(ex)
        condition, statement = ex.args
        return _cpp_statement!(ctx, ex.head === :&& ? Expr(:if, condition, statement) :
                                    Expr(:if, condition, nothing, statement))
    end
    if ex isa Expr
        if _cpp_is_push(ex) || ex.head === :(=) && ex.args[1] isa Symbol && _cpp_is_push(ex.args[2], ex.args[1])
            # `out = push!(out, x)` assigns the vector to its own name.
            value = _cpp_push!(ctx, ex.head === :(=) ? ex.args[2] : ex)
            value === nothing || return _cpp_is_bottom(value) ? value : nothing
        end
        if (ex.head === :(=) || ex.head === :function) && Meta.isexpr(ex.args[1], (:call, :where))
            return _cpp_define_function!(ctx, ex)
        elseif ex.head === :(=)
            value = _cpp_expr(ctx, ex.args[2])
            _cpp_check_grown_alias(ctx, ex.args[1], ex.args[2], value)
            return _cpp_assign_in_order!(ctx, ex.args[1], ex.args[2], value)
        elseif ex.head in (:(+=), :(-=), :(*=), :(/=))
            op = Symbol(first(String(ex.head)))
            target = _cpp_update_target!(ctx, ex.args[1])
            return _cpp_assign!(ctx, target, _cpp_expr(ctx, Expr(:call, op, target, ex.args[2])))
        elseif ex.head === :block
            return _cpp_body!(ctx, ex)
        elseif _cpp_is_broadcast_assignment(ex)
            value = _cpp_broadcast_assign!(ctx, ex)
            return _cpp_is_bottom(value) ? value : nothing
        elseif ex.head === :local
            for declaration in ex.args
                _cpp_local_declaration!(ctx, declaration)
                if declaration isa Expr && declaration.head === :(=)
                    value = _cpp_expr(ctx, declaration.args[2])
                    _cpp_check_grown_alias(ctx, declaration.args[1], declaration.args[2], value)
                    value = _cpp_assign!(ctx, declaration.args[1], value)
                    _cpp_is_bottom(value) && return value
                end
            end
            return
        elseif ex.head === :return
            return _cpp_return!(ctx, _cpp_result_expr(ctx, only(ex.args)))
        elseif ex.head in (:if, :elseif)
            condition = _cpp_expr(ctx, _cpp_condition_source(ex.args[1]))
            taken = _cpp_static_condition(condition)
            if taken !== nothing
                # Julia runs only the arm a condition known while translating
                # selects, in the enclosing scope (a conditional opens none).
                arm = taken ? ex.args[2] : get(ex.args, 3, nothing)
                return arm === nothing ? nothing : _cpp_statement!(ctx, arm)
            end
            condition = _cpp_boolean(ctx, condition)
            arms = ex.args[2:end]
            length(arms) == 1 && _cpp_branch_unbound!(ctx, only(arms))
            slots = length(arms) == 2 ? _cpp_branch_open!(ctx, arms) : _CppBranchLocal[]
            _cpp_line!(ctx, "if (" * _cpp_statement_condition(condition) * ") {")
            paths = Dict{Symbol,Any}[]
            bottom = length(arms) == 2
            for (i, arm) in enumerate(arms)
                i == 2 && _cpp_line!(ctx, "} else {")
                child = _cpp_narrowed(() -> _cpp_subcontext(ctx), ctx, ex.args[1], arm, i == 1)
                value = _cpp_body!(child, arm)
                bottom &= _cpp_is_bottom(value)
                if !(_cpp_is_bottom(value) || _cpp_exits(arm))
                    _cpp_branch_epilogue!(child, slots)
                    push!(paths, child.locals)
                end
                append!(ctx.lines, "  " .* child.lines)
                append!(ctx.returns, child.returns)
            end
            length(arms) == 1 && push!(paths, copy(ctx.locals))
            _cpp_line!(ctx, "}")
            _cpp_branch_close!(ctx, slots, paths)
            _cpp_merge_owned!(ctx, paths)
            return bottom ? _CppValue("", Union{}) : nothing
        elseif ex.head === :for
            nest = _nested_loop_iterations(ex; last = true)
            nest === ex || return _cpp_statement!(ctx, nest)
            destructured = _cpp_enumeration(ctx, ex.args[1]) === nothing ? _cpp_destructured_loop(ex) : nothing
            destructured === nothing || return _cpp_statement!(ctx, destructured)
            iterator = ex.args[1]
            pair = _cpp_enumeration(ctx, iterator)
            pair === nothing || _cpp_check_grown_loop(ctx, ex, nothing)
            pair === nothing || return _cpp_enumerate!(ctx, pair, ex.args[2])
            iterator isa Expr && iterator.head === :(=) && iterator.args[1] isa Symbol ||
                _cpp_error(ctx, "unsupported loop iterator `$iterator`")
            iterable = _cpp_expr(ctx, iterator.args[2])
            if iterable isa _CppZip
                _cpp_check_grown_loop(ctx, ex, nothing)
                return _cpp_zip_loop!(ctx, iterator.args[1], iterable, ex.args[2])
            end
            iterable = _cpp_value(ctx, iterable)
            _cpp_is_bottom(iterable) && return _cpp_bottom!(ctx, iterable)
            iterable = _cpp_number_entries(iterable)
            iterable.T <: Union{Tuple,NamedTuple} && return _cpp_tuple_loop!(ctx, iterator.args[1], iterable, ex.args[2])
            _cpp_is_table(iterable.T) && _cpp_table_call(ctx, iterate, Any[iterable])
            _cpp_check_grown_loop(ctx, ex, iterable)
            taken = _cpp_views_mark(ctx)
            name = _cpp_name!(ctx, iterator.args[1])
            sequence, copied = _cpp_name!(ctx, :sequence), _CppTakenView[]
            _cpp_loop_array!(ctx, iterable, ex.args[2], copied; name = sequence, reference = true)
            head = length(ctx.lines)
            element = eltype(iterable.T)
            iterator_type = element <: Union{AbstractFloat,Integer,Bool} ? _cpp_type(element) : "auto&"
            # The body may write the entry it runs at, which Julia has read before.
            # An entry that holds an array is not replaced (`_cpp_element_needs_alias`).
            entry = iterator_type == "auto&" && !_cpp_holds_array(element) ? _cpp_name!(ctx, :entry) : nothing
            _cpp_line!(ctx, "for (" * (entry === nothing ?
                _cpp_range_element(iterator_type, name, iterator.args[1], ex.args[2]) : "const auto& " * entry) *
                       " : " * sequence * ") {")
            child = _cpp_loop!(ctx, ex) do
                local child = _cpp_subcontext(ctx)
                delete!(child.locals, _CPP_BREAK_KEY)
                _cpp_shadow_locals!(child, ex.args[2]; keep = Set([iterator.args[1]]))
                _cpp_shadow!(child, iterator.args[1])
                delete!(child.declarations, iterator.args[1])
                delete!(child.pending, iterator.args[1])
                _cpp_collect_declarations!(child, ex.args[2])
                entry === nothing || _cpp_line!(child,
                    _cpp_range_element("auto", name, iterator.args[1], ex.args[2]) * " = " * entry * ";")
                local iteration = _CppValue(name, eltype(iterable.T))
                if haskey(child.declarations, iterator.args[1]) &&
                        !(iteration.T <: child.declarations[iterator.args[1]])
                    _cpp_assign!(child, iterator.args[1], iteration)
                else
                    child.locals[iterator.args[1]] = iteration
                end
                _cpp_bounds_loop!(child, ctx, iterator.args[1], iteration, iterable.T, sequence, ex.args[2])
                _cpp_body!(child, ex.args[2])
                child
            end
            _cpp_check_iterated(ctx, iterable, taken)
            _cpp_check_loop_copies(ctx, copied)
            proofs = _cpp_bounds_lines(child, ctx)
            splice!(ctx.lines, (head + 1):head, proofs)
            head += length(proofs)
            # The mark goes between the sequence and the loop.
            mark = _cpp_loop_mark!(ctx, child.lines)
            if mark !== nothing
                insert!(ctx.lines, head + 1, pop!(ctx.lines))
                head += 1
                release = _cpp_loop_release(mark, _cpp_loop_roots(ctx, ex))
                pushfirst!(child.lines, release)
            end
            append!(ctx.lines, "  " .* child.lines)
            append!(ctx.returns, child.returns)
            _cpp_line!(ctx, "}")
            proof = length(child.bounds) > length(ctx.bounds) ? last(child.bounds) : nothing
            _cpp_bounds_version!(ctx, head, proof, ex.args[2])
            mark === nothing || push!(ctx.lines, release)
            return
        elseif ex.head === :while
            declarations = _cpp_subcontext(ctx)
            empty!(declarations.declarations)
            _cpp_collect_declarations!(declarations, ex.args[1])
            isempty(declarations.declarations) || _cpp_error(ctx,
                "local declarations in a while condition are not translated yet")
            # What a `while true` loop leaves in the locals around it, as it does
            # at each `break` (`_CppBranchLocal`).
            slots = _cpp_is_endless(ex) ? _cpp_branch_slots!(ctx, _cpp_round_names!(ctx, Symbol[], ex)) : _CppBranchLocal[]
            paths = Dict{Symbol,Any}[]
            leave = isempty(slots) ? nothing : function (at)
                _cpp_branch_epilogue!(at, slots)
                push!(paths, copy(at.locals))
            end
            condition, child = _cpp_loop!(ctx, ex) do
                empty!(paths)
                local condition = _cpp_boolean(ctx, _cpp_lambda(ctx, ex.args[1]; lazy = true))
                local child = _cpp_subcontext(ctx)
                child.locals[_CPP_BREAK_KEY] = leave
                _cpp_shadow_locals!(child, ex.args[2])
                _cpp_body!(child, ex.args[2])
                condition, child
            end
            _cpp_branch_close!(ctx, slots, paths, _CPP_ROUNDS)
            mark = _cpp_loop_mark!(ctx, condition, child.lines)
            if mark !== nothing
                release = _cpp_loop_release(mark, _cpp_loop_roots(ctx, ex))
                pushfirst!(child.lines, release)
            end
            _cpp_line!(ctx, "while (" * _cpp_statement_condition(condition) * ") {")
            append!(ctx.lines, "  " .* child.lines)
            append!(ctx.returns, child.returns)
            _cpp_line!(ctx, "}")
            mark === nothing || push!(ctx.lines, release)
            return
        elseif ex.head in (:break, :continue)
            leave = ex.head === :break ? get(ctx.locals, _CPP_BREAK_KEY, nothing) : nothing
            leave === nothing || leave(ctx)
            _cpp_line!(ctx, string(ex.head) * ";")
            return
        end
    end
    value = _cpp_expr(ctx, ex)
    # A statement whose value is known while translating (a dispatch tag such
    # as `Val{:+}()`, a type, a function) has nothing left to run: Julia
    # evaluates it and drops its value, and its evaluation emitted its effects.
    _cpp_known_value(value) && return nothing
    value = _cpp_value(ctx, value)
    # A local's name read alone does nothing (`sort!(v)` gives `v`).
    isempty(value.code) || _cpp_is_local_name(ctx, value.code) || _cpp_line!(ctx, value.code * ";")
    _cpp_is_bottom(value) ? _CppValue("", Union{}) : nothing
end
_cpp_known_value(x) = x isa Union{Symbol,Type,Function,Module} ||
    Base.issingletontype(typeof(x)) && !(x isa Nothing)
# `final` tells that `ex` is the value of the body around it.
function _cpp_expr(ctx, ex; final = false)
    ex isa _CppValue && return ex
    ex isa _CppEvaluated && return ex.value
    ex isa Symbol && return _cpp_lookup(ctx, ex)
    ex isa QuoteNode && return _cpp_literal(ctx, ex.value)
    ex isa GlobalRef && return _cpp_lookup(_cpp_subcontext(ctx; mod = ex.mod, locals = Dict{Symbol,Any}()), ex.name)
    ex isa Expr || return _cpp_literal(ctx, ex)
    if ex.head === :call
        f = _cpp_expr(ctx, ex.args[1])
        if f === _KernelSource
            lifted = Emission.recorded_lambda(_cpp_refusal(ctx), ex.args[2:end])
            lifted === nothing && _cpp_error(ctx, "unrecognized source record constructor")
            lambda, captures, mod = lifted
            lambda = Emission.written_generators(_cpp_refusal(ctx), lambda, mod)
            locals = Dict{Symbol,Any}(n => _cpp_expr(ctx, x) for (n, x) in pairs(captures))
            return _cpp_closure(_cpp_subcontext(ctx; mod, locals, captures = nothing), lambda)
        end
        if _cpp_table_constructor(f) && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :generator)
            return _cpp_table_generator(ctx, f, ex.args[2])
        end
        if f in (sort, sort!) && length(ex.args) == 2
            sorted = _cpp_sorted_table(ctx, ex.args[2])
            sorted === nothing || return sorted
        end
        if f === get && length(ex.args) == 4 && ex.args[2] isa Symbol
            table = get(ctx.locals, ex.args[2], nothing)
            table isa _CppFirstPositions && return _cpp_get_position(ctx, table, ex.args[3], ex.args[4])
        end
        f isa Union{_KernelObjectSkeleton,KernelObjectSpec} &&
            return _cpp_kernel_object_call(ctx, f, ex.args[2:end])
        if f === Val && length(ex.args) == 2 && ex.args[2] isa Integer
            return Val(ex.args[2])
        end
        if f === getindex && length(ex.args) == 3 && ex.args[3] isa Integer
            value = _cpp_expr(ctx, ex.args[2])
            _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
            return _cpp_call(ctx, f, Any[value, _cpp_literal(ctx, ex.args[3])])
        end
        if f === sizehint! && length(ex.args) == 3 &&
           !any(x -> Meta.isexpr(x, (:parameters, :kw, :...)), ex.args[2:3])
            hinted = _cpp_sizehint_new!(ctx, ex.args[2], ex.args[3])
            hinted === nothing || return hinted
        end
        # A shape written in the call, `reshape(x, (2, :))`, is the same
        # dimensions given apart; no C++ tuple could hold its `:`.
        if f === reshape && length(ex.args) == 3 && Meta.isexpr(ex.args[3], :tuple)
            return _cpp_expr(ctx, Expr(:call, ex.args[1:2]..., ex.args[3].args...))
        end
        generator = findfirst(x -> x isa Expr && x.head === :generator, ex.args)
        f isa Function && haskey(_CPP_FOLDS, f) && generator !== nothing &&
            return _cpp_generator_call(ctx, f, @view ex.args[2:end])
        f === Tuple && generator == 2 && length(ex.args) == 2 && return _cpp_tuple_generator(ctx, ex.args[2])
        # `stack(f(x) for x in xs)` collects its elements first, as Julia does.
        f === stack && generator !== nothing && return _cpp_expr(ctx, Expr(:call,
            (k == generator ? Expr(:comprehension, x) : x for (k, x) in enumerate(ex.args))...))
        if f in (string, join) && length(ex.args) > 2 && !any(x -> Meta.isexpr(x, (:parameters, :kw, :...)), ex.args)
            # `string(a, b)` is what `"$a$b"` lowers to.
            f === string && return _cpp_interpolation(ctx, ex.args[2:end])
            Meta.isexpr(ex.args[2], (:generator, :flatten)) && length(ex.args) <= 4 &&
                return _cpp_join(ctx, ex.args[2], ex.args[3:end])
        end
        # A declared-type check is proved from its operands' types and reads
        # no runtime value: it neither binds an operand nor ends its storage.
        if f === _input_check || _authored_check(f)
            return _cpp_call(ctx, f, Any[_cpp_expr(ctx, x) for x in ex.args[2:end]])
        end
        args = Any[]
        # Keyword arguments, `f(x; k = v)` or `f(x, k = v)`, are bound to the
        # callee's keyword formals. Where an argument assigns a name, a call with
        # keywords computes all of them in Julia's order (`Emission.call_order`).
        keywords = _cpp_call_keywords(ctx, @view ex.args[2:end])
        positional = filter(!_cpp_is_keyword, ex.args[2:end])
        if !isempty(keywords) && any(_cpp_assigns, Any[positional; last.(keywords)])
            values = _cpp_values_in_order!(ctx, positional, keywords, Emission.call_order(@view ex.args[2:end]))
            return values isa _CppValue ? _cpp_bottom!(ctx, values) : _cpp_keyword_call(ctx, f, values...)
        end
        order = _cpp_operand_order(positional)
        place = 0
        # An argument whose storage only it holds passes that storage to a
        # callee that binds it once and runs once (`_cpp_takes_storage`). A
        # function's recorded source does too, but only the call's translation
        # finds whether it lowers that source: each argument passes its storage
        # provisionally, held for that source alone (`_cpp_hold_pending!`).
        takes = _cpp_takes_storage(f)
        provisional = !takes && _cpp_is_portable(ctx) && f isa Function
        # A kernel reading only some fields of a record argument
        # (`_cpp_callee_object_fields`) is passed those fields' storage.
        keyed = _cpp_is_portable(ctx) &&
            !any(x -> x isa Expr && x.head in (:parameters, :kw, :...), ex.args[2:end])
        lazy = _cpp_lazy_operand(f, @view ex.args[2:end])
        _cpp_is_materialized(ex) && _cpp_read_in_place!(ctx, ex.args[2])
        # The deferred `cumsum` results of an enclosing operand, which this
        # call leaves to its own `vcat`.
        enclosing = lazy == 0 ? nothing : Set(keys(ctx.ownership.deferred))
        for (j, x) in enumerate(ex.args[2:end])
            _cpp_is_keyword(x) && continue
            place += 1
            if j == lazy
                marked = _cpp_deferrable!(ctx, x)
                value = try
                    _cpp_expr(ctx, x.args[2])
                finally
                    _each(e -> delete!(ctx.ownership.deferrable, e), marked)
                end
                _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
                push!(args, value)
                continue
            end
            if Meta.isexpr(x, :..., 1)
                spread = _cpp_splat!(ctx, x)
                spread isa Vector || return _cpp_bottom!(ctx, spread)
                append!(args, Any[_cpp_keep!(ctx, value, order, place) for value in spread])
                continue
            end
            # A literal message is part of its exception (`_CppConstantException`).
            if x isa String && !_cpp_is_portable(ctx) && _cpp_exception_info(f) !== nothing
                push!(args, _cpp_literal(ctx, x))
                continue
            end
            wrapper = j == 1 && length(ex.args) == 3 ? _cpp_triangle_wrapper(ctx, f, x) : nothing
            if wrapper !== nothing
                value = _cpp_argument!(ctx, _cpp_keep!(ctx, _cpp_expr(ctx, x.args[2]), order, place), false)
                _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
                push!(args, _cpp_triangle_operand!(ctx, wrapper, value))
                continue
            end
            fields = keyed ? _cpp_callee_object_fields(ctx, f, j) : nothing
            value = _cpp_keep!(ctx, _cpp_measured_list(ctx, f, x) ? ctx.locals[x] : _cpp_expr(ctx, x), order, place)
            value = _cpp_argument!(ctx, value, takes || provisional, fields)
            _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
            push!(args, value)
        end
        # A later argument may write what an earlier one views.
        _cpp_check_kept(ctx, order)
        map!(a -> _cpp_measures(f) && a isa _CppValue && _cpp_lists_arrays(a) ? a : _cpp_current(ctx, a), args, args)
        length(args) == 2 && first(args) isa _CppTriangleOperand &&
            return _cpp_triangle_product(ctx, first(args), last(args))
        pending = provisional ? _cpp_hold_pending!(ctx, f, args, isempty(keywords)) : nothing
        if isempty(keywords)
            writable = _cpp_dotted_writable(ctx, ex, f, args)
            result = try
                deferred = f === cumsum && ex in ctx.ownership.deferrable ? _cpp_cumsum_deferred(ctx, args) : nothing
                if f === (^) && _kernel_literal_power(ex.args[1], @view ex.args[2:end])
                    _cpp_literal_pow(ctx, f, args[1], Val(ex.args[3]))
                elseif deferred !== nothing
                    deferred
                else
                    isempty(writable) ? _cpp_call(ctx, f, args) : _cpp_materialize(ctx, only(args); writable)
                end
            finally
                _cpp_end_pending!(ctx, pending)
            end
            # The `cumsum` results of a lazy operand have their storage once
            # `vcat` has its block (`_cpp_give_deferred!`).
            lazy == 0 || keys(ctx.ownership.deferred) ⊆ enclosing || _cpp_error(ctx,
                "internal: a deferred cumsum result of `", f, "` was given no storage")
            return result
        end
        kw = Pair{Symbol,Any}[]
        for (key, x) in keywords
            value = _cpp_bind_argument!(ctx, x, takes)
            _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
            push!(kw, key => value)
        end
        return _cpp_keyword_call(ctx, f, args, kw)
    elseif ex.head === :block || ex.head === :let
        if ex.head === :let
            bindings = ex.args[1] isa Expr && ex.args[1].head === :block ?
                Any[x for x in ex.args[1].args if !(x isa LineNumberNode)] : Any[ex.args[1]]
            if length(bindings) > 1
                # Julia introduces a fresh nested scope for each authored
                # header binding; later local declarations belong to the last.
                inner = Expr(:let, Expr(:block, bindings[2:end]...), ex.args[2])
                return _cpp_expr(ctx, Expr(:let, first(bindings), inner); final)
            end
            order = ctx.ownership.views.count
            child, bottom = _cpp_let_scope(ctx, bindings, ex.args[2])
            bottom === nothing || return _CppValue(_cpp_wrap(ctx, child.lines, Union{}), Union{})
            mark = length(ctx.ownership.changes)
            _cpp_begin_body!(child, false, final)
            value = _cpp_body!(child, ex.args[2]; result = true, functions = true)
            _cpp_settle_owned!(ctx, mark)
            if _cpp_unstored(value)
                append!(ctx.lines, child.lines)
                return value
            end
            alias = _cpp_returned_alias!(ctx, child.lines, Any[child.returns...; value], order; what = "a `let`")
            alias === nothing || return alias
            value = _CppValue(_cpp_wrap_array(ctx, child.lines, value.T, value.owned, [value.code], order),
                              value.T, value.owned)
            return value.T === Nothing ? _cpp_effects!(ctx, value) : value
        end
        return _cpp_lambda(ctx, ex; final)
    elseif ex.head in (:if, :elseif)
        length(ex.args) == 3 || _cpp_error(ctx, "an if used as a value must have an else arm")
        condition = _cpp_expr(ctx, _cpp_condition_source(ex.args[1]))
        taken = _cpp_static_condition(condition)
        taken === nothing || return _cpp_static_arm(ctx, taken ? ex.args[2] : ex.args[3]; final)
        condition = _cpp_boolean(ctx, condition)
        slots = _cpp_branch_open!(ctx, (ex.args[2], ex.args[3]))
        completing = Dict{Symbol,Any}[]
        completed = isempty(slots) ? nothing : function (child)
            _cpp_branch_epilogue!(child, slots)
            push!(completing, child.locals)
        end
        left = _cpp_narrowed(() -> _cpp_lambda(ctx, ex.args[2]; completed, lazy = true, final), ctx, ex.args[1], ex.args[2], true)
        right = _cpp_narrowed(() -> _cpp_lambda(ctx, ex.args[3]; completed, lazy = true, final), ctx, ex.args[1], ex.args[3], false)
        _cpp_branch_close!(ctx, slots, completing)
        value = _cpp_conditional(ctx, condition, left, right)
        # Arms that return `nothing` run for their effects (`_cpp_lambda`).
        return value.T === Nothing ? _cpp_effects!(ctx, value) : value
    elseif ex.head === :comparison
        # Julia evaluates the shared operand once before the first comparison,
        # and from 1.14 on the first operand before that one. Before 1.14 it
        # reads a shared operand that is a name again in the next comparison.
        # Keep each later operand inside the existing lazy && lowering, so a
        # failed comparison skips its effects and checked operations as well.
        left, right = ex.args[1], ex.args[3]
        if VERSION >= v"1.14-" && left isa Union{Symbol,Expr} && right isa Expr
            left = _cpp_argument!(ctx, _cpp_expr(ctx, left), false)
            _cpp_is_bottom(left) && return _cpp_bottom!(ctx, left)
        end
        if VERSION >= v"1.14-" || !(right isa Symbol)
            right = _cpp_argument!(ctx, _cpp_expr(ctx, right), false)
            _cpp_is_bottom(right) && return _cpp_bottom!(ctx, right)
        end
        condition = Expr(:call, ex.args[2], left, right)
        length(ex.args) == 3 && return _cpp_expr(ctx, condition)
        rest = Expr(:comparison, right, ex.args[4:end]...)
        return _cpp_expr(ctx, Expr(:&&, condition, rest))
    elseif ex.head in (:&&, :||)
        left = _cpp_expr(ctx, ex.args[1])
        decided = _cpp_static_condition(left)
        if decided !== nothing
            # A left operand known while translating decides whether the right
            # one runs, as in Julia; when it runs, it runs on every path.
            decided === (ex.head === :||) && return left
            right = _cpp_value(ctx, _cpp_expr(ctx, ex.args[2]))
            _cpp_is_bottom(right) && return _cpp_bottom!(ctx, right)
            _cpp_static_condition(right) === nothing || return right
            return _CppValue(_cpp_boolean(ctx, right), Bool)
        end
        left = _cpp_boolean(ctx, left)
        # The right operand runs on one path only, so its locals stay unassigned on the other.
        _cpp_branch_unbound!(ctx, ex.args[2])
        right = _cpp_boolean(ctx, _cpp_lambda(ctx, ex.args[2]; lazy = true))
        return _CppValue("(" * left * " " * string(ex.head) * " " * right * ")", Bool)
    elseif ex.head === :ref
        order = ex.args[1] isa _CppEvaluated ? nothing : _cpp_operand_order(ex.args)
        if order !== nothing
            # An index assigns a name, which the array may be read through.
            head = _cpp_keep!(ctx, _cpp_expr(ctx, ex.args[1]), order, 1; read = true)
            value = _cpp_expr(ctx, Expr(:ref, _CppEvaluated(head), @view(ex.args[2:end])...))
            _cpp_check_kept(ctx, order)
            return value
        end
        entry = length(ex.args) == 2 ? _cpp_current_entry(ctx, ex.args[1], ex.args[2]) : nothing
        entry === nothing || return entry
        head = _cpp_expr(ctx, ex.args[1])
        # `T[x, y, …]` is Julia's typed vector literal, `getindex(T, x, y, …)`.
        head isa Type && return _cpp_vector_literal(ctx, ex.args[2:end], head)
        head isa Union{_CppTransposed,_CppSlices} && return _cpp_matrix_ref(ctx, head, ex.args[2:end])
        head isa _CppCellRows && return _cpp_cell_ref(ctx, head, ex.args[2:end])
        array = _cpp_current(ctx, _cpp_value(ctx, head))
        _cpp_is_bottom(array) && return _cpp_bottom!(ctx, array)
        _cpp_position(array.T) && length(ex.args) == 2 &&
            return _cpp_position_entry(ctx, array, _cpp_expr(ctx, ex.args[2]))
        _record_struct(array.T) && return _cpp_record_ref(ctx, array, ex.args[2:end])
        _cpp_is_number(array) && return _cpp_number_ref(ctx, array, ex.args[2:end])
        _cpp_is_table(array.T) && length(ex.args) == 2 &&
            return _cpp_table_call(ctx, getindex, Any[array, _cpp_expr(ctx, ex.args[2])])
        (array.T <: AbstractMatrix || _cpp_is_cube(array.T)) && return _cpp_matrix_ref(ctx, array, ex.args[2:end])
        array.T <: AbstractVector && length(ex.args) > 2 &&
            return _cpp_matrix_ref(ctx, array, ex.args[2:end])
        length(ex.args) == 2 || _cpp_error(ctx, "only vector indexing is translated yet")
        in_place = ex in ctx.ownership.read_in_place
        in_place && delete!(ctx.ownership.read_in_place, ex)
        if array.T <: Union{Tuple,NamedTuple}
            child = _cpp_subcontext(ctx)
            child.locals[:begin] = _cpp_literal(ctx, 1)
            child.locals[:end] = _cpp_literal(ctx, fieldcount(array.T))
            index = _cpp_expr(child, ex.args[2])
            append!(ctx.lines, child.lines)
            return _cpp_call(ctx, getindex, Any[array, index])
        end
        child = _cpp_subcontext(ctx)
        child.locals[:begin] = _cpp_literal(ctx, Int64(1))
        child.locals[:end] = _CppValue("rk_cpp::length(" * array.code * ")", Int64)
        index = _cpp_expr(child, ex.args[2])
        append!(ctx.lines, child.lines)
        _cpp_is_optional_index(index) && (index = _cpp_present_index(ctx, index))
        # The index may write what the array views.
        array = _cpp_current(ctx, array)
        # Several elements of a local whose elements only it holds would make
        # a second array holding them, past the writes into them.
        (_cpp_is_slice_index(index) || _cpp_is_array_index(index)) && array.code in ctx.ownership.sole_elements &&
            _cpp_error(ctx, "`", _cpp_authored_name(ex.args[1]), "[…]` with an array of indices reads several ",
                       "elements that the body writes into, which only one name may hold; not translated yet")
        in_place && _cpp_is_slice_index(index) && _cpp_in_range_vector(array) && !(array.T <: AbstractRange) &&
            return _cpp_view(ctx, Any[array, index])
        _cpp_is_slice_index(index) && return _cpp_slice(ctx, array, Any[index])
        _cpp_is_array_index(index) && return _cpp_gather(ctx, array, index)
        proof = _cpp_bounds_proof!(ctx, array, ex.args[1], ex.args[2])
        code = proof === nothing ?
            "rk_cpp::at(" * array.code * ", " * _cpp_index(ctx, index) * ")" :
            "rk_cpp::bounded_get(rk_context, $(array.code), $(_cpp_index(ctx, index)), $proof)"
        eltype(array.T) === Bool && (code = "static_cast<bool>($code)")
        return _CppValue(code, eltype(array.T))
    elseif ex.head === :tuple
        values = Any[]
        named = length(ex.args) == 1 && ex.args[1] isa Expr && ex.args[1].head === :parameters
        elements = named ? ex.args[1].args : ex.args
        named |= !isempty(elements) && all(x -> x isa Expr && x.head in (:(=), :kw), elements)
        names = Symbol[]
        alone = true
        ends = Bool[]
        hidden = get(ctx.locals, _CPP_HIDDEN_KEY, Tuple{String,String}[])
        order = _cpp_operand_order(Any[_labeled_value(x) for x in elements])
        for (j, x) in enumerate(elements)
            if named
                field = _literal_field(x)
                field === nothing && _cpp_error(ctx, "named tuple fields must be structural names")
                push!(names, first(field))
                x = last(field)
            end
            value = _cpp_keep!(ctx, _cpp_value(ctx, _cpp_expr(ctx, x)), order, j)
            _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
            push!(ends, !_cpp_is_nothing(value) && _cpp_holds_array(value.T) && _cpp_ends_in_tuple(ctx, x, value, final))
            if _cpp_is_nothing(value)
                push!(values, value)
                continue
            end
            name = _cpp_name!(ctx, :tuple_element)
            _cpp_line!(ctx, _cpp_reference(ctx, value.T) * name * " = " * value.code * ";")
            # The literal holds alone the storage of every element that held
            # its own alone: fresh, or a local read here for the last time.
            alone &= !_cpp_has_array(value.T) || _cpp_lazy_range(value.T) || _cpp_holds_alone(ctx, value)
            _cpp_pass_storage!(ctx, value.code, name, false)
            push!(values, _CppValue(name, value.T, value.owned))
            _cpp_hide!(ctx, "an earlier value of the same tuple", last(values))
        end
        _cpp_is_portable(ctx) || (ctx.locals[_CPP_HIDDEN_KEY] = hidden)
        _cpp_check_kept(ctx, order)
        tuple = _cpp_held_tuple!(ctx, values, i -> ends[i])
        if alone && _cpp_is_portable(ctx) && _cpp_has_array(tuple.T)
            push!(ctx.ownership.fresh, tuple.code)
            _cpp_note_elements!(ctx, tuple, [_cpp_trace(ctx, v.code) for v in values if _cpp_nests_arrays(v.T)])
        end
        return named ? _CppValue(tuple.code, NamedTuple{Tuple(names),tuple.T}, tuple.owned) : tuple
    elseif ex.head === :vect
        return _cpp_vector_literal(ctx, ex.args, nothing)
    elseif ex.head === :hcat || (ex.head === :vcat && !any(x -> Meta.isexpr(x, :row), ex.args))
        # `[a b]` and `[a; b]` call hcat and vcat. A literal with rows calls hvcat.
        return _cpp_expr(ctx, _array_literal_call(ex))
    elseif ex.head in (:<:, :>:) && length(ex.args) == 2
        a, b = (_cpp_type_operand(ctx, x) for x in ex.args)
        return _cpp_static_bool(ex.head === :<: ? a <: b : b <: a)
    elseif ex.head === :(::)
        value = _cpp_value(ctx, _cpp_expr(ctx, ex.args[1]))
        T = _cpp_expr(ctx, ex.args[2])
        T isa Type && value.T <: T || _cpp_error(ctx, "a failing type assertion is not translated yet")
        return value
    elseif ex.head === :(=)
        # Julia returns the RHS of an assignment, before a declared local's
        # storage conversion. Materialize once before updating that storage.
        value = _cpp_value(ctx, _cpp_expr(ctx, ex.args[2]))
        _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
        _cpp_is_nothing(value) && (_cpp_assign!(ctx, ex.args[1], value); return value)
        # The assigned value has two holders: the name and the expression.
        _cpp_check_grown_alias(ctx, ex.args[1], ex.args[2], value)
        name = _cpp_name!(ctx, :assigned_value)
        _cpp_line!(ctx, _cpp_reference(ctx, value.T) * name * " = " * value.code * ";")
        original = _CppValue(name, value.T, value.owned)
        _cpp_assign_in_order!(ctx, ex.args[1], ex.args[2], original)
        # The exception runtime's local holds the array itself (`cpp_aliases.jl`).
        !_cpp_is_portable(ctx) && ex.args[1] isa Symbol && _cpp_owns_array(original) && return ctx.locals[ex.args[1]]
        return original
    elseif ex.head === :local
        _cpp_statement!(ctx, ex)
        return _CppValue("", Nothing)
    elseif ex.head === :.
        call = Emission.dotted_keywords(_cpp_refusal(ctx), ex)
        call === nothing || return _cpp_dotted_keywords(ctx, call)
        object = _cpp_expr(ctx, ex.args[1])
        field = ex.args[2] isa QuoteNode ? ex.args[2].value : ex.args[2]
        object isa Module && return _cpp_lookup(_cpp_subcontext(ctx; mod = object, locals = Dict{Symbol,Any}()), field)
        return _cpp_field(ctx, _cpp_value(ctx, object), field)
    elseif ex.head === Symbol("'") && length(ex.args) == 1
        # Postfix `x'` is `adjoint(x)`.
        value = _cpp_expr(ctx, ex.args[1])
        _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
        return _cpp_call(ctx, adjoint, Any[value])
    elseif ex.head === :comprehension
        return _cpp_comprehension(ctx, only(ex.args), nothing)
    elseif ex.head === :typed_comprehension
        T = _cpp_expr(ctx, ex.args[1])
        T isa Type || _cpp_error(ctx, "a typed comprehension's element type must resolve to a type")
        return _cpp_comprehension(ctx, ex.args[2], T)
    elseif ex.head === :macrocall
        _cpp_transparent_macro(ex) && return _cpp_expr(ctx, ex.args[end])
        wide = _cpp_int128_macro(ex)
        wide === nothing || return _cpp_literal(ctx, wide)
    elseif _cpp_function_literal(ex) !== nothing
        return _cpp_closure(ctx, ex)
    elseif Meta.isexpr(ex, :do, 2)
        # `g(x) do v … end` is `g(v -> …, x)`.
        return _cpp_expr(ctx, Emission.desugar_do(ex.args...))
    elseif ex.head === :curly
        return _cpp_curly(ctx, ex)
    elseif ex.head === :string
        return _cpp_interpolation(ctx, ex.args)
    elseif _cpp_is_broadcast_assignment(ex)
        return _cpp_broadcast_assign!(ctx, ex)
    end
    _cpp_error(ctx, "source construct `", ex.head, "` is not translated yet: ", ex)
end

# A vector literal: `[x, y, …]` (`T === nothing`) or the typed `T[x, y, …]`.
# The elements run in order. Julia then converts each to the element type, the
# promoted type of the elements or `T`, so a converted element is that type's
# `T(x)` translation and the C++ element type is the recorded one. `T[]` is an
# empty `Vector{T}`; an untyped `[]` has no element type.
#
# `evaluate` gives each element's value: the translation of its source
# expression, or, for the call form `Base.vect(x, y)` and `getindex(T, x, y)`
# that a graph node holds (a literal a program binds to a name, or passes to a
# kernel), its operand as it already is.
function _cpp_vector_literal(ctx, args, T, evaluate = x -> _cpp_expr(ctx, x))
    values = Any[]
    for x in args
        value = _cpp_value(ctx, _cpp_literal(ctx, evaluate(x)))
        _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
        name = _cpp_name!(ctx, :literal_element)
        _cpp_line!(ctx, "auto $name = $(value.code);")
        push!(values, _CppValue(name, value.T, value.owned))
    end
    typed = T !== nothing
    if !typed
        isempty(values) && _cpp_error(ctx, "an untyped empty vector has no C++ element type")
        T = promote_type((x.T for x in values)...)
    end
    return _cpp_vector_of(ctx, values, T; typed)
end

# A fresh `Vector{T}` of `values`, each converted to `T` by its `T(x)`
# translation.
function _cpp_vector_of(ctx, values, T; typed = false)
    values = Any[x.T === T ? x : _cpp_value(ctx, _cpp_call(ctx, T, Any[x])) for x in values]
    helds = _CppHeld[_cpp_as_element(ctx, x, typed ? T : nothing) for x in values if _cpp_holds_array(T)]
    type = _cpp_array_element(ctx, T)
    elements = join((x.code for x in values), ", ")
    code = _cpp_is_portable(ctx) ? "rk_cpp::array_values<$type>(rk_context, {" * elements * "})" :
        "std::vector<" * _cpp_type(T) * ">{" * elements * "}"
    push!(ctx.ownership.built, code)
    return _cpp_note_elements!(ctx, _CppValue(code, Vector{T}, true), helds)
end

# A type test of types known while translating (`typeof(x) <: Number`,
# `x isa AbstractVector`, `eltype(v) === Float64`) is a constant, as Julia's
# compiler folds it for concrete argument types. Its value carries the
# constant as its literal, so a conditional, `!`, `&&` or `||` written around
# the test is decided while translating too: the arm Julia does not run is not
# translated, as `jax_source` leaves it out. A local assigned that result
# once retains the decision (`_cpp_assign!`).
_cpp_static_bool(x::Bool) = _CppValue(x ? "true" : "false", Bool, false, x)
_cpp_static_condition(value) =
    value isa _CppValue && value.T === Bool && value.literal isa Bool ? value.literal : nothing
function _cpp_type_operand(ctx, ex)
    T = _cpp_expr(ctx, ex)
    T isa Type || _cpp_error(ctx, "the type test of `", ex, "`, which is not a type known while translating, ",
                             "is not translated yet; a test of `typeof(x)`, `eltype(x)` or a named type is")
    T
end
# Julia writes an `elseif` condition as a block holding its line and the
# condition; a block of one expression is that expression.
function _cpp_condition_source(ex)
    Meta.isexpr(ex, :block) || return ex
    statements = filter(x -> !(x isa LineNumberNode), ex.args)
    length(statements) == 1 ? only(statements) : ex
end
# The arm a conditional used as a value takes when its condition is known
# while translating: the arm alone, and the locals it assigns are defined
# after the conditional as when every completing arm assigns them.
function _cpp_static_arm(ctx, arm; final = false)
    slots = _cpp_branch_open!(ctx, (arm,))
    completing = Dict{Symbol,Any}[]
    completed = isempty(slots) ? nothing : function (child)
        _cpp_branch_epilogue!(child, slots)
        push!(completing, child.locals)
    end
    value = _cpp_lambda(ctx, arm; completed, final)
    _cpp_branch_close!(ctx, slots, completing)
    value
end

function _cpp_boolean(ctx, value)
    value = _cpp_value(ctx, value)
    value = _cpp_bottom_as(ctx, value, Bool)
    value.T === Bool || _cpp_error(ctx, "non-Boolean control operand is not translated yet")
    value.code
end

# The condition of an `if` or `while` statement, which brings its own pair of
# parentheses, without the pairs that enclose all of `code`: Clang's
# -Wparentheses-equality (in -Wall) reads `if ((a == b))` as a mistyped
# assignment. An operand whose parentheses this cannot match exactly (a
# character literal or a comment, which RK does not emit) keeps them.
function _cpp_statement_condition(code::AbstractString)
    while _cpp_enclosed(code)
        code = SubString(code, nextind(code, firstindex(code)), prevind(code, lastindex(code)))
    end
    String(code)
end
# Whether the parenthesis opening `code` closes at its last character. RK's
# string literals hold no unescaped quote (`_cpp_string_literal`).
function _cpp_enclosed(code::AbstractString)
    startswith(code, '(') && endswith(code, ')') || return false
    depth, quoted, escaped, previous = 0, false, false, ' '
    for (i, c) in pairs(code)
        if quoted
            if escaped
                escaped = false
            elseif c == '\\'
                escaped = true
            elseif c == '"'
                quoted = false
            end
        elseif c == '"'
            quoted = true
        elseif c == '\'' || (previous == '/' && (c == '/' || c == '*'))
            return false
        elseif c == '('
            depth += 1
        elseif c == ')'
            depth -= 1
            depth == 0 && return i == lastindex(code)
        end
        previous = c
    end
    false
end

# The declaration `const <type> <name>` of a range-`for` element that Julia
# binds to `symbol`, marked [[maybe_unused]] when none of `reads`, the Julia
# code that can read it, names `symbol`. -Wall's -Wunused-variable reports an
# element that is never read, and Julia's own spelling of such a loop,
# `for _ in 1:n`, still binds one.
function _cpp_range_element(type, name, symbol::Symbol, reads...)
    read = any(ex -> _kernel_mentions_any(ex, Set([symbol])), reads)
    "const " * type * " " * name * (read ? "" : " [[maybe_unused]]")
end

function _cpp_index(ctx, value)
    value = _cpp_value(ctx, value)
    value = _cpp_bottom_as(ctx, value, Int64)
    value.T <: Integer && value.T !== Bool || _cpp_error(ctx,
        "vector indexing with ", value.T, " is not translated; an integer index is required")
    value.code
end

function _cpp_alias_equal(ctx, a::_CppValue, b::_CppValue)
    a.T === b.T || return "false"
    if a.T <: Real
        x, y = a.code, b.code
        a.T <: AbstractFloat || return "($x == $y)"
        return "(($x == $y && ($x != 0 || std::signbit($x) == std::signbit($y))) || " *
               "(std::isnan($x) && std::isnan($y)))"
    elseif a.T <: AbstractVector
        equal = _cpp_name!(ctx, :aliases_equal)
        i = _cpp_name!(ctx, :alias_index)
        _cpp_line!(ctx, "bool $equal = rk_cpp::length($(a.code)) == rk_cpp::length($(b.code));")
        _cpp_line!(ctx, "for (int64_t $i = 1; $equal && $i <= rk_cpp::length($(a.code)); ++$i) {")
        left = _CppValue("rk_cpp::at($(a.code), $i)", eltype(a.T))
        right = _CppValue("rk_cpp::at($(b.code), $i)", eltype(b.T))
        comparison = _cpp_alias_equal(ctx, left, right)
        _cpp_line!(ctx, "$equal = $comparison;")
        _cpp_line!(ctx, "}")
        return equal
    end
    _cpp_error(ctx, "alias consistency for ", a.T, " is not translated yet")
end

# A record whose fields are read: `std::get` returns a reference into the
# record. A record no local holds (a call's result, a `std::make_tuple`, a
# wrapped body) is a temporary that C++ destroys at the end of its statement,
# so a field of it that a later line binds by reference (`auto&& rk_argument =
# std::get<0>(kernel_two(rk_context, rk_n));`) would read a destroyed handle.
# Such a record is held in a local first, as `t = two(n); t[1]` holds it
# (snag `portable-c-eleme-62626b3e`). A local, a parameter and a field of one
# already name storage that outlives the statement.
_cpp_names_storage(code) = occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", code) ||
    ((m = match(r"^std::get<[0-9]+>\((.*)\)$", code)) !== nothing && _cpp_names_storage(m.captures[1]))
# `sum` and `prod` of a tuple of numbers of one type, its fields added or
# multiplied left to right as Julia folds them, each first converted as
# `Base.add_sum` and `Base.mul_prod` convert it (small integers to `Int`).
# The fields are the tuple type's, so the fold is structural.
function _cpp_tuple_fold(ctx, f, a::_CppValue)
    E = eltype(a.T)
    fieldcount(a.T) > 0 && E in _CPP_SCALAR_TYPES && all(==(E), fieldtypes(a.T)) || _cpp_error(ctx,
        "`", f, "` of a ", a.T, " is not translated yet; of a nonempty tuple of numbers of one type it is")
    T = Base.promote_op(f === sum ? Base.add_sum : Base.mul_prod, E, E)
    held = _cpp_held_record(ctx, a)
    fields = Any[_cpp_call(ctx, T, Any[_cpp_record_field(ctx, held, i)]) for i in 1:fieldcount(a.T)]
    foldl((x, y) -> _cpp_call(ctx, f === sum ? (+) : (*), Any[x, y]), fields)
end
function _cpp_held_record(ctx, value::_CppValue)
    _cpp_names_storage(value.code) && return value
    # The exception runtime's record holds its arrays: a copy would not see a
    # write. Another arm's local names storage too, and so may a conditional.
    shared = !_cpp_is_portable(ctx) && _cpp_holds_array(value.T) && _cpp_is_lvalue(ctx, value.code)
    shared && !haskey(ctx.ownership.views.objects, value.code) && return value
    name = _cpp_name!(ctx, :record)
    _cpp_line!(ctx, (shared ? "auto& " : "auto ") * name * " = " * value.code * ";")
    _cpp_pass_storage!(ctx, value.code, name, false)
    _CppValue(name, value.T, value.owned, value.literal)
end

# The field `field` of a record, the named tuple a kernel body reads as
# `record.field` and `record_input` reads for a port, or a factorization's
# factor (`_cpp_factor_field`, cpp_linalg.jl): the element at its position.
function _cpp_field(ctx, value::_CppValue, field::Symbol)
    _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
    value.T <: KernelObjectValue && return _cpp_kernel_object_field(ctx, value, field)
    _record_struct(value.T) && return _cpp_record_property(ctx, value, field)
    i = value.T <: NamedTuple ? findfirst(==(field), fieldnames(value.T)) :
        _cpp_factor_types(value.T) !== nothing ? _cpp_factor_field(ctx, value.T, field) :
        _cpp_error(ctx, "field access on ", value.T)
    i === nothing && _cpp_error(ctx, "no field `$field` in ", value.T)
    value = _cpp_held_record(ctx, value)
    _CppValue("std::get<$(i-1)>(" * value.code * ")", _cpp_record_type(value.T, i),
              _cpp_field_owned(value.owned, i))
end
_cpp_call(ctx, ::_RecordField{Name}, args) where {Name} =
    _cpp_field(ctx, _cpp_value(ctx, only(args)), Name)

# Element `i` of `(a, b, …) = value`, the one Julia binds through
# `Base.indexed_iterate` (`_kernel_destructure_element`): a tuple's or named
# tuple's field, a QR factorization's Q and R, an eigendecomposition's values
# and vectors, and a vector's entry `i`, a `BoundsError` when it is shorter.
# A struct or a kernel object's value iterates by methods of its own, if any,
# which are not translated. The plate cell's element reads
# (`_plate_cell_plan`), a one-name `(a,) = value` (`_kernel_add_first!`), a
# multi-output recipe of a vector and a source assignment of one read it here.
function _cpp_destructure_element(ctx, value, i::Int)
    value = _cpp_value(ctx, value)
    _cpp_is_bottom(value) && return _cpp_bottom!(ctx, value)
    T = value.T
    if _cpp_is_record(T) && !_record_struct(T) && !(T <: KernelObjectValue)
        n = length(_cpp_record_types(T))
        i <= n || _cpp_error(ctx, "destructuring ", i, " values from a ", T,
                             " of ", n, " throws a BoundsError")
        value = _cpp_held_record(ctx, value)
        return _CppValue("std::get<$(i-1)>(" * value.code * ")", _cpp_record_type(T, i),
                         _cpp_field_owned(value.owned, i))
    elseif T <: AbstractVector
        return _cpp_call(ctx, getindex, Any[value, _cpp_literal(ctx, Int64(i))])
    end
    _cpp_error(ctx, "destructuring a ", T, " iterates it, which has no C++ translation; ",
               "read its fields or entries by name or position")
end
_cpp_call(ctx, ::_KernelDestructureElement{I}, args) where {I} =
    _cpp_destructure_element(ctx, only(args), I)
_cpp_call(ctx, ::typeof(_kernel_destructure_first), args) =
    _cpp_destructure_element(ctx, only(args), 1)

# A kernel object called with values (`lognormal(mu, s)`,
# `gamma(; shape, scale)`): its `KernelObjectValue`, the `std::tuple` of its
# parameters. The emission keeps the object under the value's type, so a
# function the value is passed to reads `d.location` as the tuple's element
# and `d.cdf(x)` as a call of the endpoint's kernel over the parameters.
struct _CppKernelObjectEndpoint
    spec::KernelSpec
    parameters::Vector{_CppValue}
end
function _cpp_kernel_object_call(ctx, f, arguments)
    positional, names, named = Any[], Symbol[], Any[]
    for a in arguments
        for p in (a isa Expr && a.head === :parameters ? a.args : (a,))
            p isa Symbol && a isa Expr && a.head === :parameters && (p = Expr(:kw, p, p))
            if p isa Expr && p.head === :kw && p.args[1] isa Symbol
                push!(names, p.args[1])
                push!(named, p.args[2])
            else
                a isa Expr && a.head === :parameters && _cpp_error(ctx,
                    "the kernel object `", f, "` takes named parameters as `name = value`")
                push!(positional, p)
            end
        end
    end
    isempty(named) || isempty(positional) || _cpp_error(ctx, "the kernel object `", f,
        "` called with both positional and named parameters")
    any(n -> n === :have || n === :want, names) && _cpp_error(ctx,
        "the graph view of the kernel object `", f, "` is not a value")
    values = Any[]
    order = _cpp_operand_order(isempty(named) ? positional : named)
    for (j, x) in enumerate(isempty(named) ? positional : named)
        v = _cpp_expr(ctx, x)
        # The parameters are read in one C++ expression.
        order === nothing || (v = _cpp_argument!(ctx, _cpp_keep!(ctx, v, order, j), false))
        _cpp_is_bottom(v) && return _cpp_bottom!(ctx, v)
        push!(values, v)
    end
    _cpp_kernel_object_value(ctx, f,
        isempty(named) ? _kernel_object_parameter_names(f) : Tuple(names), values)
end
function _cpp_kernel_object_value(ctx, f, names, args)
    values = _CppValue[]
    for a in args
        a isa _CppValue || _cpp_error(ctx, "the kernel object `", f, "` called with `", a,
            "`: a kernel-valued port is not translated")
        push!(values, a)
    end
    names isa Tuple{Vararg{Symbol}} && length(names) == length(values) ||
        _cpp_error(ctx, "the kernel object `", f, "` called with ", length(values),
                   " value(s); its parameters are ",
                   names === nothing ? "named only" : join(names, ", "))
    O = typeof(f)
    known = get!(ctx.helpers.cache, (:kernel_object, O), f)
    known === f || _cpp_error(ctx, "two different kernel objects of type `", O, "` in one emission")
    tuple = _cpp_tuple(values)
    _CppValue(tuple.code, KernelObjectValue{O,NamedTuple{names,tuple.T}}, tuple.owned)
end
function _cpp_kernel_object_field(ctx, value::_CppValue, field::Symbol)
    O, P = value.T.parameters
    names = fieldnames(P)
    i = findfirst(==(field), names)
    value = _cpp_held_record(ctx, value)
    i === nothing || return _CppValue("std::get<$(i-1)>(" * value.code * ")", fieldtype(P, i),
                                      _cpp_field_owned(value.owned, i))
    object = get(ctx.helpers.cache, (:kernel_object, O), nothing)
    object === nothing && _cpp_error(ctx, "the kernel object of a `", value.T,
                                     "` value constructed outside this emission")
    spec = try
        _kernel_object_value_endpoint(object, names, field)
    catch err
        err isa ArgumentError || rethrow()
        _cpp_error(ctx, err.msg)
    end
    _CppKernelObjectEndpoint(spec, _CppValue[_cpp_kernel_object_field(ctx, value, n) for n in names])
end

function _cpp_call(ctx, ::_AliasInputs{Names}, args) where {Names}
    values = _cpp_value.(Ref(ctx), args)
    for i in 2:length(values)
        valid = _cpp_alias_equal(ctx, first(values), values[i])
        message = "HAVE ports $(Names[1]) and $(Names[i]) have conflicting values for one graph value"
        quoted = "\"" * replace(message, "\\" => "\\\\", "\"" => "\\\"", "\n" => "\\n", "\r" => "\\r") * "\""
        _cpp_guard!(ctx, "!($valid)", 4, "std::invalid_argument(" * quoted * ")")
    end
    first(values)
end

# Julia's `length` of a string counts its characters, and its `lastindex` and
# `eachindex` give where they start, which a string's bytes alone do not:
# refused rather than read as a vector of bytes.
_cpp_text_positions(ctx, f, value) = value isa _CppValue && value.T <: AbstractString && _cpp_error(ctx,
    "`", f, "` of a `", value.T, "` counts or steps through its characters, which C++ emission does ",
    "not translate yet; `isempty`, `==` and `isequal` of text translate")
# The call forms of a type test (`isa(x, T)`, `<:(S, T)`, `isnothing(x)`,
# `ismissing(x)`) and a comparison of two types (`eltype(x) === Float64`): a
# constant (`_cpp_static_bool`), or `nothing` for a call that is not one.
function _cpp_type_test(ctx, f, args)
    if f === isa
        length(args) == 2 || return nothing
        value, T = args
        T isa Type || _cpp_error(ctx, "`isa` with a type not known while translating is not translated yet")
        return _cpp_decided_isa(ctx, value, T, isa)
    elseif f === (<:) || f === (>:)
        length(args) == 2 && all(a -> a isa Type, args) || _cpp_error(ctx,
            "`", f, "` of operands that are not types known while translating is not translated yet")
        return _cpp_static_bool(f(args...))
    elseif f in (===, !==, ==, !=) && length(args) == 2 && all(arg -> _cpp_char_literal(arg) !== nothing, args)
        return _cpp_static_bool(f(args[1].literal, args[2].literal))
    elseif (f === (===) || f === (!==) || f === (==) || f === (!=)) && length(args) == 2 &&
           all(a -> a isa Type, args)
        return _cpp_static_bool(f(args...))
    elseif (f === (===) || f === (!==) || f === (==) || f === (!=)) && length(args) == 2 &&
           any(_cpp_is_nothing, args)
        # `x === nothing`: `nothing` is the one value of its type, and a C++
        # value's type is its Julia type, so the types decide it. Julia's `==`
        # of `nothing` and any other value is `===`.
        S, T = _cpp_argtypes(args)
        same = S === Nothing && T === Nothing
        if _cpp_is_optional_index(S) || _cpp_is_optional_index(T)
            test = _cpp_type_test(ctx, isa, Any[args[_cpp_is_optional_index(S) ? 1 : 2], Nothing])
            return f === (===) || f === (==) ? test : _CppValue("(!" * test.code * ")", Bool)
        end
        same || typeintersect(S, T) === Union{} || _cpp_error(ctx,
            "`", f, "` of a ", S, " and a ", T, " depends on the runtime value; it is not translated yet")
        return _cpp_static_bool(f === (===) || f === (==) ? same : !same)
    elseif (f === isnothing || f === ismissing) && length(args) == 1
        # `nothing` and `missing` are each the one value of their type, so the
        # operand's type decides the test: a value whose type excludes
        # `Missing` (a number's, a string's) is never missing.
        return _cpp_decided_isa(ctx, only(args), f === isnothing ? Nothing : Missing, f)
    end
    nothing
end
# `isa(value, T)` decided by the operand's type, or a refusal that names the
# test `f` as written (`isa`, `isnothing` or `ismissing`).
function _cpp_decided_isa(ctx, value, T, f)
    # A fieldless dispatch tag is the Julia value itself. It has no C++
    # storage. A slice write's placeholder, in contrast, stands for a view.
    if f === isa && _cpp_singleton(typeof(value)) && !(value isa _CppSliceWrite)
        return _cpp_static_bool(value isa T)
    end
    S = value isa Union{Type,Function,_CppTransposed,_CppSlices} ? _cpp_operand_type(value) :
        _cpp_julia_type(_cpp_value(ctx, value).T)
    S <: T && return _cpp_static_bool(true)
    # A C++ value's type is its Julia type, so a type disjoint from it decides the test too.
    typeintersect(S, T) === Union{} && return _cpp_static_bool(false)
    # A position `findfirst` gives is `nothing` where it holds 0 (`cpp_optional_index.jl`).
    if _cpp_is_optional_index(S)
        position = _cpp_value(ctx, value)
        return _CppValue("(" * position.code * (Nothing <: T ? " == 0)" : " != 0)"), Bool)
    end
    _cpp_error(ctx, "`", f, "` of a ", S, f === isa ? " and $T" : "",
               " depends on the runtime value; it is not translated yet")
end

# Julia's one-operand `*`, `+`, `&`, `|` and `xor` return their operand
# (`*(x::Number)`, `+(x::Number)` and `&(x::Integer)` are `x`), except that
# `+` of a Bool is an Int. C++ reads those spellings as a dereference, a
# promotion to `int`, an address-of and no expression at all, so the value is
# the operand itself, converted only where Julia converts it. `-` negates,
# as the caller translates it. `/` has no one-operand method, and a
# one-operand comparison is a function (`Base.Fix2`), not a value.
function _cpp_one_operand(ctx, f, x::_CppValue)
    # `>(0)` is Julia's `Base.Fix2(>, 0)`: a function of its first operand,
    # here a function value capturing the second (`all(>(0), v)`).
    f in (<, <=, >, >=, ==, !=) && return _cpp_fixed_second(ctx, f, x)
    f in (*, +, &, |, xor) || _cpp_error(ctx, "`", f, "` of one operand is not a value: ",
        f === (/) ? "Julia has no such method" : "Julia returns a function (`Base.Fix2`)")
    T = Base.promote_op(f, x.T)
    T === x.T && return x
    T in _CPP_SCALAR_TYPES && x.T in _CPP_SCALAR_TYPES || _cpp_error(ctx,
        "`", f, "` of one ", x.T, " operand is not translated yet")
    _CppValue("static_cast<" * _cpp_type(T) * ">(" * x.code * ")", T)
end

function _cpp_call(ctx, f, args)
    f isa _CppValue && _cpp_error(ctx, "runtime callable arguments are not translated yet")
    # Only a package's function takes trailing arguments it may not read.
    any(a -> a isa _CppTrailing, args) && !_cpp_package_function(f) &&
        _each(a -> a isa _CppTrailing && _cpp_value(ctx, a), args)
    if any(_cpp_labelled, args)
        labelled = _cpp_label_call(ctx, f, args)
        labelled === nothing || return labelled
    end
    table = _cpp_table_call(ctx, f, args)
    table === nothing || return table
    f === zip && return _cpp_zip(ctx, args)
    f === enumerate && length(args) == 1 && return _cpp_enumerate_value(ctx, only(args))
    f === collect && length(args) == 1 && args[1] isa _CppZip && return _cpp_value(ctx, args[1])
    if any(_cpp_record_operand, args)
        record = _cpp_record_call(ctx, f, args)
        record === nothing || return record
    end
    if (f === eachrow || f === eachcol) && length(args) == 1
        return _cpp_slices(ctx, f, only(args))
    end
    if !isempty(args) && first(args) isa _CppSlices
        read = _cpp_slices_call(ctx, f, args)
        read === nothing || return read
    end
    if any(a -> a isa _CppTransposed, args)
        read = _cpp_transposed_call(ctx, f, args)
        read === nothing || return read
    end
    f isa Union{_KernelObjectSkeleton,KernelObjectSpec} &&
        return _cpp_kernel_object_value(ctx, f, _kernel_object_parameter_names(f), args)
    f isa _CppKernelObjectEndpoint && return _cpp_call(ctx, f.spec, Any[f.parameters; args])
    f isa _TypeOperation && return _cpp_call(ctx, _type_operation_type(f), args)
    f === _native_mul && return _cpp_call(ctx, *, args)
    f === _native_exp && return _cpp_call(ctx, exp, args)
    f === _kernel_tuple_pack && return _cpp_held_tuple!(ctx, _cpp_value.(Ref(ctx), args))
    if f isa _KernelRecord
        fields = _cpp_held_tuple!(ctx, _cpp_value.(Ref(ctx), args))
        return _CppValue(fields.code, NamedTuple{_record_names(f),fields.T}, fields.owned)
    end
    f === stack && return _cpp_stack(ctx, args, Pair{Symbol,Any}[])
    f === cumsum && return _cpp_cumsum(ctx, args, Pair{Symbol,Any}[])
    (f === _native_vcat || f === vcat) && return _cpp_cat(ctx, :vcat, args)
    (f === _native_hcat || f === hcat) && return _cpp_cat(ctx, :hcat, args)
    f === Base.add_sum && return _cpp_call(ctx, +, args)
    f === Base.mul_prod && return _cpp_call(ctx, *, args)
    # The optional sum producer of a port that also has a direct formula
    # (`_grouped_sum`): without bound data the planner may choose it for an
    # entry, as for the fused Binomial form whose coefficient the entry takes
    # as an input. It is the sum of its rows, plus its offset.
    if f === _grouped_sum
        total = _cpp_call(ctx, sum, Any[first(args)])
        return length(args) == 1 ? total : _cpp_call(ctx, +, Any[total, args[2]])
    end
    f in (_native_broadcasted, Base.Broadcast.broadcasted) &&
        return _CppBroadcast(first(args), Any[_cpp_stored_entries(ctx, a) for a in args[2:end]])
    f in (_native_broadcast_materialize, Base.materialize) &&
        return _cpp_materialize(ctx, only(args))
    f === broadcast && return _cpp_materialize(ctx,
        _CppBroadcast(first(args), Any[_cpp_stored_entries(ctx, a) for a in args[2:end]]))
    f === Base.literal_pow && return _cpp_literal_pow(ctx, args...)
    f === throw && return _cpp_throw!(ctx, args)
    f === error && return _cpp_throw!(ctx, Any[_cpp_exception(ctx, ErrorException, args)])
    f === _runtime_check && return _cpp_runtime_check!(ctx, args)
    _cpp_exception_info(f) === nothing || return _cpp_exception(ctx, f, args)
    if f === _input_check
        _cpp_input_check(ctx, first(args), args[2:end])
        return _CppValue("", Nothing)
    elseif _authored_check(f)
        _cpp_authored_check(ctx, f, args)
        return _CppValue("", Nothing)
    end
    tested = _cpp_type_test(ctx, f, args)
    tested === nothing || return tested
    if f isa Type && f !== Union{} && f <: NamedTuple
        named = _cpp_named_tuple(ctx, f, args)
        named === nothing || return named
    end
    if f in (==, !=, ===, !==, isequal, <, <=, >, >=, searchsortedfirst) &&
       any(x -> x isa _CppValue && x.T === _CppMessageTemplate, args)
        _cpp_error(ctx, "portable string interpolation supplies an error message only. ",
            "Pass the computed label as input or compare with a string literal.")
    end
    f === (*) && any(x -> x isa _CppValue && _cpp_textual(x.T), args) &&
        return _cpp_string_product(ctx, args)
    f === string && return _cpp_string_call(ctx, args)
    f isa _CppJoinedPart && return _cpp_joined_part!(ctx, f, only(args))
    if f === join && length(args) in 1:3 && first(args) isa _CppValue
        part = gensym(:joined_element)
        return _cpp_join(ctx, Expr(:generator, part, Expr(:(=), part, first(args))), args[2:end])
    end
    if any(_cpp_is_nothing, args)
        called = _cpp_nothing_call(ctx, f, args)
        called === nothing || return called
    end
    if any(arg -> arg isa AbstractIrrational, args)
        result = _cpp_irrational_call(ctx, f, args)
        result === nothing || return result
    end
    if any(_cpp_is_optional_index, args)
        used = _cpp_optional_index_call(ctx, f, args)
        used === nothing || return used
    end
    _cpp_folds(f, args) && return foldl((a, b) -> _cpp_call(ctx, f, Any[a, b]), args)
    library = _cpp_library_call(ctx, f, args)
    library === nothing || return library
    # `isequal(x)` is `Base.Fix2(isequal, x)`, as `==(x)` is (`_cpp_one_operand`).
    f === isequal && length(args) == 1 && return _cpp_fixed_second(ctx, isequal, _cpp_value(ctx, only(args)))
    if f in (+, -, *, /, <, <=, >, >=, ==, !=, &, |, xor)
        values = _push_each!(Any[], (_cpp_value(ctx, a) for a in args))
        length(values) == 1 && f !== (-) && return _cpp_one_operand(ctx, f, only(values))
        _cpp_has_int128(values) && return _cpp_int128_operation(ctx, f, values)
        comparison = _cpp_mixed_comparison(ctx, f, values)
        comparison === nothing || return comparison
        op = f === xor ? "^" : string(nameof(f))
        code = length(values) == 1 ? "(" * op * only(values).code * ")" :
               "(" * join((v.code for v in values), " " * op * " ") * ")"
        T = Base.promote_op(f, (v.T for v in values)...)
        # No result type: Julia has no method for these operands (`"a" + "b"`),
        # and C++ would read the operator as one that returns no value.
        T === Union{} && !any(_cpp_is_bottom, values) && _cpp_error(ctx, "`", f, "` of ",
            join((_cpp_julia_type(v.T) for v in values), ", "), " has no method in Julia")
        # C++ promotes `bool & bool` (and `|`, `^`) to `int`; Julia keeps Bool.
        # Cast back so a store, binding or deduced template sees Julia's type.
        # Both operands are still evaluated, as Julia's `&` and `|` do.
        f in (&, |, xor) && T === Bool && (code = "static_cast<bool>" * code)
        T <: AbstractFloat && f in (+, *) && any(v -> v.T === Bool, values) &&
            return _cpp_bool_arithmetic(f, T, values)
        if f in (+, -, *) && T <: Integer
            operation = f === (+) ? "add" : f === (-) ? "subtract" : "multiply"
            if length(values) == 1
                f === (-) && (code = "rk_cpp::subtract<$(_cpp_type(T))>(0, $(only(values).code))")
            else
                code = first(values).code
                for value in values[2:end]
                    code = _cpp_integer_arithmetic(ctx, operation, T, code, value.code)
                end
            end
        end
        if f === /
            T = Base.promote_op(/, (v.T for v in values)...)
            code = "(static_cast<$(_cpp_type(T))>(" * values[1].code * ") / " * values[2].code * ")"
        end
        return _CppValue(code, T)
    elseif f === !
        decided = _cpp_static_condition(only(args))
        decided === nothing || return _cpp_static_bool(!decided)
        return _CppValue("(!" * _cpp_boolean(ctx, only(args)) * ")", Bool)
    elseif f === ifelse
        length(args) == 3 || _cpp_error(ctx, "ifelse requires three operands")
        condition, left, right = _cpp_value.(Ref(ctx), args)
        _cpp_boolean(ctx, condition)
        left.T === right.T || _cpp_error(ctx,
            "ifelse operands have different types: ", left.T, " and ", right.T)
        left.T in _CPP_SCALAR_TYPES || _cpp_error(ctx,
            "ifelse result representation for ", left.T, " is not translated yet")
        # Every call operand is eager, including callers that bypass source
        # expression lowering. Bind in Julia order before the value selection;
        # portable bindings also propagate the first error before the next one.
        names = String[]
        for value in (condition, left, right)
            name = _cpp_name!(ctx, :ifelse_operand)
            _cpp_line!(ctx, "auto $name = $(value.code);")
            push!(names, name)
        end
        return _CppValue("($(names[1]) ? $(names[2]) : $(names[3]))", left.T)
    elseif f in (floor, ceil, trunc) && length(args) == 2
        T, value = args
        T isa Type && T <: Integer || _cpp_error(ctx,
            "typed rounding with result type ", T, " is not translated yet")
        # Round before converting, keeping the existing range and nonfinite
        # checks. Integer inputs retain their precision through the unary form.
        rounded = _cpp_call(ctx, f, Any[value])
        return _cpp_call(ctx, T, Any[rounded])
    elseif f in (iszero, isone) && length(args) == 1 && _cpp_operand_type(only(args)) in _CPP_SCALAR_TYPES
        # Julia's `x == 0` (`x == 1`): -0.0 is zero, NaN is neither.
        value = _cpp_value(ctx, only(args))
        return _CppValue("(" * value.code * (f === iszero ? " == 0)" : " == 1)"), Bool)
    elseif f in (exp, log, log1p, expm1, sqrt, sin, cos, tan, tanh, atanh, abs, floor, ceil, trunc, isfinite, isnan, isinf)
        value = _cpp_value(ctx, only(args))
        # Julia's `exp` of a matrix is that of the whole matrix, not of each entry.
        value.T <: AbstractArray && _cpp_error(ctx, "`", f, "` of a whole `", value.T,
            "` is not translated; write `", f, ".(x)` if each entry is meant")
        name = string(nameof(f))
        name = f === abs ? "abs" : name
        T = f in (isfinite, isnan, isinf) ? Bool :
            f in (abs, floor, ceil, trunc) ? value.T : float(value.T)
        f in (floor, ceil, trunc) && value.T <: Integer && return value
        f === abs && value.T <: Unsigned && return value
        if value.T === Int128
            f === abs || _cpp_error(ctx, "`", f, "` of an Int128 is not translated yet; convert it with a checked `Int(x)` first")
            return _CppValue("rk_cpp::absolute_int128($(value.code))", Int128)
        end
        f === abs && value.T <: Integer && return _CppValue("rk_cpp::absolute<$(_cpp_type(value.T))>($(value.code))", value.T)
        prefix = f in (log, log1p, sqrt, sin, cos, tan, atanh) ? "rk_cpp::" : "std::"
        return _CppValue(prefix * name * "(" * value.code * ")", T)
    elseif f === LogExpFunctions.log1mexp
        return _cpp_log1mexp(ctx, args)
    elseif f === ^
        base, exponent = _cpp_value.(Ref(ctx), args)
        base.T <: AbstractFloat ||
            (base.T in _CPP_SCALAR_TYPES && exponent.T in _CPP_SCALAR_TYPES && exponent.T <: Integer) ||
            _cpp_error(ctx, "power of ", base.T, " by ", exponent.T, " is not translated yet")
        # Julia promotes two floats first; an integer exponent keeps the base's type.
        T = exponent.T <: AbstractFloat ? promote_type(base.T, exponent.T) : base.T
        code = T === base.T ? base.code : "static_cast<$(_cpp_type(T))>($(base.code))"
        return _CppValue("rk_cpp::power($code, $(exponent.code))", T)
    elseif f in (min, max)
        values = _cpp_value.(Ref(ctx), args)
        # Julia converts each operand to the promoted type, so a negative
        # signed operand beside an unsigned one is an InexactError there.
        _cpp_mixed_signedness(values) && _cpp_error(ctx, "`", f, "` of signed and unsigned integers",
            " is not translated yet; convert the operands to one integer type first")
        T = promote_type((v.T for v in values)...)
        return _CppValue("rk_cpp::" * string(nameof(f)) * "<" * _cpp_type(T) * ">({" *
                         join((v.code for v in values), ", ") * "})", T)
    elseif f === length || f === lastindex
        value = _cpp_value(ctx, only(args))
        value.T <: Union{Tuple,NamedTuple} && return _cpp_literal(ctx, fieldcount(value.T))
        _cpp_text_positions(ctx, f, value)
        return _CppValue("rk_cpp::length(" * _cpp_code(ctx, only(args)) * ")", Int64)
    elseif f === firstindex
        return _cpp_literal(ctx, Int64(1))
    elseif f === isempty
        value = only(args)
        # Text is empty when it holds no bytes, as Julia's `isempty` of a
        # string tests (`ncodeunits(s) == 0`).
        value isa _CppValue && (value.T <: AbstractString || value.T === _CppStepRange) &&
            return _CppValue("(" * value.code * ").empty()", Bool)
        return _CppValue("(rk_cpp::length(" * _cpp_code(ctx, only(args)) * ") == 0)", Bool)
    elseif f === eachindex
        length(args) == 1 || _cpp_error(ctx, "multiple eachindex arguments are not translated yet")
        _cpp_text_positions(ctx, f, only(args))
        return _CppValue("rk_cpp::range{1, rk_cpp::length(" * _cpp_code(ctx, only(args)) * ")}", UnitRange{Int64})
    elseif f === axes
        return _cpp_axes(ctx, args)
    elseif f === Base.Broadcast.broadcast_shape
        return _cpp_broadcast_shape(ctx, args)
    elseif f === Colon() || f === (:)
        length(args) == 3 && return _cpp_stepped_range(ctx, args)
        length(args) == 2 || _cpp_error(ctx, "a range of ", length(args), " parts has no method in Julia")
        return _CppValue("rk_cpp::range{" * join(_cpp_code.(Ref(ctx), args), ", ") * "}", UnitRange{Int64})
    elseif f === Base.OneTo || f === Base.OneTo{Int64} || f === Base.oneto
        return _cpp_oneto(ctx, args)
    elseif f in (zeros, ones, fill)
        if f === fill
            value = _cpp_value(ctx, args[1]); dims = args[2:end]; T = value.T
        else
            typed = first(args) isa Type
            T = typed ? args[1] : Float64
            T isa Type || _cpp_error(ctx, "array element type is not a type")
            dims = typed ? args[2:end] : args
            value = _CppValue(f === zeros ? "0" : "1", T)
        end
        # A shape tuple is structural in rank only; each extent stays a runtime value.
        if length(dims) == 1 && first(dims) isa _CppValue && first(dims).T <: Tuple
            shape = only(dims)
            dims = [_CppValue("std::get<$(i-1)>($(shape.code))", fieldtype(shape.T, i)) for i in 1:fieldcount(shape.T)]
        end
        length(dims) in 1:3 || _cpp_error(ctx, "array allocation supports one, two or three dimensions")
        length(dims) == 3 && !(T in _CPP_SCALAR_TYPES) && _cpp_error(ctx, "an array of `", T, "` with three axes is not translated yet; one of numbers is")
        n = join((_cpp_index(ctx, d) for d in dims), ", ")
        operation = _cpp_filled!(ctx, length(dims))
        code = "rk_cpp::$operation<" * _cpp_array_element(ctx, T) * ">(" * n * ", " * value.code * ")"
        push!(ctx.ownership.fresh, code)
        filled = _CppValue(code, Array{T,length(dims)}, true)
        return _cpp_has_array(T) ? _cpp_note_elements!(ctx, filled, [_cpp_trace(ctx, value.code)]) : filled
    elseif f === copy
        a = _cpp_value(ctx, only(args))
        _cpp_lazy_range(a.T) && return a
        a.T <: AbstractMatrix && push!(ctx.features, :matrix)
        T = _cpp_is_cube(a.T) ? a.T : a.T <: AbstractMatrix ? Matrix{eltype(a.T)} : Vector{eltype(a.T)}
        # Storage nothing else holds, read for the last time, is already the
        # copy: a callee copying a fresh argument before writing it takes it.
        a.owned === true && a.code in ctx.ownership.expiring && return _CppValue(a.code, T, true)
        code = "rk_cpp::copy(" * a.code * ")"
        push!(ctx.ownership.fresh, code)
        return _cpp_note_elements!(ctx, _CppValue(code, T, true), [_cpp_trace(ctx, a.code)])
    elseif f === sum || f === prod
        a = _cpp_value(ctx, only(args))
        a.T <: Union{Tuple,NamedTuple} && return _cpp_tuple_fold(ctx, f, a)
        T = Base.promote_op(f === sum ? Base.add_sum : Base.mul_prod, eltype(a.T), eltype(a.T))
        _cpp_has_array(T) && _cpp_error(ctx, f, " with an array-valued result is not translated yet")
        return _CppValue("rk_cpp::" * string(nameof(f)) * "<$(_cpp_type(T))>(" * a.code * ")", T)
    elseif (f === all || f === any) && length(args) == 1
        return _cpp_all_any(ctx, f, only(args))
    elseif f === Base.vect
        # A vector literal a graph node holds, `[x, y]` as the call Julia
        # lowers it to; the source form `[x, y]` is `_cpp_expr`'s `:vect`.
        return _cpp_vector_literal(ctx, args, nothing, identity)
    elseif f === getindex && !isempty(args) && args[1] isa Type
        # A typed vector literal a graph node holds, `T[x, y]`.
        return _cpp_vector_literal(ctx, args[2:end], args[1], identity)
    elseif f === getindex
        a = _cpp_value(ctx, args[1])
        index = args[2]
        _cpp_position(a.T) && length(args) == 2 && return _cpp_position_entry(ctx, a, index)
        if a.T <: Union{Tuple,NamedTuple}
            lit = index isa _CppValue ? index.literal : nothing
            if lit === nothing
                matched = index isa _CppValue ? match(r"^int(?:32|64)_t\((-?[0-9]+)\)$", index.code) : nothing
                matched === nothing || (lit = parse(Int, matched.captures[1]))
            end
            if !(lit isa Integer)
                fields = fieldtypes(a.T)
                isempty(fields) && _cpp_error(ctx, "indexing an empty tuple has no result type")
                T = first(fields)
                all(==(T), fields) && T in _CPP_SCALAR_TYPES ||
                    _cpp_error(ctx, "a runtime tuple index needs homogeneous scalar fields")
                a = _cpp_held_record(ctx, a)
                child = _cpp_subcontext(ctx)
                k = _cpp_name!(ctx, :tuple_index)
                _cpp_line!(child, "const int64_t $k = " * _cpp_index(ctx, index) * ";")
                _cpp_guard!(child, "$k < 1 || $k > $(length(fields))", 3,
                            "std::out_of_range(\"RK tuple index\")")
                # Tuple arity is structural; its index and field values stay
                # runtime inputs. No data-sized collection is expanded here.
                for j in 1:(length(fields) - 1)
                    _cpp_line!(child, "if ($k == $j) return std::get<$(j-1)>($(a.code));")
                end
                _cpp_line!(child, "return std::get<$(length(fields)-1)>($(a.code));")
                return _CppValue(_cpp_wrap(ctx, child.lines, T), T)
            end
            i = Int(lit)
            1 <= i <= fieldcount(a.T) || _cpp_error(ctx, "tuple index ", i, " is outside its structural fields")
            a = _cpp_held_record(ctx, a)
            return _CppValue("std::get<$(i-1)>(" * a.code * ")", fieldtype(a.T, i), _cpp_field_owned(a.owned, i))
        end
        (a.T <: AbstractMatrix || _cpp_is_cube(a.T)) && return _cpp_matrix_at(ctx, a, args[2:end])
        a.T <: AbstractVector && length(args) > 2 && return _cpp_matrix_at(ctx, a, args[2:end])
        _cpp_is_optional_index(index) && (index = _cpp_present_index(ctx, index))
        length(args) == 2 && _cpp_is_slice_index(index) && return _cpp_slice(ctx, a, Any[index])
        length(args) == 2 && _cpp_is_array_index(index) && return _cpp_gather(ctx, a, index)
        code = "rk_cpp::at(" * a.code * ", " * _cpp_index(ctx, index) * ")"
        _cpp_label_storage(eltype(a.T)) === Bool && (code = "static_cast<bool>($code)")
        return _CppValue(code, eltype(a.T))
    elseif f === view
        return _cpp_view(ctx, args)
    elseif f === size
        return _cpp_matrix_size(ctx, args)
    elseif f === Ref
        return _CppBroadcastScalar(only(args))
    elseif f in (zero, one, floatmax)
        a = only(args)
        T = a isa Type ? a : _cpp_value(ctx, a).T
        f === zero && !(a isa Type) && T <: AbstractArray && return _cpp_zero_array(ctx, _cpp_value(ctx, a))
        f === one && !(a isa Type) && T <: AbstractMatrix && return _cpp_identity_of(ctx, _cpp_value(ctx, a))
        supported = f === floatmax ? (Float32, Float64) : (_CPP_SCALAR_TYPES..., Int128)
        T in supported || _cpp_error(ctx, "", f, " operand representation for ", T,
            " is not translated yet")
        # These Base operations depend on the scalar type, not its runtime value.
        return _cpp_literal(ctx, f(T))
    elseif f === inv
        a = _cpp_value(ctx, only(args))
        a.T in _CPP_SCALAR_TYPES || _cpp_error(ctx,
            "inv operand representation for ", a.T, " is not translated yet")
        return _cpp_call(ctx, /, Any[_cpp_literal(ctx, one(a.T)), a])
    elseif f in (first, last) && length(args) == 1
        a = _cpp_value(ctx, only(args))
        a.T <: Union{Tuple,NamedTuple} || _cpp_error(ctx,
            f, " is currently translated for numerical tuples")
        index = f === first ? 1 : fieldcount(a.T)
        return _cpp_call(ctx, getindex, Any[a, _cpp_literal(ctx, index)])
    elseif f === float
        a = _cpp_value(ctx, only(args))
        a.T in _CPP_SCALAR_TYPES || _cpp_error(ctx,
            "float operand representation for ", a.T, " is not translated yet")
        return _cpp_call(ctx, float(a.T), args)
    elseif f isa Type && f <: Union{AbstractFloat,Integer}
        f in (Float32, Float64) && only(args) isa AbstractIrrational &&
            return _cpp_literal(ctx, f(only(args)))
        a = _cpp_value(ctx, only(args))
        (f === Int128 || a.T === Int128) && return _cpp_int128_conversion(ctx, f, a)
        convert = f <: Integer ? "rk_cpp::convert_integer" : "static_cast"
        return _CppValue(convert * "<" * _cpp_type(f) * ">(" * a.code * ")", f)
    elseif f === identity
        return only(args)
    elseif f === promote_type && all(a -> a isa Type, args)
        # Known while translating. The operand of `typeof(x[i])` was evaluated in order.
        return promote_type(args...)
    elseif f === eltype || f === typeof
        # Both read only the operand's static representation; the operand
        # itself was already evaluated in order.
        a = only(args)
        T = a isa Type ? a : a isa _CppLazyArray ? a.T : _cpp_julia_type(_cpp_value(ctx, a).T)
        f === typeof && a isa Type && _cpp_error(ctx, "typeof of a type is not translated yet")
        return f === eltype ? eltype(T) : T
    elseif f isa _KernelSource
        return _cpp_source_call(ctx, f, args)
    elseif f isa _KernelSourceOp
        return _cpp_source_operation(ctx, f, args, f.source)
    elseif f isa Union{_KernelSplit,_KernelReduction}
        return _cpp_call(ctx, f.call, args)
    elseif f isa _KernelBranch
        return _cpp_branch(ctx, f, args)
    elseif f isa PreparedKernel
        return _cpp_prepared_call(ctx, f, args)
    elseif f isa _KernelPreparedChild
        return _cpp_prepared_call(ctx, f.kernel, args)
    elseif f isa KernelSpec
        # Called with no arguments, a kernel is the `extract` graph view
        # native Julia returns, not a value; a kernel body applies its own
        # `child()` before this point (`_kernel_unspliced_call_lowering`).
        # `jax_source` refuses the call likewise.
        isempty(args) && _cpp_error(ctx, "the kernel `", f, "` called with no arguments is a ",
                                    "graph view, not a value")
        # One plan per kernel and emission, so every call of it calls one function.
        return _cpp_plan_call(ctx, _cpp_called_plan(ctx, f), args)
    elseif f === _owned_here
        return only(args)
    elseif f === rk_ode_rk45_tol
        return _cpp_ode_rk45(ctx, args)
    elseif f === rk_ode_bdf_tol
        _cpp_error(ctx, "`rk_ode_bdf_tol` (FBDF) has no C++ translation yet; `rk_ode_rk45_tol` has one")
    elseif f isa Union{ScalarDerivativeRule,DerivativeRule}
        return _cpp_derivative_rule_call(ctx, f, args)
    elseif f isa ADDerivativeKernel
        return _cpp_derivative(ctx, f, args)
    end
    external = _cpp_external_call(ctx, f, args)
    external === nothing || return external
    result = _cpp_source_call(ctx, f, args, Pair{Symbol,Any}[])
    result === nothing || return result
    if f isa Type
        constructed = _cpp_construct(ctx, f, args)
        constructed === nothing || return constructed
    end
    _cpp_error(ctx, "call to `$f` with types ", _cpp_argtypes(args),
               " has no C++ translation or captured source yet")
end

_cpp_argtypes(args) = Any[_cpp_operand_type(a) for a in args]

# `NamedTuple{names, T}(t)` and `NamedTuple{names}(t)` of a tuple: the record
# whose fields are the tuple's elements, as the literal `(a = t[1], b = t[2])`
# gives it, each converted to its field type in `T` as Julia's constructor
# converts it. A named tuple is held as the tuple of its fields (the `:tuple`
# construct in `_cpp_expr`), so a tuple whose elements have the field types
# is the record itself. A tuple of another length throws Julia's error.
# `nothing` for another argument.
function _cpp_named_tuple(ctx, F, args)
    length(args) == 1 && args[1] isa _CppValue && args[1].T <: Tuple || return nothing
    t = only(args)
    isconcretetype(t.T) || return nothing
    body = Base.unwrap_unionall(F)
    names = body.parameters[1]
    names isa Tuple{Vararg{Symbol}} || return nothing
    types = if isconcretetype(F)
        fieldtypes(F)
    elseif F isa UnionAll && body.parameters[2] === F.var
        fieldtypes(t.T)
    else
        return nothing
    end
    if length(names) != fieldcount(t.T)
        # Julia's constructor throws, or with names alone no such type exists.
        E, message = isconcretetype(F) ? (ArgumentError, "Wrong number of arguments to named tuple constructor.") :
            (ErrorException, "NamedTuple names and field types must have matching lengths")
        return _cpp_throw!(ctx, Any[_cpp_exception(ctx, E, Any[_cpp_literal(ctx, message)])])
    end
    fieldtypes(t.T) == types && return _CppValue(t.code, NamedTuple{names,t.T}, t.owned)
    all(T -> T in _CPP_SCALAR_TYPES, (fieldtypes(t.T)..., types...)) || _cpp_error(ctx, "`", F, "` of a `", t.T,
        "` converts its values to the field types, which is translated for numbers only; ",
        "pass values of the field types")
    t = _cpp_held_record(ctx, t)
    values = Any[]
    for (i, (S, T)) in enumerate(_zip(fieldtypes(t.T), types))
        value = _cpp_call(ctx, getindex, Any[t, _cpp_literal(ctx, i)])
        S === T || (value = _cpp_call(ctx, T, Any[value]))
        push!(values, _cpp_value(ctx, value))
    end
    tuple = _cpp_tuple(values)
    _CppValue(tuple.code, NamedTuple{names,tuple.T}, tuple.owned)
end

# A call that passes `nothing` (`_cpp_is_nothing`) binds it to a formal of a
# translated body: a recorded helper's or a provided source's, or a kernel's,
# plan's or branch's own. A type test of it is decided before this
# (`_cpp_type_test`), and `identity`, `typeof` and `eltype` read nothing
# but its type. Any other operation would read a value that C++ has no
# local for, as Julia's numerical methods have none for `nothing`, so it
# refuses here rather than emit an empty operand. A `nothing` result lets
# `_cpp_call` continue on its ordinary path.
function _cpp_nothing_call(ctx, f, args)
    f in (identity, typeof, eltype) && return nothing
    f isa Union{_KernelSource,_KernelSourceOp,_KernelSplit,_KernelReduction,_KernelBranch,
                PreparedKernel,_KernelPreparedChild,KernelSpec} && return nothing
    external = _cpp_external_call(ctx, f, args)
    external === nothing || return external
    result = _cpp_source_call(ctx, f, args, Pair{Symbol,Any}[])
    result === nothing || return result
    _cpp_error(ctx, "`", f, "` of `nothing` (argument types ", _cpp_argtypes(args), ") is not translated: ",
               "C++ holds no value for `nothing`; it translates as a recorded helper's argument, and ",
               "its type tests (`isa`, `===`, `!==`, `==`, `isnothing`) are decided while translating")
end

# Whether the exception runtime's `code` computes an array, which it then
# returns by value: a function body's closure, or a runtime function other than
# an element access. A name, a field, a conditional and a closure that returns
# a reference (`_cpp_returned_alias!`) refer to existing storage.
_cpp_computes_array(code) = startswith(code, "([&]()") && !startswith(code, "([&]() RK_CPP_INLINE_LAMBDA -> auto& ") ||
    startswith(code, "rk_cpp::") && !startswith(code, "rk_cpp::at(")
# The call of `f` with keywords, whose arguments are translated.
function _cpp_keyword_call(ctx, f, args, kw)
    result = f === stack ? _cpp_stack(ctx, args, kw) :
        f in (sort, sort!, sortperm) ? _cpp_order_call(ctx, f, args, kw) :
        f === cumsum ? _cpp_cumsum(ctx, args, kw) :
        f === repeat ? _cpp_repeat_keywords(ctx, args, kw) :
        f in (maximum, minimum) && any(k -> first(k) === :dims, kw) ? _cpp_dims_extremum(ctx, f, args, kw) :
        f in (argmin, argmax, findmin, findmax) ? _cpp_dims_extreme(ctx, f, args, kw) :
        f in (any, all) ? _cpp_dims_truth(ctx, f, args, kw) :
        f in (sum, prod, maximum, minimum) && !isempty(args) && last(args) isa _CppValue &&
            last(args).T <: Union{Tuple,NamedTuple,Number} ? _cpp_tuple_reduction(ctx, f, args, kw) :
        f in (maximum, minimum) || first.(kw) == [:init] ? _cpp_init_reduction(ctx, f, args, kw) :
        _cpp_dims_reduction(ctx, f, args, kw)
    result === nothing || return result
    result = _cpp_source_call(ctx, f, args, kw)
    result === nothing || return result
    return _cpp_error(ctx, "keyword call to `$f` with types ", _cpp_argtypes(args),
                      " and keywords ", join(first.(kw), ", "),
                      " has no C++ translation or captured source yet")
end
# A call argument, held in a local of its own. An argument whose storage only
# it holds passes that storage to a callee that `takes` it.
# `fields`, where the callee reads only those fields of a record argument
# (`_cpp_callee_object_fields`), pass on one by one; any other reader reads
# the whole record.
function _cpp_argument!(ctx, value, takes, fields = nothing)
    value isa _CppValue && value.T !== Nothing && !_cpp_is_bottom(value) || return value
    _cpp_constant_exception(value) && return value
    name = _cpp_name!(ctx, :argument)
    # A table is filled through the name that holds it (`cpp_tables.jl`).
    _cpp_line!(ctx, _cpp_reference(ctx, value.T) * name * " = " * value.code * ";")
    # A deferred `cumsum` result (`_cpp_cumsum_deferred`) binds by reference,
    # so the storage given to its name later is this argument's too.
    record = get(ctx.ownership.deferred, value.code, nothing)
    record === nothing || (ctx.ownership.deferred[name] = record)
    !_cpp_is_portable(ctx) && _stored_array(value.T) && value.owned === true &&
        _cpp_computes_array(value.code) && push!(ctx.ownership.temporaries, name)
    _cpp_pass_storage!(ctx, value.code, name, takes, takes ? _cpp_field_indices(value.T, fields) : ())
    fields === nothing && _cpp_end_field_expiry!(ctx, value)
    value = _CppValue(name, value.T, value.owned, value.literal)
    ctx.locals[gensym(:cpp_argument)] = value
    value
end

# A call argument translated into a local of its own (`_cpp_argument!`).
_cpp_bind_argument!(ctx, x, takes, fields = nothing) = _cpp_argument!(ctx, _cpp_expr(ctx, x), takes, fields)

# The arguments a splat `xs...` passes: `xs`, evaluated once where it stands, is
# a tuple or named tuple, whose type fixes how many values it has, and each is
# an argument. A vector's length is data, and a C++ call takes a fixed number
# of arguments. Returns `xs` itself where its evaluation always throws.
function _cpp_splat!(ctx, x)
    value = _cpp_value(ctx, _cpp_bind_argument!(ctx, x.args[1], false))
    _cpp_is_bottom(value) && return value
    value.T <: Union{Tuple,NamedTuple} && !Base.isvatuple(value.T) || _cpp_error(ctx, "the splat `", x, "` of a ",
        value.T, " is not translated: how many arguments it passes must be known from its type, as a tuple's is")
    # An empty tuple passes nothing; C++ warns of a local nothing reads.
    fieldcount(value.T) == 0 && _cpp_line!(ctx, "static_cast<void>(" * value.code * ");")
    Any[_cpp_argument!(ctx, _cpp_destructure_element(ctx, value, i), false) for i in 1:fieldcount(value.T)]
end

# One keyword argument of a call as `name => expression`: `k = v`, or `k`
# for `k = k`.
function _cpp_keyword_argument(ctx, x)
    x isa Symbol && return x => x
    x isa Expr && x.head in (:kw, :(=)) && x.args[1] isa Symbol && return x.args[1] => x.args[2]
    x isa Expr && x.head === :... && _cpp_error(ctx, "splatted keyword arguments are not translated yet: ", x)
    _cpp_error(ctx, "keyword argument `", x, "` is not translated yet")
end

# A call of `f` translated from Julia source: the recorded source of an
# `@traceable` method, or the source a provider registered with
# `register_source_provider!` supplies, asked as `jax_source` asks it.
# `kw` holds the call's keyword arguments, which bind the method's keyword
# formals. `nothing` when no source answers.
function _cpp_source_call(ctx, f, args, kw::Vector{Pair{Symbol,Any}})
    argtypes = _cpp_argtypes(args)
    source = nothing
    if isempty(kw)
        source = _traceable_source(typeof(f), argtypes...)
        if source !== nothing
            selected_method = which(f, Tuple{argtypes...})
            length(source) < 4 || selected_method.sig == source[4] || _cpp_error(ctx,
                "the selected method of `$f` differs from its recorded source")
        end
    end
    if source === nothing && all(T -> T isa Type, argtypes)
        source = _cpp_keyword_source(f, argtypes, kw)
        # A method a package generates: the provider answers for the method
        # these argument types call natively. Julia selects the method of a
        # keyword call by its positional argument types alone.
        source === nothing && (source = _provided_source(f, argtypes))
        source === nothing && f === _owned_copy && (source = _owned_copy_source(only(argtypes)))
    end
    lowered = source === nothing && isempty(kw) && all(T -> T isa Type, argtypes) &&
        (source = _cpp_lowered_source(ctx, f, argtypes)) !== nothing
    source === nothing && return nothing
    lowered && return _cpp_inside_call(() -> _cpp_lowered_call(ctx, f, args, argtypes, source), ctx, f, argtypes)
    names, body, mod = source[1:3]
    # A Vararg source's last formal reads the trailing arguments as one tuple,
    # whose length the call fixes, as `jax_source` binds it: the tuple literal
    # of those arguments' values.
    inputs = _traceable_arguments(source, args, rest -> _cpp_expr(ctx, Expr(:tuple, rest...)))
    inputs === nothing && _cpp_error(ctx, "the call of `$f` passes ", length(args),
                                     " arguments to a source with formals ", join(names, ", "))
    length(source) >= 9 && !isempty(source[9]) && return _cpp_default_forward(ctx, f, source, args, kw)
    locals = Dict{Symbol,Any}(_zip(names, inputs))
    arguments = collect(Symbol, names)
    # The `where` parameters the call binds, as `jax_source` reads them:
    # `exp(k * float(x))` of a `::Val{k}` argument reads the literal `k`.
    length(source) >= 5 && (body = Emission.splice_static_parameters(body, source[5]))
    if length(source) >= 7
        body = _cpp_bind_keywords!(ctx, f, source, locals, arguments, kw)
    elseif !isempty(kw)
        _cpp_error(ctx, "the source of `$f` declares no keywords; the call passes ",
                   join(first.(kw), ", "))
    end
    isempty(kw) && _cpp_take_pending!(ctx, f, args)
    _cpp_inside_call(ctx, f, argtypes) do
        push!(ctx.stack, string(f))
        result = _cpp_lambda(ctx, body; locals, mod, captures = nothing, arguments)
        pop!(ctx.stack)
        result
    end
end

# `translate()`, the code of a call of `f` written where it stands, unless the
# call belongs to a recursion without an end (`_translation_endless`).
function _cpp_inside_call(translate, ctx::_CppContext, f, argtypes)
    all(T -> T isa Type, argtypes) || return translate()
    signature = Tuple{Core.Typeof(f),argtypes...}
    signatures = get!(() -> Any[], ctx.helpers.cache, :source_calls)::Vector{Any}
    depths = get!(() -> Int[], ctx.helpers.cache, :source_call_depths)::Vector{Int}
    endless = _translation_endless(signatures, signature)
    if endless !== nothing
        reason, outermost = endless
        resize!(ctx.stack, depths[outermost])  # the place named is the outermost call's
        _cpp_error(ctx, "`", f, "` ", reason, ". Its C++ is written in place of each call, so the ",
                   "translation has no end. Use a loop")
    end
    push!(signatures, signature)
    push!(depths, length(ctx.stack))
    try
        return translate()
    finally
        pop!(signatures)
        pop!(depths)
    end
end

# A function of a package, neither Julia's nor ReactiveKernels': its
# translation is its recorded, provided or lowered source, never one of
# Julia's or this package's own.
_cpp_package_function(f) = f isa Function && Base.issingletontype(typeof(f)) && !Emission.is_internal_function(f)

# A Vararg method's trailing arguments that its lowered code reads as one
# tuple holding an array, in the exception runtime. That runtime's tuples copy
# their arrays, which Julia's share, so it builds none (the literal refuses
# likewise). It is passed on to a package's function, whose source may never
# read it, as StanBlocks' `jcall` passes its arguments to `_julia_result`,
# which returns the result alone; any read of it refuses.
struct _CppTrailing
    values::Tuple
end
_cpp_operand_type(x::_CppTrailing) = Tuple{map(_cpp_operand_type, x.values)...}
_cpp_value(ctx, ::_CppTrailing) = _cpp_error(ctx, "tuples containing arrays require reference-preserving ",
    "storage, not translated yet: the trailing arguments of a Vararg method, read as one tuple, ",
    "hold an array (`runtime = :portable` holds them)")

# A plain helper with no recorded or provided source, outside Julia and
# ReactiveKernels: its method's lowered code read as source
# (`_lowered_source`), the code `jax_source` translates too. `nothing` for
# any other callable, which keeps its own translation or refusal.
function _cpp_lowered_source(ctx, f, argtypes)
    _cpp_package_function(f) || return nothing
    source = get!(() -> _lowered_source(f, argtypes), ctx.helpers.cache,
                  (:lowered_source, f, Tuple(argtypes)))
    source isa String && _cpp_error(ctx, source, ". Define it with `@traceable` (its authored ",
                                    "body is translated) or author it as a kernel; for a method a ",
                                    "package generates, the package supplies its source with ",
                                    "`ReactiveKernels.register_source_provider!`")
    source
end
function _cpp_lowered_call(ctx, f, args, argtypes, (names, body, mod, trailing))
    # A body that returns one of its arguments as it is, as StanBlocks'
    # `_julia_result(scope, f, args, result) = result` does, is that argument,
    # as `identity` is: the caller's value itself, which Julia returns, not a
    # copy, and its storage stays the caller's.
    if body isa Symbol
        i = findfirst(==(body), names)
        i === nothing || return args[i]
    end
    calls = get!(() -> Any[], ctx.helpers.cache, :lowered_calls)
    key = (f, Tuple(argtypes))
    key in calls && _cpp_error(ctx, "the function `", f, "` calls itself with argument types ",
                               _cpp_argtypes(args), " in its lowered code, which has no C++ translation")
    push!(calls, key)
    try
        _cpp_take_pending!(ctx, f, args)
        push!(ctx.stack, string(f))
        # Trailing arguments read as one tuple are that tuple's literal, except
        # where the exception runtime could not hold it (`_CppTrailing`).
        deferred = nothing
        if trailing !== nothing
            whole, rest = trailing
            values = Any[arg for (name, arg) in _zip(names, args) if name in rest]
            if !_cpp_is_portable(ctx) && any(v -> v isa _CppValue && _stored_array(v.T), values)
                deferred = whole => _CppTrailing(Tuple(values))
            else
                body = Expr(:block, Expr(:(=), whole, Expr(:tuple, rest...)), body)
            end
        end
        # An argument the code never reads, such as a Vararg method's trailing
        # `_...`, gets no local: -Wall reports an unread one.
        read = Pair{Symbol,Any}[name => arg for (name, arg) in _zip(names, args)
                                if _kernel_mentions_any(body, Set([name]))]
        deferred === nothing || push!(read, deferred)
        result = _cpp_lambda(ctx, body; locals = Dict{Symbol,Any}(read), mod,
                             captures = nothing, arguments = Symbol[first(r) for r in read])
        pop!(ctx.stack)
        result
    finally
        pop!(calls)
    end
end

# The recorded source of an `@traceable` method with keyword formals that
# this call selects, or `nothing`. A more specific unrecorded method keeps its
# own body: Julia's keyword sorter may select another method than a
# positional call.
function _cpp_keyword_source(f, argtypes, kw)
    source = _traceable_keyword_source(typeof(f), argtypes...)
    source === nothing && return nothing
    calltypes, expected = if isempty(kw)
        (Tuple{typeof(f),argtypes...}, source[4])
    else
        kwtypes = _cpp_argtypes(last.(kw))
        all(T -> T isa Type, kwtypes) || return nothing
        (Tuple{typeof(Core.kwcall),NamedTuple{Tuple(first.(kw)),Tuple{kwtypes...}},typeof(f),argtypes...},
         source[8])
    end
    called = try which(calltypes) catch; nothing end
    called !== nothing && called.sig == expected ? source : nothing
end

# Bind a keyword method's formals as Julia's keyword sorter does. A passed
# value becomes an argument of the translated body; an omitted formal runs its
# default in the method's scope, left to right, so a default reads the
# arguments and the keywords before it. A declared keyword type must hold.
# Returns the body that starts with the defaults.
function _cpp_bind_keywords!(ctx, f, source, locals, arguments, kw)
    statics = source[5]
    remaining = Dict{Symbol,Any}(kw)
    prologue = Any[]
    for declaration in source[7]
        defaulted = declaration isa Expr && declaration.head === :kw
        formal = defaulted ? declaration.args[1] : declaration
        typed = formal isa Expr && formal.head === :(::)
        name = typed ? formal.args[1] : formal
        name isa Symbol || _cpp_error(ctx, "the keyword declaration `", declaration,
                                      "` of `", f, "` is not translated yet")
        annotation = typed ? Emission.splice_static_parameters(formal.args[2], statics) : nothing
        if haskey(remaining, name)
            value = pop!(remaining, name)
            if typed
                T = _cpp_expr(_cpp_subcontext(ctx; mod = source[3], locals = Dict{Symbol,Any}()), annotation)
                S = _cpp_operand_type(value)
                T isa Type && S isa Type && S <: T || _cpp_error(ctx, "keyword `", name, "` of `", f,
                                                                 "` must have type ", annotation, "; got ", S)
            end
            locals[name] = value
            push!(arguments, name)
        elseif defaulted
            expression = Emission.splice_static_parameters(declaration.args[2], statics)
            typed && (expression = Expr(:(::), expression, annotation))
            push!(prologue, Expr(:(=), name, expression))
        else
            _cpp_error(ctx, "required keyword `", name, "` is missing from the call of `", f, "`")
        end
    end
    isempty(remaining) || _cpp_error(ctx, "`", f, "` has no keyword ", join(keys(remaining), ", "))
    body = Emission.splice_static_parameters(source[2], statics)
    isempty(prologue) ? body : Expr(:block, prologue..., body)
end

# Julia's optional-positional wrapper fills the omitted arguments and calls
# `f` again: the filled-in types can select a more specific method, with its
# own body and defaults, so translate that call.
function _cpp_default_forward(ctx, f, source, args, kw)
    names = collect(Symbol, source[1])
    locals = Dict{Symbol,Any}(_zip(names, args))
    positional = Any[names...]
    body = Expr(:block)
    for declaration in source[9]
        formal = declaration.args[1]
        name = formal isa Symbol ? formal : formal.args[1]
        push!(body.args, Expr(:(=), name, Emission.splice_static_parameters(declaration.args[2], source[5])))
        push!(positional, name)
    end
    parameters = Expr(:parameters)
    for (key, value) in kw
        name = Symbol("_kw_", key)
        while name in names || name in positional
            name = Symbol(name, "_")
        end
        locals[name] = value
        push!(names, name)
        push!(parameters.args, Expr(:kw, key, name))
    end
    push!(body.args, isempty(kw) ? Expr(:call, f, positional...) : Expr(:call, f, parameters, positional...))
    push!(ctx.stack, string(f))
    result = _cpp_lambda(ctx, body; locals, mod = source[3], captures = nothing, arguments = names)
    pop!(ctx.stack)
    result
end

# Package extensions register primitive source spellings here. Derivative
# adapters, when needed, must be generated from the owned rule graph.
_cpp_external_call(ctx, f, args) = nothing

# `LogExpFunctions.log1mexp(x)`, `log(1 - exp(x))`, written as the library's
# own choice between its two accurate forms: `log1p(-exp(x))` below
# `x = log(1/2)` (the library rounds that threshold to the operand's type) and
# `log(-expm1(x))` from there on, as jax_source's `_rk_log1mexp` also does.
# The C++ conditional is lazy, so differentiating the emitted code
# differentiates only the selected form, and `log`'s domain check still
# reports a positive `x` as Julia's `log` does.
function _cpp_log1mexp(ctx, args)
    value = _cpp_float_operand(ctx, only(args))
    value.T <: AbstractFloat || _cpp_error(ctx, "log1mexp requires a floating point or integer operand")
    name = _cpp_name!(ctx, :log1mexp_operand)
    _cpp_line!(ctx, "auto $name = $(value.code);")
    threshold = _cpp_literal(ctx, value.T(-log(big(2)))).code
    _CppValue("($name < $threshold ? rk_cpp::log1p(-std::exp($name)) : " *
              "rk_cpp::log(-std::expm1($name)))", value.T)
end

# One cut body of a generated derivative rule (`derivative_rules.jl`): each step
# `(outputs, index, arguments)` calls operation `index` of the cut's table, keeps
# an authored declaration (`:local`) or runs an authored check (`nothing`).
function _cpp_cut_steps!(child, steps, ops)
    declarations = Dict{Symbol,Any}()
    for (outputs, index, inputs) in steps
        if index === :local
            declarations[outputs] = _rule_step_declared_type(inputs)
            continue
        end
        operands = Any[x isa Symbol ? child.locals[x] : _cpp_literal(child, x) for x in inputs]
        if outputs === nothing
            _cpp_authored_check(child, _rule_step_check(index), operands)
            continue
        end
        op = ops[index]
        if op isa _RuleRegion
            _cpp_rule_region!(child, op, outputs, operands)
            continue
        end
        value = _cpp_value(child, _cpp_op_call(child, op, operands))
        target(name) = haskey(declarations, name) ? Expr(:(::), name, declarations[name]) : name
        lhs = outputs isa Symbol ? target(outputs) : Expr(:tuple, target.(outputs)...)
        _cpp_assign!(child, lhs, value)
    end
    child
end

# A rule cut that runs a plate, a scan or a branch is one region whose source
# plan is the same mathematical region (`_rule_region_cut`). Its body is emitted
# in the cut's own scope, so each output, arrays included, is a local of the
# cut (a helper returning several arrays would need reference-preserving
# storage). The cut's encoding binds the region's outputs by name and declares
# none of them.
function _cpp_rule_region!(child, region::_RuleRegion, outputs, operands)
    p = region.plan
    length(operands) == length(p.have) || _cpp_error(child,
        "a derivative region's argument count differs from its source plan")
    names = outputs isa Symbol ? (outputs,) : outputs
    length(names) == length(p.want) || _cpp_error(child,
        "a derivative region's output count differs from its source plan")
    body = _cpp_subcontext(child; locals = Dict{Symbol,Any}())
    values = Dict(canon_id(p.graph, v.id) => a for (v, a) in _zip(p.have, operands))
    outs = _cpp_plan_body!(body, p, values)
    append!(child.lines, body.lines)
    for (name, value) in _zip(names, outs)
        child.locals[name] = value
    end
    child
end

# Whether a call binds each argument once and runs once, so an argument whose
# storage only it holds may hand that storage over (`_cpp_pass_storage!`): a
# kernel or authored source, `copy`, `identity`, `cumsum` and `sizehint!`,
# which returns its vector (`_cpp_sizehint`). A loop over a body, an ODE
# right-hand side or a lazy branch may read an argument again, and keeps it.
_cpp_takes_storage(f) = f === copy || f === identity || f === cumsum || f === sizehint!
_cpp_takes_storage(::Union{_KernelSource,PreparedKernel,_KernelPreparedChild,KernelSpec}) = true
_cpp_takes_storage(op::_KernelSourceOp) = _cpp_takes_storage(op.f)
_cpp_takes_storage(f::Union{_KernelSplit,_KernelReduction}) = _cpp_takes_storage(f.call)

# The storage the arguments of a call of `f` pass provisionally (`_cpp_expr`).
# Their marks leave the expiring set and wait for `_cpp_source_call` to lower
# `f`'s recorded source for these very arguments (`_cpp_take_pending!`), the
# one translation known to bind each argument once and run once. Any other
# translation, and a call with keywords, reads them as storage others hold.
function _cpp_hold_pending!(ctx, f, args, positional)
    expiring = ctx.ownership.expiring
    marks = String[a.code for a in args if a isa _CppValue && a.code in expiring]
    _each(c -> delete!(expiring, c), marks)
    positional && !isempty(marks) || return nothing
    pending = (f, _cpp_argument_codes(args), marks)
    push!(ctx.ownership.pending, pending)
    pending
end
_cpp_argument_codes(args) = String[a isa _CppValue ? a.code : "" for a in args]
# Where `_cpp_source_call` lowers the recorded source of the call whose
# arguments hold marks, those arguments expire for it.
function _cpp_take_pending!(ctx, f, args)
    pending = ctx.ownership.pending
    isempty(pending) && return nothing
    g, codes, marks = last(pending)
    g === f && codes == _cpp_argument_codes(args) || return nothing
    pop!(pending)
    union!(ctx.ownership.expiring, marks)
    nothing
end
function _cpp_end_pending!(ctx, pending)
    pending === nothing && return nothing
    filter!(p -> p !== pending, ctx.ownership.pending)
    _each(c -> delete!(ctx.ownership.expiring, c), pending[3])
    nothing
end

# A recipe operation of a plan or a rule cut.
function _cpp_op_call(ctx, op, args)
    op isa _BoundConstant && _cpp_error(ctx, "bound numerical data must remain runtime HAVE inputs")
    op isa _KernelSourceOp && return _cpp_call(ctx, op.f, args)
    op isa _AuthoredScanOp && return _cpp_scan!(ctx, op, args)
    op isa _HoistedPlateOp && return _cpp_plate!(ctx, op.plate, args; split = op.split)
    op isa _AuthoredPlateOp && return _cpp_plate!(ctx, op, args)
    _cpp_call(ctx, op, args)
end

function _cpp_rule_primal(ctx, rule::ScalarDerivativeRule{Name,N,Inputs,Primal}, args) where {Name,N,Inputs,Primal}
    names, steps, returned = Primal
    locals = Dict{Symbol,Any}(_zip(names, args))
    order = ctx.ownership.views.count
    child = _cpp_subcontext(ctx; locals)
    _cpp_cut_steps!(child, steps, rule.primal_ops)
    value = returned isa Symbol ? child.locals[returned] :
        _cpp_expr(child, Expr(:tuple, returned...))
    _cpp_line!(child, "return $(value.code);")
    _CppValue(_cpp_wrap_array(ctx, child.lines, value.T, value.owned, [value.code], order), value.T, value.owned)
end

# SpecialFunctions' and LogExpFunctions' scalar functions take any real
# operand and compute in `float(x)`: `loggamma(3)` is `loggamma(3.0)`. Their
# translations convert an integer or `Bool` operand as the `float` translation
# does, and keep a floating-point one.
function _cpp_float_operand(ctx, x)
    value = _cpp_value(ctx, x)
    value.T <: Integer && value.T in _CPP_SCALAR_TYPES || return value
    _cpp_value(ctx, _cpp_call(ctx, float, Any[value]))
end

function _cpp_loggamma(ctx, args)
    value = _cpp_float_operand(ctx, only(args))
    value.T <: AbstractFloat || _cpp_error(ctx, "loggamma requires a floating point or integer operand")
    # A gradient entry supplies the `digamma` Enzyme's derivative of `lgamma` calls.
    push!(ctx.features, Symbol(:loggamma_, value.T))
    _CppValue("rk_cpp::loggamma($(value.code))", value.T)
end

# SpecialFunctions.gamma_inc(a, z) returns (P, Q). No C or C++ standard
# library function computes them, and a library routine would hide the shape
# from AD, so the call emits RK's own recorded series and continued fraction.
# SpecialFunctions rejects a negative operand and the point (0, 0); the guard
# reports those as math domain errors before the recorded source runs.
function _cpp_gamma_inc(ctx, args)
    length(args) == 2 || _cpp_error(ctx, "gamma_inc with ", length(args),
        " arguments is not translated yet; the two-argument form is")
    values = [_cpp_float_operand(ctx, arg) for arg in args]
    all(value -> value.T === Float64, values) || _cpp_error(ctx,
        "gamma_inc requires two Float64 or integer operands, got ", Any[value.T for value in values])
    names = String[]
    for value in values
        name = _cpp_name!(ctx, :gamma_inc_operand)
        _cpp_line!(ctx, "auto $name = $(value.code);")
        push!(names, name)
    end
    a, z = names
    _cpp_guard!(ctx, "$a < 0 || $z < 0 || ($a == 0 && $z == 0)", 4,
                "std::domain_error(\"RK gamma_inc domain\")")
    _cpp_call(ctx, _gamma_inc_pair, Any[_CppValue(a, Float64), _CppValue(z, Float64)])
end

# SpecialFunctions.besselix(nu, x) = exp(-x) I_nu(x) for a non-negative order
# and a non-negative argument. The C++ standard library's `std::cyl_bessel_i`
# has no scaled form and is not portable (see `bessel_modified.jl`), so the
# call emits RK's own recorded algorithm, which an AD compiler differentiates
# in the argument. The order is data: a derivative in it is not provided. The
# guard reports a negative or infinite order or argument as a math domain
# error before the recorded source runs; SpecialFunctions throws at an
# infinite argument too. A NaN operand gives NaN.
function _cpp_besselix(ctx, args)
    length(args) == 2 || _cpp_error(ctx, "besselix with ", length(args),
        " arguments is not translated yet; the two-argument form is")
    order, argument = _cpp_value.(Ref(ctx), args)
    order.T in (Float64, Int64, Int32) && argument.T === Float64 || _cpp_error(ctx,
        "besselix requires a Float64 argument and a Float64 or integer order, got ",
        Any[order.T, argument.T])
    nu = _cpp_name!(ctx, :bessel_order)
    _cpp_line!(ctx, "auto $nu = static_cast<double>($(order.code));")
    x = _cpp_name!(ctx, :bessel_argument)
    _cpp_line!(ctx, "auto $x = $(argument.code);")
    _cpp_guard!(ctx, "$nu < 0 || $x < 0 || std::isinf($nu) || std::isinf($x)", 4,
                "std::domain_error(\"RK besselix domain\")")
    _cpp_call(ctx, _besselix_nonnegative, Any[_CppValue(nu, Float64), _CppValue(x, Float64)])
end

# The C++ standard library's error functions are total: every finite or
# infinite operand has a value and NaN propagates, so neither runtime mode
# needs a domain guard or an error channel for them.
function _cpp_error_function(ctx, name, args)
    value = _cpp_float_operand(ctx, only(args))
    value.T <: AbstractFloat || _cpp_error(ctx, name, " requires a floating point or integer operand")
    _CppValue("std::$name($(value.code))", value.T)
end

function _cpp_branch(ctx, b::_KernelBranch{CI,TI,EI}, args) where {CI,TI,EI}
    condition = _cpp_value(ctx, _cpp_call(ctx, b.condition, args[collect(Int, CI)]))
    left = _cpp_value(ctx, _cpp_call(ctx, b.then_arm, args[collect(Int, TI)]))
    right = _cpp_value(ctx, _cpp_call(ctx, b.else_arm, args[collect(Int, EI)]))
    _cpp_conditional(ctx, condition.code, left, right)
end

# A lazy branch recipe is lowered from its recipe source, as `jax_source`
# lowers it (`_jax_branch`). A composed call inside an arm, such as
# `x <= 0 ? 0.0 : normal(a, b).cdf(log(x))`, is spliced into that source with
# the callee's operations embedded as objects, among them a law's prepared
# `standardized` child. The recipe source keeps those objects; the branch's
# rebuilt arm records embed execution copies whose plans were discarded
# (`_execution_copy_object`), from which nothing can be emitted. The arms stay
# lazy: the source is an `if`, `&&` or `||`, each arm its own lambda.
function _cpp_branch_recipe(ctx, scope, plan::Plan, recipe::Recipe, op::_KernelSourceOp, args)
    source = recipe.source
    names = _recipe_source_names(recipe)
    source isa Expr && source.head in (:if, :&&, :||) && length(names) == length(args) ||
        return _cpp_call(ctx, op.f, args)
    captures = Emission.captured_values(op.f.call)
    stable = _cpp_stable_recipe(ctx, scope, plan, recipe, args, captures)
    stable === nothing || return stable
    _cpp_lambda(ctx, source; locals = Dict{Symbol,Any}(_zip(names, args)),
                mod = _kernel_endpoint_source_module(op), captures, arguments = names)
end

# The values a plan body has lowered so far, which the stable rewrites read a
# producer's operands through (`stable_recipes.jl`). A plan's values are locals
# of the function its body is emitted in, or its parameters, so every one of
# them is readable from every later recipe of that body. A nested plan (a
# cell, an arm's plan, a called kernel) is a function of its own arguments
# here, so no input of one is linked to its enclosing plan's value.
struct _CppStableScope
    values::Dict
end
Emission.translated_value(scope::_CppStableScope, g::Graph, v::Value) = get(scope.values, canon_id(g, v.id), nothing)
Emission.enclosing_value(::_CppStableScope, ::Graph, ::Value) = nothing
Emission.translated_type(::_CppStableScope, x) = _cpp_operand_type(x)
# The value of a recipe that the body leaves out, as nothing reads it
# (`_cpp_plan_reads`). A recipe that names it is lowered without it.
struct _CppUnread end
Emission.translated_type(::_CppStableScope, ::_CppUnread) = Any

# A recipe's computation through RK's stable algebraic rewrites
# (`stable_rewrites.jl`, on unless `simplify = false`), as `jax_source`
# translates it: the recipe's expression and its operands' definitions, read
# through the adapter both source-reading backends share (`stable_recipes.jl`),
# so `log(exp(u))`, and `log(v)` of `v = exp(u)`, are computed as native
# computes them. The rewritten expression is lowered over the values it reads;
# the helpers it calls (`_rk_log_of`, …) lower from their recorded sources.
# The recipe then reads a producer's operand after the producer did, so that
# read counts for the operand (`_cpp_plan_reads`): its storage may not pass on
# to the producer's result. An operation that may read an argument again keeps
# the storage of what its stable form reads too (`_cpp_takes_storage`).
# `nothing` when no rule applies: the recipe lowers as written.
function _cpp_stable_recipe(ctx, scope, plan::Plan, recipe::Recipe, args, captures)
    stable = _cpp_stable_form(scope, plan, recipe, args)
    stable === nothing && return nothing
    (; expr, names, values, mod) = stable
    _cpp_takes_storage(recipe.op) || _each(v -> _cpp_end_expiry!(ctx, v), values)
    _cpp_lambda(ctx, expr; locals = Dict{Symbol,Any}(_zip(names, values)), mod, captures, arguments = names)
end
# The rewritten expression of `recipe` with the names and values it reads and
# its module, or `nothing` when no rule applies.
function _cpp_stable_form(scope, plan::Plan, recipe::Recipe, args)
    _simplify() || return nothing
    view = _stable_view(recipe)
    view === nothing && return nothing
    # A function's call over its inputs composes only with their definitions.
    stable = _stable_rewrite(scope, plan, view, recipe.inputs, args;
                             alone = !(recipe.op isa Function))
    stable === nothing && return nothing
    # The rewritten expression reads a producer's operand in place of the
    # producer's value (`log(v)` reads `u`, not `v`), which is then no argument
    # of it.
    reads = _rw_reads!(Dict{Symbol,Int}(), stable.expr)
    read = [get(reads, name, 0) > 0 for name in stable.names]
    (; stable.expr, names = stable.names[read], values = stable.values[read], stable.mod)
end

# The scope that names the graph values a stable form reads, before any of them
# is lowered: those of `known`, which the plan's body then holds. Their types are
# not known yet, so `rounds` records that a typed local might round its value
# (`_stable_rounds`), and the form found may not be the one the body lowers.
struct _CppStableReads
    known::Set{ValueId}
    rounds::Base.RefValue{Bool}
end
Emission.translated_value(scope::_CppStableReads, g::Graph, v::Value) = canon_id(g, v.id) in scope.known ? v : nothing
Emission.enclosing_value(::_CppStableReads, ::Graph, ::Value) = nothing
function ReactiveKernels._stable_rounds(scope::_CppStableReads, r::Recipe, values)
    _rounding_local(_assigned_type(r, only(r.outputs))) && (scope.rounds[] = true)
    false
end
# The values that `recipe` reads where a plan's body lowers it, one for each
# name that reads it: its inputs, or what its stable form reads instead. A form
# that depends on types not known yet may read any input, and any operand of the
# recipes that computed the inputs.
function _cpp_recipe_reads(plan::Plan, recipe::Recipe, known)
    inputs = Value[recipe.inputs...]
    any(v -> haskey(plan.producer, canon_id(plan.graph, v.id)), inputs) || return inputs
    # A branch with no lazy source has no stable form (`_cpp_branch_recipe`).
    recipe.op isa _KernelSourceOp && recipe.op.f isa _KernelBranch &&
        !(recipe.source isa Expr && recipe.source.head in (:if, :&&, :||)) && return inputs
    scope = _CppStableReads(known, Ref(false))
    stable = _cpp_stable_form(scope, plan, recipe, Any[inputs...])
    scope.rounds[] || return stable === nothing ? inputs : Value[stable.values...]
    operands = Value[]
    _each(inputs) do v
        producer = _stable_producer(scope, plan, v)
        producer === nothing || append!(operands, producer[2])
    end
    Value[inputs; operands]
end

# A source record is lowered from its generated body, the code native runs.
# `source` is the recipe source that body was compiled from, when the record
# is a recipe's own operation. A source Julia must own (a comprehension, a
# generator, a local function or an exception scope) has no generated body:
# its recipe source is lowered instead (`_cpp_source_recipe`), as `jax_source`
# lowers every recipe source.
function _cpp_source_call(ctx, f::_KernelSource, args, source = _NO_KERNEL_SOURCE)
    getfield(f, :companion) === nothing && !(source isa Expr) && _cpp_error(ctx, "an embedded operation whose source ",
        "Julia owns (a comprehension, a generator, a local function or an exception scope) ",
        "has no generated body, and no recipe source reached it")
    params, body, captures = Emission.operation_body(_cpp_refusal(ctx), f, source)
    mod = _kernel_endpoint_source_module(f)
    # A function built with `compile_helper` keeps no other source of its generators.
    source isa Expr || (body = Emission.written_generators(_cpp_refusal(ctx), body, Emission.record_module(f)))
    body = _stable_spliced_body(body, params, captures, mod)
    _cpp_lambda(ctx, body; locals = Dict{Symbol,Any}(_zip(params, args)),
                mod, captures, arguments = params)
end

# A composed call inside a source recipe, such as `normal(a, b).cdf(x)` in an
# authored loop, is spliced into the recipe with the callee's operations
# embedded as objects. The generated body keeps execution copies of them, and
# the copy of a prepared kernel, such as a law's `standardized` child inside
# a lazy arm of its endpoint, has no plan (`_execution_copy_object`). The
# recipe source keeps the objects themselves, so the body is lowered with each
# copy replaced by its object (`_embedded_originals`). The lowered code is
# otherwise the generated body's, as before.
function _cpp_source_recipe(ctx, scope, plan::Plan, recipe::Recipe, op::_KernelSourceOp, args)
    stable = _cpp_stable_recipe(ctx, scope, plan, recipe, args, Emission.captured_values(op.f))
    stable === nothing || return stable
    _cpp_written_recipe(ctx, recipe, op, args)
end
# The recipe as its source reads.
function _cpp_written_recipe(ctx, recipe::Recipe, op, args)
    op isa _KernelSourceOp || return _cpp_call(ctx, op, args)
    # A split or reduction wraps the source record it decomposes; its recipe
    # source is the whole computation.
    f = op.f isa Union{_KernelSplit,_KernelReduction} ? op.f.call : op.f
    if f isa _KernelSource && getfield(f, :companion) === nothing && recipe.source isa Expr
        names = _recipe_source_names(recipe)
        length(names) == length(args) || _cpp_error(ctx,
            "a recipe source's names differ in number from its inputs")
        return _cpp_lambda(ctx, recipe.source; locals = Dict{Symbol,Any}(_zip(names, args)),
                           mod = _kernel_endpoint_source_module(op), captures = getfield(f, :captures),
                           arguments = names)
    end
    _cpp_source_operation(ctx, op, args, recipe.source)
end

function _cpp_source_operation(ctx, op::_KernelSourceOp, args, source)
    f = op.f isa Union{_KernelSplit,_KernelReduction} ? op.f.call : op.f
    f isa _KernelBranch && Emission.translates_whole_branch(f, source) && (f = f.call)
    f isa _KernelSource || return _cpp_call(ctx, op.f, args)
    written = _cpp_written_generators(_cpp_refusal(ctx), op, f, source)
    written === nothing && return _cpp_source_call(ctx, f, args, source)
    params, body, captures, mod = written
    _cpp_lambda(ctx, body; locals = Dict{Symbol,Any}(_zip(params, args)), mod, captures, arguments = params)
end

# The formals, body, captures and module of a source operation whose generated
# body holds a generator that its recipe source writes as one, or `nothing`.
# A definition supplied as an expression (`KernelSpec(expr)`, `kernel_from_expr`)
# is built without Julia's closure lowering, so every step has a generated body,
# and `[2x for x in o]` is `collect(Base.Generator(record, o))` in it, the element
# a source record of its own (`_constructor_lift`, kernel_constructors.jl). The
# recipe source still reads `[2x for x in o]`, and is lowered as the same step of
# a `@kernel` is, whose closure Julia owns (`_cpp_written_recipe`).
function _cpp_written_generators(refuse, op::_KernelSourceOp, f::_KernelSource, source)
    getfield(f, :companion) !== nothing && source isa Expr && _has_generator(source) || return nothing
    params, body, _ = Emission.operation_body(refuse, f)
    _cpp_calls_generator(body) || return nothing
    spelled = Set{Symbol}()
    _source_symbols!(spelled, source)
    (Symbol[_spelled_parameter_name(p, spelled) for p in params], source, getfield(f, :captures),
     _kernel_endpoint_source_module(op))
end
_cpp_calls_generator(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (ex.head === :call && ex.args[1] === GlobalRef(Base, :Generator) || any(_cpp_calls_generator, ex.args))

# A prepared kernel called as a value is lowered from its plan. An execution
# copy keeps the compiled body and discards the plan, so it has nothing to
# lower: say so instead of emitting a call with no value.
function _cpp_prepared_call(ctx, kernel::PreparedKernel, args)
    kernel.plan === _EXECUTION_PLAN && _cpp_error(ctx, "the embedded prepared kernel for `",
        join((v.name for v in outputs(kernel)), ", "),
        "` is an execution copy whose plan was discarded, so it has no source to emit")
    _cpp_plan_call(ctx, kernel.plan, args)
end

function _cpp_authored_check(ctx, ::_AuthoredInputCheck{T,Name}, args) where {T,Name}
    value = only(args)
    S = _cpp_unstored(value) ? _cpp_operand_type(value) : _cpp_value(ctx, value).T
    # The numerical ABI and each emitted operation retain their concrete
    # Julia type. A successful declared-argument check is therefore proved
    # here, without converting its value or inspecting runtime data.
    S <: T || _cpp_error(ctx, "authored argument `", Name, "` requires ", T,
        ", but its C++ operand represents ", S,
        "; a failing authored argument check is not translated yet")
    nothing
end
function _cpp_authored_check(ctx, check::_AuthoredCallCheck{Types}, args) where {Types}
    length(args) == length(Types.parameters) || _cpp_error(ctx,
        "authored call check argument count differs from its declaration")
    for (each, value) in _zip(_authored_argument_checks(check), args)
        _cpp_authored_check(ctx, each, Any[value])
    end
    nothing
end

# A plan input check runs as the check it is: an authored declaration's type
# check, or a package's own check that translates through
# `_cpp_external_call` (ReactiveKernelsPPL's packed-length check). A check
# with neither has no C++ to run, so the plan is refused rather than emitted
# without it.
function _cpp_input_check(ctx, f, args)
    if _authored_check(f)
        _cpp_authored_check(ctx, f, args)
    else
        _cpp_external_call(ctx, f, args) === nothing && _cpp_error(ctx,
            "the input check `", f, "` has no C++ translation")
    end
    nothing
end

# The check of a plate's or scan's cells that runs ahead of them: not where one of the
# arguments they run over, those in front of `Val(:cells)`, has no entries.
function _cpp_external_call(ctx, ::typeof(_check_nonempty_cells), args)
    at = findfirst(a -> a isa Val{:cells}, args)::Int
    empty = [_cpp_boolean(ctx, _cpp_call(ctx, isempty, Any[a])) for a in args[2:at-1]]
    child = _cpp_subcontext(ctx)
    _cpp_input_check(child, first(args), args[at+1:end])
    isempty(child.lines) && return _CppValue("", Nothing)
    _cpp_line!(ctx, "if (!(" * join(empty, " || ") * ")) {")
    append!(ctx.lines, "  " .* child.lines)
    _cpp_line!(ctx, "}")
    _CppValue("", Nothing)
end

# Every plan lowers its gathered row sums as one operation each
# (`_gathered_sum_plan`, lane_sources.jl), a loop that reads the table's rows
# in place (`_cpp_call` of a `_GatheredRowSum`, cpp_arrays.jl).
#
# `first_cell` names the shared work of a plate's cell that the first cell alone
# computes (`_source_first_cell_values`), with the test for that cell and the
# lines ahead of the loop, which declare the locals that hold it. `kept` holds
# values that code after the body reads, so each is computed and no recipe takes
# over its storage.
function _cpp_plan_body!(ctx, plan::Plan, values; first_cell = nothing, kept = ())
    _has_plate_cells(plan) && (plan = _cell_row_plan((parts...) -> _cpp_error(ctx, parts...), plan,
        Any[_cpp_operand_type(values[canon_id(plan.graph, v.id)]) for v in plan.have]))
    plan = _gathered_sum_plan(plan)
    pending = copy(plan.checks)
    known(a) = haskey(values, canon_id(plan.graph, a.id))
    check_ready!() = _emit_ready_checks!(pending, c -> _check_arguments_known(known, c)) do check
        args = Any[a isa Value ? values[canon_id(plan.graph, a.id)] :
                   _cpp_literal(ctx, a) for a in check.args]
        _cpp_input_check(ctx, check.f, args)
    end
    # A value whose storage only it holds passes that storage on where one
    # recipe input, and no WANT, reads it (`_cpp_pass_storage!`). A check is
    # proved from types (`_cpp_authored_check`) and reads no runtime value.
    storage = _cpp_is_portable(ctx) && length(plan.recipes) > 1 ? _CppPlanStorage(ctx, plan) : nothing
    reads, unread = _cpp_plan_reads(plan, kept; storage)
    for (id, value) in values
        get(reads, id, 0) == 1 || _cpp_end_expiry!(ctx, value)
    end
    check_ready!()
    scope = _CppStableScope(values)
    for (k, recipe) in enumerate(plan.recipes)
        if storage !== nothing
            k > 1 && _cpp_plan_release!(ctx, storage, plan, values, k - 1)
            storage.step_start = length(ctx.lines) + 1
        end
        if length(recipe.outputs) == 1 && canon_id(plan.graph, only(recipe.outputs).id) in unread
            values[canon_id(plan.graph, only(recipe.outputs).id)] = _CppUnread()
            continue
        end
        push!(ctx.stack, join(string.(getproperty.(recipe.outputs, :name)), ", "))
        args = Any[_cpp_current(ctx, values[canon_id(plan.graph, v.id)], v.name) for v in recipe.inputs]
        any(a -> a isa _CppLazyArray, args) && _cpp_read_steps!(ctx, scope, plan, recipe, args, values)
        op = recipe.op
        # A call of a function passes its arguments' storage provisionally, as
        # in a source body, held for the function's recorded source alone
        # (`_cpp_hold_pending!`).
        callee = op isa _KernelSourceOp ? op.f : op
        provisional = !_cpp_takes_storage(op) && _cpp_is_portable(ctx) && callee isa Function
        _cpp_takes_storage(op) || provisional || _each(a -> _cpp_end_expiry!(ctx, a), args)
        marks = provisional ? _cpp_hold_pending!(ctx, callee, args, true) : nothing
        held = first_cell !== nothing && length(recipe.outputs) == 1 &&
            canon_id(plan.graph, only(recipe.outputs).id) in first_cell.values
        work = held ? _cpp_subcontext(ctx) : ctx
        value = if op isa _BoundConstant
            _cpp_error(ctx, "bound numerical data must remain runtime HAVE inputs")
        elseif op isa _KernelSourceOp
            # A step vector that only the next recipe reads, in its loop (`cpp_steps.jl`).
            step = held ? nothing : _cpp_step_recipe(ctx, scope, plan, k, args, reads, pending, first_cell)
            step !== nothing ? step :
            op.f isa _KernelBranch ? _cpp_branch_recipe(work, scope, plan, recipe, op, args) :
                _cpp_source_recipe(work, scope, plan, recipe, op, args)
        elseif op isa _AuthoredScanOp
            _cpp_scan!(ctx, op, args)
        elseif op isa _HoistedPlateOp
            _cpp_plate!(ctx, op.plate, args; split = op.split)
        elseif op isa _AuthoredPlateOp
            _cpp_plate!(ctx, op, args)
        elseif op isa _CellProducer
            _cpp_cell_producer!(ctx, plan, recipe, op, args)
        else
            # A call whose operands' definitions compose with it (`log(v)` of
            # `v = exp(a)`): the stable form native computes.
            stable = op isa Function ? _cpp_stable_recipe(work, scope, plan, recipe, args, nothing) :
                nothing
            stable === nothing ? _cpp_call(work, op, args) : stable
        end
        _cpp_end_pending!(ctx, marks)
        # A typed local of the plan converts its value (`_assigned_type`), in
        # the scope that computes it. A value of no return is assigned nowhere.
        if length(recipe.outputs) == 1
            T = _assigned_type(recipe, only(recipe.outputs))
            if !(_cpp_operand_type(value) <: T)
                value isa _CppLazyArray && (value = _cpp_materialize(work, value.broadcast))
                value = _cpp_assigned(work, T, _cpp_unstored(value) ? value : _cpp_value(work, value))
            end
        end
        if held
            computed = _cpp_is_function(value) ? value : _cpp_value(work, value)
            if computed isa _CppValue && computed.T in _CPP_SCALAR_TYPES
                name = _cpp_name!(ctx, only(recipe.outputs).name)
                push!(first_cell.lines, _cpp_type(computed.T) * " " * name * "{};")
                _cpp_line!(ctx, "if (" * first_cell.test * ") {")
                start = length(ctx.lines)
                append!(ctx.lines, work.lines)
                _cpp_line!(ctx, name * " = " * computed.code * ";")
                _cpp_line!(ctx, "}")
                last(ctx.lines) == "}" &&
                    _join_first_cell_guards!(ctx.lines, start, first_cell.closed; brace = true)
                values[canon_id(plan.graph, only(recipe.outputs).id)] = _CppValue(name, computed.T)
                pop!(ctx.stack)
                check_ready!()
                continue
            end
            # No local holds a function, or the value of a call that never
            # returns: every cell runs the work.
            append!(ctx.lines, work.lines)
            value = computed
        end
        if length(recipe.outputs) == 1 && (_cpp_unstored(value) || _cpp_is_nothing(value))
            # Keep the binding for later recipes without declaring a C++ local.
            # A check returning `nothing` runs for its effects, usually already
            # emitted by `_cpp_called`. A transpose needs only its parent.
            if _cpp_is_nothing(value) && !isempty(value.code)
                # The expression can also be a forwarded input name. Discard
                # it explicitly so it never stands alone as a useless read.
                _cpp_line!(ctx, "static_cast<void>(" * value.code * ");")
                value = _CppValue("", Nothing)
            end
            value isa _CppTransposed && (value = _cpp_held_transposed(ctx, value))
            values[canon_id(plan.graph, only(recipe.outputs).id)] = value
            pop!(ctx.stack)
            check_ready!()
            continue
        end
        value = _cpp_value(ctx, value)
        if _cpp_is_bottom(value)
            value = _cpp_bottom!(ctx, value)
            pop!(ctx.stack)
            return fill(value, length(plan.want))
        end
        # A vector a multi-output recipe destructures is named for itself, not
        # for its first entry, which gets a local of its own below.
        name = _cpp_name!(ctx, length(recipe.outputs) == 1 || _cpp_is_record(value.T) ?
                          first(recipe.outputs).name : :unpack)
        shared = _cpp_is_shared(ctx, value)
        _cpp_line!(ctx, (shared ? "auto& " : "auto ") * name * " = " * value.code * ";")
        shared || _cpp_note_own!(ctx, name, value)
        _cpp_pass_storage!(ctx, value.code, name, length(recipe.outputs) == 1 &&
            get(reads, canon_id(plan.graph, only(recipe.outputs).id), 0) == 1)
        for (i, output) in enumerate(recipe.outputs)
            id = canon_id(plan.graph, output.id)
            if length(recipe.outputs) == 1
                values[id] = _CppValue(name, value.T, value.owned, _cpp_char_literal(value))
            elseif _cpp_is_record(value.T)
                field = _CppValue("std::get<$(i-1)>($name)", _cpp_record_type(value.T, i),
                                  _cpp_field_owned(value.owned, i))
                T = _assigned_type(recipe, output)
                if !(field.T <: T)
                    # Converted once, here, as the assignment does.
                    field = _cpp_value(ctx, _cpp_assigned(ctx, T, field))
                    field_name = _cpp_name!(ctx, output.name)
                    _cpp_line!(ctx, "auto " * field_name * " = " * field.code * ";")
                    field = _CppValue(field_name, field.T, field.owned)
                end
                values[id] = field
            else
                # A vector's entries are bound here, in order, as Julia binds
                # them, so one too short throws whether or not the entry is read.
                element = _cpp_value(ctx, _cpp_assigned(ctx, _assigned_type(recipe, output),
                    _cpp_value(ctx, _cpp_destructure_element(ctx,
                        _CppValue(name, value.T, value.owned), i))))
                element_name = _cpp_name!(ctx, output.name)
                _cpp_line!(ctx, "auto " * element_name * " = " * element.code * ";")
                values[id] = _CppValue(element_name, element.T, element.owned)
            end
        end
        pop!(ctx.stack)
        check_ready!()
    end
    isempty(pending) || _cpp_error(ctx, "an input check has unavailable inputs")
    Any[_cpp_current(ctx, _cpp_value(ctx, values[canon_id(plan.graph, v.id)]), v.name) for v in plan.want]
end

# At a recipe boundary the live plan values, including the results, are the
# roots of this plan's storage. Arguments and outer loop carries predate the
# mark. The loop runtime tests actual allocation ranges, so even an interior
# view or a field of a tuple can keep another value's block alive.
mutable struct _CppPlanStorage
    expires::Vector{Vector{ValueId}}
    roots::Dict{ValueId,Union{Nothing,String}}
    start::Int
    step_start::Int
    allocated::Bool
    mark::Union{Nothing,String}
end
_CppPlanStorage(ctx, plan) = _CppPlanStorage([ValueId[] for _ in plan.recipes],
    Dict{ValueId,Union{Nothing,String}}(), length(ctx.lines) + 1, 0, false, nothing)

function _cpp_plan_release!(ctx, storage, plan, bindings, k)
    roots = storage.roots
    scalar = true
    for v in plan.recipes[k].outputs
        id = canon_id(plan.graph, v.id)
        value = bindings[id]
        value isa _CppUnread && continue
        if _cpp_unstored(value)
            # A closure, transpose or deferred step may still read its operands.
            roots[id] = nothing
        elseif _cpp_plan_storage(value.T)
            # A gathered view may reread its parent and indices. Wait for its
            # last read, and likewise for nested arrays: scanning every element
            # for each block would be quadratic in a ragged result's length.
            opaque = _cpp_nested_storage(value.T) || any(view -> view.copied, _cpp_trace(ctx, value.code).taken)
            roots[id] = opaque ? nothing : value.code
        else
            continue
        end
        scalar = false
    end
    died = false
    for id in storage.expires[k]
        died |= haskey(roots, id)
        delete!(roots, id)
    end
    # A scalar reduction can allocate an array local to that recipe.
    allocates = _cpp_may_allocate(ctx, @view(ctx.lines[storage.step_start:end]))
    storage.allocated |= allocates
    storage.allocated && (died || (scalar && allocates)) || return
    any(isnothing, values(roots)) && return
    # A view taken again after a write can be read from this block's cache.
    any(entry -> first(entry) === ctx.lines, values(ctx.ownership.views.again)) && return
    if storage.mark === nothing
        storage.mark = _cpp_name!(ctx, :plan_mark)
        insert!(ctx.lines, storage.start, _cpp_loop_mark_line(storage.mark))
    end
    push!(ctx.lines, _cpp_loop_release(storage.mark, sort!(collect(values(roots)))))
    nothing
end
_cpp_plan_storage(T) = _cpp_is_record(T) ? any(_cpp_plan_storage, _cpp_record_types(T)) :
    _cpp_holds_array(T) || _cpp_is_table(T)
_cpp_nested_storage(T) = _cpp_is_record(T) ? any(_cpp_nested_storage, _cpp_record_types(T)) :
    _stored_array(T) && _cpp_element_needs_alias(eltype(T))

# How the plan's body reads its values:
# - `counts`: how many times its recipes, its WANTs and `kept` read each. A
#   recipe that lowers in its stable form reads operands of its producers:
#   `log.(b)` of `b = exp.(a)` reads `a`, after `exp.(a)` did. Its own inputs
#   count too, so that a value passes its storage on only where nothing else
#   names it.
# - `unread`: the values that nothing reads once those forms are chosen, and
#   whose recipes can go (`_stable_droppable`), as native drops their statements.
#   The body computes none of them, and what only their recipes read is not read.
#   A value that no recipe names is one that code after the body reads.
# - `storage.expires[k]`, if requested: values last read by recipe k. Count results
#   first so a returned or kept value never expires in the body.
function _cpp_plan_reads(plan, kept = (); storage = nothing)
    id(v) = canon_id(plan.graph, v.id)
    known = Set{ValueId}(id(v) for v in plan.have)
    named = Set{ValueId}()
    reads = Vector{Value}[]
    _each(plan.recipes) do r
        push!(reads, _cpp_recipe_reads(plan, r, known))
        _each(v -> push!(named, id(v)), r.inputs)
        _each(v -> push!(known, id(v)), r.outputs)
    end
    counts, needed, unread = Dict{ValueId,Int}(), Set{ValueId}(), Set{ValueId}()
    function count!(v, k = nothing)
        key = id(v)
        n = get(counts, key, 0)
        storage !== nothing && k !== nothing && n == 0 && push!(storage.expires[k], key)
        counts[key] = n + 1
        nothing
    end
    for values in (plan.want, kept), v in values
        count!(v)
        push!(needed, id(v))
    end
    for check in plan.checks, a in check.args
        a isa Value && push!(needed, id(a))
    end
    for k in reverse(eachindex(plan.recipes))
        r = plan.recipes[k]
        if all(v -> id(v) in named && !(id(v) in needed), r.outputs) && _stable_droppable(r)
            push!(unread, id(only(r.outputs)))
            continue
        end
        read = Set{ValueId}(id(v) for v in reads[k])
        union!(needed, read)
        _each(v -> count!(v, k), reads[k])
        _each(v -> id(v) in read || count!(v, k), r.inputs)
    end
    (; counts, unread)
end
# For each HAVE input of `plan`, the fields its recipes read, each once and
# only field by field, or `nothing` where it is read whole: by a WANT, an input
# check, a recipe other than an authored source, or a source body that reads
# it so (`_CppLastReads`).
function _cpp_plan_field_keys(ctx, plan)
    get!(ctx.helpers.cache, (:plan_field_keys, _CppSame(plan))) do
        p = _gathered_sum_plan(plan)
        keys = Dict{ValueId,Any}(canon_id(p.graph, v.id) => Any[] for v in p.have)
        whole!(id) = (haskey(keys, id) && (keys[id] = nothing); nothing)
        _each(v -> whole!(canon_id(p.graph, v.id)), p.want)
        for check in p.checks, a in check.args
            a isa Value && whole!(canon_id(p.graph, a.id))
        end
        for r in p.recipes
            ids = [canon_id(p.graph, v.id) for v in r.inputs]
            for (j, id) in enumerate(ids)
                haskey(keys, id) && keys[id] !== nothing || continue
                read = count(==(id), ids) == 1 ? _cpp_recipe_field_keys(ctx, r, j) : nothing
                read === nothing ? whole!(id) : append!(keys[id], read)
            end
        end
        for (id, read) in keys
            read === nothing || allunique(read) || (keys[id] = nothing)
        end
        keys
    end
end
# The fields of its `j`-th input an authored source recipe's body reads, or
# `nothing`. The body is the one `_cpp_source_recipe` lowers: the recipe
# source, or the source record's generated body (`_cpp_source_op_field_keys`).
# A stable form of the recipe (`_cpp_stable_recipe`) reads the same fields of
# an input, which no recipe of the plan defines.
function _cpp_recipe_field_keys(ctx, r, j)
    op = r.op
    op isa _KernelSourceOp || return nothing
    f = op.f isa Union{_KernelSplit,_KernelReduction} ? op.f.call : op.f
    f isa _KernelSource || return nothing
    getfield(f, :companion) === nothing && r.source isa Expr ||
        return _cpp_source_op_field_keys(ctx, op, r.source, j)
    names = _recipe_source_names(r)
    length(names) == length(r.inputs) || return nothing
    _cpp_body_field_keys(ctx, r.source, names, _kernel_endpoint_source_module(op), getfield(f, :captures), j)
end
# The fields of its `j`-th argument the generated body of a source operation
# reads, as `_cpp_source_operation` lowers it with recipe source `source`.
function _cpp_source_op_field_keys(ctx, op::_KernelSourceOp, source, j)
    f = op.f isa Union{_KernelSplit,_KernelReduction} ? op.f.call : op.f
    f isa _KernelSource && getfield(f, :companion) !== nothing || return nothing
    written = _cpp_written_generators(_cpp_refusal(ctx), op, f, source)
    if written !== nothing
        names, body, captures, mod = written
        return _cpp_body_field_keys(ctx, body, names, mod, captures, j)
    end
    names, body, captures = Emission.operation_body(_cpp_refusal(ctx), f, source)
    mod = _kernel_endpoint_source_module(f)
    _cpp_body_field_keys(ctx, _stable_spliced_body(body, names, captures, mod), names, mod, captures, j)
end
function _cpp_body_field_keys(ctx, body, names, mod, captures, j)
    1 <= j <= length(names) || return nothing
    reads = _cpp_last_reads(_cpp_source_body(body), names, _cpp_callee_fields(ctx, mod, captures))
    get(reads.fields, names[j], nothing)
end
# The fields of its `j`-th argument a call of `f` reads, each once, or
# `nothing`: a kernel or prepared kernel whose plan reads that input only so,
# or a source operation (a kernel a body calls is spliced in as one) whose
# body does.
function _cpp_callee_object_fields(ctx, f, j)
    f isa _KernelSourceOp && return _cpp_source_op_field_keys(ctx, f, f.source, j)
    f isa _KernelPreparedChild && (f = f.kernel)
    p = f isa KernelSpec ? _cpp_called_plan(ctx, f) :
        f isa PreparedKernel && f.plan !== _EXECUTION_PLAN ? f.plan : nothing
    p isa Plan && 1 <= j <= length(p.have) || return nothing
    get(_cpp_plan_field_keys(ctx, p), canon_id(p.graph, p.have[j].id), nothing)
end
# The `callee_fields` of `_cpp_last_reads` for a body of `mod` with `captures`:
# a callee is the global or capture its name finds, as `_cpp_lookup` finds it.
# The exception runtime passes no storage, so it reads no callee.
function _cpp_callee_fields(ctx, mod, captures)
    _cpp_is_portable(ctx) || return nothing
    function (f, j)
        f isa QuoteNode && (f = f.value)
        callee = if f isa GlobalRef
            isdefined(f.mod, f.name) ? getglobal(f.mod, f.name) : nothing
        elseif f isa Symbol
            captures !== nothing && hasproperty(captures, f) ? getproperty(captures, f) :
                isdefined(mod, f) ? getglobal(mod, f) : nothing
        else
            f
        end
        _cpp_callee_object_fields(ctx, callee, j)
    end
end
# The plan of a kernel that a source calls. The arrays it is given are the
# caller's, so a call in it that writes into one gets a copy, as in Julia.
_cpp_called_plan(ctx, f::KernelSpec) =
    get!(() -> _owned_inputs(plan(f)), ctx.helpers.cache, (:kernel_plan, _CppSame(f)))
function _cpp_plan_call(ctx, plan, args; first_cell = nothing)
    # A cell that writes the locals its loop holds is emitted in that loop.
    if _cpp_is_portable(ctx) && first_cell === nothing
        called = _cpp_plan_function_call(ctx, plan, args)
        called === nothing || return called
    end
    child = _cpp_subcontext(ctx; locals = Dict{Symbol,Any}())
    order = ctx.ownership.views.count
    values = Dict{ValueId,Any}(canon_id(plan.graph, v.id) => a for (v, a) in _zip(plan.have, args))
    outs = _cpp_plan_body!(child, plan, values; first_cell)
    any(_cpp_is_bottom, outs) && return _CppValue(_cpp_wrap(ctx, child.lines, Union{}), Union{})
    if !_cpp_is_portable(ctx)
        length(outs) > 1 && any(v -> _stored_array(v.T), outs) && _cpp_error(ctx,
            "multiple array outputs require reference-preserving storage, not translated by the exception runtime")
    end
    result = length(outs) == 1 ? only(outs) :
        _cpp_tuple(outs)
    _cpp_line!(child, "return " * result.code * ";")
    alias = _cpp_returned_alias!(ctx, child.lines, Any[result], order; what = "a prepared helper")
    alias === nothing || return alias
    _CppValue(_cpp_wrap_array(ctx, child.lines, result.T, result.owned, [result.code], order), result.T, result.owned)
end

# `RK_CPP_UNLIKELY` marks the condition of each branch that reports an error
# (`_cpp_error_check`, `_cpp_guard!`). Without it each such branch counts as
# taken half the time, so after a few checks clang counts a call as cold and
# inlines none of a program's called functions into its entry. It has its own
# guard, so a translation unit that already holds an older source's hint still
# defines it.
#
# `RK_CPP_ALWAYS_INLINE` marks the portable runtime's small accessors. The
# immediate closures are inlined into one entry function, and on a large one
# GCC stops inlining calls when the function's growth limit is reached
# (`--param large-function-growth`), even for an accessor declared `inline`: at
# `-O2` every element access was then an out-of-line call.
_cpp_inline_hint() = raw"""
#ifndef REACTIVEKERNELS_CPP_INLINE_HINT_HPP
#define REACTIVEKERNELS_CPP_INLINE_HINT_HPP
#if defined(__GNUC__) || defined(__clang__)
#define RK_CPP_INLINE_LAMBDA __attribute__((always_inline))
#define RK_CPP_NOINLINE __attribute__((noinline))
#define RK_CPP_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#define RK_CPP_INLINE_LAMBDA
#define RK_CPP_NOINLINE
#define RK_CPP_ALWAYS_INLINE inline
#endif
#endif
#ifndef RK_CPP_UNLIKELY
#if defined(__GNUC__) || defined(__clang__)
#define RK_CPP_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define RK_CPP_UNLIKELY(x) (x)
#endif
#endif
#ifndef RK_CPP_MULTIPLY_ADD
#define RK_CPP_MULTIPLY_ADD
namespace rk_cpp {
// Julia's `muladd`: one operation where the processor has it.
template<class T> RK_CPP_ALWAYS_INLINE T multiply_add(T x, T y, T z) {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__FMA__) || defined(__FP_FAST_FMA))
  if constexpr (sizeof(T) == sizeof(float)) return __builtin_fmaf(x, y, z);
  else return __builtin_fma(x, y, z);
#else
  return x * y + z;
#endif
}
}
#endif
"""

# Julia rounds a product before it is added or subtracted. For a processor with
# fused multiply-add instructions, GCC merges the two across statements and
# clang within one expression, so `sqrt(a*a - b*b)` with `a == b` was the square
# root of a rounding error: NaN, 1e-8 or an error status instead of 0. These
# lines around the emitted code turn that off. GCC does not know the standard
# pragma in C++. The closing lines give code after the source, such as the
# caller's own, the compiler's setting back; a template keeps the setting of the
# place it is written at, wherever it is instantiated.
#
# An included header stands outside the lines. GCC inlines no function with such a
# setting into one without it, so the caller's own loop over `std::max` would call
# a function per entry. For the same reason a comparison that emitted code hands
# to a library algorithm is marked `RK_CPP_INLINE_LAMBDA`: a sort took twice the
# time without it. Inlined there, the library's setting holds for it, so a
# function that multiplies and adds must not be marked.
const _CPP_SEPARATE_ROUNDING = raw"""
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#endif
"""
const _CPP_COMPILER_ROUNDING = raw"""
#if defined(__clang__)
#pragma STDC FP_CONTRACT DEFAULT
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
"""
_cpp_separately_rounded(text) = _CPP_SEPARATE_ROUNDING * replace(text, r"^(?:#include [^\n]*\n)+"m =>
    headers -> _CPP_COMPILER_ROUNDING * headers * _CPP_SEPARATE_ROUNDING) * _CPP_COMPILER_ROUNDING

function _cpp_power_runtime(portable)
    prefix = portable ? "RK_CPP_ALWAYS_INLINE " : ""
    context = portable ? "context& ctx, " : ""
    check = portable ? "  if (RK_CPP_UNLIKELY(ctx.error)) return BaseType{};\n" : ""
    failure = portable ? "ctx.error = 4; return BaseType{};" : "throw std::domain_error(\"RK power domain\");"
    """
    template<class BaseType, class Exponent> $(prefix)BaseType power($(context)BaseType base, Exponent exponent) {
    $(check)  if constexpr (std::is_integral<BaseType>::value) {
        if constexpr (std::is_signed<Exponent>::value) {
          if (exponent < 0) {
            if (base == BaseType(1)) return base;
            if (base == BaseType(-1)) return (exponent & 1) ? base : BaseType(1);
            $failure
          }
        }
        BaseType result = 1;
        while (exponent != 0) {
          if (exponent & 1) result = multiply<BaseType>(result, base);
          exponent >>= 1;
          if (exponent != 0) base = multiply<BaseType>(base, base);
        }
        return result;
      } else {
        if constexpr (std::is_integral<Exponent>::value) {
          // Julia writes these two out, which rounds otherwise than std::pow
          // and lets a loop over them be vectorized.
          if (exponent == 3) return base * base * base;
          if constexpr (std::is_signed<Exponent>::value) {
            if (exponent == -2) { const BaseType inverse = BaseType(1) / base; return inverse * inverse; }
          }
          // std::pow takes the exponent as a double, which rounds an odd one
          // past 2^53 to an even one and would lose the sign of the base.
          if ((exponent & 1) && std::abs(static_cast<double>(exponent)) >= 9007199254740992.0 && std::signbit(base))
            return -std::pow(-base, exponent);
        } else if (RK_CPP_UNLIKELY(base < 0 && std::trunc(exponent) != exponent && !std::isnan(exponent))) {
          $failure
        }
        return std::pow(base, exponent);
      }
    }
    """
end

# Whether `a + b + c` or `a * b * c` is written as its steps. Julia folds it from
# the left, each step in the type of its two operands, which wraps small integers
# and keeps a Bool; C++ promotes operands narrower than `int` before each step.
# Operands of one type, or floats alone, mean the same in both.
_cpp_folds(f, args) = f in (+, *) && length(args) > 2 &&
    all(a -> a isa _CppValue && a.T isa Type && a.T !== Union{} && a.T <: Number, args) &&
    !allequal(a.T for a in args) && !all(a -> a.T <: AbstractFloat, args)
# A Bool and a float: Julia's `true * x` is `x` and `false * x` a zero of `x`'s
# sign, also for an infinite or NaN `x`; `false + x` is `x`, so `-0.0` stays.
function _cpp_bool_arithmetic(f, T, values)
    flag, x = first(values).T === Bool ? values : reverse(values)
    _CppValue("rk_cpp::bool_$(f === (+) ? "add" : "multiply")<$(_cpp_type(T))>($(flag.code), $(x.code))", T)
end
_cpp_bool_runtime() = raw"""
template<class T> RK_CPP_ALWAYS_INLINE T bool_multiply(bool b, T x) { return b ? x : std::copysign(T(0), x); }
template<class T> RK_CPP_ALWAYS_INLINE T bool_add(bool b, T x) { return b ? T(1) + x : x; }
"""

# The sum of floating-point entries, `a[0]` to `a[n - 1]`. Julia adds fewer than 16
# from left to right, and more in
# blocks of 1024 with several running totals, which is faster and rounds less than
# one total from left to right. Its number of totals depends on the processor; here
# it is eight. The totals start at -0.0, which adds nothing, so a sum of negative
# zeros is -0.0, and that of no entries 0.0, as in Julia.
_cpp_sum_runtime() = raw"""
template<class T, class It> T sum_floats(It a, int64_t n) {
  if (n == 0) return T(0);
  T total = T(-0.0);
  if (n < 16) {
    for (int64_t i = 0; i < n; ++i) total += a[i];
    return total;
  }
  for (int64_t start = 0; start < n; start += 1024) {
    const int64_t stop = n - start > 1024 ? start + 1024 : n;
    int64_t i = start;
    T t0 = T(-0.0), t1 = t0, t2 = t0, t3 = t0, t4 = t0, t5 = t0, t6 = t0, t7 = t0;
    for (; i + 8 <= stop; i += 8) {
      t0 += a[i]; t1 += a[i + 1]; t2 += a[i + 2]; t3 += a[i + 3];
      t4 += a[i + 4]; t5 += a[i + 5]; t6 += a[i + 6]; t7 += a[i + 7];
    }
    T block = ((t0 + t4) + (t2 + t6)) + ((t1 + t5) + (t3 + t7));
    for (; i < stop; ++i) block += a[i];
    total += block;
  }
  return total;
}
"""

_cpp_runtime() = _cpp_inline_hint() * raw"""
#ifndef REACTIVEKERNELS_CPP_RUNTIME_HPP
#define REACTIVEKERNELS_CPP_RUNTIME_HPP
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <exception>
#include <tuple>
#include <type_traits>
#include <vector>
namespace rk_cpp {
inline int64_t checked_size_add(int64_t a, int64_t b) {
  if (a < 0 || b < 0 || a > INT64_MAX - b)
    throw std::overflow_error("RK combined vector length");
  return a + b;
}
template<class T, class A, class B> T add(A a, B b) {
  using U = typename std::make_unsigned<T>::type;
  return static_cast<T>(static_cast<U>(a) + static_cast<U>(b));
}
template<class T, class A, class B> T subtract(A a, B b) {
  using U = typename std::make_unsigned<T>::type;
  return static_cast<T>(static_cast<U>(a) - static_cast<U>(b));
}
template<class T, class A, class B> T multiply(A a, B b) {
  if constexpr (std::is_same<T, bool>::value) return a && b;
  else {
    using U = typename std::make_unsigned<T>::type;
    return static_cast<T>(static_cast<U>(a) * static_cast<U>(b));
  }
}
template<class T> T absolute(T x) { return x < 0 ? subtract<T>(0, x) : x; }
template<class T> auto sin(T x) {
  if (std::isinf(x)) throw std::domain_error("RK sin domain");
  return std::sin(x);
}
template<class T> auto cos(T x) {
  if (std::isinf(x)) throw std::domain_error("RK cos domain");
  return std::cos(x);
}
template<class T> auto tan(T x) {
  if (std::isinf(x)) throw std::domain_error("RK tan domain");
  return std::tan(x);
}
template<class T> auto atanh(T x) {
  if (x < -1.0 || x > 1.0) throw std::domain_error("RK atanh domain");
  return std::atanh(x);
}
// Whether the integer x is a value of the integer type T, compared by value
// whatever the signedness of either type.
template<class T, class U> bool integer_fits(U x) {
  if constexpr (std::is_signed<U>::value) {
    if (x < 0) return std::is_signed<T>::value &&
      static_cast<intmax_t>(x) >= static_cast<intmax_t>(std::numeric_limits<T>::min());
  }
  return static_cast<uintmax_t>(x) <= static_cast<uintmax_t>(std::numeric_limits<T>::max());
}
template<class T, class U> T convert_integer(U x) {
  if constexpr (std::is_integral<U>::value) {
    if (!integer_fits<T>(x)) throw std::domain_error("RK inexact integer conversion");
  } else {
    // T's bounds are 0, 2 or powers of two, exact in U, so no wider type is
    // needed: the upper bound is twice the power of two that half of T's
    // maximum rounds up to (2 for bool, 2^63 for int64_t, 2^64 for uint64_t).
    const U lower = static_cast<U>(std::numeric_limits<T>::min());
    const U upper = static_cast<U>(std::numeric_limits<T>::max() / 2 + 1) * U(2);
    if (!std::isfinite(x) || std::trunc(x) != x || x < lower || x >= upper)
      throw std::domain_error("RK inexact integer conversion");
    if constexpr (std::is_same<T, bool>::value)
      if (x > 1) throw std::domain_error("RK inexact Boolean conversion");
  }
  return static_cast<T>(x);
}
""" * _cpp_bool_runtime() * _cpp_power_runtime(false) * raw"""
template<class T> T min(std::initializer_list<T> args) {
  auto it = args.begin(); T value = *it++;
  for (; it != args.end(); ++it) {
    if constexpr (std::is_floating_point<T>::value) {
      if (std::isnan(value)) return value;
      if (std::isnan(*it)) return *it;
      if (*it == value && *it == 0 && std::signbit(*it)) value = *it;
    }
    if (*it < value) value = *it;
  }
  return value;
}
template<class T> T max(std::initializer_list<T> args) {
  auto it = args.begin(); T value = *it++;
  for (; it != args.end(); ++it) {
    if constexpr (std::is_floating_point<T>::value) {
      if (std::isnan(value)) return value;
      if (std::isnan(*it)) return *it;
      if (*it == value && *it == 0 && !std::signbit(*it)) value = *it;
    }
    if (*it > value) value = *it;
  }
  return value;
}
template<class T> auto loggamma(T x) {
  if (x < 0 && std::floor(x) != x && std::signbit(std::tgamma(x)))
    throw std::domain_error("RK loggamma domain");
  return std::lgamma(x);
}
template<class T> auto log(T x) {
  if (x < 0) throw std::domain_error("RK log domain");
  return std::log(x);
}
template<class T> auto log1p(T x) {
  if (x < -1) throw std::domain_error("RK log1p domain");
  return std::log1p(x);
}
template<class T> auto sqrt(T x) {
  if (x < 0) throw std::domain_error("RK sqrt domain");
  return std::sqrt(x);
}
inline int64_t broadcast_length(int64_t a, int64_t b) {
  if (a == b || b == 1) return a;
  if (a == 1) return b;
  throw std::invalid_argument("RK plate lengths differ");
}
template<class T> struct view {
  const T* data;
  int64_t n;
  const T* begin() const { return data; }
  const T* end() const { return n == 0 ? data : data + n; }
  // Where a body also returns an array of its own, its value is a copy.
  operator std::vector<T>() const { return n == 0 ? std::vector<T>() : std::vector<T>(begin(), end()); }
};
struct range {
  int64_t first, last;
  struct iterator {
    int64_t value, last;
    bool done;
    int64_t operator*() const { return value; }
    void operator++() { if (value == last) done = true; else ++value; }
    bool operator!=(const iterator& other) const { return done != other.done; }
  };
  iterator begin() const { return {first, last, last < first}; }
  iterator end() const { return {0, 0, true}; }
};
template<class T> int64_t length(const view<T>& a) { return a.n; }
template<class T> const T* data_of(const view<T>& a) { return a.data; }
template<class T> const T* data_of(const std::vector<T>& a) { return a.data(); }
template<class T> int64_t length(const std::vector<T>& a) { return static_cast<int64_t>(a.size()); }
inline int64_t length(const range& a) {
  if (a.last < a.first) return 0;
  uint64_t difference = static_cast<uint64_t>(a.last) - static_cast<uint64_t>(a.first);
  if (difference >= static_cast<uint64_t>(INT64_MAX)) throw std::overflow_error("RK range length");
  return static_cast<int64_t>(difference) + 1;
}
template<class T> const T& at(const view<T>& a, int64_t i) {
  if (i < 1 || i > a.n) throw std::out_of_range("RK vector index");
  return a.data[i-1];
}
template<class T> decltype(auto) at(const std::vector<T>& a, int64_t i) {
  if (i < 1 || i > length(a)) throw std::out_of_range("RK vector index");
  return a[static_cast<size_t>(i-1)];
}
template<class T> decltype(auto) at(std::vector<T>& a, int64_t i) {
  if (i < 1 || i > length(a)) throw std::out_of_range("RK vector index");
  return a[static_cast<size_t>(i-1)];
}
inline int64_t at(const range& a, int64_t i) {
  if (i < 1 || i > length(a)) throw std::out_of_range("RK range index");
  return a.first + (i - 1);
}
// Accesses at a position their caller keeps within `1:length(a)`, as the loops
// RK writes over an array's own extent do. They compare no bound, so a compiler
// may vectorize such a loop. `broadcast_get` repeats the first entry of an
// operand of extent 1, as a broadcast does.
template<class T> T in_range_get(const view<T>& a, int64_t i) { return a.data[i-1]; }
template<class T> T in_range_get(const std::vector<T>& a, int64_t i) { return a[static_cast<size_t>(i-1)]; }
inline int64_t in_range_get(const range& a, int64_t i) { return a.first + (i - 1); }
template<class A> auto broadcast_get(const A& a, int64_t i) { return in_range_get(a, length(a) == 1 ? 1 : i); }
// The same where `spans` says that no operand of the loop repeats its entry.
template<class A> auto broadcast_get(const A& a, int64_t i, bool spans) { return in_range_get(a, !spans && length(a) == 1 ? 1 : i); }
template<class T, class U> void in_range_store(std::vector<T>& a, int64_t i, U value) { a[static_cast<size_t>(i-1)] = value; }
template<class T> std::vector<T> filled(int64_t n, T value) {
  if (n < 0) throw std::length_error("negative RK vector length");
  return std::vector<T>(static_cast<size_t>(n), value);
}
// A std::vector constructs each entry, so this runtime fills it as `filled`.
template<class T> std::vector<T> uninitialized(int64_t n) { return filled<T>(n, T{}); }
template<class T> std::vector<T> copy(const view<T>& a) {
  return a.n == 0 ? std::vector<T>() : std::vector<T>(a.begin(), a.end());
}
template<class T> std::vector<T> copy(const std::vector<T>& a) { return a; }
""" * _cpp_sum_runtime() * raw"""
// Whether `I` is an iterator that reads any entry at once. A `range`'s has no category.
template<class I, class = void> struct random_access : std::false_type {};
template<class I> struct random_access<I, std::void_t<typename std::iterator_traits<I>::iterator_category>>
  : std::is_base_of<std::random_access_iterator_tag, typename std::iterator_traits<I>::iterator_category> {};
template<class T, class A> T sum(const A& a) {
  if constexpr (std::is_floating_point<T>::value && random_access<decltype(a.begin())>::value)
    return sum_floats<T>(a.begin(), static_cast<int64_t>(a.end() - a.begin()));
  T value = 0;
  for (auto x : a) {
    if constexpr (std::is_integral<T>::value) value = add<T>(value, x);
    else value += x;
  }
  return value;
}
template<class T, class A> T prod(const A& a) {
  T value = 1;
  for (auto x : a) {
    if constexpr (std::is_integral<T>::value) value = multiply<T>(value, x);
    else value *= x;
  }
  return value;
}
template<class T> view<T> prefix(const std::vector<T>& a, int64_t n) {
  if (n < 0 || n > length(a)) throw std::out_of_range("RK history prefix");
  return {a.data(), n};
}
}
#endif
"""

"""
    cpp_source(spec; have, want, types=nothing, name=:kernel, runtime=:exceptions, gradient=()) -> String

Emit C++17 source for a supported RK plan. In the default exception runtime,
one scalar, vector or tuple output is supported. Scalars are C ABI
arguments; each vector input becomes `const T* <name>_data, int64_t <name>_size`.
The selected `name` has C linkage. A name that C++ or a header of the source
already has, such as `double` or `round`, is refused. A scalar WANT returns its scalar value. A
vector WANT appends `T* rk_result_data, int64_t rk_result_capacity` and returns
its length as `int64_t`; the caller owns that result storage. Passing a null
result pointer and zero capacity queries the length without copying.
A tuple of numbers, vectors and matrices returns through the records that
`runtime=:portable` uses, described below:
`void name(const name_inputs*, name_outputs*)`.
Lengths remain runtime inputs. Index checks
throw C++ exceptions, which an embedding wrapper must catch before crossing its
foreign-function boundary. This emitter contains no AD implementation: compile
its numerical function with the target's ordinary Enzyme integration.

`types` gives the inputs' types, by name or in HAVE order, where the kernel does
not declare them. An input declared `AbstractVector{Float64}` is taken as
`Vector{Float64}`, and `AbstractMatrix{Float64}` as `Matrix{Float64}`, unless
`types` says otherwise. Any other abstract type, such as `Real` or a bare
`AbstractVector`, is refused.

This initial coverage includes captured numerical source, recorded `@traceable`
helpers, methods whose source a provider registered with
[`register_source_provider!`](@ref ReactiveKernels.register_source_provider!) supplies, loops, lazy branches, scalar
math, tuples and fresh vector storage.
Unsupported constructs raise `CppEmissionError` with their recipe context.
Authored `throw` supports `ArgumentError`, `DimensionMismatch`, `DomainError`,
`OverflowError`, `ErrorException`, `AssertionError`,
`ReactiveKernels.FactorizationFailure` and
`ReactiveKernels.DistributionParameterFailure` with translated string messages;
`error(message)` is equivalent to throwing `ErrorException(message)`.
Construction does not fail the call. Lazy guards and first-error order are retained.
A `ReactiveKernels.FactorizationFailure` is `rk_cpp::factorization_failure`,
a `ReactiveKernels.DistributionParameterFailure` is
`rk_cpp::distribution_parameter_failure` and a failed ODE solve is
`rk_cpp::ode_solve_failure`. All three derive from
`rk_cpp::numerical_failure`, as native Julia's are
`ReactiveKernels.NumericalFailure`s, so a caller that rejects such a point
(a sampler answering `-Inf`) catches that type.

With `runtime=:portable`, the C ABI instead returns an integer status and
appends a caller-owned result pointer. Vector results additionally take a
capacity and a pointer to their returned length. Status zero means success;
statuses 1–8 identify input shape, length, bounds, domain, allocation, output
capacity, inexact conversion, and integer overflow errors. Authored throws
share that status channel; `ErrorException` and
`AssertionError` use status 10, and `ReactiveKernels.FactorizationFailure`
(thrown, or as the failure of `ReactiveKernels._cholesky_lower`) uses
status 11. `ReactiveKernels.DistributionParameterFailure` uses status 12.
Statuses 9, 11 and 12 are numerical failures. Generated numerical
code uses explicit error propagation and call-owned storage without C++
exceptions.

Portable calls with tuple, matrix or nested array ports, or multiple WANTs, use
`int name(const name_inputs*, name_outputs*)`. Generated records mirror the
structural fields; arrays carry runtime lengths/dimensions and output capacity.
`cpp_header(source)` returns the corresponding C declarations. The caller owns
output buffers; all fields remain unchanged on failure. Output arrays may alias
inputs but must not overlap each other or the output record. A null array data
pointer with zero capacity queries that field's dimensions. For a nested
array, query all its buffers together. The outer buffer holds descriptors.
Each inner array field has a contiguous buffer (`values`, `values_2`, ...)
whose returned length counts elements across all slices.
All allocations are retained until the call ends. Compiler/AD/export support
must be validated separately; this mode alone does not establish it.

With `runtime=:portable`, `gradient = :q` (a HAVE port, or an ordered tuple of
them) also defines `int name_gradient(inputs..., T* value, T* q_gradient...)`:
it returns the primal's status, or the error of a derivative rule that fails
in the gradient alone, writes the value, and writes the derivative with
respect to each named port, which static Enzyme computes as the ordinary
reverse derivative of the generated primal. Such a source compiles only with
the Enzyme plugin. See the C++ gradient entries guide.

A call of `rk_ode_rk45_tol` is translated in both runtimes into
Boost.odeint's Dormand–Prince 5(4) solve with dense output, taking the steps
Stan's `ode_rk45_tol` takes: a first step of 0.1 and at most `maxsteps` steps
between two consecutive outputs. Such a source includes
`<boost/numeric/odeint.hpp>`, so compiling it needs the Boost headers; any
other source is unchanged and needs none. The right-hand side is a recorded
`@traceable` function of `(t, y, args...)` returning a state-length vector.
The result is the times-by-states matrix, read as `values[i, j]`, `values[k]`,
`size(values)`, `size(values, d)`, `length`, `sum` or by iteration; slices,
writes, `copy` and a matrix WANT are not translated yet. Values agree with
native Julia's `DP5()` within the requested tolerances, not to rounding, and
the two runtimes agree with each other bit for bit. A solve the method cannot
complete (the step budget ran out, no step size was accepted, or the solution
is not finite at an output) throws `rk_cpp::ode_solve_failure`, or returns
status 9 in the portable runtime, where native throws
`ReactiveKernels.ODESolveFailure`. Invalid arguments are the input, domain and
overflow errors above (statuses 1, 4 and 8). What a right-hand side
allocates in the portable runtime is released after each evaluation.
`rk_ode_bdf_tol` has no C++ translation yet.
"""
cpp_source

function Emission.emission(::CppTarget, ::typeof(cpp_source), spec::KernelSpec; have = _KERNEL_DEFAULT_BOUNDARY,
                    want = _KERNEL_DEFAULT_BOUNDARY, types = nothing, name = :kernel,
                    runtime = :exceptions, gradient = ())
    p = want === _KERNEL_DEFAULT_BOUNDARY ? plan(spec; have) :
        plan(spec; have, want = _kernel_want_leaves(want))
    cpp_source(p; types, name, runtime, gradient)
end

include("cpp_names.jl")
include("cpp_ranges.jl")
include("cpp_aliases.jl")
include("cpp_closures.jl")
include("cpp_loops.jl")
include("cpp_steps.jl")
include("cpp_growth.jl")
include("cpp_collections.jl")
include("cpp_tables.jl")
include("cpp_portable.jl")
include("cpp_bounds.jl")
include("cpp_complex.jl")
include("cpp_fft.jl")
include("cpp_errors.jl")
include("cpp_arrays.jl")
include("cpp_cubes.jl")
include("cpp_cumulative.jl")
include("cpp_abi.jl")
include("cpp_abi_values.jl")
include("cpp_math.jl")
include("cpp_ode.jl")
include("cpp_rules.jl")
include("cpp_calls.jl")
include("cpp_base_operations.jl")
include("cpp_positions.jl")
include("cpp_optional_index.jl")
include("cpp_linalg.jl")
include("cpp_transposed.jl")
include("cpp_slices.jl")
include("cpp_plate_cell.jl")
include("cpp_matvec.jl")
include("cpp_operand_order.jl")
include("cpp_random.jl")
include("cpp_gradient.jl")
include("cpp_entry.jl")
include("cpp_data_split.jl")
include("cpp_bindings.jl")
include("cpp_library.jl")
include("cpp_value_and_gradient.jl")
include("cpp_records.jl")
include("cpp_int128.jl")
include("cpp_labels.jl")
Emission.emission(::CppTarget, ::typeof(cpp_source), p::Plan; types = nothing, name = :kernel, runtime = :exceptions, gradient = ()) =
    Emission.in_latest_world(() -> _cpp_source(p, types, name, runtime, gradient), String)
# A portable translation records its entry (`CppEntry`); `entry = true` returns
# that, and `cpp_source` its source.
function _cpp_source(p::Plan, types, name, runtime, gradient = (); entry = false)
    runtime in (:exceptions, :portable) || throw(ArgumentError("unknown C++ runtime `$runtime`"))
    _cpp_check_entry_name(name)
    result = _cpp_translated(p, types, name, runtime, gradient; entry)
    # Which headers the source includes is known now.
    _cpp_check_entry_name(name, entry ? result.source : result)
    result
end
function _cpp_translated(p::Plan, types, name, runtime, gradient; entry)
    ports = _cpp_check_gradient_ports(p, _cpp_gradient_ports(gradient), runtime)
    ctx = _CppContext()
    ctx.helpers.prefix = String(name)
    ctx.locals[_CPP_MODE_KEY] = runtime
    push!(ctx.taken, "rk_context")
    union!(ctx.taken, _cpp_rule_slot.(_CPP_RULE_SCALAR))
    input_types = types === nothing ? Any[_export_type(v) for v in p.have] :
        types isa NamedTuple ? Any[get(types, v.name, _export_type(v)) for v in p.have] : Any[types...]
    length(input_types) == length(p.have) || throw(ArgumentError("one type is required per HAVE input"))
    # A call that writes into an array of another statement gets a copy, as in
    # Julia. A write into an input is refused where it is translated.
    p = _owned_inputs(p; have_types = input_types, inputs = false)
    p = _hoist_plan_plates(p, input_types;
        output_allowed = T -> T in _CPP_SCALAR_TYPES,
        shared_input = (j, atomic, T) -> _cpp_plate_shares(T, j in atomic))
    if _cpp_is_portable(ctx)
        e = _cpp_source_portable(ctx, p, input_types, name, ports)
        return entry ? e : e.source
    end
    args, names = String[], String[]
    values = Dict{ValueId,Any}()
    record = nothing
    for (v, T) in _zip(p.have, input_types)
        isconcretetype(T) || _cpp_error(ctx, "HAVE `", v.name, "` requires a concrete type")
        _cpp_int128_port(ctx, T, v.name)
        n = _cpp_name!(ctx, v.name)
        refusal = _cpp_label_refusal(T)
        refusal === nothing || _cpp_error(ctx, "HAVE `", v.name, "`: ", refusal)
        # A categorical column crosses as its labels, a label as itself.
        W = _cpp_label_storage(T)
        if W <: Vector && eltype(W) <: Union{AbstractFloat,Integer,Bool}
            push!(args, "const " * _cpp_type(eltype(W)) * "* " * n * "_data", "int64_t " * n * "_size")
            _cpp_vector_input!(ctx, n, eltype(W), n * "_data", n * "_size")
            push!(ctx.ownership.views.pointers, n)
            ctx.ownership.views.origins[n] = _CppArrayOrigin(n, false)
        elseif W <: Union{AbstractFloat,Integer,Bool}
            push!(args, _cpp_type(W) * " " * n)
        else
            _cpp_error(ctx, "HAVE `", v.name, "` has unsupported ABI type ", T,
                "; this pointer/length ABI requires ordinary vectors with one-based contiguous storage")
        end
        values[canon_id(p.graph, v.id)] = _CppValue(n, T)
        push!(names, n)
    end
    input_end = length(ctx.lines)
    outs = _cpp_plan_body!(ctx, p, values)
    length(outs) == 1 || _cpp_error(ctx, "the C ABI currently returns one WANT")
    result = _cpp_unlabelled(only(outs))
    _cpp_is_bottom(result) && _cpp_error(ctx, "the C ABI output has no returning numerical type")
    _cpp_int128_port(ctx, result.T, only(p.want).name)
    if result.T <: AbstractVector && eltype(result.T) <: Union{AbstractFloat,Integer,Bool}
        data = _cpp_name!(ctx, :result_data)
        capacity = _cpp_name!(ctx, :result_capacity)
        n = _cpp_name!(ctx, :result_length)
        push!(args, _cpp_type(eltype(result.T)) * "* " * data, "int64_t " * capacity)
        _cpp_line!(ctx, "const int64_t $n = rk_cpp::length($(result.code));")
        _cpp_line!(ctx, "if ($data == nullptr && $capacity == 0) return $n;")
        _cpp_line!(ctx, "if ($capacity < $n || $data == nullptr) throw std::length_error(\"RK result capacity\");")
        i = _cpp_name!(ctx, :result_index)
        _cpp_line!(ctx, "for (int64_t $i = 0; $i < $n; ++$i) $data[$i] = rk_cpp::at($(result.code), $i + 1);")
        _cpp_line!(ctx, "return $n;")
        return_type = "int64_t"
    elseif result.T <: Union{AbstractFloat,Integer,Bool}
        _cpp_line!(ctx, "return " * result.code * ";")
        return_type = _cpp_type(result.T)
    elseif result.T <: Union{Tuple,NamedTuple}
        # A tuple returns through records, as the portable runtime's does.
        record = _cpp_record_export(ctx, p, input_types, names, input_end, result, name)
        args, return_type = record.args, "void"
    else
        _cpp_error(ctx, "the C ABI output must be a numerical scalar, vector or tuple; `", only(p.want).name, "` is a ", result.T)
    end
    prototype = return_type * " " * string(name) * "(" * join(args, ", ") * ")"
    header = _cpp_c_header(record === nothing ? "" : record.declarations, prototype, name)
    body = _cpp_finished(ctx, join("  " .* _cpp_with_rule_slots(ctx.lines), "\n"))
    "// Generated by ReactiveKernels.cpp_source.\n" * _cpp_header_source(header) *
        _cpp_separately_rounded(
            _cpp_runtime() * _cpp_feature_runtime(ctx) * (record === nothing ? "" : record.runtime) * _cpp_helper_text(ctx) *
            "\nextern \"C\" " *
            return_type * " " * string(name) * "(" * join(args, ", ") * ") {\n" * body * "\n}\n")
end
