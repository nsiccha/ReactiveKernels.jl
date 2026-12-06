# R `.Call` and WebAssembly/JavaScript bindings of portable C++ entries,
# written from the ABI layout each entry's translation recorded (`CppEntry`).
# They bind the scalar/vector ABI: one numerical scalar or vector result, or a
# gradient entry's value and derivatives. Record entries are refused.

const _CPP_STATUS_MEANINGS = ("success", "input shape", "length", "bounds", "domain",
    "allocation", "output capacity", "inexact conversion", "integer overflow",
    "ODE solve failure", "authored error")

_cpp_binding_entries(entry::CppEntry) = _cpp_binding_entries([entry])
function _cpp_binding_entries(entries)
    list = collect(entries)
    isempty(list) && throw(ArgumentError("bindings need at least one CppEntry"))
    all(e -> e isa CppEntry, list) || throw(ArgumentError(
        "bindings take CppEntry values (`cpp_entry`), got $(join(unique(typeof.(list)), ", "))"))
    symbols = String[]
    for e in list
        push!(symbols, string(e.name))
        isempty(e.gradient) || push!(symbols, string(e.name, "_gradient"))
    end
    allunique(symbols) || throw(ArgumentError("entry names and generated gradient names must be distinct"))
    for e in list
        e.record === nothing || throw(ArgumentError("entry `$(e.name)` uses the record ABI " *
            "(tuple or matrix inputs, or several WANTs), which has no generated bindings yet"))
    end
    list
end

# The C argument names of the scalar/vector ABI, as the prototype names them.
_cpp_entry_arg_names(input::_CppEntryInput) =
    input.T <: Vector ? [input.cname * "_data", input.cname * "_size"] : [input.cname]
_cpp_entry_arg_names(inputs::AbstractVector) =
    reduce(vcat, map(_cpp_entry_arg_names, inputs); init = String[])
# The element type of a result (a scalar, or a vector such as a range).
_cpp_entry_result_element(e::CppEntry) = e.result <: AbstractVector ? eltype(e.result) : e.result
_cpp_entry_result_arg_names(e::CppEntry) =
    e.result <: AbstractVector ? collect(e.result_names) : [first(e.result_names)]
# The C name of the gradient entry's value parameter is the primal's result data.
_cpp_entry_value_name(e::CppEntry) = first(e.result_names)

_cpp_c_literal(x) = _cpp_string_literal(string(x))

# ---------------------------------------------------------------------------
# R

const _CPP_R_RUNTIME = raw"""
#ifndef RK_R_BINDINGS_RUNTIME_H
#define RK_R_BINDINGS_RUNTIME_H
/* R-owned marshalling for ReactiveKernels' portable C++ entries. */
#define R_NO_REMAP
#include <R.h>
#include <Rinternals.h>
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <math.h>
#include <string.h>

/* An input by name in a named list (the first match), or by position in an
   unnamed list holding exactly the entry's inputs. */
static SEXP rk_r_input(SEXP inputs, R_xlen_t position, R_xlen_t count,
                       const char *name, const char *entry) {
    if (TYPEOF(inputs) != VECSXP)
        Rf_error("%s: the inputs must be a list", entry);
    SEXP names = Rf_getAttrib(inputs, R_NamesSymbol);
    if (TYPEOF(names) != STRSXP) {
        if (XLENGTH(inputs) != count)
            Rf_error("%s: an unnamed input list holds the entry's %lld inputs in order, not %lld",
                     entry, (long long)count, (long long)XLENGTH(inputs));
        return VECTOR_ELT(inputs, position);
    }
    for (R_xlen_t j = 0; j < XLENGTH(inputs); ++j)
        if (STRING_ELT(names, j) != NA_STRING && strcmp(CHAR(STRING_ELT(names, j)), name) == 0)
            return VECTOR_ELT(inputs, j);
    Rf_error("%s: missing input '%s'", entry, name);
    return R_NilValue;
}
static void rk_r_numeric(SEXP x, const char *name, const char *entry) {
    if (TYPEOF(x) != REALSXP && TYPEOF(x) != INTSXP)
        Rf_error("%s: input '%s' must be a numeric vector", entry, name);
}
static void rk_r_scalar(SEXP x, const char *name, const char *entry) {
    if (XLENGTH(x) != 1) Rf_error("%s: input '%s' must have length one", entry, name);
}
static double rk_r_double_element(SEXP x, R_xlen_t j) {
    /* NaN, infinities and R's NA pass to the entry as they are. */
    if (TYPEOF(x) == REALSXP) return REAL(x)[j];
    int v = INTEGER(x)[j];
    return v == NA_INTEGER ? NA_REAL : (double)v;
}
static int64_t rk_r_int64_element(SEXP x, R_xlen_t j, const char *name, const char *entry) {
    if (TYPEOF(x) == INTSXP) {
        int v = INTEGER(x)[j];
        if (v == NA_INTEGER) Rf_error("%s: input '%s' cannot represent NA as Int64", entry, name);
        return (int64_t)v;
    }
    double v = REAL(x)[j];
    /* The upper bound is exclusive: double(INT64_MAX) rounds to 2^63. */
    if (!R_FINITE(v) || v < -0x1p63 || v >= 0x1p63 || trunc(v) != v)
        Rf_error("%s: input '%s' must hold integers representable as Int64", entry, name);
    return (int64_t)v;
}
static int32_t rk_r_int32_element(SEXP x, R_xlen_t j, const char *name, const char *entry) {
    if (TYPEOF(x) == INTSXP) {
        int v = INTEGER(x)[j];
        if (v == NA_INTEGER) Rf_error("%s: input '%s' cannot represent NA as Int32", entry, name);
        return (int32_t)v;
    }
    double v = REAL(x)[j];
    if (!R_FINITE(v) || v < -0x1p31 || v >= 0x1p31 || trunc(v) != v)
        Rf_error("%s: input '%s' must hold integers representable as Int32", entry, name);
    return (int32_t)v;
}
static uint64_t rk_r_uint64_element(SEXP x, R_xlen_t j, const char *name, const char *entry) {
    double v = rk_r_double_element(x, j);
    if (!R_FINITE(v) || v < 0 || v >= 0x1p64 || trunc(v) != v)
        Rf_error("%s: input '%s' must hold integers representable as UInt64", entry, name);
    return (uint64_t)v;
}
static uint32_t rk_r_uint32_element(SEXP x, R_xlen_t j, const char *name, const char *entry) {
    double v = rk_r_double_element(x, j);
    if (!R_FINITE(v) || v < 0 || v >= 0x1p32 || trunc(v) != v)
        Rf_error("%s: input '%s' must hold integers representable as UInt32", entry, name);
    return (uint32_t)v;
}
static bool rk_r_bool_element(SEXP x, R_xlen_t j, const char *name, const char *entry) {
    double v;
    if (TYPEOF(x) == LGLSXP) {
        int b = LOGICAL(x)[j];
        if (b == NA_LOGICAL) Rf_error("%s: input '%s' cannot represent NA as Bool", entry, name);
        return b != 0;
    }
    rk_r_numeric(x, name, entry);
    v = TYPEOF(x) == REALSXP ? REAL(x)[j] : (INTEGER(x)[j] == NA_INTEGER ? NA_REAL : INTEGER(x)[j]);
    if (v != 0.0 && v != 1.0) Rf_error("%s: input '%s' must be TRUE, FALSE, zero or one", entry, name);
    return v == 1.0;
}
static double rk_r_double(SEXP x, const char *name, const char *entry) {
    rk_r_numeric(x, name, entry); rk_r_scalar(x, name, entry);
    return rk_r_double_element(x, 0);
}
static int64_t rk_r_int64(SEXP x, const char *name, const char *entry) {
    rk_r_numeric(x, name, entry); rk_r_scalar(x, name, entry);
    return rk_r_int64_element(x, 0, name, entry);
}
static int32_t rk_r_int32(SEXP x, const char *name, const char *entry) {
    rk_r_numeric(x, name, entry); rk_r_scalar(x, name, entry);
    return rk_r_int32_element(x, 0, name, entry);
}
static uint64_t rk_r_uint64(SEXP x, const char *name, const char *entry) {
    rk_r_numeric(x, name, entry); rk_r_scalar(x, name, entry);
    return rk_r_uint64_element(x, 0, name, entry);
}
static uint32_t rk_r_uint32(SEXP x, const char *name, const char *entry) {
    rk_r_numeric(x, name, entry); rk_r_scalar(x, name, entry);
    return rk_r_uint32_element(x, 0, name, entry);
}
static bool rk_r_bool(SEXP x, const char *name, const char *entry) {
    if (TYPEOF(x) != LGLSXP) rk_r_numeric(x, name, entry);
    rk_r_scalar(x, name, entry);
    return rk_r_bool_element(x, 0, name, entry);
}
static int64_t rk_r_length(SEXP x, size_t element, const char *name, const char *entry) {
    R_xlen_t n = XLENGTH(x);
    if ((uint64_t)n > (uint64_t)INT64_MAX || (uint64_t)n > SIZE_MAX / element)
        Rf_error("%s: input '%s' is too long for the C ABI", entry, name);
    return (int64_t)n;
}
static void *rk_r_buffer(int64_t n, size_t element) {
    return n ? R_alloc((size_t)n, (int)element) : NULL;
}
/* A double vector is passed as R holds it; an integer one is converted. */
static const double *rk_r_double_vector(SEXP x, const char *name, const char *entry,
                                        int64_t *n, int *protections) {
    rk_r_numeric(x, name, entry);
    *n = rk_r_length(x, sizeof(double), name, entry);
    SEXP value = PROTECT(Rf_coerceVector(x, REALSXP)); ++*protections;
    return *n ? REAL(value) : NULL;
}
static const float *rk_r_float_vector(SEXP x, const char *name, const char *entry,
                                       int64_t *n, int *protections) {
    (void)protections; rk_r_numeric(x, name, entry);
    *n = rk_r_length(x, sizeof(float), name, entry);
    float *out = (float *)rk_r_buffer(*n, sizeof(float));
    for (R_xlen_t j = 0; j < *n; ++j) out[j] = (float)rk_r_double_element(x, j);
    return out;
}
static const int64_t *rk_r_int64_vector(SEXP x, const char *name, const char *entry,
                                        int64_t *n, int *protections) {
    (void)protections; rk_r_numeric(x, name, entry);
    *n = rk_r_length(x, sizeof(int64_t), name, entry);
    int64_t *out = (int64_t *)rk_r_buffer(*n, sizeof(int64_t));
    for (R_xlen_t j = 0; j < *n; ++j) out[j] = rk_r_int64_element(x, j, name, entry);
    return out;
}
static const int32_t *rk_r_int32_vector(SEXP x, const char *name, const char *entry,
                                        int64_t *n, int *protections) {
    (void)protections; rk_r_numeric(x, name, entry);
    *n = rk_r_length(x, sizeof(int32_t), name, entry);
    int32_t *out = (int32_t *)rk_r_buffer(*n, sizeof(int32_t));
    for (R_xlen_t j = 0; j < *n; ++j) out[j] = rk_r_int32_element(x, j, name, entry);
    return out;
}
static const uint64_t *rk_r_uint64_vector(SEXP x, const char *name, const char *entry,
                                        int64_t *n, int *protections) {
    (void)protections; rk_r_numeric(x, name, entry);
    *n = rk_r_length(x, sizeof(uint64_t), name, entry);
    uint64_t *out = (uint64_t *)rk_r_buffer(*n, sizeof(uint64_t));
    for (R_xlen_t j = 0; j < *n; ++j) out[j] = rk_r_uint64_element(x, j, name, entry);
    return out;
}
static const uint32_t *rk_r_uint32_vector(SEXP x, const char *name, const char *entry,
                                        int64_t *n, int *protections) {
    (void)protections; rk_r_numeric(x, name, entry);
    *n = rk_r_length(x, sizeof(uint32_t), name, entry);
    uint32_t *out = (uint32_t *)rk_r_buffer(*n, sizeof(uint32_t));
    for (R_xlen_t j = 0; j < *n; ++j) out[j] = rk_r_uint32_element(x, j, name, entry);
    return out;
}
static const bool *rk_r_bool_vector(SEXP x, const char *name, const char *entry,
                                    int64_t *n, int *protections) {
    (void)protections;
    if (TYPEOF(x) != LGLSXP) rk_r_numeric(x, name, entry);
    *n = rk_r_length(x, sizeof(bool), name, entry);
    bool *out = (bool *)rk_r_buffer(*n, sizeof(bool));
    for (R_xlen_t j = 0; j < *n; ++j) out[j] = rk_r_bool_element(x, j, name, entry);
    return out;
}
static void rk_r_status(int status, const char *entry) {
    static const char *const meaning[] = {RK_R_STATUS_MEANINGS};
    if (status)
        Rf_error("RK entry '%s' failed with status %d (%s)", entry, status,
                 status > 0 && status < (int)(sizeof(meaning) / sizeof(*meaning)) ? meaning[status] : "unknown");
}
static R_xlen_t rk_r_result_length(int64_t n, size_t element, const char *entry) {
    if (n < 0 || (uint64_t)n > (uint64_t)R_XLEN_T_MAX || (uint64_t)n > SIZE_MAX / element)
        Rf_error("%s: the result length %lld exceeds R's limits", entry, (long long)n);
    return (R_xlen_t)n;
}
static double rk_r_from_int64(int64_t x, const char *entry) {
    /* Refuse rounding, including INT64_MAX rounded up to 2^63. */
    double value = (double)x;
    if (value >= 0x1p63 || (int64_t)value != x)
        Rf_error("%s: the Int64 result %lld has no exact R double", entry, (long long)x);
    return (double)x;
}
static double rk_r_from_uint64(uint64_t x, const char *entry) {
    double value = (double)x;
    if (value >= 0x1p64 || (uint64_t)value != x)
        Rf_error("%s: the UInt64 result %llu has no exact R double", entry, (unsigned long long)x);
    return value;
}
static int rk_r_from_int32(int32_t x, const char *entry) {
    if (x == INT32_MIN) Rf_error("%s: the Int32 result %d is R's integer NA", entry, (int)x);
    return (int)x;
}
static SEXP rk_r_named_list(int n, const char *const *labels, int *protections) {
    SEXP result = PROTECT(Rf_allocVector(VECSXP, n)); ++*protections;
    SEXP names = PROTECT(Rf_allocVector(STRSXP, n)); ++*protections;
    for (int j = 0; j < n; ++j) SET_STRING_ELT(names, j, Rf_mkChar(labels[j]));
    Rf_setAttrib(result, R_NamesSymbol, names);
    return result;
}
#endif
"""

_cpp_r_runtime() = replace(_CPP_R_RUNTIME, "RK_R_STATUS_MEANINGS" =>
    join(_cpp_c_literal.(_CPP_STATUS_MEANINGS), ", "))

const _CPP_R_KIND = Dict{Any,String}(Float64 => "double", Float32 => "float", Int64 => "int64",
    Int32 => "int32", UInt64 => "uint64", UInt32 => "uint32", Bool => "bool")

# The R vector type and element conversion of a result of element type T.
_cpp_r_result_vector(::Type{Float64}) = ("REALSXP", "REAL", x -> x)
_cpp_r_result_vector(::Type{Float32}) = ("REALSXP", "REAL", x -> "(double)$x")
_cpp_r_result_vector(::Type{Int64}) = ("REALSXP", "REAL", (x, e) -> "rk_r_from_int64($x, $e)")
_cpp_r_result_vector(::Type{UInt64}) = ("REALSXP", "REAL", (x, e) -> "rk_r_from_uint64($x, $e)")
_cpp_r_result_vector(::Type{UInt32}) = ("REALSXP", "REAL", x -> "(double)$x")
_cpp_r_result_vector(::Type{Int32}) = ("INTSXP", "INTEGER", (x, e) -> "rk_r_from_int32($x, $e)")
_cpp_r_result_vector(::Type{Bool}) = ("LGLSXP", "LOGICAL", x -> "($x ? 1 : 0)")
_cpp_r_result_vector(T) = throw(ArgumentError("no R conversion for $T"))
_cpp_r_convert(f, x, entry) = applicable(f, x, entry) ? f(x, entry) : f(x)
function _cpp_r_scalar(T, x, entry)
    vector, _, f = _cpp_r_result_vector(T)
    value = _cpp_r_convert(f, x, entry)
    vector == "REALSXP" ? "Rf_ScalarReal($value)" : vector == "INTSXP" ? "Rf_ScalarInteger($value)" :
        "Rf_ScalarLogical($value)"
end
# Allocate the R vector `var` of length `n` and fill it from the C buffer `buffer`.
function _cpp_r_fill!(lines, var, T, buffer, n, entry; indent = "    ")
    vector, accessor, f = _cpp_r_result_vector(T)
    push!(lines, indent * "SEXP $var = PROTECT(Rf_allocVector($vector, (R_xlen_t)($n))); ++protections;")
    push!(lines, indent * "for (R_xlen_t j = 0; j < (R_xlen_t)($n); ++j) $accessor($var)[j] = " *
        _cpp_r_convert(f, "$buffer[j]", entry) * ";")
end

function _cpp_r_entry_bindings(e::CppEntry)
    name = string(e.name)
    entry = _cpp_c_literal(name)
    count = length(e.inputs)
    lines = String[]
    # The inputs, read once into a record shared by the value and gradient calls.
    fields = String[]
    reads = String[]
    args = String[]
    for (k, input) in enumerate(e.inputs)
        field, port = "rk_$(k - 1)", _cpp_c_literal(input.port)
        x = "rk_r_input(inputs, $(k - 1), $count, $port, $entry)"
        if input.T <: Vector
            kind = _CPP_R_KIND[eltype(input.T)]
            push!(fields, "    const $(_cpp_type(eltype(input.T))) *$field; int64_t $(field)_n;")
            push!(reads, "    a->$field = rk_r_$(kind)_vector($x, $port, $entry, &a->$(field)_n, protections);")
            push!(args, "a.$field", "a.$(field)_n")
        else
            kind = _CPP_R_KIND[input.T]
            push!(fields, "    $(_cpp_type(input.T)) $field;")
            reader = input.T === Float32 ? "(float)rk_r_double" : "rk_r_$(kind)"
            push!(reads, "    a->$field = $reader($x, $port, $entry);")
            push!(args, "a.$field")
        end
    end
    isempty(fields) && push!(fields, "    char rk_none;")
    push!(lines, "typedef struct {", fields..., "} rk_r_$(name)_inputs;")
    push!(lines, "static void rk_r_$(name)_read(SEXP inputs, rk_r_$(name)_inputs *a, int *protections) {")
    isempty(reads) && push!(lines, "    (void)inputs; (void)a; (void)protections;")
    append!(lines, reads)
    push!(lines, "}")
    call(f, extra) = "$f(" * join([args; extra], ", ") * ")"
    # The value entry.
    T = e.result
    push!(lines, "SEXP rk_r_$name(SEXP inputs) {",
        "    int protections = 0;", "    rk_r_$(name)_inputs a;",
        "    rk_r_$(name)_read(inputs, &a, &protections);")
    if T <: AbstractVector
        element = eltype(T)
        ct = _cpp_type(element)
        push!(lines, "    int64_t n = 0, filled = 0;",
            "    rk_r_status($(call(name, ["NULL", "0", "&n"])), $entry);",
            "    R_xlen_t length = rk_r_result_length(n, sizeof($ct), $entry);")
        if element === Float64
            push!(lines, "    SEXP result = PROTECT(Rf_allocVector(REALSXP, length)); ++protections;",
                "    if (length) rk_r_status($(call(name, ["REAL(result)", "n", "&filled"])), $entry);")
        else
            push!(lines, "    $ct *buffer = ($ct *)rk_r_buffer(n, sizeof($ct));",
                "    if (length) rk_r_status($(call(name, ["buffer", "n", "&filled"])), $entry);")
            _cpp_r_fill!(lines, "result", element, "buffer", "length", entry)
        end
        push!(lines, "    if (length && filled != n)",
            "        Rf_error(\"%s: the result length changed between the length query and the call\", $entry);")
    else
        ct = _cpp_type(T)
        push!(lines, "    $ct value = 0;",
            "    rk_r_status($(call(name, ["&value"])), $entry);",
            "    SEXP result = PROTECT($(_cpp_r_scalar(T, "value", entry))); ++protections;")
    end
    push!(lines, "    UNPROTECT(protections);", "    return result;", "}")
    isempty(e.gradient) || append!(lines, _cpp_r_gradient_binding(e, args))
    lines
end

function _cpp_r_gradient_binding(e::CppEntry, args)
    name = string(e.name)
    gname = _cpp_c_literal(name * "_gradient")
    value_type = _cpp_type(e.result)
    k = length(e.gradient)
    lines = String["SEXP rk_r_$(name)_gradient(SEXP inputs) {",
        "    int protections = 0;", "    rk_r_$(name)_inputs a;",
        "    rk_r_$(name)_read(inputs, &a, &protections);",
        "    $value_type value = 0;",
        "    static const char *const ports[] = {" * join((_cpp_c_literal(p) for (p, _) in e.gradient), ", ") * "};",
        "    SEXP gradient = rk_r_named_list($k, ports, &protections);"]
    pointers = String[]
    after = String[]
    position = Dict(input.port => i - 1 for (i, input) in enumerate(e.inputs))
    for (j, (port, _)) in enumerate(e.gradient)
        input = e.inputs[position[port] + 1]
        field = "a.rk_$(position[port])"
        element = _cpp_entry_element(input.T)
        ct = _cpp_type(element)
        d = "d$(j - 1)"
        if input.T <: Vector
            if element === Float64
                push!(lines, "    SEXP $(d)_r = Rf_allocVector(REALSXP, (R_xlen_t)$(field)_n);",
                    "    SET_VECTOR_ELT(gradient, $(j - 1), $(d)_r);",
                    "    double *$d = $(field)_n ? REAL($(d)_r) : NULL;")
            else
                push!(lines, "    $ct *$d = ($ct *)rk_r_buffer($(field)_n, sizeof($ct));")
                fill = String[]
                _cpp_r_fill!(fill, "$(d)_r", element, d, "$(field)_n", gname)
                append!(after, fill)
                push!(after, "    SET_VECTOR_ELT(gradient, $(j - 1), $(d)_r);")
            end
            push!(pointers, d)
        else
            push!(lines, "    $ct $d = 0;")
            push!(pointers, "&$d")
            push!(after, "    SET_VECTOR_ELT(gradient, $(j - 1), $(_cpp_r_scalar(element, d, gname)));")
        end
    end
    push!(lines, "    rk_r_status($(name)_gradient(" * join([args; "&value"; pointers], ", ") * "), $gname);")
    append!(lines, after)
    push!(lines, "    static const char *const labels[] = {\"value\", \"gradient\"};",
        "    SEXP result = rk_r_named_list(2, labels, &protections);",
        "    SET_VECTOR_ELT(result, 0, $(_cpp_r_scalar(e.result, "value", gname)));",
        "    SET_VECTOR_ELT(result, 1, gradient);",
        "    UNPROTECT(protections);", "    return result;", "}")
    lines
end

"""
    cpp_r_bindings(entries) -> String
    cpp_r_bindings(spec; have, want, types=nothing, name=:kernel, gradient=()) -> String

Write the C source of R `.Call` bindings for portable C++ entries
([`cpp_entry`](@ref) values, one or a collection; the second form translates
one cut with `cpp_source`'s arguments). For each entry `name` it defines
`SEXP rk_r_name(SEXP inputs)`, and with a gradient entry also
`SEXP rk_r_name_gradient(SEXP inputs)`. Register them with
[`cpp_r_registration`](@ref).

`inputs` is an R list: named, with one element per HAVE port looked up by its
name (other elements are ignored), or unnamed, holding exactly the entry's
inputs in its argument order. R's `.Call` takes at most 65 arguments, which a
large cut exceeds, so the inputs travel in one list. A `Float64` or `Float32`
input is a numeric R value, an `Int64`, `Int32`, `UInt64` or `UInt32` input
a numeric one holding representable integers (no `NA`), and a `Bool` input a logical, zero or one.
Scalar inputs have length one; vector inputs are R vectors of any length.

The value binding returns the WANT: an R double for `Float64`, `Float32`,
`Int64`, `UInt64` and `UInt32` (refusing integers not exactly representable
as doubles), an R integer for `Int32`, and a logical for `Bool`, as a scalar or a vector. A vector result is sized by the
entry's length query before the call. The gradient binding returns
`list(value = ..., gradient = list(<port> = ...))`, one derivative per active
port. A nonzero status raises an R error naming the entry, its status and
the status's meaning.

The source embeds each entry's C header, so it compiles alone as C against
R's headers and links with the entry's exported C (`kernel.c` of
`benchmark/cpp_export/export.py`). Several binding sources can share a
package: their runtime is static, and the header guards are shared with
`kernel.h`. Record-ABI entries (tuple or matrix inputs, several WANTs) are
refused with an `ArgumentError`.
"""
function cpp_r_bindings(entries)
    list = _cpp_binding_entries(entries)
    parts = ["/* Generated by ReactiveKernels.cpp_r_bindings: R .Call bindings of the portable C++ " *
        "entr" * (length(list) == 1 ? "y " : "ies ") * join(string.(getfield.(list, :name)), ", ") * ". */\n",
        _cpp_r_runtime()]
    for e in list
        push!(parts, cpp_header(e), join(_cpp_r_entry_bindings(e), "\n") * "\n")
    end
    join(parts)
end
cpp_r_bindings(spec::Union{KernelSpec,Plan}; kwargs...) = cpp_r_bindings(cpp_entry(spec; kwargs...))

_cpp_r_symbols(e::CppEntry) = isempty(e.gradient) ? ["rk_r_$(e.name)"] : ["rk_r_$(e.name)", "rk_r_$(e.name)_gradient"]

"""
    cpp_r_registration(entries; package, rcpp = false) -> String

Write the registration of the R bindings [`cpp_r_bindings`](@ref) defines
for `entries` in the R package `package`.

By default the result is C source defining `R_init_<package>`, which
registers every binding (`rk_r_name`, `rk_r_name_gradient`) with one
argument and turns dynamic symbol lookup off. With `useDynLib(<package>,
.registration = TRUE)` in `NAMESPACE`, R code calls `.Call(rk_r_name,
inputs)`. A package that defines its own `R_init_<package>` lists the same
bindings in its own table instead.

With `rcpp = true` it is C++ source for Rcpp's `compileAttributes` instead:
one `// [[Rcpp::export(name = ".rk_name")]]` function per binding, so the
bindings join the registration Rcpp generates, beside a package's other Rcpp
exports and rstantools' Stan modules. R code then calls `.rk_name(inputs)`;
the leading dot keeps the functions out of `exportPattern("^[[:alpha:]]+")`.
Each call goes through `Rcpp::unwindProtect`, so an R error raised by a
binding unwinds Rcpp's C++ frames before R handles it (Rcpp 1.0.10 or later).
"""
function cpp_r_registration(entries; package::AbstractString, rcpp::Bool = false)
    list = _cpp_binding_entries(entries)
    occursin(r"^[A-Za-z][A-Za-z0-9.]*$", package) || throw(ArgumentError("invalid R package name `$package`"))
    symbols = reduce(vcat, map(_cpp_r_symbols, list))
    names = join(string.(getfield.(list, :name)), ", ")
    if rcpp
        lines = ["// Generated by ReactiveKernels.cpp_r_registration for Rcpp's compileAttributes:",
            "// the R bindings of the portable C++ entries $names.", "#include <Rcpp.h>", "",
            "extern \"C\" {", ["SEXP $s(SEXP);" for s in symbols]..., "}", ""]
        for s in symbols
            push!(lines, "// [[Rcpp::export(name = \".rk_$(chopprefix(s, "rk_r_"))\")]]",
                "SEXP $(replace(s, "rk_r_" => "rk_rcpp_"; count = 1))(SEXP inputs) {",
                "    return Rcpp::unwindProtect([&] { return $s(inputs); });", "}", "")
        end
        return join(lines, "\n")
    end
    init = "R_init_" * replace(package, "." => "_")
    lines = ["/* Generated by ReactiveKernels.cpp_r_registration: registration of the R bindings",
        "   of the portable C++ entries $names in the package $package. */",
        "#define R_NO_REMAP", "#include <R.h>", "#include <Rinternals.h>", "#include <R_ext/Rdynload.h>", "",
        ["SEXP $s(SEXP);" for s in symbols]..., "",
        "static const R_CallMethodDef rk_r_call_methods[] = {",
        ["    {\"$s\", (DL_FUNC) &$s, 1}," for s in symbols]..., "    {NULL, NULL, 0}", "};", "",
        "void $init(DllInfo *dll) {",
        "    R_registerRoutines(dll, NULL, rk_r_call_methods, NULL, NULL);",
        "    R_useDynamicSymbols(dll, FALSE);", "}", ""]
    join(lines, "\n")
end

# ---------------------------------------------------------------------------
# WebAssembly and JavaScript

const _CPP_JS_KIND = Dict{Any,String}(Float64 => "f64", Float32 => "f32", Int64 => "i64",
    Int32 => "i32", UInt64 => "u64", UInt32 => "u32", Bool => "bool")

function _cpp_wasm_shim(list)
    parts = ["/* Generated by ReactiveKernels.cpp_wasm_bindings: the WebAssembly exports of the portable C++ " *
        "entr" * (length(list) == 1 ? "y " : "ies ") * join(string.(getfield.(list, :name)), ", ") * ".\n" *
        "   Compile it for wasm32 and link it with the entries' object: each export keeps\n" *
        "   the entry's C name, and the module also exports its memory, rk_wasm_alloc and rk_wasm_free. */\n",
        "#include <stdint.h>\n#include <stdbool.h>\n#include <stdlib.h>\n",
        """
        #ifndef RK_WASM_ALLOC_EXPORTS
        #define RK_WASM_ALLOC_EXPORTS
        /* Weak, so the shims of several binding sources link into one module. */
        __attribute__((weak, export_name("rk_wasm_alloc"))) void *rk_wasm_alloc(size_t bytes) {
          return malloc(bytes ? bytes : 1);
        }
        __attribute__((weak, export_name("rk_wasm_free"))) void rk_wasm_free(void *p) { free(p); }
        #endif
        """]
    for e in list
        push!(parts, cpp_header(e))
        name = string(e.name)
        primal = _cpp_entry_prototype("rk_wasm_$name", e.inputs, e.result, e.result_names)
        args = [_cpp_entry_arg_names(e.inputs); _cpp_entry_result_arg_names(e)]
        push!(parts, "__attribute__((export_name(\"$name\"))) $primal {\n  return $name(" * join(args, ", ") * ");\n}\n")
        if !isempty(e.gradient)
            value = _cpp_entry_value_name(e)
            gradient = _cpp_entry_gradient_prototype("rk_wasm_$name", e.inputs, e.result, value, e.gradient)
            gargs = [_cpp_entry_arg_names(e.inputs); value; last.(e.gradient)]
            push!(parts, "__attribute__((export_name(\"$(name)_gradient\"))) $gradient {\n  return $(name)_gradient(" *
                join(gargs, ", ") * ");\n}\n")
        end
    end
    join(parts)
end

_cpp_js_string(x) = repr(string(x))  # a JSON-compatible double-quoted string

function _cpp_js_table(list)
    entries = map(list) do e
        inputs = join(("[" * _cpp_js_string(i.port) * ", " * repr(_CPP_JS_KIND[_cpp_entry_element(i.T)]) *
            ", " * string(i.T <: Vector) * "]" for i in e.inputs), ", ")
        "  [" * _cpp_js_string(e.name) * "]: { inputs: [" * inputs * "], result: " *
            repr(_CPP_JS_KIND[_cpp_entry_result_element(e)]) * ", vector: " * string(e.result <: AbstractVector) *
            ", gradient: [" * join(_cpp_js_string.(first.(e.gradient)), ", ") * "] },"
    end
    "export const entries = {\n" * join(entries, "\n") * "\n};\n"
end

const _CPP_JS_RUNTIME = raw"""
const STATUS = [RK_JS_STATUS_MEANINGS];
const SIZE = { f64: 8, f32: 4, i64: 8, i32: 4, u64: 8, u32: 4, bool: 1 };

/** A nonzero status of an entry: `entry` names it, `status` is the status. */
export class RKEntryError extends Error {
  constructor(entry, status) {
    super(`RK entry '${entry}' failed with status ${status} (${STATUS[status] ?? 'unknown'})`);
    this.name = 'RKEntryError';
    this.entry = entry;
    this.status = status;
  }
}

function pick(inputs, port, position, count, entry) {
  if (Array.isArray(inputs)) {
    if (inputs.length !== count)
      throw new TypeError(`${entry}: an input array holds the entry's ${count} inputs in order, not ${inputs.length}`);
    return inputs[position];
  }
  if (inputs === null || typeof inputs !== 'object' || !Object.hasOwn(inputs, port))
    throw new TypeError(`${entry}: missing input '${port}'`);
  return inputs[port];
}

function element(kind, x, port, entry) {
  switch (kind) {
    case 'f64': case 'f32':
      if (typeof x !== 'number') throw new TypeError(`${entry}: input '${port}' must hold numbers`);
      return x;
    case 'i64': case 'u64': {
      const v = typeof x === 'bigint' ? x : Number.isSafeInteger(x) ? BigInt(x) : null;
      const unsigned = kind === 'u64';
      if (v === null || v < (unsigned ? 0n : -(2n ** 63n)) || v >= 2n ** (unsigned ? 64n : 63n))
        throw new TypeError(`${entry}: input '${port}' must hold integers representable as ${unsigned ? 'UInt64' : 'Int64'}`);
      return v;
    }
    case 'i32': case 'u32': {
      const unsigned = kind === 'u32';
      if (!Number.isInteger(x) || x < (unsigned ? 0 : -(2 ** 31)) || x >= 2 ** (unsigned ? 32 : 31))
        throw new TypeError(`${entry}: input '${port}' must hold integers representable as ${unsigned ? 'UInt32' : 'Int32'}`);
      return x;
    }
    case 'bool':
      if (x !== true && x !== false && x !== 0 && x !== 1)
        throw new TypeError(`${entry}: input '${port}' must hold true, false, zero or one`);
      return x === true || x === 1 ? 1 : 0;
  }
}

function view(ex, kind, ptr, n) {
  const buffer = ex.memory.buffer;
  switch (kind) {
    case 'f64': return new Float64Array(buffer, ptr, n);
    case 'f32': return new Float32Array(buffer, ptr, n);
    case 'i64': return new BigInt64Array(buffer, ptr, n);
    case 'i32': return new Int32Array(buffer, ptr, n);
    case 'u64': return new BigUint64Array(buffer, ptr, n);
    case 'u32': return new Uint32Array(buffer, ptr, n);
    case 'bool': return new Uint8Array(buffer, ptr, n);
  }
}

function result(kind, values) {
  return kind === 'bool' ? Array.from(values, (x) => x !== 0) : values.slice();
}

function call(ex, name, entry, inputs, gradient) {
  const owned = [];
  const alloc = (bytes) => {
    if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > 0xffffffff)
      throw new RangeError(`${name}: buffer size ${bytes} does not fit wasm32`);
    const ptr = ex.rk_wasm_alloc(bytes) >>> 0;
    if (ptr === 0) throw new RangeError(`${name}: the module could not allocate ${bytes} bytes`);
    owned.push(ptr);
    return ptr;
  };
  const check = (f, status) => {
    if (status !== 0) throw new RKEntryError(f, status);
  };
  try {
    const args = [];
    const lengths = new Map();
    entry.inputs.forEach(([port, kind, vector], k) => {
      const value = pick(inputs, port, k, entry.inputs.length, name);
      if (!vector) {
        args.push(element(kind, value, port, name));
        return;
      }
      if (value === null || typeof value !== 'object' || typeof value.length !== 'number')
        throw new TypeError(`${name}: input '${port}' must be an array or typed array`);
      const n = value.length;
      if (!Number.isSafeInteger(n) || n < 0)
        throw new RangeError(`${name}: invalid length for input '${port}'`);
      const ptr = n ? alloc(n * SIZE[kind]) : 0;
      if (n) {
        const target = view(ex, kind, ptr, n);
        for (let j = 0; j < n; j++) target[j] = element(kind, value[j], port, name);
      }
      lengths.set(port, n);
      args.push(ptr, BigInt(n));
    });
    const scalar = (kind, ptr) => {
      const x = view(ex, kind, ptr, 1)[0];
      return kind === 'bool' ? x !== 0 : x;
    };
    if (gradient) {
      const value = alloc(8);
      const derivatives = entry.gradient.map((port) => {
        const [, kind, vector] = entry.inputs.find((input) => input[0] === port);
        const n = vector ? lengths.get(port) : 1;
        return { port, kind, vector, n, ptr: n ? alloc(n * SIZE[kind]) : 0 };
      });
      const f = `${name}_gradient`;
      check(f, ex[f](...args, value, ...derivatives.map((d) => d.ptr)));
      const out = { value: scalar(entry.result, value), gradient: Object.create(null) };
      for (const d of derivatives)
        out.gradient[d.port] = d.vector ? result(d.kind, view(ex, d.kind, d.ptr, d.n)) : scalar(d.kind, d.ptr);
      return out;
    }
    if (!entry.vector) {
      const value = alloc(8);
      check(name, ex[name](...args, value));
      return scalar(entry.result, value);
    }
    const slot = alloc(8);
    const length = () => {
      const n = new BigInt64Array(ex.memory.buffer, slot, 1)[0];
      if (n < 0n || n > BigInt(Number.MAX_SAFE_INTEGER)) throw new RangeError(`${name}: result length ${n}`);
      return Number(n);
    };
    check(name, ex[name](...args, 0, 0n, slot));
    const n = length();
    if (n === 0) return result(entry.result, view(ex, entry.result, 0, 0));
    const out = alloc(n * SIZE[entry.result]);
    check(name, ex[name](...args, out, BigInt(n), slot));
    if (length() !== n) throw new RangeError(`${name}: the result length changed between the length query and the call`);
    return result(entry.result, view(ex, entry.result, out, n));
  } finally {
    for (const ptr of owned) ex.rk_wasm_free(ptr);
  }
}

/**
 * Bind the entries to a WebAssembly instance's exports (wasm32): for each
 * entry `name`, `name(inputs)` and, with a gradient entry, `name_gradient(inputs)`.
 * `inputs` is an object keyed by HAVE port, or an array in the entry's order.
 */
export function bind(exports) {
  for (const f of ['memory', 'rk_wasm_alloc', 'rk_wasm_free'])
    if (!(f in exports)) throw new TypeError(`the module does not export ${f}`);
  const bound = Object.create(null);
  for (const [name, entry] of Object.entries(entries)) {
    const names = entry.gradient.length ? [name, `${name}_gradient`] : [name];
    for (const f of names)
      if (typeof exports[f] !== 'function') throw new TypeError(`the module does not export ${f}`);
    bound[name] = (inputs) => call(exports, name, entry, inputs, false);
    if (entry.gradient.length) bound[`${name}_gradient`] = (inputs) => call(exports, name, entry, inputs, true);
  }
  return bound;
}
"""

_cpp_js_runtime() = replace(_CPP_JS_RUNTIME, "RK_JS_STATUS_MEANINGS" =>
    join(_cpp_js_string.(_CPP_STATUS_MEANINGS), ", "))

"""
    cpp_wasm_bindings(entries) -> (c = String, js = String)
    cpp_wasm_bindings(spec; have, want, types=nothing, name=:kernel, gradient=()) -> (c = String, js = String)

Write WebAssembly (wasm32) bindings for portable C++ entries ([`cpp_entry`](@ref)
values, one or a collection; the second form translates one cut with
`cpp_source`'s arguments).

`c` is a C export shim: compile it for wasm32 and link it into the module with
the entries' wasm32 object. It exports each entry under its C name (and
`name_gradient` for a gradient entry) and the allocator `rk_wasm_alloc` /
`rk_wasm_free`; the module exports its `memory` as usual.

`js` is an ES module. `bind(instance.exports)` returns an object with one
function per entry, `name(inputs)`, and `name_gradient(inputs)` for a gradient
entry. `inputs` is an object keyed by HAVE port, or an array in the entry's
argument order. Each function copies its inputs into the module's memory,
calls the entry, copies the result out and frees what it allocated.
`Float64` and `Float32` values are numbers, `Int64` and `UInt64` values
BigInts (safe integer numbers are accepted), `Int32` and `UInt32` values
integer numbers and `Bool` values booleans (zero and one are accepted). A vector input is an array or a
typed array; a vector result is a `Float64Array`, `Float32Array`,
`BigInt64Array`, `BigUint64Array`, `Int32Array` or `Uint32Array`, or an array
of booleans. A gradient call returns `{ value, gradient: { <port>: ... } }`. A nonzero status throws
`RKEntryError`, whose `entry` and `status` name the call. The module also
exports `entries`, the bound entries' ports and types.
"""
function cpp_wasm_bindings(entries)
    list = _cpp_binding_entries(entries)
    js = "// Generated by ReactiveKernels.cpp_wasm_bindings: JavaScript bindings of the portable C++\n" *
        "// entr" * (length(list) == 1 ? "y " : "ies ") * join(string.(getfield.(list, :name)), ", ") *
        ", for a wasm32 module linked with the C export shim\n// generated with them.\n" *
        _cpp_js_table(list) * _cpp_js_runtime()
    (c = _cpp_wasm_shim(list), js = js)
end
cpp_wasm_bindings(spec::Union{KernelSpec,Plan}; kwargs...) = cpp_wasm_bindings(cpp_entry(spec; kwargs...))
