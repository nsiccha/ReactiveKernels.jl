# R `.Call` and WebAssembly/JavaScript bindings of portable C++ entries,
# written from the ABI layout each entry's translation recorded (`CppEntry`).
# They bind the scalar/vector ABI (one numerical scalar or vector result, or a
# gradient entry's value and derivatives) and the record ABI (tuple, named
# tuple, matrix or nested array ports, several WANTs).
#
# An array result is written into a buffer the binding allocates, so its size
# must be known first. An entry with array results is therefore called in two
# steps (`cpp_entry.jl`): `name_hold` evaluates it, writes the sizes and keeps
# the result in the entry's workspace, and `name_take` copies the result into
# buffers of these sizes. Every call evaluates the entry once.

const _CPP_STATUS_MEANINGS = ("success", "input shape", "length", "bounds", "domain",
    "allocation", "output capacity", "inexact conversion", "integer overflow",
    "ODE solve failure", "authored error", "factorization failure", "distribution parameter failure")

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
        _cpp_entry_arrays(e) && push!(symbols, string(e.name, "_hold"), string(e.name, "_take"))
    end
    allunique(symbols) || throw(ArgumentError("entry names and the names generated from them " *
        "(`name_gradient`, `name_hold`, `name_take`) must be distinct"))
    list
end
# Whether the entry has array results, so `name_hold` and `name_take`.
_cpp_entry_arrays(e::CppEntry) = e.record === nothing ? e.result <: AbstractVector :
    !isempty(_cpp_record_arrays!(Any[], e.record.outputs))

# Record-ABI layouts. A record (the inputs, the outputs, a tuple or a named
# tuple) is keyed by its Julia field names: HAVE and WANT ports at the top
# level, a named tuple's names, and `item_1`, `item_2`, ... for a tuple, as the
# C header names them.
_cpp_record_keys(layout::_CppABI) = layout.T <: NamedTuple ? String.(collect(fieldnames(layout.T))) :
    ["item_$i" for i in eachindex(layout.fields)]
_cpp_record_array(layout::_CppABI) = layout.T <: AbstractArray
_cpp_record_member(path, field) = isempty(path) ? field : "$path.$field"
# Every buffer a call sizes, in declaration order. Packed buffers count
# elements, even when the slices are matrices.
function _cpp_record_arrays!(list, layout::_CppABI, path = "")
    if _cpp_record_array(layout)
        push!(list, (layout, path, false))
        for (field, child) in _cpp_abi_pools(layout)
            push!(list, (child, "$path.$field", true))
        end
    elseif !_cpp_abi_scalar(layout.T)
        _each(((n, f),) -> _cpp_record_arrays!(list, f, _cpp_record_member(path, n)), layout.fields)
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

# A binding keeps one workspace per entry for the process's lifetime
# (`cpp_entry.jl`), made at its first call and shared by the entry's value
# and gradient bindings, so a repeated call reuses the blocks the previous one
# freed. Where it cannot be made, the entry allocates with `malloc`, and
# `name_hold`, which needs it, returns status 5.
# `prefix` is the binding family's (`rk_r`, `rk_wasm`).
_cpp_binding_workspace(prefix, name) = String[
    "static rk_cpp_workspace *$(prefix)_$(name)_workspace(void) {",
    "    static rk_cpp_workspace *workspace = NULL;",
    "    if (workspace == NULL) workspace = $(name)_workspace_new();",
    "    return workspace;", "}"]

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
#include <limits.h>
#include <math.h>
#include <string.h>

/* The `count` elements of a list in the order of `keys`, into `found`: the
   entry's inputs (`path` NULL) or the fields of the nested input record
   `path` (a tuple or named tuple). A named list gives each key its first
   element of that name and may hold other elements; an unnamed list holds
   exactly the `count` elements in order.
   `at` keeps the position of each key's element in the last named list, and
   `*seen` a copy of that list's names. R stores equal strings once, and the
   copy keeps these alive, so a list whose names are the same pointers has the
   same names, and its elements are at the same positions. Any other names are
   searched again: `order` lists the keys' positions in strcmp order, so one
   pass over the names finds each key by binary search. at[0] < 0 marks a
   search that did not finish. */
static void rk_r_inputs(SEXP list, R_xlen_t count, const char *const *keys, const int *order,
                        SEXP *seen, R_xlen_t *at, SEXP *found, const char *path, const char *entry) {
    if (TYPEOF(list) != VECSXP) {
        if (path) Rf_error("%s: input '%s' must be a list", entry, path);
        Rf_error("%s: the inputs must be a list", entry);
    }
    if (count == 0) return;
    SEXP names = Rf_getAttrib(list, R_NamesSymbol);
    const R_xlen_t n = XLENGTH(list);
    if (TYPEOF(names) != STRSXP) {
        if (n != count) {
            if (path)
                Rf_error("%s: an unnamed list for input '%s' holds its %lld fields in order, not %lld",
                         entry, path, (long long)count, (long long)n);
            Rf_error("%s: an unnamed input list holds the entry's %lld inputs in order, not %lld",
                     entry, (long long)count, (long long)n);
        }
        for (R_xlen_t k = 0; k < count; ++k) found[k] = VECTOR_ELT(list, k);
        return;
    }
    if (*seen == NULL || at[0] < 0 || XLENGTH(*seen) != n ||
        memcmp(STRING_PTR_RO(names), STRING_PTR_RO(*seen), (size_t)n * sizeof(SEXP)) != 0) {
        R_xlen_t matched = 0, missing = -1;
        at[0] = -1;
        if (*seen == NULL || XLENGTH(*seen) != n) {
            SEXP copy = PROTECT(Rf_allocVector(STRSXP, n));
            R_PreserveObject(copy);
            if (*seen != NULL) R_ReleaseObject(*seen);
            *seen = copy;
            UNPROTECT(1);
        }
        for (R_xlen_t j = 0; j < n; ++j) SET_STRING_ELT(*seen, j, STRING_ELT(names, j));
        for (R_xlen_t k = 0; k < count; ++k) at[k] = -1;
        for (R_xlen_t j = 0; j < n && matched < count; ++j) {
            SEXP name = STRING_ELT(names, j);
            if (name == NA_STRING) continue;
            const char *s = CHAR(name);
            R_xlen_t lo = 0, hi = count;
            while (lo < hi) {
                R_xlen_t mid = lo + (hi - lo) / 2;
                int c = strcmp(s, keys[order[mid]]);
                if (c == 0) {
                    if (at[order[mid]] < 0) { at[order[mid]] = j; ++matched; }
                    break;
                }
                if (c < 0) hi = mid; else lo = mid + 1;
            }
        }
        for (R_xlen_t k = 0; matched < count && missing < 0; ++k)
            if (at[k] < 0) missing = k;
        if (missing >= 0) {
            at[0] = -1;
            if (path) Rf_error("%s: missing input '%s.%s'", entry, path, keys[missing]);
            Rf_error("%s: missing input '%s'", entry, keys[missing]);
        }
    }
    for (R_xlen_t k = 0; k < count; ++k) found[k] = VECTOR_ELT(list, at[k]);
}
/* The dimensions of a matrix input: an R matrix (two dimensions). */
static void rk_r_matrix(SEXP x, const char *name, const char *entry, int64_t *rows, int64_t *cols) {
    SEXP dim = Rf_getAttrib(x, R_DimSymbol);
    if (TYPEOF(dim) != INTSXP || XLENGTH(dim) != 2)
        Rf_error("%s: input '%s' must be a matrix", entry, name);
    *rows = INTEGER(dim)[0];
    *cols = INTEGER(dim)[1];
}
/* Give an R result vector the dimensions of a matrix result. */
static void rk_r_set_dim(SEXP x, int64_t rows, int64_t cols, const char *entry) {
    if (rows > INT_MAX || cols > INT_MAX)
        Rf_error("%s: the result dimensions %lld x %lld exceed R's matrix limits", entry,
                 (long long)rows, (long long)cols);
    SEXP dim = PROTECT(Rf_allocVector(INTSXP, 2));
    INTEGER(dim)[0] = (int)rows;
    INTEGER(dim)[1] = (int)cols;
    Rf_setAttrib(x, R_DimSymbol, dim);
    UNPROTECT(1);
}
static void rk_r_numeric(SEXP x, const char *name, const char *entry) {
    if (TYPEOF(x) == REALSXP) return;
    if (TYPEOF(x) != INTSXP)
        Rf_error("%s: input '%s' must be a numeric vector", entry, name);
    if (Rf_isFactor(x))
        Rf_error("%s: input '%s' is a factor. Supply numeric values or explicit integer codes", entry, name);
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
    if (TYPEOF(x) == LGLSXP) {
        int b = LOGICAL(x)[j];
        if (b == NA_LOGICAL) Rf_error("%s: input '%s' cannot represent NA as Bool", entry, name);
        return b != 0;
    }
    /* The scalar and vector readers check the numeric type once per input. */
    double v = rk_r_double_element(x, j);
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
/* Convert the whole column with base R's strict default (sub = NA).
   translateCharUTF8 alone can silently substitute invalid input. */
static SEXP rk_r_utf8_vector(SEXP x, const char *name, const char *entry) {
    if (TYPEOF(x) != STRSXP)
        Rf_error("%s: input '%s' must be a character vector", entry, name);
    for (R_xlen_t i = 0; i < XLENGTH(x); ++i) {
        SEXP s = STRING_ELT(x, i);
        if (s == NA_STRING || Rf_getCharCE(s) == CE_BYTES)
            Rf_error("%s: input '%s' must contain non-missing text", entry, name);
    }
    SEXP from = PROTECT(Rf_mkString(""));
    SEXP to = PROTECT(Rf_mkString("UTF-8"));
    SEXP call = PROTECT(Rf_lang4(Rf_install("iconv"), x, from, to));
    SEXP result = PROTECT(Rf_eval(call, R_BaseEnv));
    /* Some iconv implementations accept code points above U+10FFFF. */
    SEXP check = PROTECT(Rf_lang2(Rf_install("validUTF8"), result));
    SEXP valid = PROTECT(Rf_eval(check, R_BaseEnv));
    for (R_xlen_t i = 0; i < XLENGTH(result); ++i)
        if (STRING_ELT(result, i) == NA_STRING || LOGICAL(valid)[i] != TRUE)
            Rf_error("%s: input '%s' cannot be converted to UTF-8", entry, name);
    UNPROTECT(6);
    return result;
}
/* The labels of a categorical port (`text`: of text, else of numbers): an R
   factor is its codes, so it becomes the level of each element, read as a
   number where the labels are numbers. Any other vector is the labels. */
static SEXP rk_r_labels(SEXP x, int text, const char *name, const char *entry, int *protections) {
    if (!Rf_isFactor(x)) return x;
    SEXP labels = PROTECT(Rf_asCharacterFactor(x)); ++*protections;
    for (R_xlen_t i = 0; i < XLENGTH(labels); ++i)
        if (STRING_ELT(labels, i) == NA_STRING) Rf_error("%s: input '%s' has a missing label", entry, name);
    if (text) return labels;
    SEXP number = PROTECT(Rf_lang2(Rf_install("as.numeric"), labels)); ++*protections;
    SEXP call = PROTECT(Rf_lang2(Rf_install("suppressWarnings"), number)); ++*protections;
    SEXP numbers = PROTECT(Rf_eval(call, R_BaseEnv)); ++*protections;
    for (R_xlen_t i = 0; i < XLENGTH(numbers); ++i)
        if (R_IsNA(REAL(numbers)[i]))
            Rf_error("%s: input '%s' has the level '%s', which is not a number", entry, name,
                     CHAR(STRING_ELT(labels, i)));
    return numbers;
}
static const uint8_t *rk_r_utf8_bytes(SEXP s, int64_t *length) {
    *length = LENGTH(s);
    /* Keep bytes in call storage, without a protection per nested vector. */
    void *bytes = rk_r_buffer(*length, 1);
    if (*length) memcpy(bytes, CHAR(s), (size_t)*length);
    return (const uint8_t *)bytes;
}
/* A double vector is passed as R holds it; an integer one is converted. */
static const double *rk_r_double_vector(SEXP x, const char *name, const char *entry,
                                        int64_t *n, int *protections) {
    (void)protections; rk_r_numeric(x, name, entry);
    *n = rk_r_length(x, sizeof(double), name, entry);
    /* Input objects remain rooted by the .Call arguments. Converted leaves
       use call storage, so a ragged input needs no PROTECT slot per row. */
    if (TYPEOF(x) == REALSXP) return *n ? REAL(x) : NULL;
    double *out = (double *)rk_r_buffer(*n, sizeof(double));
    for (R_xlen_t j = 0; j < *n; ++j) out[j] = rk_r_double_element(x, j);
    return out;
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

# A runtime's guard and includes, its helpers (each with the comment before
# it, by the name it defines, in source order) and its closing `#endif`.
function _cpp_runtime_parts(runtime::AbstractString)
    lines = split(chomp(runtime), '\n')
    last(lines) == "#endif" || error("the runtime must end with #endif")
    head = findlast(startswith("#include"), lines)
    helpers = Pair{String,String}[]
    chunk = SubString{String}[]
    function close_chunk!()
        isempty(chunk) && return
        definition = chunk[findfirst(startswith("static "), chunk)]
        m = match(r"^static [^(]*?\b(\w+)\(", definition)
        m === nothing && error("no helper name in `$definition`")
        push!(helpers, String(m[1]) => join(chunk, '\n') * '\n')
        empty!(chunk)
    end
    for line in lines[head+1:end-1]
        # A helper ends at a `}` in the first column.
        !isempty(chunk) && last(chunk) == "}" && close_chunk!()
        (isempty(chunk) && isempty(line)) || push!(chunk, line)
    end
    close_chunk!()
    join(lines[1:head], '\n') * '\n', helpers, "#endif\n"
end

# The runtime with only the helpers `code` calls, directly or through another
# helper: an unused static function draws `-Wunused-function` under `-Wall`,
# which `R CMD check` reports as a significant warning. The runtime's guard
# covers its includes; each helper has a guard of its own, so binding sources
# that share a translation unit still define every helper one of them calls.
function _cpp_runtime_for(runtime::AbstractString, code::AbstractString)
    prologue, helpers, epilogue = _cpp_runtime_parts(runtime)
    used = Set{String}()
    pending = String[code]
    while !isempty(pending)
        text = pop!(pending)
        for (name, definition) in helpers
            name in used && continue
            occursin(Regex("\\b" * name * "\\("), text) || continue
            push!(used, name)
            push!(pending, definition)
        end
    end
    guard(name) = uppercase(name) * "_DEFINED"
    prologue * epilogue * join("#ifndef $(guard(name))\n#define $(guard(name))\n$(definition)#endif\n"
        for (name, definition) in helpers if name in used)
end

_cpp_r_runtime(code::AbstractString) = _cpp_runtime_for(replace(_CPP_R_RUNTIME,
    "RK_R_STATUS_MEANINGS" => join(_cpp_c_literal.(_CPP_STATUS_MEANINGS), ", ")), code)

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

# Look up the elements `keys` (the HAVE ports, or a nested record's field keys)
# of the R list `list` into the C array `found`, through `rk_r_inputs`: its
# key table in the entry's order, that table's strcmp order, and the names and
# positions of the last list this lookup matched. Julia orders strings by their
# bytes, as strcmp does. `path` is the nested record's C string literal, or
# "NULL" for the entry's inputs.
function _cpp_r_lookup!(lines, list, keys, found, path, entry, indent)
    keys = string.(keys)
    order = sortperm(keys; by = codeunits) .- 1
    push!(lines, indent * "static const char *const $(found)_keys[] = {" * join(_cpp_c_literal.(keys), ", ") * "};",
        indent * "static const int $(found)_order[] = {" * join(order, ", ") * "};",
        indent * "static SEXP $(found)_seen = NULL;", indent * "static R_xlen_t $(found)_at[$(length(keys))];",
        indent * "SEXP $found[$(length(keys))];",
        indent * "rk_r_inputs($list, $(length(keys)), $(found)_keys, $(found)_order, &$(found)_seen, $(found)_at, $found, $path, $entry);")
end

# The R value of the HAVE `port`, `x`: the labels of an R factor for a
# categorical port (`rk_r_labels`), whose ABI type is `T`.
_cpp_r_labels(x, port, T, e::CppEntry, p, entry) = port in e.labels ?
    "rk_r_labels($x, $(Int(T === String || T === Vector{String})), $p, $entry, protections)" : x

function _cpp_r_entry_bindings(e::CppEntry)
    name = string(e.name)
    entry = _cpp_c_literal(name)
    lines = String[]
    # The inputs, read once into a record shared by the value and gradient calls.
    fields = String[]
    reads = String[]
    isempty(e.inputs) || _cpp_r_lookup!(reads, "inputs", [i.port for i in e.inputs], "rk_in", "NULL", entry, "    ")
    args = String[]
    for (k, input) in enumerate(e.inputs)
        field, port = "rk_$(k - 1)", _cpp_c_literal(input.port)
        x = _cpp_r_labels("rk_in[$(k - 1)]", input.port, input.T, e, port, entry)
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
    append!(lines, _cpp_binding_workspace("rk_r", name))
    push!(lines, "typedef struct {", fields..., "} rk_r_$(name)_inputs;")
    push!(lines, "static void rk_r_$(name)_read(SEXP inputs, rk_r_$(name)_inputs *a, int *protections) {")
    isempty(reads) && push!(lines, "    (void)inputs; (void)a; (void)protections;")
    append!(lines, reads)
    push!(lines, "}")
    call(f, extra) = "$(f)_ws(" * join(["rk_r_$(f)_workspace()"; args; extra], ", ") * ")"
    # The value entry.
    T = e.result
    push!(lines, "SEXP rk_r_$name(SEXP inputs) {",
        "    int protections = 0;", "    rk_r_$(name)_inputs a;",
        "    rk_r_$(name)_read(inputs, &a, &protections);")
    if T <: AbstractVector
        element = eltype(T)
        ct = _cpp_type(element)
        workspace = "rk_r_$(name)_workspace()"
        push!(lines, "    int64_t n = 0;",
            "    rk_r_status($(name)_hold(" * join([workspace; args; "&n"], ", ") * "), $entry);",
            "    R_xlen_t length = rk_r_result_length(n, sizeof($ct), $entry);")
        take(buffer) = "    rk_r_status($(name)_take($workspace, $buffer, n, &n), $entry);"
        if element === Float64
            push!(lines, "    SEXP result = PROTECT(Rf_allocVector(REALSXP, length)); ++protections;", take("REAL(result)"))
        else
            push!(lines, "    $ct *buffer = ($ct *)rk_r_buffer(length, sizeof($ct));", take("buffer"))
            _cpp_r_fill!(lines, "result", element, "buffer", "length", entry)
        end
    else
        ct = _cpp_type(T)
        push!(lines, "    $ct value = 0;",
            "    rk_r_status($(call(name, ["&value"])), $entry);",
            "    SEXP result = PROTECT($(_cpp_r_scalar(T, "value", entry))); ++protections;")
    end
    push!(lines, "    UNPROTECT(protections);", "    return result;", "}")
    if !isempty(e.gradient)
        position = Dict(input.port => k - 1 for (k, input) in enumerate(e.inputs))
        active = map(e.gradient) do (port, _)
            input, field = e.inputs[position[port] + 1], "a.rk_$(position[port])"
            (_cpp_entry_element(input.T), input.T <: Vector, "$(field)_n")
        end
        read = ["    rk_r_$(name)_inputs a;", "    rk_r_$(name)_read(inputs, &a, &protections);"]
        append!(lines, _cpp_r_gradient_binding(e, read, args, active))
    end
    lines
end

# Read the R value `x` into `dest`, a field of the input record: a scalar or
# vector as the scalar/vector ABI reads it, a matrix from an R matrix, and a
# tuple or named tuple from a list.
function _cpp_r_record_read!(lines, layout::_CppABI, dest, x, port, entry, indent)
    T, p = layout.T, _cpp_c_literal(port)
    if _cpp_abi_scalar(T)
        reader = T === Float32 ? "(float)rk_r_double" : "rk_r_$(_CPP_R_KIND[T])"
        push!(lines, indent * "$dest = $reader($x, $p, $entry);")
    elseif _cpp_abi_nested(layout)
        child = last(only(layout.fields))
        depth = length(indent)
        value, data, count, i = ("rk_nested_$(tag)_$depth" for tag in ("value", "data", "count", "index"))
        labels = child.T === String
        push!(lines, indent * "{")
        if labels
            push!(lines, indent * "    SEXP $value = PROTECT(rk_r_utf8_vector($x, $p, $entry));")
        else
            push!(lines, indent * "    SEXP $value = $x;",
                indent * "    if (TYPEOF($value) != VECSXP) Rf_error(\"%s: input '%s' must be a list of numerical elements\", $entry, $p);")
        end
        push!(lines, indent * "    int64_t $count = rk_r_length($value, sizeof($(child.cname)), $p, $entry);")
        if T <: Matrix
            push!(lines, indent * "    rk_r_matrix($value, $p, $entry, &$dest.rows, &$dest.cols);")
        else
            push!(lines, indent * "    $dest.length = $count;")
        end
        push!(lines, indent * "    $(child.cname) *$data = ($(child.cname) *)rk_r_buffer($count, sizeof($(child.cname)));",
            indent * "    $dest.data = $data;",
            indent * "    for (int64_t $i = 0; $i < $count; ++$i) {")
        if labels
            push!(lines, indent * "        $data[$i].data = rk_r_utf8_bytes(STRING_ELT($value, $i), &$data[$i].length);")
        else
            _cpp_r_record_read!(lines, child, "$data[$i]", "VECTOR_ELT($value, $i)", "$port[]", entry, indent * "        ")
        end
        push!(lines, indent * "    }")
        labels && push!(lines, indent * "    UNPROTECT(1);")
        push!(lines, indent * "}")
    elseif T <: AbstractVector
        push!(lines, indent * "$dest.data = rk_r_$(_CPP_R_KIND[eltype(T)])_vector($x, $p, $entry, &$dest.length, protections);")
    elseif T <: Matrix
        push!(lines, indent * "{", indent * "    SEXP rk_m = $x;", indent * "    int64_t rk_n = 0;",
            indent * "    rk_r_matrix(rk_m, $p, $entry, &$dest.rows, &$dest.cols);",
            indent * "    $dest.data = rk_r_$(_CPP_R_KIND[eltype(T)])_vector(rk_m, $p, $entry, &rk_n, protections);",
            indent * "}")
    elseif isempty(layout.fields)
        push!(lines, indent * "rk_r_inputs($x, 0, NULL, NULL, NULL, NULL, NULL, $p, $entry);")
    else
        # Named after the depth, so a nested record's lookup sees its parent's.
        found = "rk_f$(length(indent))"
        keys = _cpp_record_keys(layout)
        push!(lines, indent * "{")
        _cpp_r_lookup!(lines, x, keys, found, p, entry, indent * "    ")
        for (k, ((field, child), key)) in enumerate(_zip(layout.fields, keys))
            _cpp_r_record_read!(lines, child, "$dest.$field", "$found[$(k - 1)]", "$port.$key", entry, indent * "    ")
        end
        push!(lines, indent * "}")
    end
end

# Build the R value of `source`, a field of the output record, and return the
# C variable holding it (protected). The `j`-th array leaf is in `rk_keep[j]`
# (a `Float64` R vector of its length) or in its record buffer.
# Inside a descriptor the data is a slice of a shared buffer. It must be
# copied even for Float64. Only top-level buffers use an rk_keep index.
function _cpp_r_record_value!(lines, layout::_CppABI, source, leaf, entry)
    T = layout.T
    # Named after the lines so far: unique, as each value adds lines.
    v = "rk_v$(length(lines))"
    if _cpp_abi_scalar(T)
        push!(lines, "    SEXP $v = PROTECT($(_cpp_r_scalar(T, source, entry))); ++protections;")
    elseif _cpp_record_array(layout)
        j = leaf === nothing ? nothing : leaf[]
        leaf === nothing || (leaf[] += 1 + length(_cpp_abi_pools(layout)))
        n = T <: Matrix ? "(R_xlen_t)($source.rows * $source.cols)" : "(R_xlen_t)$source.length"
        if _cpp_abi_nested(layout)
            i = "$(v)_i"
            push!(lines, "    SEXP $v = PROTECT(Rf_allocVector(VECSXP, $n)); ++protections;",
                "    for (R_xlen_t $i = 0; $i < $n; ++$i) {",
                "        int $(v)_base = protections;")
            start = length(lines) + 1
            child = _cpp_r_record_value!(lines, last(only(layout.fields)), "$source.data[$i]", nothing, entry)
            for k in start:length(lines)
                lines[k] = "    " * lines[k]
            end
            # The list roots the child as soon as it is installed. Restore
            # the protection stack on every iteration, including tuple names.
            push!(lines, "        SET_VECTOR_ELT($v, $i, $child);",
                "        UNPROTECT(protections - $(v)_base);", "        protections = $(v)_base;", "    }")
        elseif eltype(T) === Float64 && j !== nothing
            push!(lines, "    SEXP $v = rk_keep[$j];") # written in place
        else
            _cpp_r_fill!(lines, v, eltype(T), "$source.data", n, entry)
        end
        T <: Matrix && push!(lines, "    rk_r_set_dim($v, $source.rows, $source.cols, $entry);")
    else
        values = [_cpp_r_record_value!(lines, f, "$source.$field", leaf, entry) for (field, f) in layout.fields]
        v = "rk_v$(length(lines))"  # after its fields' names
        _cpp_r_list!(lines, v, T <: NamedTuple ? _cpp_record_keys(layout) : nothing, values)
    end
    v
end

# A list `v` of the protected values `values`, named by `labels` (unnamed for
# `nothing`, as a tuple).
function _cpp_r_list!(lines, v, labels, values)
    n = length(values)
    if labels === nothing
        push!(lines, "    SEXP $v = PROTECT(Rf_allocVector(VECSXP, $n)); ++protections;")
    else
        push!(lines, "    static const char *const $(v)_labels[] = {" *
            (isempty(labels) ? "\"\"" : join(_cpp_c_literal.(labels), ", ")) * "};",
            "    SEXP $v = rk_r_named_list($n, $(v)_labels, &protections);")
    end
    for (k, x) in enumerate(values)
        push!(lines, "    SET_VECTOR_ELT($v, $(k - 1), $x);")
    end
end

# The R binding of a record-ABI entry: `rk_r_name(inputs)` fills the input
# record from the list `inputs`, evaluates the entry, and returns the WANT (a
# list for a tuple or named tuple, an R matrix for a matrix), or a list named by
# WANT for several WANTs.
function _cpp_r_record_bindings(e::CppEntry)
    name = string(e.name)
    entry = _cpp_c_literal(name)
    (; inputs, outputs, have, want) = e.record
    lines = _cpp_binding_workspace("rk_r", name)
    # The inputs.
    push!(lines, "static void rk_r_$(name)_read(SEXP inputs, $(inputs.cname) *a, int *protections) {")
    isempty(inputs.fields) && push!(lines, "    (void)inputs; (void)a; (void)protections;")
    isempty(have) || _cpp_r_lookup!(lines, "inputs", have, "rk_in", "NULL", entry, "    ")
    for (k, ((field, layout), port)) in enumerate(_zip(inputs.fields, have))
        x = _cpp_r_labels("rk_in[$(k - 1)]", port, layout.T, e, _cpp_c_literal(port), entry)
        _cpp_r_record_read!(lines, layout, "a->$field", x, string(port), entry, "    ")
    end
    push!(lines, "}")
    # The buffers of the array results: a `Float64` result is written into the
    # R vector it is returned in; other element types are converted after the call.
    arrays = _cpp_record_arrays!(Any[], outputs)
    k = length(arrays)
    out = "$(outputs.cname)"
    k == 0 || push!(lines, "static void rk_r_$(name)_buffers($out *o, SEXP *keep, int *protections) {")
    for (j, (layout, path, pooled)) in enumerate(arrays)
        ct = _cpp_abi_element(layout)
        size = !pooled && layout.T <: Matrix ? "o->$path.rows * o->$path.cols" : "o->$path.length"
        push!(lines, "    {", "        R_xlen_t length = rk_r_result_length($size, sizeof($ct), $entry);")
        if !pooled && eltype(layout.T) === Float64
            push!(lines, "        keep[$(j - 1)] = PROTECT(Rf_allocVector(REALSXP, length)); ++*protections;",
                "        o->$path.data = REAL(keep[$(j - 1)]);")
        else
            push!(lines, "        keep[$(j - 1)] = R_NilValue;", "        o->$path.data = ($ct *)rk_r_buffer(length, sizeof($ct));")
        end
        push!(lines, "        o->$path.capacity = length;", "    }")
    end
    k == 0 || push!(lines, "}")
    # `name_hold` writes the sizes into the record, whose buffers are null.
    push!(lines, "SEXP rk_r_$name(SEXP inputs) {", "    int protections = 0;",
        "    $(inputs.cname) rk_r_record_in;", "    memset(&rk_r_record_in, 0, sizeof rk_r_record_in);",
        "    rk_r_$(name)_read(inputs, &rk_r_record_in, &protections);",
        "    $out rk_r_record_out;", "    memset(&rk_r_record_out, 0, sizeof rk_r_record_out);",
        "    rk_r_status($(name)_$(k == 0 ? "ws" : "hold")(rk_r_$(name)_workspace(), &rk_r_record_in, &rk_r_record_out), $entry);")
    k == 0 || push!(lines, "    SEXP rk_keep[$k];",
        "    rk_r_$(name)_buffers(&rk_r_record_out, rk_keep, &protections);",
        "    rk_r_status($(name)_take(rk_r_$(name)_workspace(), &rk_r_record_out), $entry);")
    # The result.
    leaf = Ref(0)
    values = [_cpp_r_record_value!(lines, f, "rk_r_record_out.$field", leaf, entry) for (field, f) in outputs.fields]
    if length(values) == 1
        push!(lines, "    SEXP result = $(only(values));")
    else
        _cpp_r_list!(lines, "result", string.(want), values)
    end
    push!(lines, "    UNPROTECT(protections);", "    return result;", "}")
    if !isempty(e.gradient)
        # The gradient entry takes the same input record; each derivative has
        # its port's length.
        fields = Dict(_zip(have, first.(inputs.fields)))
        types = Dict(_zip(have, getfield.(last.(inputs.fields), :T)))
        active = map(e.gradient) do (port, _)
            T = types[port]
            (_cpp_entry_element(T), T <: Vector, "a.$(fields[port]).length")
        end
        read = ["    $(inputs.cname) a;", "    memset(&a, 0, sizeof a);",
            "    rk_r_$(name)_read(inputs, &a, &protections);"]
        append!(lines, _cpp_r_gradient_binding(e, read, ["&a"], active))
    end
    lines
end

# The R binding of a gradient entry. `read` are the lines that read the list
# `inputs` into `a`, `args` the entry's input arguments, and `active` the
# element type, vector-ness and C length expression of each active port, in
# the order the entry takes their derivatives.
function _cpp_r_gradient_binding(e::CppEntry, read, args, active)
    name = string(e.name)
    gname = _cpp_c_literal(name * "_gradient")
    value_type = _cpp_type(e.result)
    k = length(e.gradient)
    lines = String["SEXP rk_r_$(name)_gradient(SEXP inputs) {", "    int protections = 0;", read...,
        "    $value_type value = 0;",
        "    static const char *const ports[] = {" * join((_cpp_c_literal(p) for (p, _) in e.gradient), ", ") * "};",
        "    SEXP gradient = rk_r_named_list($k, ports, &protections);"]
    pointers = String[]
    after = String[]
    for (j, (element, vector, n)) in enumerate(active)
        ct = _cpp_type(element)
        d = "d$(j - 1)"
        if vector
            if element === Float64
                push!(lines, "    SEXP $(d)_r = Rf_allocVector(REALSXP, (R_xlen_t)$n);",
                    "    SET_VECTOR_ELT(gradient, $(j - 1), $(d)_r);",
                    "    double *$d = $n ? REAL($(d)_r) : NULL;")
            else
                push!(lines, "    $ct *$d = ($ct *)rk_r_buffer($n, sizeof($ct));")
                fill = String[]
                _cpp_r_fill!(fill, "$(d)_r", element, d, n, gname)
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
    push!(lines, "    rk_r_status($(name)_gradient_ws(" * join(["rk_r_$(name)_workspace()"; args; "&value"; pointers], ", ") * "), $gname);")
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
large cut exceeds, so the inputs travel in one list. A named list is matched in
one pass over its names, each looked up by binary search in the entry's ports.
The binding remembers the names it matched last and searches again only when
they change. While calls pass the same names in the same order, a named list
costs nearly what an unnamed one does: looking up EpiNow2's 168 inputs in a
list of 203 takes about 4,600 instructions, against 4,100 in an unnamed list
and 67,000 for the search.
A `Float64` or `Float32`
input is a numeric R value, an `Int64`, `Int32`, `UInt64` or `UInt32` input
a numeric one holding representable integers (no `NA`), and a `Bool` input a logical, zero or one.
Only categorical inputs accept factors and use their labels. For ordinary
numeric or Boolean inputs, pass the values explicitly, for example
`as.integer(f)` for the codes or `as.numeric(as.character(f))` for numeric labels.
Scalar inputs have length one; vector inputs are R vectors of any length.

The value binding returns the WANT: an R double for `Float64`, `Float32`,
`Int64`, `UInt64` and `UInt32` (refusing integers not exactly representable
as doubles), an R integer for `Int32`, and a logical for `Bool`, as a scalar or a vector. The gradient binding returns
`list(value = ..., gradient = list(<port> = ...))`, one derivative per active
port. A nonzero status raises an R error naming the entry, its status and
the status's meaning.

A record-ABI entry (tuple, named tuple, matrix or nested array ports, or
several WANTs) takes the same list. Within it a tuple or named tuple is a
list, named by field (`item_1`, `item_2`, ... for a tuple; other elements are
ignored) or unnamed in field order, and a matrix is an R matrix. Its binding
returns the WANT, or a list named by WANT for several WANTs; a named tuple is
a named list, a tuple an unnamed list and a matrix an R matrix. A nested
array uses a list of its elements on input and output, recursively.
A matrix of such elements is a list with matrix dimensions.

Every call evaluates the entry once. An entry with vector, matrix or nested
results first keeps them in its workspace and reports their sizes
(`name_hold`), and then copies them into buffers of these sizes (`name_take`).
A flat `Float64` result is written directly into the R vector the binding
returns.

The source embeds each entry's C header, so it compiles alone as C against
R's headers and links with the entry's exported C (`kernel.c` of
`benchmark/cpp_export/export.py`). Several binding sources can share a
package: their runtime is static, and the header guards are shared with
`kernel.h`. The runtime holds only the functions the bindings call, each
under a guard of its own, so GCC and Clang compile the source without a
warning under `-Wall -pedantic`, as CRAN checks it, and binding sources can
share a translation unit.
"""
cpp_r_bindings

function Emission.emission(::CppTarget, ::typeof(cpp_r_bindings), entries)
    list = _cpp_binding_entries(entries)
    code = String[]
    for e in list
        bindings = e.record === nothing ? _cpp_r_entry_bindings(e) : _cpp_r_record_bindings(e)
        push!(code, cpp_header(e), join(bindings, "\n") * "\n")
    end
    "/* Generated by ReactiveKernels.cpp_r_bindings: R .Call bindings of the portable C++ " *
        "entr" * (length(list) == 1 ? "y " : "ies ") * join(string.(getfield.(list, :name)), ", ") * ". */\n" *
        _cpp_r_runtime(join(code)) * join(code)
end
Emission.emission(::CppTarget, ::typeof(cpp_r_bindings), spec::Union{KernelSpec,Plan}; kwargs...) = cpp_r_bindings(cpp_entry(spec; kwargs...))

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
cpp_r_registration

function Emission.emission(::CppTarget, ::typeof(cpp_r_registration), entries; package::AbstractString, rcpp::Bool = false)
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

        #if defined(__wasm32__) && defined(__wasi__) && !defined(__wasm_atomics__)
        #include <errno.h>
        /* wasi-libc's malloc asks sbrk for whole pages. Some engines copy the
           entire memory on every growth. Reserve extra pages for later calls,
           keeping the break and the physical end in pages so even 4 GiB fits.
           A shared memory needs the thread-safe sbrk from its own libc. */
        __attribute__((weak)) void *sbrk(intptr_t bytes) {
          static size_t next, end;
          /* wasi-libc knows the linker's page size even in strict C11 mode. */
          extern int getpagesize(void);
          const size_t page = getpagesize();
          if (bytes < 0 || bytes % page) abort();
          size_t pages = __builtin_wasm_memory_size(0);
          /* First call, or the host grew memory for its own use. */
          if (pages != end) next = end = pages;
          size_t count = bytes / page;
          if (count > end - next) {
            size_t need = count - (end - next);
            size_t step = need > end / 4 ? need : end / 4;
            while (__builtin_wasm_memory_grow(0, step) == SIZE_MAX) {
              if (step == need) {
                errno = ENOMEM;
                return (void *)-1;
              }
              /* Halve the extra space down to zero. Going straight to the
                 minimum would copy on every request near a memory limit. */
              step = need + (step - need) / 2;
            }
            end += step;
          }
          void *base = (void *)(next * page);
          next += count;
          return base;
        }
        #endif
        #endif
        """]
    any(e -> e.record !== nothing, list) && push!(parts, "#include <stddef.h>\n",
        "_Static_assert(sizeof(void *) == 4, \"the record bindings address wasm32 memory\");\n")
    for e in list
        push!(parts, cpp_header(e))
        name = string(e.name)
        push!(parts, join(_cpp_binding_workspace("rk_wasm", name), "\n") * "\n")
        if e.record !== nothing
            (; inputs, outputs) = e.record
            # The JavaScript table addresses the records' fields by these offsets.
            checks = String[]
            for (layout, output) in ((inputs, false), (outputs, true))
                fields = Pair{String,Int}[]
                _, size = _cpp_wasm_node!(fields, layout, output, 0, "", nothing)
                push!(checks, "_Static_assert(sizeof($(layout.cname)) == $size, \"wasm32 layout of $(layout.cname)\");")
                for (member, at) in fields
                    push!(checks, "_Static_assert(offsetof($(layout.cname), $member) == $at, \"wasm32 layout of $(layout.cname)\");")
                end
            end
            push!(parts, join(checks, "\n") * "\n",
                "__attribute__((export_name(\"$name\"))) int rk_wasm_$name(const $(inputs.cname) *inputs, " *
                "$(outputs.cname) *outputs) {\n  return $(name)_ws(rk_wasm_$(name)_workspace(), inputs, outputs);\n}\n")
            _cpp_entry_arrays(e) && push!(parts,
                "__attribute__((export_name(\"$(name)_hold\"))) int rk_wasm_$(name)_hold(const $(inputs.cname) *inputs, " *
                "$(outputs.cname) *outputs) {\n  return $(name)_hold(rk_wasm_$(name)_workspace(), inputs, outputs);\n}\n" *
                "__attribute__((export_name(\"$(name)_take\"))) int rk_wasm_$(name)_take($(outputs.cname) *outputs) " *
                "{\n  return $(name)_take(rk_wasm_$(name)_workspace(), outputs);\n}\n")
            if !isempty(e.gradient)
                types = Dict(_zip(e.record.have, getfield.(last.(inputs.fields), :T)))
                params = ["const $(inputs.cname) *inputs"; "$(_cpp_type(e.result))* value";
                          ["$(_cpp_type(_cpp_entry_element(types[port])))* $d" for (port, d) in e.gradient]]
                push!(parts, "__attribute__((export_name(\"$(name)_gradient\"))) int rk_wasm_$(name)_gradient(" *
                    join(params, ", ") * ") {\n  return $(name)_gradient_ws(" *
                    join(["rk_wasm_$(name)_workspace()"; "inputs"; "value"; last.(e.gradient)], ", ") * ");\n}\n")
            end
            continue
        end
        primal = _cpp_entry_prototype("rk_wasm_$name", e.inputs, e.result, e.result_names)
        args = [_cpp_entry_arg_names(e.inputs); _cpp_entry_result_arg_names(e)]
        push!(parts, "__attribute__((export_name(\"$name\"))) $primal {\n  return $(name)_ws(" *
            join(["rk_wasm_$(name)_workspace()"; args], ", ") * ");\n}\n")
        if _cpp_entry_arrays(e)
            outs = last(_cpp_entry_signature(e.inputs, e.result, e.result_names), 3)
            for (step, params) in ("hold" => [_cpp_entry_params(e.inputs); last(outs)], "take" => outs)
                push!(parts, "__attribute__((export_name(\"$(name)_$step\"))) int rk_wasm_$(name)_$step(" * join(params, ", ") *
                    ") {\n  return $(name)_$step(" * join(["rk_wasm_$(name)_workspace()"; _cpp_param_names(params)], ", ") * ");\n}\n")
            end
        end
        if !isempty(e.gradient)
            value = _cpp_entry_value_name(e)
            gradient = _cpp_entry_gradient_prototype("rk_wasm_$name", e.inputs, e.result, value, e.gradient)
            gargs = [_cpp_entry_arg_names(e.inputs); value; last.(e.gradient)]
            push!(parts, "__attribute__((export_name(\"$(name)_gradient\"))) $gradient {\n  return $(name)_gradient_ws(" *
                join(["rk_wasm_$(name)_workspace()"; gargs], ", ") * ");\n}\n")
        end
    end
    join(parts)
end

_cpp_js_string(x) = repr(string(x))  # a JSON-compatible double-quoted string

# The wasm32 size and alignment of a layout: pointers take 4 bytes, `int64_t`,
# `uint64_t` and `double` 8 aligned to 8, as clang's wasm32 C ABI lays them out.
function _cpp_wasm_extent(layout::_CppABI, output::Bool)
    T = layout.T
    _cpp_abi_scalar(T) && return (sizeof(T), sizeof(T))
    # data (padded to 8), capacity for an output, then length or rows and cols
    if _cpp_abi_span(layout)
        pools = output ? length(_cpp_abi_pools(layout)) : 0
        return (8 * (1 + output + (T <: Matrix ? 2 : 1)) + 24 * pools, 8)
    end
    isempty(layout.fields) && return (1, 1)  # uint8_t reserved
    at, align = 0, 1
    for (_, f) in layout.fields
        size, a = _cpp_wasm_extent(f, output)
        at = cld(at, a) * a + size
        align = max(align, a)
    end
    (cld(at, align) * align, align)
end

# The JavaScript description of a layout at byte offset `at` in its record:
# `{ kind, at }` for a scalar, `{ kind, at, dims }` for a vector (1) or matrix
# (2), and `{ tuple, fields: [[key, ...], ...] }` for a record, keyed by
# `keys` (the field keys when `nothing`). Pushes each leaf's C member and
# offset to `members`; returns the description's text and the layout's size.
function _cpp_wasm_node!(members, layout::_CppABI, output, at, path, keys)
    T = layout.T
    size, _ = _cpp_wasm_extent(layout, output)
    if _cpp_abi_scalar(T)
        push!(members, path => at)
        return "{ kind: $(repr(_CPP_JS_KIND[T])), at: $at }", size
    elseif T === String
        return "{ kind: \"string\", at: $at }", size
    elseif _cpp_record_array(layout)
        names = ["data"; output ? ["capacity"] : String[]; T <: Matrix ? ["rows", "cols"] : ["length"]]
        append!(members, ["$path.$n" => at + (j == 1 ? 0 : 8 * (j - 1)) for (j, n) in enumerate(names)])
        if _cpp_abi_nested(layout)
            element, stride = _cpp_wasm_node!(Pair{String,Int}[], last(only(layout.fields)), false, 0, "", nothing)
            pools = String[]
            if output
                offset = at + 8 * length(names)
                for (field, child) in _cpp_abi_pools(layout)
                    for (j, member) in enumerate(("data", "capacity", "length"))
                        push!(members, "$path.$field.$member" => offset + 8 * (j - 1))
                    end
                    width = _cpp_abi_nested(child) ? first(_cpp_wasm_extent(last(only(child.fields)), false)) :
                        sizeof(eltype(child.T))
                    push!(pools, "{ at: $offset, stride: $width, dims: 1 }")
                    offset += 24
                end
            end
            extra = isempty(pools) ? "" : ", pools: [" * join(pools, ", ") * "]"
            return "{ element: $element, stride: $stride, at: $at, dims: $(T <: Matrix ? 2 : 1)$extra }", size
        end
        return "{ kind: $(repr(_CPP_JS_KIND[eltype(T)])), at: $at, dims: $(T <: Matrix ? 2 : 1) }", size
    end
    fields = String[]
    offset = at
    for ((field, f), key) in _zip(layout.fields, something(keys, _cpp_record_keys(layout)))
        fsize, falign = _cpp_wasm_extent(f, output)
        offset = at + cld(offset - at, falign) * falign
        text, _ = _cpp_wasm_node!(members, f, output, offset, _cpp_record_member(path, field), nothing)
        push!(fields, "[" * _cpp_js_string(key) * ", " * text * "]")
        offset += fsize
    end
    "{ tuple: $(keys === nothing && T <: Tuple), fields: [" * join(fields, ", ") * "] }", size
end

function _cpp_js_record(e::CppEntry)
    (; inputs, outputs, have, want) = e.record
    input, isize = _cpp_wasm_node!(Pair{String,Int}[], inputs, false, 0, "", string.(have))
    output, osize = _cpp_wasm_node!(Pair{String,Int}[], outputs, true, 0, "", string.(want))
    "  [" * _cpp_js_string(e.name) * "]: { record: { inputs: " * input * ", outputs: " * output *
        ", sizes: [$isize, $osize] }, gradient: [" * join(_cpp_js_string.(first.(e.gradient)), ", ") * "] },"
end

function _cpp_js_table(list)
    entries = map(list) do e
        e.record === nothing || return _cpp_js_record(e)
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

// Allocations of one call, freed when it returns.
function allocator(ex, name, owned) {
  return (bytes) => {
    if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > 0xffffffff)
      throw new RangeError(`${name}: buffer size ${bytes} does not fit wasm32`);
    const ptr = ex.rk_wasm_alloc(bytes) >>> 0;
    if (ptr === 0) throw new RangeError(`${name}: the module could not allocate ${bytes} bytes`);
    owned.push(ptr);
    return ptr;
  };
}

function check(f, status) {
  if (status !== 0) throw new RKEntryError(f, status);
}

// The length of a vector input.
function extent(value, port, entry) {
  if (value === null || typeof value !== 'object' || typeof value.length !== 'number')
    throw new TypeError(`${entry}: input '${port}' must be an array or typed array`);
  const n = value.length;
  if (!Number.isSafeInteger(n) || n < 0)
    throw new RangeError(`${entry}: invalid length for input '${port}'`);
  return n;
}

// The type name of a typed array, read from the array's own internal slot (so
// an array from another realm is one and a proxy or look-alike is not), or
// undefined for any other value.
const typedArrayName = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(Int8Array.prototype), Symbol.toStringTag).get;
const NUMBER_ARRAYS = ['Float64Array', 'Float32Array', 'Float16Array', 'Int8Array', 'Uint8Array', 'Uint8ClampedArray',
  'Int16Array', 'Uint16Array', 'Int32Array', 'Uint32Array'];
// For each kind, the typed arrays every element of which `element` accepts
// unchanged, and which `set` converts as assigning the elements one by one
// would: `store` copies them in one step.
const WHOLE = {
  f64: new Set(NUMBER_ARRAYS), f32: new Set(NUMBER_ARRAYS),
  i64: new Set(['BigInt64Array']), u64: new Set(['BigUint64Array']),
  i32: new Set(['Int8Array', 'Uint8Array', 'Uint8ClampedArray', 'Int16Array', 'Uint16Array', 'Int32Array']),
  u32: new Set(['Uint8Array', 'Uint8ClampedArray', 'Uint16Array', 'Uint32Array']),
  bool: new Set(),
};

// Copy `n` elements of a vector input into a fresh buffer (none if empty): a
// typed array of `WHOLE[kind]` in one step, anything else element by element.
function store(ex, alloc, kind, value, n, port, entry) {
  if (!n) return 0;
  const ptr = alloc(n * SIZE[kind]);
  const target = view(ex, kind, ptr, n);
  if (WHOLE[kind].has(typedArrayName.call(value)) && value.length === n) target.set(value);
  else for (let j = 0; j < n; j++) target[j] = element(kind, value[j], port, entry);
  return ptr;
}

// A field of a nested input record: an array in field order, or an object
// keyed by field (`item_1`, `item_2`, ... for a tuple).
function member(value, key, position, count, path, entry) {
  if (Array.isArray(value) || (ArrayBuffer.isView(value) && !(value instanceof DataView))) {
    if (value.length !== count)
      throw new TypeError(`${entry}: an array for input '${path}' holds its ${count} fields in order, not ${value.length}`);
    return value[position];
  }
  if (value === null || typeof value !== 'object')
    throw new TypeError(`${entry}: input '${path}' must be an object or an array`);
  if (!Object.hasOwn(value, key)) throw new TypeError(`${entry}: missing input '${path}.${key}'`);
  return value[key];
}

const ACCESS = {
  f64: ['getFloat64', 'setFloat64'], f32: ['getFloat32', 'setFloat32'], i64: ['getBigInt64', 'setBigInt64'],
  u64: ['getBigUint64', 'setBigUint64'], i32: ['getInt32', 'setInt32'], u32: ['getUint32', 'setUint32'],
  bool: ['getUint8', 'setUint8'], ptr: ['getUint32', 'setUint32'],
};

// Convert an input of record layout `node`, copying its arrays into fresh
// buffers; its scalar fields are queued in `writes` as [kind, offset, value].
function storeElements(ex, alloc, node, value, n, path, entry) {
  if (!node.element) return store(ex, alloc, node.kind, value, n, path, entry);
  if (!n) return 0;
  const ptr = alloc(n * node.stride);
  new Uint8Array(ex.memory.buffer, ptr, n * node.stride).fill(0);
  for (let i = 0; i < n; ++i) {
    const writes = [];
    gather(ex, alloc, node.element, value[i], `${path}[${i + 1}]`, entry, writes);
    // Recursive allocation can grow WebAssembly memory: reacquire the view.
    const memory = new DataView(ex.memory.buffer);
    for (const [kind, at, x] of writes) memory[ACCESS[kind][1]](ptr + i * node.stride + at, x, true);
  }
  return ptr;
}

let labelEncoder;
function gather(ex, alloc, node, value, path, entry, writes) {
  if (node.fields) {
    node.fields.forEach(([key, child], k) =>
      gather(ex, alloc, child, member(value, key, k, node.fields.length, path, entry), `${path}.${key}`, entry, writes));
    return;
  }
  if (node.kind === 'string') {
    // In Unicode mode a pair matches as one code point outside this range.
    // TextEncoder would replace an unpaired surrogate with U+FFFD.
    if (typeof value !== 'string' || /[\uD800-\uDFFF]/u.test(value))
      throw new TypeError(`${entry}: input '${path}' must be a well-formed string`);
    labelEncoder ??= new TextEncoder();
    const bytes = labelEncoder.encode(value);
    const ptr = bytes.length ? alloc(bytes.length) : 0;
    if (ptr) new Uint8Array(ex.memory.buffer, ptr, bytes.length).set(bytes);
    writes.push(['ptr', node.at, ptr], ['i64', node.at + 8, BigInt(bytes.length)]);
    return;
  }
  if (!node.dims) {
    writes.push([node.kind, node.at, element(node.kind, value, path, entry)]);
    return;
  }
  if (node.dims === 1) {
    if (node.element?.kind === 'string' && !Array.isArray(value))
      throw new TypeError(`${entry}: input '${path}' must be an array of strings`);
    const n = extent(value, path, entry);
    writes.push(['ptr', node.at, storeElements(ex, alloc, node, value, n, path, entry)], ['i64', node.at + 8, BigInt(n)]);
    return;
  }
  if (value === null || typeof value !== 'object')
    throw new TypeError(`${entry}: input '${path}' must be a matrix { data, rows, cols }`);
  const dims = ['rows', 'cols'].map((key) => {
    if (!Object.hasOwn(value, key)) throw new TypeError(`${entry}: missing input '${path}.${key}'`);
    const d = value[key];
    if (!Number.isSafeInteger(d) || d < 0) throw new RangeError(`${entry}: invalid ${key} for input '${path}'`);
    return d;
  });
  if (!Object.hasOwn(value, 'data')) throw new TypeError(`${entry}: missing input '${path}.data'`);
  const n = extent(value.data, `${path}.data`, entry);
  if (n !== dims[0] * dims[1])
    throw new RangeError(`${entry}: input '${path}' holds ${n} elements, not ${dims[0]} x ${dims[1]}`);
  writes.push(['ptr', node.at, storeElements(ex, alloc, node, value.data, n, path, entry)],
    ['i64', node.at + 8, BigInt(dims[0])], ['i64', node.at + 16, BigInt(dims[1])]);
}

// The arrays of an output layout, depth first.
function arrays(node, list = []) {
  if (node.fields) for (const [, child] of node.fields) arrays(child, list);
  else if (node.dims) list.push(node, ...(node.pools ?? []));
  return list;
}

// The value of output layout `node` in the record at `base`: a named tuple is
// an object, a tuple an array and a matrix `{ data, rows, cols }`; arrays are copied out.
function emit(ex, memory, node, base, descriptor = false) {
  if (node.fields) {
    if (node.tuple) return node.fields.map(([, child]) => emit(ex, memory, child, base, descriptor));
    const out = {};
    for (const [key, child] of node.fields)
      Object.defineProperty(out, key, { value: emit(ex, memory, child, base, descriptor), enumerable: true, writable: true, configurable: true });
    return out;
  }
  const at = base + node.at;
  if (!node.dims) {
    const x = memory[ACCESS[node.kind][0]](at, true);
    return node.kind === 'bool' ? x !== 0 : x;
  }
  const ptr = memory.getUint32(at, true);
  // Only caller-supplied buffers carry a capacity. Elements point into
  // those buffers through the same read-only descriptors as on input.
  const shape = at + (descriptor ? 8 : 16);
  const rows = Number(memory.getBigInt64(shape, true));
  const cols = node.dims === 1 ? 1 : Number(memory.getBigInt64(shape + 8, true));
  const data = node.element
    ? Array.from({ length: rows * cols }, (_, i) => emit(ex, memory, node.element, ptr + i * node.stride, true))
    : result(node.kind, view(ex, node.kind, ptr, rows * cols));
  return node.dims === 1 ? data : { data, rows, cols };
}

// The input record of a record-ABI call, filled from `inputs` in fresh memory.
function fill(ex, alloc, name, entry, inputs) {
  const { inputs: shape, sizes: [inputSize] } = entry.record;
  const writes = [];
  shape.fields.forEach(([port, node], k) =>
    gather(ex, alloc, node, pick(inputs, port, k, shape.fields.length, name), port, name, writes));
  const input = alloc(inputSize);
  // Allocation may grow the memory, which detaches earlier views of it.
  new Uint8Array(ex.memory.buffer, input, inputSize).fill(0);
  const memory = new DataView(ex.memory.buffer);
  for (const [kind, at, x] of writes) memory[ACCESS[kind][1]](input + at, x, true);
  return input;
}

// A record-ABI call. `name_hold` evaluates an entry with array results, writes
// their sizes and keeps them in the module, and `name_take` copies them into
// buffers of these sizes. A module of an earlier version of this package has
// neither (`state.holds`): there the buffers have the largest sizes the bound
// function has returned (`state.sizes`), and the first call, and one whose
// results outgrow them (status 6), query the sizes first (null buffers of
// capacity zero), which evaluates the entry as well.
function record(ex, name, entry, inputs, state) {
  const owned = [];
  const alloc = allocator(ex, name, owned);
  try {
    const { outputs, sizes: [, outputSize] } = entry.record;
    const input = fill(ex, alloc, name, entry, inputs);
    const output = alloc(outputSize);
    const prepare = (sizes) => {
      const buffers = sizes ? state.arrays.map((node, j) => alloc(Math.max(1, sizes[j]) * (node.stride ?? SIZE[node.kind]))) : [];
      new Uint8Array(ex.memory.buffer, output, outputSize).fill(0);
      const m = new DataView(ex.memory.buffer);
      buffers.forEach((ptr, j) => {
        m.setUint32(output + state.arrays[j].at, ptr, true);
        m.setBigInt64(output + state.arrays[j].at + 8, BigInt(Math.max(1, sizes[j])), true);
      });
    };
    const measure = () => {
      const m = new DataView(ex.memory.buffer);
      return state.arrays.map((node) => {
        const at = output + node.at + 16;
        const n = node.dims === 2 ? m.getBigInt64(at, true) * m.getBigInt64(at + 8, true) : m.getBigInt64(at, true);
        if (n < 0n || n > BigInt(Number.MAX_SAFE_INTEGER)) throw new RangeError(`${name}: result size ${n}`);
        return Number(n);
      });
    };
    if (state.holds) {
      prepare(null);
      check(name, ex[`${name}_hold`](input, output));
      prepare(measure());
      check(name, ex[`${name}_take`](output));
    } else {
      let status = 6;
      if (state.sizes) {
        prepare(state.sizes);
        status = ex[name](input, output);
      }
      if (status === 6) {
        prepare(null);
        check(name, ex[name](input, output));
        prepare(measure());
        status = ex[name](input, output);
      }
      check(name, status);
      state.sizes = measure().map((n, j) => Math.max(n, state.sizes?.[j] ?? 0));
    }
    const value = emit(ex, new DataView(ex.memory.buffer), outputs, output);
    return outputs.fields.length === 1 ? value[outputs.fields[0][0]] : value;
  } finally {
    for (const ptr of owned) ex.rk_wasm_free(ptr);
  }
}

function scalar(ex, kind, ptr) {
  const x = view(ex, kind, ptr, 1)[0];
  return kind === 'bool' ? x !== 0 : x;
}

// A gradient call: `args` are the entry's input arguments, `kind` the
// value's kind and `derivatives` the active ports, each `{ port, kind,
// vector, n }`, in the order the entry takes their buffers.
function differentiate(ex, alloc, name, args, kind, derivatives) {
  const value = alloc(8);
  for (const d of derivatives) d.ptr = d.n ? alloc(d.n * SIZE[d.kind]) : 0;
  const f = `${name}_gradient`;
  check(f, ex[f](...args, value, ...derivatives.map((d) => d.ptr)));
  const out = { value: scalar(ex, kind, value), gradient: Object.create(null) };
  for (const d of derivatives)
    out.gradient[d.port] = d.vector ? result(d.kind, view(ex, d.kind, d.ptr, d.n)) : scalar(ex, d.kind, d.ptr);
  return out;
}

// The gradient call of a record-ABI entry: it takes the input record, and
// each vector derivative has the length of its port in it.
function recordGradient(ex, name, entry, inputs) {
  const owned = [];
  const alloc = allocator(ex, name, owned);
  try {
    const { inputs: shape, outputs } = entry.record;
    const input = fill(ex, alloc, name, entry, inputs);
    const memory = new DataView(ex.memory.buffer);
    const derivatives = entry.gradient.map((port) => {
      const [, node] = shape.fields.find(([key]) => key === port);
      const n = node.dims ? Number(memory.getBigInt64(input + node.at + 8, true)) : 1;
      return { port, kind: node.kind, vector: node.dims === 1, n };
    });
    return differentiate(ex, alloc, name, [input], outputs.fields[0][1].kind, derivatives);
  } finally {
    for (const ptr of owned) ex.rk_wasm_free(ptr);
  }
}

// A scalar/vector-ABI call. A vector result is held and taken, or sized by the
// largest length so far (`state.length`), as `record` does with its arrays.
function call(ex, name, entry, inputs, gradient, state) {
  const owned = [];
  const alloc = allocator(ex, name, owned);
  try {
    const args = [];
    const lengths = new Map();
    entry.inputs.forEach(([port, kind, vector], k) => {
      const value = pick(inputs, port, k, entry.inputs.length, name);
      if (!vector) {
        args.push(element(kind, value, port, name));
        return;
      }
      const n = extent(value, port, name);
      lengths.set(port, n);
      args.push(store(ex, alloc, kind, value, n, port, name), BigInt(n));
    });
    if (gradient) {
      const derivatives = entry.gradient.map((port) => {
        const [, kind, vector] = entry.inputs.find((input) => input[0] === port);
        return { port, kind, vector, n: vector ? lengths.get(port) : 1 };
      });
      return differentiate(ex, alloc, name, args, entry.result, derivatives);
    }
    if (!entry.vector) {
      const value = alloc(8);
      check(name, ex[name](...args, value));
      return scalar(ex, entry.result, value);
    }
    const slot = alloc(8);
    const length = () => {
      const n = new BigInt64Array(ex.memory.buffer, slot, 1)[0];
      if (n < 0n || n > BigInt(Number.MAX_SAFE_INTEGER)) throw new RangeError(`${name}: result length ${n}`);
      return Number(n);
    };
    if (state.holds) {
      check(name, ex[`${name}_hold`](...args, slot));
      const n = length();
      const out = n ? alloc(n * SIZE[entry.result]) : 0;
      check(name, ex[`${name}_take`](out, BigInt(n), slot));
      return result(entry.result, view(ex, entry.result, out, n));
    }
    let out = 0, status = 6;
    if (state.length !== undefined) {
      const capacity = Math.max(1, state.length);
      out = alloc(capacity * SIZE[entry.result]);
      status = ex[name](...args, out, BigInt(capacity), slot);
    }
    if (status === 6) {
      check(name, ex[name](...args, 0, 0n, slot));
      const n = length();
      out = n ? alloc(n * SIZE[entry.result]) : 0;
      status = n ? ex[name](...args, out, BigInt(n), slot) : 0;
    }
    check(name, status);
    const n = length();
    state.length = Math.max(n, state.length ?? 0);
    return result(entry.result, view(ex, entry.result, out, n));
  } finally {
    for (const ptr of owned) ex.rk_wasm_free(ptr);
  }
}

/**
 * Bind the entries of `table` to a WebAssembly instance's exports (wasm32): for each
 * entry `name`, `name(inputs)` and, with a gradient entry, `name_gradient(inputs)`.
 * `inputs` is an object keyed by HAVE port, or an array in the entry's order.
 */
export function bind(exports, tableRK_JS_DEFAULT_TABLE) {
  for (const f of ['memory', 'rk_wasm_alloc', 'rk_wasm_free'])
    if (!(f in exports)) throw new TypeError(`the module does not export ${f}`);
  const bound = Object.create(null);
  for (const [name, entry] of Object.entries(table)) {
    const names = entry.gradient.length ? [name, `${name}_gradient`] : [name];
    for (const f of names)
      if (typeof exports[f] !== 'function') throw new TypeError(`the module does not export ${f}`);
    const holds = [`${name}_hold`, `${name}_take`].every((f) => typeof exports[f] === 'function');
    if (entry.record) {
      const list = arrays(entry.record.outputs);
      const state = { holds, sizes: list.length ? null : [], arrays: list };
      bound[name] = (inputs) => record(exports, name, entry, inputs, state);
      if (entry.gradient.length) bound[`${name}_gradient`] = (inputs) => recordGradient(exports, name, entry, inputs);
      continue;
    }
    const state = { holds, length: undefined };
    bound[name] = (inputs) => call(exports, name, entry, inputs, false, state);
    if (entry.gradient.length) bound[`${name}_gradient`] = (inputs) => call(exports, name, entry, inputs, true, null);
  }
  return bound;
}
"""

# `bind` takes the entries' layout as its second argument. A module generated
# with its own `entries` has them as the default.
_cpp_js_runtime(default_table = "") = replace(_CPP_JS_RUNTIME, "RK_JS_STATUS_MEANINGS" =>
    join(_cpp_js_string.(_CPP_STATUS_MEANINGS), ", "), "RK_JS_DEFAULT_TABLE" => default_table)

"""
    cpp_wasm_runtime() -> String

The JavaScript every module of [`cpp_wasm_bindings`](@ref) contains, as an ES
module of its own, without the layout of any entry. Its `bind(exports, entries)`
takes that layout as data: the `entries` such a module exports, which
`JSON.stringify` writes and `JSON.parse` reads.

A page can thus run a kernel compiled elsewhere with its own copy of this code
and load only the wasm32 module and the layout. The module may come from an
earlier version of this package.

    write("runtime.mjs", cpp_wasm_runtime())
"""
cpp_wasm_runtime

Emission.emission(::CppTarget, ::typeof(cpp_wasm_runtime)) =
    "// Generated by ReactiveKernels.cpp_wasm_runtime: runs the portable C++ entries of a wasm32\n" *
    "// module from the layout cpp_wasm_bindings wrote for them (`entries`).\n" * _cpp_js_runtime()

"""
    cpp_wasm_bindings(entries) -> (c = String, js = String)
    cpp_wasm_bindings(spec; have, want, types=nothing, name=:kernel, gradient=()) -> (c = String, js = String)

Write WebAssembly (wasm32) bindings for portable C++ entries ([`cpp_entry`](@ref)
values, one or a collection; the second form translates one cut with
`cpp_source`'s arguments).

`c` is a C export shim: compile it for wasm32 and link it into the module with
the entries' wasm32 object. It exports each entry under its C name (and
`name_gradient` for a gradient entry) and the allocator `rk_wasm_alloc` /
`rk_wasm_free`; the module exports its `memory` as usual. On single-threaded
wasm32 WASI builds without atomics, the shim supplies a weak `sbrk` for
wasi-libc. It grows memory in larger steps to avoid repeated copies. If the
extra space does not fit, it retries with less, down to just the pages needed.

`js` is an ES module. `bind(instance.exports)` returns an object with one
function per entry, `name(inputs)`, and `name_gradient(inputs)` for a gradient
entry. `inputs` is an object keyed by HAVE port, or an array in the entry's
argument order. Each function copies its inputs into the module's memory,
calls the entry, copies the result out and frees what it allocated.
`Float64` and `Float32` values are numbers, `Int64` and `UInt64` values
BigInts (safe integer numbers are accepted), `Int32` and `UInt32` values
integer numbers and `Bool` values booleans (zero and one are accepted). A vector input is an array or a
typed array. A typed array that can only hold values the input accepts is copied in one step: one of
the input's own type (`Float64Array` for `Float64`, `BigInt64Array` for `Int64`, and so on), any typed
array of numbers for `Float64` and `Float32`, or a narrower integer typed array for `Int32` and
`UInt32`. Arrays, `Bool` inputs and other typed arrays are checked element by element, so a large
input, such as a result passed back, is cheapest as a typed array. A vector result is a `Float64Array`, `Float32Array`,
`BigInt64Array`, `BigUint64Array`, `Int32Array` or `Uint32Array`, or an array
of booleans. A gradient call returns `{ value, gradient: { <port>: ... } }`. A nonzero status throws
`RKEntryError`, whose `entry` and `status` name the call. The module also
exports `entries`, the bound entries' ports and types.

A record-ABI entry (tuple, named tuple, matrix or nested array ports, or
several WANTs) takes the same `inputs`. Within it a tuple or named tuple is an
object keyed by field (`item_1`, `item_2`, ... for a tuple) or an array in
field order, and a matrix is `{ data, rows, cols }` with `data` an array or
typed array in column-major order. Its function returns the WANT, or an object
keyed by WANT for several WANTs; a named tuple is an object, a tuple an array
and a matrix `{ data, rows, cols }` with `data` as a vector result. A result
can be passed back as an input. A nested array uses an array of elements
represented recursively this way on input and output. A matrix's `data` contains its elements
in column-major order.

Every call evaluates the entry once. For an entry with vector, matrix or nested
results the shim also exports `name_hold`, which keeps them in the module and
reports their sizes, and `name_take`, which copies them into buffers of these
sizes. With a module of an earlier version of this package, which has neither,
the JavaScript allocates the largest sizes so far: there the first call
evaluates the entry twice, and a call with a larger result up to three times.
The shim checks the record layouts the JavaScript addresses with static
assertions.
"""
cpp_wasm_bindings

function Emission.emission(::CppTarget, ::typeof(cpp_wasm_bindings), entries)
    list = _cpp_binding_entries(entries)
    js = "// Generated by ReactiveKernels.cpp_wasm_bindings: JavaScript bindings of the portable C++\n" *
        "// entr" * (length(list) == 1 ? "y " : "ies ") * join(string.(getfield.(list, :name)), ", ") *
        ", for a wasm32 module linked with the C export shim\n// generated with them.\n" *
        _cpp_js_table(list) * _cpp_js_runtime(" = entries")
    (c = _cpp_wasm_shim(list), js = js)
end
Emission.emission(::CppTarget, ::typeof(cpp_wasm_bindings), spec::Union{KernelSpec,Plan}; kwargs...) = cpp_wasm_bindings(cpp_entry(spec; kwargs...))
