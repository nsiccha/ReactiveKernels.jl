module CppLoweredHelpersTests

# What a package writes around its numerical code, which `cpp_source` refused
# until 0.2.94 (snag `cpp-refusals-in-2612ff72`): a dispatch tag, a struct
# without fields constructed by `Tag()`; a plain dispatcher with no recorded
# source, as StanBlocks' `jcall(Val{:+}(), scope, a, b)` is, whose
# straight-line lowered code selects its callee by `getglobal` and splats its
# trailing arguments; and the column names a data check interpolates into its
# message, as BayesianRegressionModels' ragged-row checks hold them, `[:x, :g]`,
# and the loop over a tuple of columns those checks iterate.
# From 0.2.150 a message written as a call, `string(a, b)` or `join(parts, ", ")`,
# as StanBlocks' `@deffun` size checks write theirs (snag `cpp-string-call-5f8467e5`).
# Each kernel is compiled and compared with the native `prepare` of the same
# kernel, its errors with Julia's, and in the exception runtime the message.

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source, CppEmissionError, LogExpFunctions

const FORMS = Pair{Symbol,Any}[]
const REFUSED = Pair{Symbol,Any}[]
macro form(list, name, body)
    esc(quote
        @kernel $name(x::Vector{Float64}, n::Int64, k::Vector{Int64}) = begin
            result = begin
                $body
            end
        end
        push!($list, $(QuoteNode(name)) => $name)
    end)
end
# A matrix as its extents and its entries.
@traceable flat(M) = vcat(size(M, 1), size(M, 2), [1.0 * M[i] for i in 1:length(M)])

# Dispatch tags, as ReactiveKernelsPPL orients its simplex slices: one
# simplex per column of the log-simplex matrix.
struct Columns end
struct Rows end
# A singleton used as a default argument is never read as a Boolean.
# Both the type test and the short circuit are decided before emission.
use_columns(tag = Columns()) = tag isa Columns || tag
column_value(x, tag = Columns()) = tag isa Columns || tag ? Float64(length(x)) : x[0]
@form FORMS tag_test begin
    columns = Columns() isa Columns
    columns = n == length(k)
    [column_value(x), use_columns() ? 2.0 : x[0], Columns() isa Rows ? x[0] : 3.0,
     columns ? 4.0 : 5.0]
end
@traceable oriented(::Columns, A) = A
@traceable oriented(::Rows, A) = transpose(A)
@traceable unoriented(::Columns, P) = P
@traceable unoriented(::Rows, P) = permutedims(P)
@traceable function simplex_log(o, U)
    C = oriented(o, U)
    j = 1:size(C, 1)
    w = C ./ sqrt.(j .* (j .+ one(eltype(C))))
    z = vcat(zeros(1, size(C, 2)), .-(cumsum(w; dims=1) .+ j .* w))
    z .- LogExpFunctions.logsumexp(z; dims=1)
end
@traceable simplex_constrain(o, U) = unoriented(o, exp.(simplex_log(o, U)))
@traceable function simplex_logjac(o, U)
    L = simplex_log(o, U)
    sum(L) + size(L, 2) * log(size(L, 1) * one(eltype(L))) / 2
end
@form FORMS simplex_columns flat(simplex_constrain(Columns(), reshape(x, n, 2)))
@form FORMS simplex_rows flat(simplex_constrain(Rows(), reshape(x, 2, n)))
@form FORMS simplex_jacobian [simplex_logjac(Columns(), reshape(x, n, 2))]

# A dispatcher without recorded source, as StanBlocks' `@deffun` bodies call
# every function: its callee is a global of a module the scope's type names.
# `Scope{M}()` constructs `Scope{M,false}()` through an outer constructor.
struct Scope{M,Rows} end
Scope{M}() where {M} = Scope{M,false}()
callee(::Scope{M}, ::Val{name}) where {M,name} = getglobal(M, name)
passed(::Scope, ::F, args::Tuple, value) where {F} = value
function dispatch(tag::Val, scope::Scope, args::Vararg{Any,N}) where {N}
    f = callee(scope, tag)
    passed(scope, f, args, f(args...))
end
@traceable surface(a, b, c) = dispatch(Val{:+}(), Scope{Base}(),
    dispatch(Val{:*}(), Scope{Base}(), a, b), dispatch(Val{:exp}(), Scope{Base}(), c))
@form FORMS dispatched [surface(x[1], x[2], x[3])]
@traceable scaled_total(v, s) = dispatch(Val{:sum}(), Scope{Base}(), dispatch(Val{:*}(), Scope{Base}(), v, s))
@form FORMS dispatched_vector [scaled_total(x, x[1])]
# A tag alone in a statement, which Julia evaluates and drops.
@traceable tagged(a) = (Val{:+}(); a)
@form FORMS tag_statement [tagged(x[1])]
# The trailing arguments read as a tuple.
second_of(args::Vararg{Any,N}) where {N} = args[2]
@form FORMS trailing_tuple [second_of(x[1], 2.0 * x[1], 3.0)]

# Column names a check prints, read at a literal and a run-time position.
@traceable function check_axis(x, group::Symbol, column, len::Integer, n::Integer, prefix::AbstractString)
    if len != n
        throw(ErrorException("$prefix: `$x` read through `$group`: `$x` has $len entries (data vector `$column`) but `$group` has $n."))
    end
    nothing
end
@traceable function check_axes(names::AbstractVector, offset::Integer, axes::Tuple, n::Integer, prefix::AbstractString)
    if length(axes) > 0
        j = offset
        for axis in axes
            j += 1
            check_axis(names[1], names[2], names[j], length(axis), n, prefix)
        end
    end
    nothing
end
@traceable function shared_rows(rows::AbstractVector, names::AbstractVector, groups, axes::Tuple)
    check_axes(names, 2, axes, length(groups), "RK backend")
    rows
end
@form FORMS named_rows 2.0 .* shared_rows(x, [:log_placebo, :placebo_subject, :placebo_time], k, (x[1:n],))
# A loop over a tuple visits elements of different types, here a carried
# total over float and integer vectors. The tuple's length is part of its
# type, not data, so the loop is unrolled.
@traceable function weighted_parts(parts::Tuple)
    total = 0.0
    j = 0
    for part in parts
        j += 1
        total += j * sum(part)
    end
    total
end
@form FORMS tuple_loop [weighted_parts((x[1:n], k, [0.5 * n]))]
@traceable function weighted_numbers(parts::Tuple)
    total = 0.0
    j = 0
    for part in parts
        j += 1
        total += j * part
    end
    total
end
@form FORMS tuple_numbers [weighted_numbers((x[1], n, 0.5f0))]

# A plain function that calls itself with the same argument types never ends
# its lowered code, so the translation refuses it, as `jax_source` does.
calls_itself(a) = calls_itself(a)
@form REFUSED self_calling [calls_itself(x[1])]
# A `break` leaves the loop and skips the later elements (0.2.127+;
# `test_cpp_findfirst_loops.jl` has the other ways out of a tuple loop).
@traceable function counted_until_large(parts::Tuple)
    count = 0
    for part in parts
        count += 1
        part > 1 && break
    end
    count
end
@form FORMS tuple_break [Float64(counted_until_large((x[1], n)))]

# A size check as StanBlocks' `@deffun` emits it: its message is a `string`
# call over the names it is given and the sizes it read.
@traceable check_size(x, i::Integer, expected, fname, argname) = begin
    actual = size(x, i)
    actual == expected || throw(DimensionMismatch(
        string(fname, ": size mismatch — `", argname, "` dim ", i,
               " (= ", actual, ") does not match expected ", expected)))
    nothing
end
# The check of a size several arguments share, which lists each of them.
@traceable check_size(x, i::Integer, expected, fname, argname, dimname, sites) = begin
    actual = size(x, i)
    if actual != expected
        sizes = join((string("`", s[1], "` dim ", s[2], " (= ", s[3], ")") for s in sites), ", ")
        throw(DimensionMismatch(string(fname, ": `", argname, "` dim ", i, " (= ", actual,
            ") does not match `", dimname, "` (= ", expected, "); sizes: ", sizes, ".")))
    end
    nothing
end
@traceable sized(x, k, n) = (check_size(k, 1, n, :sized, :k); 2.0 .* x)
@traceable shared_size(x, k, n) = begin
    m = size(x, 1)
    check_size(k, 1, m, :shared_size, :k, :m, ((:x, 1, size(x, 1)), (:k, 1, size(k, 1)), (:n, 1, n)))
    x .+ 1.0
end
@form FORMS string_message sized(x, k, n)
@form FORMS joined_message shared_size(x, k, n)
# Numbers as `print` prints them, a vector's entries with another last
# delimiter, and a generator with a filter or a destructured iterator.
@traceable described(x, k, n) = begin
    length(k) == 2 || throw(ArgumentError(string("x[1] = ", x[1], ", ", Float32(x[1]), ", ", x[1] > 0, "; k = ",
        join(k, ", ", " and "), "; above 1: ", join((2j for j in k if j > 1), ';'), "; ",
        join((string(a, "=", b) for (a, b) in ((:n, n), (:m, 2n))), " "), "; ", join(("a", :b, 3)), string(), string("!"))))
    2.0 .* x
end
@form FORMS described_message described(x, k, n)
# Each element runs, in order, also where the message is not kept: a position
# past the end is the BoundsError Julia gives, not the ArgumentError.
@traceable listed(x, k, n) = x[1] > 0 ? 2.0 .* x : throw(ArgumentError(join((string(k[j]) for j in 1:n), ",")))
@form FORMS listed_positions listed(x, k, n)
# `string` called through a dispatcher, and the call an interpolation lowers
# to in a function without recorded source.
@traceable dispatched_text(x, n) = n < 3 ? 2.0 .* x : throw(ErrorException(
    dispatch(Val{:string}(), Scope{Base}(), "n = ", n, ", x[1] = ", x[1])))
@form FORMS dispatched_message dispatched_text(x, n)
lowered_text(n) = "n is $n, not 1"
@traceable lowered_check(x, n) = n == 1 ? 2.0 .* x : throw(ErrorException(lowered_text(n)))
@form FORMS lowered_message lowered_check(x, n)
# `string(a, b)` is the call `"$a$b"` lowers to, so both emit the same C++.
@traceable called_message(x, n) = n > 0 ? 2.0 .* x : throw(ArgumentError(string("n = ", n, " for ", x[1])))
@traceable interpolated_message(x, n) = n > 0 ? 2.0 .* x : throw(ArgumentError("n = $n for $(x[1])"))
@form FORMS called called_message(x, n)
@form FORMS interpolated interpolated_message(x, n)

# The forms whose `DimensionMismatch` or `ArgumentError` is authored above, so
# that the exception runtime's message is Julia's.
const AUTHORED = (:string_message, :joined_message, :described_message, :listed_positions, :called, :interpolated)

# The exception runtime refuses these forms with two existing limitations,
# which `cpp_entry`'s portable runtime does not have: a tuple holding arrays
# ("tuples containing arrays require reference-preserving storage") and a
# helper returning an array its argument owns, as `unoriented(::Columns, P)`
# returns `P` (todo `1c8hdjy`).
const PORTABLE_ONLY = (:simplex_columns, :named_rows, :tuple_loop)

const X = [-1.25, 0.25, 0.75, 2.0, 1.0, -0.5]
const CASES = [(X, 3, [3, 1, 1]), (X, 3, [2, 1]), (X, 1, [1]), (X[1:2], 1, [1]), (Float64[], 0, Int64[]),
               ([0.5, 1.5, -2.0, 4.0, 0.0, 0.0, 3.0, 1.0], 4, [1, 2, 3, 4])]

status_of(::Union{DimensionMismatch,ArgumentError}) = 1
status_of(::BoundsError) = 3
status_of(::ErrorException) = 10
status_of(err) = throw(err)

const CHECKED = raw"""
#include <stdexcept>
#include <string>
static std::string rk_last_message;
extern "C" const char* rk_message() { return rk_last_message.c_str(); }
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::invalid_argument& e) { rk_last_message = e.what(); return 1; }
  catch (const std::out_of_range&) { return 3; }
  catch (const std::runtime_error& e) { rk_last_message = e.what(); return 10; }
  catch (...) { return 99; }
}
"""
checked(name) = """
extern "C" int checked_$name(const double* x, int64_t nx, int64_t n, const int64_t* k, int64_t nk,
                             double* out, int64_t capacity, int64_t* length) {
  return rk_checked([&] { *length = $name(x, nx, n, k, nk, out, capacity); });
}
"""

function compiled(f, sources; flags = String[])
    compiler = Sys.which("c++")
    mktempdir() do dir
        file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
        write(file, join(sources, "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            f(name -> Libdl.dlsym(handle, name))
        finally
            Libdl.dlclose(handle)
        end
    end
end

function entry(fn, x, n, k)
    out, len = fill(-99.0, 64), Ref(Int64(-1))
    status = ccall(fn, Cint, (Ptr{Float64}, Int64, Int64, Ptr{Int64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                   x, length(x), n, k, length(k), out, 64, len)
    status, status == 0 ? out[1:len[]] : nothing
end

@testset "C++ dispatch tags, lowered dispatchers and column names" begin
    for runtime in (:portable, :exceptions)
        @test_throws "calls itself with argument types" cpp_source(self_calling; want = :result,
                                                                   name = :self_calling, runtime)
    end
    for runtime in (:portable, :exceptions)
        call, interpolation = (replace(cpp_source(spec; want = :result, name = :entry, runtime),
                                       "called_message" => "message", "interpolated_message" => "message")
                               for spec in (called, interpolated))
        @test call == interpolation
    end
    if Sys.which("c++") === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
        return
    end
    @testset "values and errors ($runtime)" for runtime in (:portable, :exceptions)
        portable = runtime === :portable
        forms = portable ? FORMS : filter(form -> !(first(form) in PORTABLE_ONLY), FORMS)
        sources = [cpp_source(spec; want = :result, name, runtime) for (name, spec) in forms]
        portable || push!(sources, CHECKED, (checked(name) for (name, _) in forms)...)
        compiled(sources; flags = portable ? ["-fno-exceptions", "-Wall", "-Werror"] : ["-Wall"]) do symbol
            @testset "$name" for (name, spec) in forms
                native, fn = prepare(spec; want = :result), symbol(portable ? name : Symbol(:checked_, name))
                for (x, n, k) in CASES
                    expected = try native(copy(x), n, k) catch err; err end
                    status, value = entry(fn, x, n, k)
                    same = expected isa Exception ? status == status_of(expected) :
                        status == 0 && length(value) == length(expected) && all(isapprox.(value, expected; rtol = 1e-14, atol = 1e-15))
                    same || @info "C++ and native differ" runtime name n k expected status value
                    @test same
                    # The exception runtime prints the names as Julia does.
                    if !portable && (expected isa ErrorException ||
                                     name in AUTHORED && expected isa Union{ArgumentError,DimensionMismatch})
                        @test unsafe_string(ccall(symbol(:rk_message), Cstring, ())) == expected.msg
                    end
                end
            end
        end
    end
end

end # module
