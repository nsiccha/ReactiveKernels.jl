module CppFirstLastTests

# `first(v, n)` and `last(v, n)` of a vector in `cpp_source`, both runtimes
# (src/cpp_base_operations.jl): the first or last `min(n, length(v))`
# entries in a fresh vector, and Julia's ArgumentError for a negative `n`,
# status 1 in the portable runtime. BayesianRegressionModels' intrinsic
# second-order walk takes `first(transformed, n)` and
# `last(differences, n - 2)` with `n` the data's length; `cpp_source` refused
# the call ("call to `first` with types Any[Vector{Float64}, Int64] has no C++
# translation"). The JAX counterpart is test_jax_first_last.jl. Each compiled
# entry is compared with the native kernel on the same inputs. The gradient
# checks run where `RK_CPP_ENZYME_PLUGIN` names an LLVM 21 Enzyme plugin, as
# in test_cpp_gradient_entry.jl; they pass with the plugin of dogfood
# libEnzyme `d4ea6e59` (LLVM 21.1.8).

using ReactiveKernels, Test, Libdl
using ReactiveKernels: cpp_source

# The walk's shape: a vector one longer than the data, its first `n`
# entries, and the last `n - 2` of those, with `n` the data's length.
@kernel fl_leading(x::Vector{Float64}, steps::Vector{Float64}) = begin
    n = length(steps)
    d = first(x, n)
    r = last(d, n - 2)
    total = sum(abs2, d) + 3.0 * sum(r) + last(x)
end
# A count that is an input.
@kernel fl_counted(x::Vector{Float64}, n::Int64) = begin
    total = sum(abs2, first(x, n)) + 2.0 * sum(last(x, n))
end
# The entries themselves, as the result.
@kernel fl_heads(x::Vector{Float64}, n::Int64) = begin
    y = first(x, n)
end
@kernel fl_tails(x::Vector{Float64}, n::Int64) = begin
    y = last(x, n)
end
# The ends of an integer table, as indices.
@kernel fl_table(u::Vector{Float64}, table::Vector{Int64}) = begin
    total = sum(u[first(table, 2)]) + 2.0 * sum(u[last(table, 2)])
end
# A count per plate cell.
@kernel fl_cells(x::Vector{Float64}, counts::Vector{Int64}) = begin
    lp = plate(counts, Ref(x)) do k, v
        sum(last(v, k)) + 10.0 * sum(first(v, k))
    end
    total = sum(lp)
end
# The leading entries of each ragged row, at most its own length (a nested
# input: the portable runtime's record ABI).
@kernel fl_rows(x::Vector{Vector{Float64}}) = begin
    lp = plate(x) do row
        sum(first(row, 2)) + 10.0 * sum(last(row, 1))
    end
    total = sum(lp)
end
# Not translated yet: a range keeps its type in Julia, and a matrix gives its
# leading entries in column-major order.
@kernel fl_matrix(A::Matrix{Float64}) = begin
    total = sum(first(A, 2))
end
@kernel fl_range(n::Int64) = begin
    total = sum(first(1:n, 2))
end

# The gradient of `fl_leading` by `x` for `n` steps (`n >= 2`): `d` is the
# first `m = min(n, length(x))` entries and `r` the last `min(n - 2, m)` of
# them; entries past `m` reach only `last(x)`.
function leading_slope(x, n)
    m = min(n, length(x))
    g = zeros(length(x))
    g[1:m] .= 2 .* x[1:m]
    g[(m - min(n - 2, m) + 1):m] .+= 3.0
    g[end] += 1.0
    g
end
counted_slope(x, n) = [2 * x[k] * (k <= n) + 2.0 * (k > length(x) - n) for k in eachindex(x)]

# (kernel, C name, input types, output type).
const ENTRIES = (
    (fl_leading, :fl_leading, (Vector{Float64}, Vector{Float64}), Float64),
    (fl_counted, :fl_counted, (Vector{Float64}, Int64), Float64),
    (fl_heads, :fl_heads, (Vector{Float64}, Int64), Vector{Float64}),
    (fl_tails, :fl_tails, (Vector{Float64}, Int64), Vector{Float64}),
    (fl_table, :fl_table, (Vector{Float64}, Vector{Int64}), Float64),
    (fl_cells, :fl_cells, (Vector{Float64}, Vector{Int64}), Float64),
)
want(T) = T <: Vector ? :y : :total
ctype(T) = T === Float64 ? "double" : lowercase(string(T)) * "_t"

# The exception runtime's errors as statuses, so that both runtimes report one.
const CHECKED_RUNTIME = raw"""
#include <stdexcept>
template<class F> int rk_checked(F f) {
  try { f(); return 0; }
  catch (const std::invalid_argument&) { return 1; }
  catch (const std::out_of_range&) { return 3; }
  catch (...) { return 99; }
}
"""
function checked_wrapper(name, inputs, output)
    params, args = String[], String[]
    for (k, T) in enumerate(inputs)
        if T <: Vector
            append!(params, ["const $(ctype(eltype(T)))* x$k", "int64_t n$k"])
            append!(args, ["x$k", "n$k"])
        else
            push!(params, "$(ctype(T)) x$k"); push!(args, "x$k")
        end
    end
    if output <: Vector
        E = ctype(eltype(output))
        append!(params, ["$E* out", "int64_t capacity", "int64_t* count"])
        call = "*count = $name($(join([args; "out"; "capacity"], ", ")));"
    else
        push!(params, "$(ctype(output))* out")
        call = "*out = $name($(join(args, ", ")));"
    end
    "extern \"C\" int checked_$name($(join(params, ", "))) {\n  return rk_checked([&] { $call });\n}\n"
end

# `call(Val(name), fn, args...)` gives `(status, value)`: the value is
# `nothing` unless the status is 0. ccall's types must be literal, so each
# signature gets its own method.
for (_, name, inputs, output) in ENTRIES
    params = [Symbol(:x, k) for k in eachindex(inputs)]
    types, args = Any[], Any[]
    for (x, T) in zip(params, inputs)
        if T <: Vector
            append!(types, [:(Ptr{$(eltype(T))}), :Int64]); append!(args, [x, :(length($x))])
        else
            push!(types, T); push!(args, x)
        end
    end
    body = if output <: Vector
        E = eltype(output)
        quote
            out, count = Vector{$E}(undef, 64), Ref(Int64(-1))
            status = ccall(fn, Cint, ($(types...), Ptr{$E}, Int64, Ref{Int64}), $(args...), out, 64, count)
            status, status == 0 ? out[1:count[]] : nothing
        end
    else
        quote
            out = Ref{$output}(NaN)
            status = ccall(fn, Cint, ($(types...), Ref{$output}), $(args...), out)
            status, status == 0 ? out[] : nothing
        end
    end
    @eval call(::Val{$(QuoteNode(name))}, fn, $(params...)) = $body
end

const PREPARED = IdDict{Any,Any}()
native(spec, out, args...) = get!(() -> prepare(spec; want = out), PREPARED, spec)(args...)
function expected_of(spec, out, args...)
    try
        native(spec, out, args...)
    catch err
        err isa Union{ArgumentError,BoundsError} || rethrow()
        err
    end
end
status_of(err) = err isa ArgumentError ? 1 : err isa BoundsError ? 3 : error("unexpected $err")
agrees(a, b) = b isa AbstractFloat ? isapprox(a, b; rtol = 1e-14) :
    b isa AbstractVector ? (typeof(a) === typeof(b) && a == b) : isequal(a, b)

function check(fn, spec, name, output, args...)
    expected = expected_of(spec, want(output), args...)
    status, value = call(Val(name), fn, args...)
    ok = expected isa Exception ? status == status_of(expected) :
        status == 0 && agrees(value, expected)
    ok || @info "C++ and native differ" name args expected status value
    @test ok
end

const XS = ([0.5, -1.0, 2.0, 0.25, 1.5, -0.75], [0.1 * k for k in 1:31], [1.0, 2.0], [-3.0], Float64[])
const COUNTS = (-2, -1, 0, 1, 2, 3, 5, 6, 7, 40)

@testset "cpp_source: first(v, n) and last(v, n)" begin
    # The count's check is Julia's, with Julia's message.
    @test occursin("Number of elements must be nonnegative",
                   cpp_source(fl_counted; want = :total, name = :fl_counted))
    @test_throws r"`first\(v, n\)` of a Matrix\{Float64\} is not translated yet" cpp_source(
        fl_matrix; want = :total, runtime = :portable)
    @test_throws r"`first\(v, n\)` of a UnitRange\{Int64\} is not translated yet" cpp_source(fl_range; want = :total)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for the numerical checks"
        return
    end
    for runtime in (:exceptions, :portable)
        sources = [cpp_source(spec; want = want(output), name, runtime) for (spec, name, _, output) in ENTRIES]
        runtime === :exceptions &&
            push!(sources, CHECKED_RUNTIME, (checked_wrapper(name, inputs, output) for (_, name, inputs, output) in ENTRIES)...)
        mktempdir() do dir
            source, library = joinpath(dir, "first_last.cpp"), joinpath(dir, "first_last." * Libdl.dlext)
            write(source, join(sources, "\n"))
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            log = joinpath(dir, "warnings.txt")
            run(pipeline(`$compiler -std=c++17 -O1 -Wall -Wextra -fPIC -shared $flags $source -o $library`;
                         stderr = log))
            @test read(log, String) == ""
            handle = Libdl.dlopen(library)
            try
                fn(name) = Libdl.dlsym(handle, runtime === :portable ? name : Symbol(:checked_, name))
                @testset "$runtime" begin
                    for x in XS
                        # `n = length(steps)`, and `n - 2` of it: a negative
                        # count for fewer than two steps.
                        for m in 0:length(x) + 2
                            check(fn(:fl_leading), fl_leading, :fl_leading, Float64, x, ones(m))
                        end
                        for n in COUNTS
                            check(fn(:fl_counted), fl_counted, :fl_counted, Float64, x, n)
                            check(fn(:fl_heads), fl_heads, :fl_heads, Vector{Float64}, x, n)
                            check(fn(:fl_tails), fl_tails, :fl_tails, Vector{Float64}, x, n)
                        end
                        for counts in (Int64[], [0, 1, 2], [length(x), 7, 3], [2, -1, 1])
                            check(fn(:fl_cells), fl_cells, :fl_cells, Float64, x, counts)
                        end
                    end
                    u = [1.0, 2.0, 4.0, 8.0, 16.0]
                    # An index out of range is Julia's BoundsError, status 3.
                    for table in ([5, 1, 3], [2, 4], [3], Int64[], [5, 6, 1])
                        check(fn(:fl_table), fl_table, :fl_table, Float64, u, table)
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# The portable runtime's record ABI for a nested input.
struct VectorRecord{T}
    data::Ptr{T}
    length::Int64
end
record(a::Vector) = VectorRecord(pointer(a), Int64(length(a)))

@testset "cpp_source: first(row, n) of ragged rows counts each row's own length" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for the numerical checks"
        return
    end
    native_rows = prepare(fl_rows; want = :total)
    mktempdir() do dir
        source, library = joinpath(dir, "rows.cpp"), joinpath(dir, "rows." * Libdl.dlext)
        write(source, cpp_source(fl_rows; want = :total, name = :fl_rows, runtime = :portable))
        run(`$compiler -std=c++17 -O1 -Wall -Wextra -Werror -fno-exceptions -fPIC -shared $source -o $library`)
        handle = Libdl.dlopen(library)
        try
            entry = Libdl.dlsym(handle, :fl_rows)
            for rows in ([[1.0, 2.0, 3.0], [4.0], [5.0, 6.0], Float64[]], [Float64[]], Vector{Float64}[],
                         [collect(1.0:9.0), [0.5]])
                inner = record.(rows)
                out = Ref(NaN)
                status = GC.@preserve rows inner ccall(entry, Cint, (Ref{VectorRecord{VectorRecord{Float64}}},
                                                                      Ref{Float64}), record(inner), out)
                @test status == 0
                @test out[] ≈ native_rows(rows)
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "cpp_source: the gradient through first(v, n) and last(v, n)" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
        return
    end
    source = cpp_source(fl_leading; want = :total, name = :fl_leading, runtime = :portable, gradient = :x) *
             cpp_source(fl_counted; want = :total, name = :fl_counted, runtime = :portable, gradient = :x)
    mktempdir() do dir
        file, ll, ell = (joinpath(dir, "grad" * ext) for ext in (".cpp", ".ll", ".e.ll"))
        write(file, source)
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
        log = joinpath(dir, "enzyme.log")
        ok = success(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`;
                              stderr = log))
        ok || error("static Enzyme failed:\n" * read(log, String))
        library = joinpath(dir, "grad." * Libdl.dlext)
        run(`$opt -passes=default\<O2\> $ell -o $(joinpath(dir, "grad.bc"))`)
        run(`$clang -shared -fPIC $(joinpath(dir, "grad.bc")) -o $library`)
        handle = Libdl.dlopen(library)
        try
            leading, counted = Libdl.dlsym(handle, :fl_leading_gradient), Libdl.dlsym(handle, :fl_counted_gradient)
            for x in ([0.5, -1.0, 2.0, 0.25, 1.5, -0.75], [0.1 * k for k in 1:31])
                for steps in (ones(length(x) - 1), ones(2), ones(length(x) + 3))
                    value, dx = Ref(NaN), fill(NaN, length(x))
                    @test ccall(leading, Cint, (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}),
                                x, length(x), steps, length(steps), value, dx) == 0
                    @test value[] ≈ native(fl_leading, :total, x, steps)
                    # `first(x, n)` past the length is the whole vector.
                    @test dx ≈ leading_slope(x, length(steps))
                end
                for n in (0, 3, length(x), length(x) + 4)
                    value, dx = Ref(NaN), fill(NaN, length(x))
                    @test ccall(counted, Cint, (Ptr{Float64}, Int64, Int64, Ref{Float64}, Ptr{Float64}),
                                x, length(x), n, value, dx) == 0
                    @test value[] ≈ native(fl_counted, :total, x, n)
                    @test dx ≈ counted_slope(x, min(n, length(x)))
                end
                # A negative count: Julia's ArgumentError, status 1, the value
                # unchanged and the gradient zero.
                value, dx = Ref(-1.0), fill(7.0, length(x))
                @test ccall(counted, Cint, (Ptr{Float64}, Int64, Int64, Ref{Float64}, Ptr{Float64}),
                            x, length(x), -1, value, dx) == 1
                @test value[] == -1.0 && all(iszero, dx)
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end
