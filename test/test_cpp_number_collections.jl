module CppNumberCollectionTests

# A number is a one-entry collection in Julia: `length(x) == 1` and
# `x[1] === x` (Base's `number.jl`). `cpp_source` read it as an array, and the
# emitted C++ did not compile: "no matching function for call to
# 'length(double&)'" and "'at(double&, int64_t)'" (snag
# `cpp-number-lengt-21bd5dba`). A program generated without its data reads
# `max(length(lo[i]), length(loc[i]), 1)` whether `lo[i]` is a number or a
# vector, as BayesianRegressionModels' plate cells do. Each compiled entry is
# compared with the native kernel, in both runtimes. The gradient check runs
# where `RK_CPP_ENZYME_PLUGIN` names an LLVM 21 Enzyme plugin.
using ReactiveKernels, Test, Libdl
using ReactiveKernels: cpp_source, CppEmissionError

# The snag's two kernels.
@kernel number_length(x::Float64, v::Vector{Float64}) = y = max(length(x), length(v), 1)
@kernel number_index(x::Float64) = y = x[1]
# An index that is an input: 1, or Julia's BoundsError.
@kernel number_at(x::Float64, i::Int64, j::Int64) = y = x[i] + 2.0 * x[i, j] + 4.0 * x[end, j]
# `x[]`, `begin`, `end` and the ends, of an expression as of a name.
@kernel number_ends(x::Float64, k::Int64) = begin
    y = begin
        z = 3.0 * x
        x[] + 10.0 * z[end] + 100.0 * first(x * z) + 1000.0 * last(z) + 1.0e4 * copy(x)[begin] +
            1.0e5 * (k + 1)[1]
    end
end
# The extents, each as a digit, and a dimension that is an input.
@kernel number_extents(x::Float64, k::Int64, d::Int64) = begin
    y = length(k) + 10 * lastindex(x) + 100 * firstindex(x) + 1000 * length(size(x)) +
        10_000 * size(x, d) + 100_000 * length(axes(x, d)) + 1_000_000 * lastindex(x, d) +
        (isempty(x) ? 20_000_000 : 10_000_000)
end
@kernel number_positions(x::Float64) = begin
    y = begin
        s = 0.0
        for i in eachindex(x)
            s += x[i] * i
        end
        s
    end
end
# Reductions and loops over the one entry.
@kernel number_sums(x::Float64, k::Int32, b::Bool) = begin
    y = sum(x) + 10.0 * prod(x) + 100.0 * sum(abs2, x) + 1000.0 * sum(x; init = 0.5) + 1.0e4 * prod(abs, 2.0 * x) +
        1.0e5 * sum(k) + 1.0e6 * sum(b)
end
@kernel number_loop(x::Float64) = begin
    y = begin
        s = 1.0
        for e in 2.0 * x
            e < 0.0 && continue
            s += e
        end
        for e in x
            s = s * e
            break
        end
        s + sum(3.0 * e for e in x) + 10.0 * sum(e * k for e in x for k in 1:3; init = 0.5)
    end
end
# Small integers and `Bool` sum as `Int`, as Julia's do.
@kernel number_sum_types(k::Int32, b::Bool) = y = sum(k) + sum(b)
# A cell that broadcasts a bound, one number or one vector per cell, over its
# entries: the same source for both, as the snag's generated program has it.
@traceable function entry_or_number(value, k)
    length(value) == 1 ? value[1] : value[k]
end
@traceable function cell_total(lo, loc)
    s = 0.0
    for k in 1:max(length(lo), length(loc), 1)
        s += entry_or_number(lo, k) * k + 10.0 * entry_or_number(loc, k)
    end
    s
end
@kernel number_cells(lo::Vector{Float64}, loc::Vector{Float64}, rows::Vector{Int64}) = begin
    cells = plate(rows) do i
        cell_total(lo[i], loc) + cell_total(loc, lo[i]) + cell_total(lo[i], lo[i])
    end
    y = sum(cells)
end
# The operand is evaluated though its value is not read, so an index out of
# range is still an error.
@kernel number_checked(v::Vector{Float64}, i::Int64) = y = length(v[i]) + 10 * size(v[i], 1)
@kernel number_types(a::Float32, b::Int32, c::Bool) = begin
    y = a[1] + b[1] + (c[1] ? 100 : 0) + length(a) + length(b) + length(c)
end
# The loss of a gradient entry.
@kernel number_loss(q::Vector{Float64}, v::Vector{Float64}) = begin
    y = begin
        s = 0.0
        for k in 1:max(length(q[1]), length(v))
            s += q[1][1] * v[k] + last(q[2])^2
        end
        s + sum(abs2, q[1])
    end
end

# Julia has no method for these (`MethodError`).
@kernel number_slice(x::Float64) = y = sum(x[1:1])
@kernel number_colon(x::Float64) = y = sum(x[:])

const ENTRIES = (
    (number_length, :number_length, (Float64, Vector{Float64}), Int64),
    (number_index, :number_index, (Float64,), Float64),
    (number_at, :number_at, (Float64, Int64, Int64), Float64),
    (number_ends, :number_ends, (Float64, Int64), Float64),
    (number_extents, :number_extents, (Float64, Int64, Int64), Int64),
    (number_positions, :number_positions, (Float64,), Float64),
    (number_sums, :number_sums, (Float64, Int32, Bool), Float64),
    (number_loop, :number_loop, (Float64,), Float64),
    (number_sum_types, :number_sum_types, (Int32, Bool), Int64),
    (number_cells, :number_cells, (Vector{Float64}, Vector{Float64}, Vector{Int64}), Float64),
    (number_checked, :number_checked, (Vector{Float64}, Int64), Int64),
    (number_types, :number_types, (Float32, Int32, Bool), Float32),
)
ctype(T) = T === Float64 ? "double" : T === Float32 ? "float" : T === Bool ? "bool" : lowercase(string(T)) * "_t"

# The exception runtime's bounds error as the portable runtime's status.
function checked_wrapper(name, inputs, output)
    params, args = String[], String[]
    for (k, T) in enumerate(inputs)
        if T <: Vector
            append!(params, ["const $(ctype(eltype(T)))* x$k", "int64_t n$k"])
            append!(args, ["x$k", "n$k"])
        else
            push!(params, "$(ctype(T)) x$k")
            push!(args, "x$k")
        end
    end
    push!(params, "$(ctype(output))* out")
    """
    extern "C" int checked_$name($(join(params, ", "))) {
      try { *out = $name($(join(args, ", "))); return 0; }
      catch (const std::out_of_range&) { return 3; }
      catch (...) { return 99; }
    }
    """
end

# `call(Val(name), fn, args...)` gives `(status, value)`. ccall's types must be
# literal, so each signature gets its own method.
for (_, name, inputs, output) in ENTRIES
    params = [Symbol(:x, k) for k in eachindex(inputs)]
    types, args = Any[], Any[]
    for (x, T) in zip(params, inputs)
        if T <: Vector
            append!(types, [:(Ptr{$(eltype(T))}), :Int64])
            append!(args, [x, :(length($x))])
        else
            push!(types, T)
            push!(args, x)
        end
    end
    @eval function call(::Val{$(QuoteNode(name))}, fn, $(params...))
        out = Ref{$output}(-1)
        status = ccall(fn, Cint, ($(types...), Ref{$output}), $(args...), out)
        status, out[]
    end
end

const PREPARED = IdDict{Any,Any}()
native(spec, args...) = get!(() -> prepare(spec; want = :y), PREPARED, spec)(args...)
function check(fn, spec, name, args...)
    expected = try
        native(spec, args...)
    catch err
        err isa BoundsError || rethrow()
        err
    end
    status, value = call(Val(name), fn, args...)
    # A failed portable call leaves its output as it was.
    ok = expected isa BoundsError ? status == 3 && value == -1 :
         status == 0 && typeof(value) === typeof(expected) && isapprox(value, expected; rtol = 1e-14)
    ok || @info "C++ and native differ" name args expected status value
    @test ok
end

@testset "cpp_source: a number as a one-entry collection" begin
    for spec in (number_slice, number_colon), runtime in (:exceptions, :portable)
        @test_throws CppEmissionError cpp_source(spec; want = :y, runtime)
    end
    # A read at a literal 1 is the number itself, with no check of its index.
    for runtime in (:exceptions, :portable)
        @test !occursin("number_index !=", cpp_source(number_index; want = :y, name = :read_one, runtime))
    end
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for the numerical checks"
        return
    end
    @testset "$runtime" for runtime in (:exceptions, :portable)
        sources = [cpp_source(spec; want = :y, name, runtime) for (spec, name, _, _) in ENTRIES]
        if runtime === :exceptions
            push!(sources, "#include <stdexcept>\n")
            append!(sources, checked_wrapper(name, inputs, output) for (_, name, inputs, output) in ENTRIES)
        end
        mktempdir() do dir
            source, library = joinpath(dir, "numbers.cpp"), joinpath(dir, "numbers." * Libdl.dlext)
            write(source, join(sources, "\n"))
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            log = joinpath(dir, "warnings.txt")
            run(pipeline(`$compiler -std=c++17 -O1 -Wall -Wextra -fPIC -shared $flags $source -o $library`;
                         stderr = log))
            @test read(log, String) == ""
            handle = Libdl.dlopen(library)
            try
                checked(name, spec, args...) = check(Libdl.dlsym(handle,
                    runtime === :portable ? name : Symbol(:checked_, name)), spec, name, args...)
                for n in (0, 1, 3, 17)
                    checked(:number_length, number_length, 2.0, ones(n))
                end
                for x in (2.5, -0.75)
                    checked(:number_index, number_index, x)
                    checked(:number_positions, number_positions, x)
                    checked(:number_ends, number_ends, x, 4)
                    checked(:number_loop, number_loop, x)
                    checked(:number_sums, number_sums, x, Int32(3), true)
                    for i in (0, 1, 2), j in (-1, 1, 2)
                        checked(:number_at, number_at, x, i, j)
                    end
                    for d in (0, 1, 2, 5)
                        checked(:number_extents, number_extents, x, 7, d)
                    end
                end
                # One compiled program for every length: the extents are data.
                lo = [0.5, -1.0, 2.0]
                for loc in (Float64[], [3.0], [1.0, -2.0, 0.25, 4.0]), rows in (Int64[], [2], [3, 1, 1, 2], [1, 4])
                    checked(:number_cells, number_cells, lo, loc, rows)
                end
                for i in (0, 1, 3, 4)
                    checked(:number_checked, number_checked, lo, i)
                end
                for c in (false, true)
                    checked(:number_types, number_types, 1.5f0, Int32(3), c)
                    checked(:number_sum_types, number_sum_types, typemax(Int32), c)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "cpp_source: static Enzyme reverse through reads of a number" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        return
    end
    source = cpp_source(number_loss; want = :y, name = :number_loss, runtime = :portable, gradient = :q)
    mktempdir() do dir
        file, ll, ell, bc = (joinpath(dir, "number_loss" * ext) for ext in (".cpp", ".ll", ".e.ll", ".bc"))
        write(file, source)
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
        run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
        run(`$opt -passes=default\<O2\> $ell -o $bc`)
        library = joinpath(dir, "number_loss." * Libdl.dlext)
        run(`$clang -shared -fPIC $bc -o $library`)
        handle = Libdl.dlopen(library)
        try
            gradient = Libdl.dlsym(handle, :number_loss_gradient)
            for v in ([2.0], [1.0, -3.0, 0.5]), q in ([0.7, 1.3], [-1.5, 0.25])
                value, dq = Ref(NaN), fill(NaN, 2)
                @test ccall(gradient, Cint, (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}),
                            q, 2, v, length(v), value, dq) == 0
                @test value[] ≈ native(number_loss, q, v)
                # The closed form, an independent reference.
                @test dq ≈ [sum(v) + 2 * q[1], 2 * length(v) * q[2]]
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end
