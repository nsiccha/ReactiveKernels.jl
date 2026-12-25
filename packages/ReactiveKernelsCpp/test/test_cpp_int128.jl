module CppInt128Tests
# Julia's Int128 is translated as an internal C++ scalar (`rk_cpp::int128`):
# a local, an operand and a called function's argument or result, never an
# entry input, output, array element or table entry. A model widens to it so
# that the range of its labels cannot overflow, as a dense label table's check
# does, and converts back with a checked `Int(x)` (snag
# `cpp-source-ismis-3a1d029b`).
#
# Emitted sources compile without a warning under -Wall -pedantic with GCC and
# Clang (`test_cpp_warnings.jl`): `__int128` is an extension, declared with
# `__extension__`. Its product is formed from 64-bit products, because on
# wasm32 a 128-bit one calls compiler-rt's `__multi3`, which a link against
# wasi-libc alone lacks (the WebAssembly items of `test_cpp_fft.jl`).

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source, cpp_entry, CppEmissionError

# Whether `labels` span few enough values for a dense table. The range is
# formed in Int128, where `typemax(Int) - typemin(Int) + 1` does not wrap.
@traceable dense_labels(labels) = !isempty(labels) &&
    Int128(maximum(labels)) - Int128(minimum(labels)) + 1 <= 4 * length(labels) + 64
# The dense table, `k` at the offset of `labels[k]`. Its length is the
# checked `Int` of the range: an InexactError where the range has no Int.
@traceable function label_table(labels)
    lo = minimum(labels)
    table = zeros(Int, Int(Int128(maximum(labels)) - Int128(lo) + 1))
    for k in eachindex(labels)
        table[Int(Int128(labels[k]) - Int128(lo)) + 1] = k
    end
    table
end
@kernel label_check(labels::Vector{Int}) = begin
    dense = dense_labels(labels)
end
@kernel label_positions(labels::Vector{Int}) = begin
    positions = label_table(labels)
end

# Every 128-bit operation on Int64, UInt64, Int32 and Bool operands, observed
# through comparisons and checked conversions of values an Int64 holds. The
# first entry is -1 exactly when each product keeps all 128 bits.
@kernel wide_arithmetic(a::Int64, b::Int64, c::UInt64, d::Int32) = begin
    values = begin
        x = Int128(a)
        y = Int128(b)
        p = x * y
        [Int(p - (x - 1) * (y - 1) - x - y),
         Int(p < c * x), Int(p >= -p), Int(p == y * x), Int(p != x * x), Int(p <= c),
         Int(-x - c + d + true + 3 * x - 2 * x + c - d),
         Int(abs(x) - abs(-x)), Int(max(x, y) - min(x, y) >= 0),
         Int((x & y) + (x | y) - x - y), Int(xor(x, c) == xor(c, x)),
         Int(x * y * y - p * y), Int(x + y + c + d - c - d - y)]
    end
end
# Twice 2^127, the largest Int128 plus one, wraps to zero, as Julia's does;
# its literal is beyond Int64.
@kernel wide_literal(a::Int64) = begin
    wrapped = Int(Int128(a) + 170141183460469231731687303715884105727 + 1 +
                  170141183460469231731687303715884105727 + 1)
end
# Checked narrowing: Julia's InexactError outside the target type.
@kernel narrow_int64(a::Int64, b::Int64) = begin narrowed = Int(Int128(a) - Int128(b)) end
@kernel narrow_int32(a::Int64, b::Int64) = begin narrowed = Int32(Int128(a) - Int128(b)) end
@kernel narrow_uint64(a::Int64, b::Int64) = begin narrowed = UInt64(Int128(a) + Int128(b)) end
@kernel narrow_uint32(a::Int64, b::Int64) = begin narrowed = UInt32(Int128(a) + Int128(b)) end
@kernel narrow_bool(a::Int64, b::Int64) = begin narrowed = Bool(Int128(a) - Int128(b)) end
const NARROWING = ((narrow_int64, :narrow_int64, "int64_t", Int64),
                   (narrow_int32, :narrow_int32, "int32_t", Int32),
                   (narrow_uint64, :narrow_uint64, "uint64_t", UInt64),
                   (narrow_uint32, :narrow_uint32, "uint32_t", UInt32),
                   (narrow_bool, :narrow_bool, "bool", Bool))

# What Int128 does not translate to.
@kernel wide_input(x::Int128) = begin y = Int(x) end
@kernel wide_output(a::Int64) = begin y = Int128(a) end
@kernel wide_array(a::Int64) = begin y = Int(first(fill(Int128(a), 2))) end
@kernel wide_table(a::Int64) = begin
    y = begin
        d = Dict{Int128,Int}()
        d[Int128(a)] = 1
        length(d)
    end
end
@kernel wide_float(a::Int64, x::Float64) = begin y = Int128(a) < x end
@kernel wide_division(a::Int64) = begin y = Int(div(Int128(a), 2)) end

const LABELS = ([1, 2, 3], [5, -2, 9, 0], [typemin(Int)], [typemax(Int)],
                [typemin(Int), typemax(Int)], [typemax(Int), typemin(Int), 0],
                [-3, 68], [-3, 69], [0, 71], Int[], [typemax(Int) - 2, typemax(Int)],
                [typemin(Int), typemin(Int) + 3])
const NUMBERS = (0, 1, -1, 7, -12, Int64(typemax(Int32)), Int64(typemin(Int32)), 2^40 + 3,
                 typemax(Int), typemin(Int), typemax(Int) - 5, typemin(Int) + 9)
const UNSIGNED = (UInt64(0), UInt64(5), typemax(UInt64), UInt64(2)^63)
const SMALL = (Int32(0), Int32(-4), typemax(Int32), typemin(Int32))

# Each distinct C++ compiler of the host among these names.
function compilers()
    found = Dict{String,String}()
    for name in ("c++", "clang++")
        path = Sys.which(name)
        path === nothing || get!(found, realpath(path), path)
    end
    sort!(collect(values(found)))
end

# The native value, or `nothing` where Julia raises the InexactError.
const PREPARED = Dict{Any,Any}()
function native(spec, want, args...)
    try
        get!(() -> prepare(spec; want), PREPARED, (spec, want))(args...)
    catch err
        err isa InexactError || rethrow()
        nothing
    end
end

# The exceptions runtime throws `std::domain_error` for the InexactError;
# these wrappers return status 7 for it, as the portable runtime does.
checked(name, parameters, arguments, output) = """
extern "C" int checked_$name($parameters, $output) {
  try { $(startswith(output, "int64_t* out, int64_t capacity") ? "*n = $name($arguments, out, capacity)" :
          "*out = $name($arguments)"); return 0; }
  catch (const std::domain_error&) { return 7; }
}
"""
const VECTOR_OUTPUT = "int64_t* out, int64_t capacity, int64_t* n"
const CHECKED = join([
    checked(:label_check, "const int64_t* data, int64_t size", "data, size", "bool* out"),
    checked(:label_positions, "const int64_t* data, int64_t size", "data, size", VECTOR_OUTPUT),
    checked(:wide_arithmetic, "int64_t a, int64_t b, uint64_t c, int32_t d", "a, b, c, d", VECTOR_OUTPUT),
    checked(:wide_literal, "int64_t a", "a", "int64_t* out"),
    (checked(name, "int64_t a, int64_t b", "a, b", "$ctype* out") for (_, name, ctype, _) in NARROWING)...])
const ENTRIES = ((label_check, :dense, :label_check), (label_positions, :positions, :label_positions),
                 (wide_arithmetic, :values, :wide_arithmetic), (wide_literal, :wrapped, :wide_literal),
                 ((spec, :narrowed, name) for (spec, name, _, _) in NARROWING)...)

function translation(runtime)
    source = join((cpp_source(spec; want, name, runtime) for (spec, want, name) in ENTRIES), "\n")
    runtime === :exceptions ? source * CHECKED : source
end

# The status and value of one call, through the exceptions runtime's wrapper
# or the portable runtime's own status.
# `ccall` takes a literal tuple of argument types, one signature each.
function labels_call(fn, labels, ::Type{Bool})
    out = Ref(false)
    status = ccall(fn, Cint, (Ptr{Int64}, Int64, Ref{Bool}), labels, length(labels), out)
    status, status == 0 ? out[] : nothing
end
function labels_call(fn, labels, ::Type{Vector})
    out, n = fill(-77, 128), Ref{Int64}(-1)
    status = ccall(fn, Cint, (Ptr{Int64}, Int64, Ptr{Int64}, Int64, Ref{Int64}),
                   labels, length(labels), out, length(out), n)
    status, status == 0 ? out[1:n[]] : nothing
end
function arithmetic_call(fn, a, b, c, d)
    out, n = fill(-77, 128), Ref{Int64}(-1)
    status = ccall(fn, Cint, (Int64, Int64, UInt64, Int32, Ptr{Int64}, Int64, Ref{Int64}),
                   a, b, c, d, out, length(out), n)
    status, status == 0 ? out[1:n[]] : nothing
end
function literal_call(fn, a)
    out = Ref{Int64}(-77)
    status = ccall(fn, Cint, (Int64, Ref{Int64}), a, out)
    status, status == 0 ? out[] : nothing
end
# The narrowed value is written through an untyped pointer into a buffer of
# its own type.
function narrowing_call(fn, a, b, ::Type{T}) where {T}
    out = zeros(T, 1)
    status = GC.@preserve out ccall(fn, Cint, (Int64, Int64, Ptr{Cvoid}), a, b, pointer(out))
    status, status == 0 ? out[1] : nothing
end

function agrees(status, value, expected)
    expected === nothing && return status == 7
    status == 0 && value == expected
end

@testset "Int128 as an internal C++ scalar" begin
    @testset "native results" begin
        @test prepare(label_check; want = :dense)([typemin(Int), typemax(Int)]) == false
        @test prepare(label_check; want = :dense)([5, -2, 9, 0]) == true
        @test native(label_positions, :positions, [typemin(Int), typemax(Int)]) === nothing
        @test native(label_positions, :positions, [5, -2, 9, 0]) == [2, 0, 4, 0, 0, 0, 0, 1, 0, 0, 0, 3]
        @test native(wide_arithmetic, :values, typemax(Int), typemin(Int), UInt64(3), Int32(-4))[1] == -1
        @test native(wide_literal, :wrapped, 5) == 5
        @test native(narrow_int64, :narrowed, typemax(Int), -1) === nothing
        @test native(narrow_uint64, :narrowed, typemax(Int), typemax(Int)) === UInt64(2)^64 - 2
        @test native(narrow_bool, :narrowed, 1, 0) === true
    end

    @testset "translation" begin
        for runtime in (:exceptions, :portable)
            source = translation(runtime)
            @test occursin("__extension__ typedef __int128 int128;", source)
            @test count("#define REACTIVEKERNELS_CPP_INT128_HPP", source) == length(ENTRIES)
            @test occursin("rk_cpp::multiply_int128(", source)
            @test occursin("rk_cpp::convert_int128<int64_t>(", source)
            # The data-dependent fill keeps its loop.
            @test occursin(r"for \(", cpp_source(label_positions; want = :positions, runtime))
        end
        @test occursin("rk_cpp::convert_int128<int64_t>(rk_context, ",
                       cpp_source(narrow_int64; want = :narrowed, runtime = :portable))
    end

    @testset "refusals" begin
        for runtime in (:exceptions, :portable)
            @test_throws r"`x` of type Int128 does not cross the entry ABI" cpp_source(wide_input; want = :y, runtime)
            @test_throws r"`y` of type Int128 does not cross the entry ABI" cpp_source(wide_output; want = :y, runtime)
            @test_throws r"Int128 is translated as a scalar local" cpp_source(wide_array; want = :y, runtime)
            @test_throws r"Int128 is translated as a scalar local" cpp_source(wide_table; want = :y, runtime)
            @test_throws r"an Int128 operand is translated beside" cpp_source(wide_float; want = :y, runtime)
            @test_throws CppEmissionError cpp_source(wide_division; want = :y, runtime)
        end
        @test_throws r"`x` of type Int128 does not cross the entry ABI" cpp_entry(wide_input; want = :y)
    end

    available = compilers()
    if isempty(available)
        @test_skip "a C++17 compiler is needed to compile the emitted sources"
        return
    end
    for runtime in (:exceptions, :portable), compiler in available
        @testset "$runtime runtime, $(basename(compiler))" begin
            mktempdir() do dir
                file = joinpath(dir, "int128.cpp")
                library = joinpath(dir, "int128." * Libdl.dlext)
                write(file, translation(runtime))
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                log = joinpath(dir, "int128.log")
                compiled = success(pipeline(
                    `$compiler -std=c++17 -O2 -fPIC -shared -Wall -pedantic -Werror $flags $file -o $library`;
                    stdout = log, stderr = log))
                compiled || println(compiler, ":\n", read(log, String))
                @test compiled
                compiled || return
                handle = Libdl.dlopen(library)
                try
                    symbol(name) = Libdl.dlsym(handle, runtime === :portable ? name : Symbol(:checked_, name))
                    for labels in LABELS
                        status, value = labels_call(symbol(:label_check), labels, Bool)
                        @test agrees(status, value, native(label_check, :dense, labels))
                        isempty(labels) && continue
                        status, value = labels_call(symbol(:label_positions), labels, Vector)
                        @test agrees(status, value, native(label_positions, :positions, labels))
                    end
                    for a in NUMBERS, b in NUMBERS
                        for c in UNSIGNED, d in SMALL
                            status, value = arithmetic_call(symbol(:wide_arithmetic), a, b, c, d)
                            @test agrees(status, value, native(wide_arithmetic, :values, a, b, c, d))
                        end
                        for (spec, name, _, T) in NARROWING
                            status, value = narrowing_call(symbol(name), a, b, T)
                            @test agrees(status, value, native(spec, :narrowed, a, b))
                        end
                    end
                    for a in NUMBERS
                        status, value = literal_call(symbol(:wide_literal), a)
                        @test agrees(status, value, native(wide_literal, :wrapped, a))
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

end
