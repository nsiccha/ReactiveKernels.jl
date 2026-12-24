module GetSourceTests

# `get(A, i, default)`, Base's read that is total over indices, and the bounds
# test it makes, `checkbounds(Bool, A, i...)`, in `cpp_source` and `js_source`
# modules (todo 0w7vfg3). Values are checked against the native kernels, and
# derivatives against their closed forms: an index outside an array reads
# nothing, so the array receives no cotangent and the default receives all of
# it. The compiled gradients run only when `RK_CPP_ENZYME_PLUGIN` names an
# LLVM 21 Enzyme plugin and clang++-21 and opt-21 are found.
using ReactiveKernels, Test, Libdl
import ReactiveKernelsJS
using ReactiveKernels: cpp_source, js_source, js_run, CppEmissionError, JSEmissionError

# One array, one index, one default.
@kernel entry(u::Vector{Float64}, i::Int, d::Float64) = begin
    value = get(u, i, d)
end
@kernel tuple_index(u::Vector{Float64}, i::Int, d::Float64) = begin
    value = get(u, (i,), d)
end
@kernel tested_read(u::Vector{Float64}, i::Int, d::Float64) = begin
    value = checkbounds(Bool, u, i) ? u[i] : d
end
# A default that is computed, and only where the index lies outside: `log`
# of a negative number is an error.
@kernel computed_default(u::Vector{Float64}, i::Int, d::Float64) = begin
    value = get(() -> log(d), u, i)
end
@kernel of_range(u::Vector{Float64}, i::Int, d::Float64) = begin
    value = d + get(2:length(u), i, -1)
end
@kernel of_flags(u::Vector{Float64}, i::Int, d::Float64) = begin
    value = get([x > 0.5 for x in u], i, true) ? d : 2.0 * d
end
# A matrix its author defined by `size` and `getindex`.
struct Shifted <: AbstractMatrix{Float64}
    values::Vector{Float64}
end
@traceable Base.size(A::Shifted) = (length(A.values), 1)
@traceable function Base.getindex(A::Shifted, i::Int, j::Int)
    checkbounds(A, i, j)
    A.values[i] + 10.0 * j
end
@kernel of_record(u::Vector{Float64}, i::Int, d::Float64) = begin
    A = Shifted(u)
    value = get(A, (i, 1), d) + (checkbounds(Bool, A, i, 1) ? 100.0 : 0.0)
end
const ENTRIES = (:entry, :tuple_index, :tested_read, :computed_default, :of_range, :of_flags)
const U = [0.25, 0.5, 4.0]
const ENTRY_CASES = [(u, i, d) for u in (U, Float64[]) for i in (2, 3, 1, 0, -1, 4, 400, typemin(Int), typemax(Int))
                     for d in (0.75,)]
const INSIDE = [(U, 3, -1.0)]   # no default is computed

# One index per axis, and one index in column-major order.
@kernel matrix_entries(x::Vector{Float64}, rows::Int, cols::Int, i::Int, j::Int, d::Float64) = begin
    A = reshape(x, rows, cols)
    value = get(A, (i, j), d) + 10.0 * get(A, i, d) +
        (checkbounds(Bool, A, i, j) ? 100.0 : 0.0) + (checkbounds(Bool, A, i) ? 1000.0 : 0.0)
end
const MATRIX_CASES = [[(collect(1.0:6.0), 2, 3, i, j, -0.5) for i in -1:8 for j in 0:4];
                      [(Float64[], 0, 3, 1, 1, -0.5), (Float64[], 2, 0, 1, 1, -0.5)]]

# A superposition: each cell weighs entries of `units`, or zero outside it.
@kernel superposed(units::Vector{Float64}, weights::Vector{Float64}, rows::Vector{Int}) = begin
    n = length(rows) ÷ length(weights)
    cells = plate(1:n, Ref(units), Ref(weights), Ref(rows), Ref(n)) do t, u, w, r, m
        sum((w[j] * get(u, r[(j - 1) * m + t], 0.0) for j in eachindex(w)); init = 0.0)
    end
    total = sum(cells)
    return total
end
# The read in a helper, at an index its cell computes, and reads of data alone.
@traceable lagged_unit(u, t, s) = get(u, t - s, 0.0)
@kernel lagged(units::Vector{Float64}, weights::Vector{Float64}, rows::Vector{Int}) = begin
    cells = plate(1:length(units), Ref(units), Ref(rows)) do t, u, s
        sum(lagged_unit(u, t, s[j]) for j in eachindex(s); init = 0.0)
    end
    positions = [get(rows, i, 1) for i in rows]
    total = sum(abs2, cells) + weights[1] * sum(positions)
    return total
end
const UNITS, WEIGHTS, ROWS = [0.0, 0.5, 0.3, 0.1], [2.0, 1.0], [1, 2, 3, 4, 0, 0, 1, 2]
const SUPERPOSED_CASES = [(UNITS, WEIGHTS, ROWS), (UNITS, WEIGHTS, [5, 2, 3, 400, -1, 0, 1, 2]),
                          (UNITS, WEIGHTS, zeros(Int, 8)), (Float64[], WEIGHTS, ROWS), (UNITS, WEIGHTS, repeat(ROWS, 50))]
# The derivative of `superposed` by each unit.
unit_slopes(units, weights, rows) = [sum(weights[(k - 1) ÷ (length(rows) ÷ length(weights)) + 1]
    for (k, r) in enumerate(rows) if r == i; init = 0.0) for i in eachindex(units)]

# A ragged row in its cell: each row ends at its own length.
@kernel row_entries(d::Float64, x::Vector{Vector{Float64}}, at::Vector{Int}) = begin
    cells = plate(x, at, Ref(d)) do row, i, e
        2.0 * get(row, i, e) + (checkbounds(Bool, row, i) ? 100.0 : 0.0)
    end
    total = sum(cells)
    return total
end
const X = [[1.0, 2.0, 3.0], Float64[], [4.0]]
const ROW_CASES = [(-7.0, X, at) for at in ([3, 1, 2], [1, 0, 1], [4, 2, 3])]

# Refusals name `get`, the call the author wrote.
@kernel range_index(u::Vector{Float64}) = begin
    value = sum(get(u, 1:3, 0.0))
end
@kernel flag_index(u::Vector{Float64}, b::Bool) = begin
    value = get(u, b, 0.0)
end
@kernel extra_index(x::Vector{Float64}) = begin
    value = get(reshape(x, 2, 2), (1, 2, 1), 0.0)
end
@kernel two_types(u::Vector{Float64}, i::Int) = begin
    value = 1.5 * get(u, i, 0)
end

struct VectorRecord{T}
    data::Ptr{T}
    length::Int64
end
record(a::Vector{T}) where {T} = VectorRecord(pointer(a), length(a))
struct RowInputs
    d::Float64
    x::VectorRecord{VectorRecord{Float64}}
    at::VectorRecord{Int64}
end
const Floats, Ints = Ptr{Float64}, Ptr{Int64}

function cpp_call(f, runtime, (u, i, d)::Tuple{Vector,Int,Float64})
    runtime === :portable || return ccall(f, Float64, (Floats, Int64, Int64, Float64), u, length(u), i, d)
    out = Ref(NaN)
    @test ccall(f, Cint, (Floats, Int64, Int64, Float64, Ref{Float64}), u, length(u), i, d, out) == 0
    out[]
end
function cpp_call(f, runtime, (x, rows, cols, i, j, d)::Tuple{Vector,Int,Int,Int,Int,Float64})
    runtime === :portable || return ccall(f, Float64, (Floats, Int64, Int64, Int64, Int64, Int64, Float64),
                                          x, length(x), rows, cols, i, j, d)
    out = Ref(NaN)
    @test ccall(f, Cint, (Floats, Int64, Int64, Int64, Int64, Int64, Float64, Ref{Float64}),
                x, length(x), rows, cols, i, j, d, out) == 0
    out[]
end
function cpp_call(f, runtime, (units, weights, rows)::Tuple{Vector,Vector,Vector})
    runtime === :portable || return ccall(f, Float64, (Floats, Int64, Floats, Int64, Ints, Int64),
        units, length(units), weights, length(weights), rows, length(rows))
    out = Ref(NaN)
    @test ccall(f, Cint, (Floats, Int64, Floats, Int64, Ints, Int64, Ref{Float64}),
                units, length(units), weights, length(weights), rows, length(rows), out) == 0
    out[]
end
function cpp_call(f, runtime, (d, x, at)::Tuple{Float64,Vector,Vector})
    descriptors, out = record.(x), Ref(NaN)
    GC.@preserve x at descriptors begin
        @test ccall(f, Cint, (Ref{RowInputs}, Ref{Float64}), RowInputs(d, record(descriptors), record(at)), out) == 0
    end
    out[]
end

# The kernels, what each gives, and the cases it is run on.
const PROGRAMS = [[(getglobal(@__MODULE__, name), name, :value, [ENTRY_CASES; INSIDE]) for name in ENTRIES];
                  [(matrix_entries, :matrix_entries, :value, MATRIX_CASES),
                   (superposed, :superposed, :total, SUPERPOSED_CASES), (lagged, :lagged, :total, SUPERPOSED_CASES)]]
# The exceptions runtime takes no nested vector and no struct holding an array.
const PORTABLE_PROGRAMS = [PROGRAMS; (of_record, :of_record, :value, [ENTRY_CASES; INSIDE]);
                           (row_entries, :row_entries, :total, ROW_CASES)]

@testset "get(array, index, default) is refused by its name" begin
    for (emit, E, refusal) in ((cpp_source, CppEmissionError, "is not translated"),
                               (js_source, JSEmissionError, "has no JavaScript translation"))
        for (k, message) in ((range_index, "`get` of a `Vector{Float64}` with an index of type `UnitRange{Int64}`"),
                             (flag_index, "`get` of a `Vector{Float64}` with an index of type `Bool`"),
                             (extra_index, "with indices of type `Int64`, `Int64`, `Int64`"))
            @test_throws E emit(k; want = :value)
            @test_throws message emit(k; want = :value)
            @test_throws refusal emit(k; want = :value)
        end
    end
    # A C++ conditional has one type; a JavaScript number has no other.
    @test_throws "`get` of a `Vector{Float64}` with a default of type `Int64`" cpp_source(two_types; want = :value)
end

@testset "cpp_source: get(array, index, default), $runtime runtime" for runtime in (:exceptions, :portable)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for the numerical checks"
        continue
    end
    programs = runtime === :portable ? PORTABLE_PROGRAMS : PROGRAMS
    mktempdir() do dir
        source, library = joinpath(dir, "reads.cpp"), joinpath(dir, "reads." * Libdl.dlext)
        write(source, join((cpp_source(k; want, name, runtime) for (k, name, want, _) in programs), "\n"))
        flags = runtime === :portable ? ["-fno-exceptions"] : String[]
        run(`$compiler -std=c++17 -O1 -Wall -Werror -fPIC -shared $flags $source -o $library`)
        handle = Libdl.dlopen(library)
        try
            @testset "$name" for (k, name, want, cases) in programs
                native, f = prepare(k; want), Libdl.dlsym(handle, name)
                for c in cases
                    @test cpp_call(f, runtime, c) ≈ native(c...)
                end
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "js_source: get(array, index, default)" begin
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "no node on the PATH"
    else
        # JavaScript numbers hold integers up to 2^53 exactly.
        exact(c) = all(a -> !(a isa Int) || abs(Float64(a)) < 2.0^53, c)
        @testset "$name ($vectors)" for (k, name, want, cases) in PORTABLE_PROGRAMS,
                                        vectors in (:array, :float64array)
            native, cases = prepare(k; want), filter(exact, cases)
            for (c, r) in zip(cases, js_run(js_source(k; want, name), name, cases; vectors))
                @test r.error === nothing && !r.inputs_mutated && r.value ≈ native(c...)
            end
        end
        r = js_run(js_source(two_types; want = :value, name = :two_types), :two_types, [(U, 3), (U, 4)])
        @test [x.value for x in r] == [6.0, 0.0]
    end
end

@testset "cpp_source: static Enzyme reverse through get" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        return
    end
    sources = [cpp_source(entry; want = :value, name = :entry, runtime = :portable, gradient = (:u, :d)),
               cpp_source(computed_default; want = :value, name = :computed_default, runtime = :portable, gradient = (:u, :d)),
               cpp_source(superposed; want = :total, name = :superposed, runtime = :portable, gradient = :units),
               cpp_source(row_entries; want = :total, name = :row_entries, runtime = :portable, gradient = :d)]
    mktempdir() do dir
        file, ll, ell, bc = (joinpath(dir, "reads" * ext) for ext in (".cpp", ".ll", ".e.ll", ".bc"))
        write(file, join(sources, "\n"))
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
        run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
        run(`$opt -passes=default\<O2\> $ell -o $bc`)
        library = joinpath(dir, "reads." * Libdl.dlext)
        run(`$clang -shared -fPIC $bc -o $library`)
        handle = Libdl.dlopen(library)
        try
            for (name, k, slope) in ((:entry, entry, d -> 1.0), (:computed_default, computed_default, inv))
                f, native = Libdl.dlsym(handle, Symbol(name, :_gradient)), prepare(k; want = :value)
                for (u, i, d) in ENTRY_CASES
                    value, du, dd = Ref(NaN), fill(NaN, length(u)), Ref(NaN)
                    @test ccall(f, Cint, (Floats, Int64, Int64, Float64, Ref{Float64}, Floats, Ref{Float64}),
                                u, length(u), i, d, value, du, dd) == 0
                    @test value[] ≈ native(u, i, d)
                    @test du == [Float64(k == i) for k in eachindex(u)]
                    @test dd[] ≈ (checkbounds(Bool, u, i) ? 0.0 : slope(d))
                end
            end
            f, native = Libdl.dlsym(handle, :superposed_gradient), prepare(superposed; want = :total)
            for (units, weights, rows) in SUPERPOSED_CASES
                value, slopes = Ref(NaN), fill(NaN, length(units))
                @test ccall(f, Cint, (Floats, Int64, Floats, Int64, Ints, Int64, Ref{Float64}, Floats),
                            units, length(units), weights, length(weights), rows, length(rows), value, slopes) == 0
                @test value[] ≈ native(units, weights, rows)
                @test slopes ≈ unit_slopes(units, weights, rows)
            end
            f, native = Libdl.dlsym(handle, :row_entries_gradient), prepare(row_entries; want = :total)
            for (d, x, at) in ROW_CASES
                descriptors, value, slope = record.(x), Ref(NaN), Ref(NaN)
                GC.@preserve x at descriptors begin
                    @test ccall(f, Cint, (Ref{RowInputs}, Ref{Float64}, Ref{Float64}),
                                RowInputs(d, record(descriptors), record(at)), value, slope) == 0
                end
                @test value[] ≈ native(d, x, at)
                @test slope[] == 2.0 * count(((r, i),) -> !checkbounds(Bool, r, i), zip(x, at))
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

end
