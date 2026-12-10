module OnlySourceTests

using ReactiveKernels, Test, Libdl, Enzyme
include("jax_python.jl")

# Base.only checks cardinality; replacing it with x[1] changes the authored
# contract. All rejection assertions below compare that Base behavior.
@kernel scalar_coordinate(u::Vector{Float64}) = only(u)
@kernel singleton32(u::Vector{Float32}) = only(u)
@kernel singleton_int(u::Vector{Int64}) = only(u)
@kernel singleton_bool(u::Vector{Bool}) = only(u)
@kernel singleton_matrix(u::Matrix{Float64}) = only(u)
@traceable helper_only(u) = 2 * only(u)
@kernel singleton_helper(u::Vector{Float64}) = helper_only(u)
@kernel singleton_guard(u::Vector{Float64}, take::Bool) = take ? only(u) : 3.0
@kernel singleton_slice(u::Vector{Float64}) = only(view(u, 1:length(u)))
@kernel singleton_host(a::Float64, u::Vector{Float64}) = a * only(u)
@kernel singleton_rows(a::Float64, rows::Vector{Vector{Float64}}) = begin
    parts = plate(rows) do row
        a * only(row)
    end
    total = sum(parts)
    return total
end
@kernel singleton_rows_guard(a::Float64, rows::Vector{Vector{Float64}}) = begin
    parts = plate(rows) do row
        isempty(row) ? a : a * only(row)
    end
    total = sum(parts)
    return total
end

const SPECS = (scalar_coordinate, singleton32, singleton_int, singleton_bool,
               singleton_helper, singleton_guard, singleton_slice)

struct MatrixInput
    data::Ptr{Float64}
    rows::Int64
    cols::Int64
end

function typed_call(ptr, ::Type{T}, value, n) where {T}
    u = fill(value, n)
    sentinel = zero(T)
    out = Ref(sentinel)
    status = ccall(ptr, Cint, (Ptr{T}, Int64, Ref{T}), u, n, out)
    status == (n == 1 ? 0 : 1) && out[] == (n == 1 ? value : sentinel)
end

@testset "checked singleton native semantics" begin
    for spec in (scalar_coordinate, singleton_helper)
        native = prepare(spec)
        @test native([1.2]) == (spec === scalar_coordinate ? 1.2 : 2.4)
        for n in (0, 2, 17)
            @test_throws ArgumentError native(fill(1.2, n))
        end
    end
    guard = prepare(singleton_guard)
    for u in (Float64[], [1.2, 2.3])
        @test guard(u, false) == 3.0
        @test_throws ArgumentError guard(u, true)
    end
    @test prepare(singleton_rows)(2.0, Vector{Float64}[]) == 0.0
    @test prepare(singleton_rows)(2.0, [[1.2], [-0.5]]) ≈ 1.4
    @test prepare(singleton_rows_guard)(2.0, [Float64[], [1.2]]) ≈ 4.4
end

@testset "checked singleton C++ runtimes" begin
    compiler = Sys.which("c++")
    compiler === nothing && error("C++17 compiler required for singleton acceptance")
    for runtime in (:portable, :exceptions)
        sources = [cpp_source(spec; name=Symbol("single_", i), runtime)
                   for (i, spec) in enumerate(SPECS)]
        @test sources[1] == cpp_source(scalar_coordinate; name=:single_1, runtime)
        if runtime === :portable
            push!(sources, cpp_source(singleton_matrix; name=:single_matrix, runtime))
        end
        if runtime === :exceptions
            for (i, T) in enumerate(("double", "float", "int64_t", "bool", "double", "double", "double"))
                extra = i == 6 ? ", bool take" : ""
                passed = i == 6 ? ", take" : ""
                push!(sources, """
                extern "C" int checked_$i(const $T* x, int64_t n$extra, $T* out) {
                    try { *out = single_$i(x, n$passed); return 0; }
                    catch (const std::invalid_argument&) { return 1; }
                }
                """)
            end
        end
        mktempdir() do dir
            file, library = joinpath(dir, "only.cpp"), joinpath(dir, "only." * Libdl.dlext)
            write(file, join(sources, "\n"))
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                entry(i) = Libdl.dlsym(handle, Symbol(runtime === :portable ? "single_" : "checked_", i))
                for i in (1, 5), n in (0, 1, 2, 17), value in (1.2, -3.4)
                    u = fill(value, n)
                    before = copy(u)
                    out = Ref(91.0)
                    status = ccall(entry(i), Cint, (Ptr{Cdouble}, Int64, Ref{Cdouble}), u, n, out)
                    @test status == (n == 1 ? 0 : 1)
                    @test out[] == (n == 1 ? value * (i == 5 ? 2 : 1) : 91.0)
                    @test u == before
                end
                for (i, T, value) in ((2, Float32, 1.25f0), (3, Int64, typemax(Int64)), (4, Bool, true))
                    # ccall's argument types are compile-time values: dispatch
                    # to one method specialized by T rather than converting.
                    for n in (0, 1, 2)
                        @test typed_call(entry(i), T, value, n)
                    end
                end
                if runtime === :portable
                    for shape in ((0, 3), (1, 1), (2, 1), (1, 17))
                        u, out = fill(1.2, shape), Ref(91.0)
                        status = GC.@preserve u begin
                            input = Ref(MatrixInput(pointer(u), shape...))
                            ccall(Libdl.dlsym(handle, :single_matrix), Cint,
                                  (Ref{MatrixInput}, Ref{Float64}), input, out)
                        end
                        @test status == (length(u) == 1 ? 0 : 1)
                        @test out[] == (length(u) == 1 ? 1.2 : 91.0)
                    end
                end
                for n in (0, 1, 2, 17), take in (false, true)
                    u, out = fill(1.2, n), Ref(91.0)
                    status = ccall(entry(6), Cint, (Ptr{Cdouble}, Int64, Bool, Ref{Cdouble}), u, n, take, out)
                    valid = !take || n == 1
                    @test status == (valid ? 0 : 1)
                    @test out[] == (valid ? (take ? 1.2 : 3.0) : 91.0)
                end
                for n in (0, 1, 2, 17)
                    u, out = fill(1.0, n), Ref(91.0)
                    status = ccall(entry(7), Cint, (Ptr{Cdouble}, Int64, Ref{Cdouble}), u, n, out)
                    @test status == (n == 1 ? 0 : 1)
                    @test out[] == (n == 1 ? 1.0 : 91.0)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end


@testset "checked singleton ordinary native reverse" begin
    for (spec, slope) in ((scalar_coordinate, 1.0), (singleton_helper, 2.0),
                          (singleton_slice, 1.0))
        f = prepare(spec)
        for value in (1.2, -3.4)
            @test only(Enzyme.gradient(Enzyme.Reverse, f, [value])) == [slope]
        end
    end
    guard = prepare(singleton_guard)
    for n in (0, 1, 2, 17)
        @test only(Enzyme.gradient(Enzyme.Reverse, u -> guard(u, false), ones(n))) == zeros(n)
    end
    @test only(Enzyme.gradient(Enzyme.Reverse, u -> guard(u, true), [1.2])) == [1.0]
    for (spec, rows, expected) in ((singleton_rows, Vector{Float64}[], 0.0),
                                  (singleton_rows, [[1.2], [-0.5]], 0.7),
                                  (singleton_rows_guard, [Float64[], [1.2]], 2.2))
        f = prepare(spec)
        @test only(Enzyme.gradient(Enzyme.Reverse, a -> f(a, rows), 2.0)) ≈ expected
    end
end

@testset "checked singleton ordinary static reverse" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        specs = (scalar_coordinate, singleton_helper, singleton_guard, singleton_slice)
        source = join([cpp_source(spec; name=Symbol("g", i), runtime=:portable, gradient=:u)
                       for (i, spec) in enumerate(specs)], "\n")
        mktempdir() do dir
            file, ll, ell, bc, library = (joinpath(dir, "only" * ext)
                for ext in (".cpp", ".ll", ".e.ll", ".bc", "." * Libdl.dlext))
            write(file, source)
            run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
            run(`$opt -passes=default\<O2\> $ell -o $bc`)
            run(`$clang -shared -fPIC $bc -o $library`)
            handle = Libdl.dlopen(library)
            try
                for i in (1, 2, 4), n in (0, 1, 2, 17), value in (1.2, -3.4)
                    u, out, du = fill(value, n), Ref(91.0), fill(7.0, n)
                    before = copy(u)
                    ptr = Libdl.dlsym(handle, Symbol("g", i, "_gradient"))
                    status = ccall(ptr, Cint, (Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}),
                                   u, n, out, du)
                    slope = i == 2 ? 2.0 : 1.0
                    @test status == (n == 1 ? 0 : 1)
                    @test out[] == (n == 1 ? slope * value : 91.0)
                    @test du == (n == 1 ? [slope] : zeros(n))
                    @test u == before
                end
                for n in (0, 1, 2, 17), take in (false, true)
                    u, out, du = fill(1.2, n), Ref(91.0), fill(7.0, n)
                    ptr = Libdl.dlsym(handle, :g3_gradient)
                    status = ccall(ptr, Cint, (Ptr{Float64}, Int64, Bool, Ref{Float64}, Ptr{Float64}),
                                   u, n, take, out, du)
                    valid = !take || n == 1
                    @test status == (valid ? 0 : 1)
                    @test out[] == (valid ? (take ? 1.2 : 3.0) : 91.0)
                    @test du == (take && n == 1 ? [1.0] : zeros(n))
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "checked singleton JAX source and execution" begin
    specs = (SPECS..., singleton_matrix, singleton_rows, singleton_rows_guard)
    sources = jax_source.(specs)
    # The host-prepared module is identical across data lengths: only a
    # runtime/trace-time cardinality check changes its outcome.
    prepared(n) = jax_source(singleton_host; data=(u=fill(1.2, n),))
    @test string(prepared(1)) == string(prepared(17))
    ragged(n) = jax_source(singleton_rows; data=(rows=fill([1.2], n),))
    @test string(ragged(1)) == string(ragged(17))
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON is required for JAX singleton acceptance"
    else
        mktempdir() do dir
            for (i, source) in enumerate(sources)
                write(joinpath(dir, "single_$i.py"), source)
            end
            write(joinpath(dir, "single_host.py"), prepared(1))
            cp(joinpath(@__DIR__, "only_source.py"), joinpath(dir, "check.py"))
            output = IOBuffer()
            process = run(pipeline(ignorestatus(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`);
                                   stdout=output, stderr=output))
            print(String(take!(output)))
            @test success(process)
        end
    end
end

end # module
