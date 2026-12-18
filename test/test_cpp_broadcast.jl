module CppBroadcastTests

using ReactiveKernels, Test, Libdl, Enzyme
using ReactiveKernels: cpp_source

@kernel shift(x::Vector{Float64}, delta::Float64) = begin
    result = x .+ delta
end
@kernel scale(x::Vector{Float64}) = begin
    result = x .* 2
end
@kernel fused(x::Vector{Float64}, delta::Float64) = begin
    result = x .* (x .+ delta)
    total = sum(result)
end
@kernel pairs(x::Vector{Float64}, y::Vector{Float64}) = begin
    result = log.(x) .+ sqrt.(y)
end
@traceable selected(x, delta) = x > 0 ? log(x) + delta : delta
@kernel helper(x::Vector{Float64}, delta::Float64) = begin
    result = selected.(x, Ref(delta))
end
@traceable helper_broadcast(x, delta) = x .+ delta
@kernel recorded(x::Vector{Float64}, delta::Float64) = begin
    result = helper_broadcast(x, delta)
end
@traceable plus_sum(x, y) = x + sum(y)
@kernel shared(x::Vector{Float64}, y::Vector{Float64}) = begin
    result = plus_sum.(x, Ref(y))
end
@kernel scalars(x::Float64, delta::Float64) = begin
    result = x .+ delta
end
@kernel powers(x::Vector{Float64}) = begin
    result = x .^ 2
end
@traceable readat(i, values) = values[i]
@kernel ordered(indices::Vector{Int64}, values::Vector{Float64}, y::Vector{Float64}) = begin
    result = readat.(indices, Ref(values)) .+ log.(y)
end
@kernel guarded(x::Vector{Float64}, y::Vector{Float64}, active::Bool) = begin
    result = active ? sum(log.(x) .+ sqrt.(y)) : 7.0
end
@kernel ragged(lengths::Vector{Int64}, delta::Float64) = begin
    result = begin
        total = 0.0
        for n in lengths
            x = zeros(n)
            total += sum(x .+ delta)
        end
        total
    end
end

const SPECS = (shift, scale, fused, pairs, helper, shared, scalars, guarded, ragged, powers, ordered, recorded)
const NAMES = (:shift, :scale, :fused, :pairs, :helper, :shared, :scalars, :guarded, :ragged, :powers, :ordered, :recorded)

@testset "C++ fused broadcasts retain runtime lengths and Julia semantics" begin
    sources = [cpp_source(spec; want=:result, name=Symbol(:bc_, name), runtime=:portable)
               for (spec, name) in zip(SPECS, NAMES)]
    fused_source = sources[3]
    # One fused body, independent of all runtime operand lengths. The output
    # publication loop is separate from this computation loop.
    @test count(r"for \(int64_t rk_broadcast_index", fused_source) == 1
    @test count(r"auto rk_broadcast_output[^=]*= rk_cpp::uninitialized", fused_source) == 1
    @test occursin("rk_cpp::broadcast_length(rk_context", fused_source)
    @test all(s -> !occursin("throw ", s), sources)

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for compiled broadcast checks"
    else
        mktempdir() do dir
            source, library = joinpath(dir, "broadcast.cpp"), joinpath(dir, "broadcast." * Libdl.dlext)
            write(source, join(sources, "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $source -o $library`)
            handle = Libdl.dlopen(library)
            try
                ptrs = Dict(name => Libdl.dlsym(handle, Symbol(:bc_, name)) for name in NAMES)
                for n in (0, 1, 7, 1003), delta in (-0.5, 2.0)
                    x = collect(range(-1.0; step=0.25, length=n))
                    before = copy(x)
                    out, count = fill(-99.0, n), Ref(Int64(-1))
                    for (name, spec) in ((:shift, shift), (:fused, fused), (:helper, helper), (:recorded, recorded))
                        @test ccall(ptrs[name], Cint,
                            (Ptr{Cdouble}, Int64, Cdouble, Ptr{Cdouble}, Int64, Ref{Int64}),
                            x, n, delta, out, n, count) == 0
                        @test count[] == n
                        @test out ≈ prepare(spec; want=:result)(x, delta)
                        @test x == before
                    end
                    @test ccall(ptrs[:scale], Cint,
                        (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                        x, n, out, n, count) == 0
                    @test out == x .* 2
                    @test ccall(ptrs[:powers], Cint,
                        (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                        x, n, out, n, count) == 0
                    @test out ≈ x .^ 2
                    @test ccall(ptrs[:shift], Cint,
                        (Ptr{Cdouble}, Int64, Cdouble, Ptr{Cdouble}, Int64, Ref{Int64}),
                        x, n, delta, C_NULL, 0, count) == 0
                    @test count[] == n
                    if n > 0
                        fill!(out, -99.0); count[] = -1
                        @test ccall(ptrs[:shift], Cint,
                            (Ptr{Cdouble}, Int64, Cdouble, Ptr{Cdouble}, Int64, Ref{Int64}),
                            x, n, delta, out, n-1, count) == 6
                        @test all(==(-99.0), out) && count[] == -1
                    end
                end
                for (x, y) in (([1.0, 2.0, 3.0], [4.0]), ([2.0], [1.0, 4.0]),
                               (Float64[], [4.0]), ([2.0], Float64[]), (Float64[], Float64[]))
                    expected = prepare(pairs; want=:result)(x, y)
                    out, count = fill(-99.0, length(expected)), Ref(Int64(-1))
                    @test ccall(ptrs[:pairs], Cint,
                        (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                        x, length(x), y, length(y), out, length(out), count) == 0
                    @test out ≈ expected
                    @test count[] == length(expected)
                end
                # Fused evaluation checks shape before element work, and never
                # publishes partially filled storage after a later element fails.
                for (x, y, status) in (([-1.0, 2.0], [4.0, 9.0, 16.0], 1),
                                       ([1.0, -2.0], [4.0, 9.0], 4))
                    out, count = fill(-99.0, 3), Ref(Int64(-1))
                    @test ccall(ptrs[:pairs], Cint,
                        (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                        x, length(x), y, length(y), out, length(out), count) == status
                    @test all(==(-99.0), out) && count[] == -1
                end
                x, y = [1.0, 2.0], [3.0, 4.0, 5.0]
                out, count = zeros(2), Ref(Int64(-1))
                @test ccall(ptrs[:shared], Cint,
                    (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                    x, 2, y, 3, out, 2, count) == 0
                @test out == prepare(shared; want=:result)(x, y)
                fill!(out, -99.0); count[] = -1
                # The first lane's right operand fails before the second
                # lane's left operand; materializing dotted children early
                # would incorrectly report a bounds failure (3).
                @test ccall(ptrs[:ordered], Cint,
                    (Ptr{Int64}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                     Ptr{Cdouble}, Int64, Ref{Int64}),
                    Int64[1, 99], 2, [1.0], 1, [-1.0, 4.0], 2, out, 2, count) == 4
                @test all(==(-99.0), out) && count[] == -1
                value = Ref(-99.0)
                @test ccall(ptrs[:scalars], Cint, (Cdouble, Cdouble, Ref{Cdouble}), 2.0, 3.0, value) == 0
                @test value[] == 5.0
                @test ccall(ptrs[:guarded], Cint,
                    (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Bool, Ref{Cdouble}),
                    [-1.0, -2.0], 2, [-1.0], 1, false, value) == 0
                @test value[] == 7.0
                for lengths in (Int64[], [0, 1, 0, 7], [3, 0, 1003])
                    @test ccall(ptrs[:ragged], Cint,
                        (Ptr{Int64}, Int64, Cdouble, Ref{Cdouble}), lengths, length(lengths), 2.0, value) == 0
                    @test value[] == prepare(ragged; want=:result)(lengths, 2.0)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
        # The same lowering also serves the exception runtime.
        mktempdir() do dir
            source, library = joinpath(dir, "default.cpp"), joinpath(dir, "default." * Libdl.dlext)
            write(source, cpp_source(fused; want=:total, name=:bc_default))
            run(`$compiler -std=c++17 -O1 -fPIC -shared $source -o $library`)
            handle = Libdl.dlopen(library)
            try
                pointer = Libdl.dlsym(handle, :bc_default)
                for n in (0, 1, 101)
                    x = collect(1.0:n)
                    @test ccall(pointer, Cdouble, (Ptr{Cdouble}, Int64, Cdouble), x, n, 0.5) ≈
                          prepare(fused; want=:total)(x, 0.5)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "Ordinary reverse through emitted broadcasts" begin
    native = prepare(fused; want=:total)
    fixtures = [(collect(range(-1.0; step=0.25, length=n)), delta)
                for n in (0, 1, 7, 101) for delta in (-0.5, 2.0)]
    derivatives = map(fixtures) do (x, delta)
        dx = zero(x)
        result = Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                                Enzyme.Duplicated(x, dx), Enzyme.Active(delta))
        dd = result[1][2]
        @test dx ≈ 2 .* x .+ delta
        @test dd ≈ sum(x)
        (dx, dd)
    end

    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
    else
        mktempdir() do dir
            source = cpp_source(fused; want=:total, name=:bc_total, runtime=:portable)
            driver = raw"""
            extern "C" { extern int enzyme_dup, enzyme_const; double __enzyme_autodiff(void*, ...); }
            static double objective(double* x, int64_t n, double delta) {
              double result = 0.0;
              bc_total(x, n, delta, &result);
              return result;
            }
            extern "C" double bc_reverse(double* x, double* dx, int64_t n, double delta) {
              return __enzyme_autodiff((void*)objective, enzyme_dup, x, dx, enzyme_const, n, delta);
            }
            """
            file, primal, reverse, library = (joinpath(dir, name) for name in
                ("driver.cpp", "primal.ll", "reverse.bc", "reverse." * Libdl.dlext))
            write(file, source * "\n" * driver)
            run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $file -o $primal`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme $primal -o $reverse`)
            run(`$clang -O2 -shared -fPIC $reverse -o $library`)
            handle = Libdl.dlopen(library)
            try
                pointer = Libdl.dlsym(handle, :bc_reverse)
                for ((x, delta), (expected_x, expected_delta)) in zip(fixtures, derivatives)
                    before, dx = copy(x), zero(x)
                    dd = ccall(pointer, Cdouble, (Ptr{Cdouble}, Ptr{Cdouble}, Int64, Cdouble),
                               x, dx, length(x), delta)
                    @test dx ≈ expected_x
                    @test dd ≈ expected_delta
                    @test x == before
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end # module
