module CppPlateInvariantTests

using ReactiveKernels, Test, Libdl, Enzyme

@kernel repeated(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        scale = exp(-t)
        yi * scale
    end
    total::Float64 = sum(cells)
end

@kernel varying(y::Vector{Float64}, t::Vector{Float64}) = begin
    cells = plate(y, t) do yi, ti
        scale = exp(-ti)
        yi * scale
    end
    total::Float64 = sum(cells)
end

@kernel matrix_scale(m::Int64, n::Int64, t::Float64) = begin
    cells = plate(fill(0.25, m, n)) do yi
        scale = exp(-t)
        yi * scale
    end
    total::Float64 = sum(cells)
end

@kernel chained(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y, t) do yi, ti
        x = yi + 1.0
        shift = ti + 2.0
        scale = exp(-shift)
        x * scale
    end
    total::Float64 = sum(cells)
end

@kernel guarded(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y, Ref(t)) do yi, t
        scale = t > 0.0 ? exp(-t) : log(-t)
        yi * scale
    end
    total::Float64 = sum(cells)
end

@kernel checked(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        scale = log(t)
        yi * scale
    end
    total::Float64 = sum(cells)
end

@kernel selected(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        yi > 0.0 ? yi * log(t) : 0.0
    end
    total::Float64 = sum(cells)
end

@kernel ordered(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        x = yi < 0.0 ? throw(ArgumentError("negative row")) : yi
        scale = log(t)
        x * scale
    end
    total::Float64 = sum(cells)
end

# The log of the shared exponential can read t directly, even from a
# row-dependent branch. At t = -800 the literal exponential underflows.
@kernel stable(y::Vector{Float64}, t::Float64) = begin
    cells = plate(y) do yi
        scale = exp(t)
        yi > 0.0 ? log(scale) : yi
    end
    total::Float64 = sum(cells)
end

const ROWS = (Float64[], [0.3], [-3.0, 0.0], [0.3, -1.0, 2.1], fill(0.25, 257))

# The native plate can evaluate log(t) before the first row's check.
# Use the scalar evaluation order to distinguish two competing errors.
function ordered_reference(y, t)
    total = 0.0
    for yi in y
        yi < 0.0 && throw(ArgumentError("negative row"))
        total += yi * log(t)
    end
    total
end

# Default simplification preserves log(exp(t)) = t. The native plate can
# lose this rewrite across the row-dependent branch when exp(t) underflows.
stable_reference(y, t) = sum(yi -> yi > 0.0 ? t : yi, y; init = 0.0)

# Count actual executions, including calls inside the portable runtime's
# out-of-line helpers. Compile the original, uninstrumented source for AD.
const COUNTER = raw"""
#include <cmath>
static int calls;
static double counted_exp(double x) { ++calls; return std::exp(x); }
extern "C" int take_calls() { int n = calls; calls = 0; return n; }
"""

@testset "C++ plate scalar work follows the inputs and guards" begin
    compiler = Sys.which("c++")
    for runtime in (:exceptions, :portable)
        cases = (; repeated, chained, guarded, selected, checked, ordered, stable)
        sources = [cpp_source(spec; name, want = :total, runtime)
                   for (name, spec) in pairs((; cases..., varying, matrix_scale))]
        @test all(s -> occursin("for (int64_t rk_plate_index", s), sources)
        if compiler === nothing
            @test_skip "a C++17 compiler is needed for plate checks"
            continue
        end
        mktempdir() do dir
            source = COUNTER * replace(join(sources, "\n"), "std::exp(" => "counted_exp(")
            if runtime === :exceptions
                for name in keys(cases)
                    source *= """
                    extern "C" int try_$name(const double* y, int64_t n, double t, double* out) {
                      try { *out = $name(y, n, t); return 0; }
                      catch (const std::invalid_argument&) { return 1; }
                      catch (const std::domain_error&) { return 4; }
                    }
                    """
                end
            end
            file, library = joinpath(dir, "plate.cpp"), joinpath(dir, "plate." * Libdl.dlext)
            write(file, source)
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O2 -Wall -Werror -fPIC -shared $flags $file -o $library`)
            Libdl.dlopen(library) do handle
                calls = Libdl.dlsym(handle, :take_calls)
                for (name, spec) in pairs(cases)
                    reference = if name === :ordered
                        ordered_reference
                    elseif name === :stable
                        stable_reference
                    else
                        prepare(spec; want = :total)
                    end
                    f = Libdl.dlsym(handle, runtime === :portable ? name : Symbol(:try_, name))
                    for y in ROWS, t in (name === :stable ? (-800.0, 0.2) : (-0.5, 0.2))
                        out = Ref(-99.0)
                        status = ccall(f, Cint, (Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}),
                                       y, length(y), t, out)
                        expected, value = try
                            (0, reference(y, t))
                        catch e
                            (e isa ArgumentError ? 1 : e isa DomainError ? 4 : rethrow(), -99.0)
                        end
                        @test status == expected
                        @test out[] ≈ value
                        count = ccall(calls, Cint, ())
                        if name === :stable
                            @test count <= Int(!isempty(y))
                        else
                            active = name in (:repeated, :chained) || (name === :guarded && t > 0)
                            @test count == Int(active && !isempty(y))
                        end
                    end
                end
                native = prepare(varying; want = :total)
                f = Libdl.dlsym(handle, :varying)
                for y in ROWS
                    t = collect(0.01 .* eachindex(y))
                    n, out = length(y), Ref(NaN)
                    if runtime === :portable
                        @test ccall(f, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                                    y, n, t, n, out) == 0
                    else
                        out[] = ccall(f, Cdouble, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64), y, n, t, n)
                    end
                    @test out[] ≈ native(y, t)
                    @test ccall(calls, Cint, ()) == n
                end
                native = prepare(matrix_scale; want = :total)
                f = Libdl.dlsym(handle, :matrix_scale)
                for (m, n) in ((0, 3), (3, 0), (1, 1), (2, 7))
                    out = Ref(NaN)
                    if runtime === :portable
                        @test ccall(f, Cint, (Int64, Int64, Cdouble, Ref{Cdouble}), m, n, 0.2, out) == 0
                    else
                        out[] = ccall(f, Cdouble, (Int64, Int64, Cdouble), m, n, 0.2)
                    end
                    @test out[] ≈ native(m, n, 0.2)
                    @test ccall(calls, Cint, ()) == Int(m > 0 && n > 0)
                end
            end
        end
    end
end

@testset "C++ shared scale in ordinary reverse" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        mktempdir() do dir
            file, ll, bc, library = (joinpath(dir, "plate" * ext)
                for ext in (".cpp", ".ll", ".bc", "." * Libdl.dlext))
            cases = (; repeated, guarded)
            write(file, join((cpp_source(spec; name, runtime = :portable, want = :total,
                                          gradient = (:y, :t)) for (name, spec) in pairs(cases)), "\n"))
            run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $file -o $ll`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end $ll -o $bc`)
            run(`$clang -O2 -shared -fPIC $bc -o $library`)
            Libdl.dlopen(library) do handle
                for (name, spec) in pairs(cases)
                    f = Libdl.dlsym(handle, Symbol(name, :_gradient))
                    native = prepare(spec; want = :total)
                    for y in ROWS, t in (0.2, -0.5)
                        before, dy, dt, out = copy(y), fill(NaN, length(y)), Ref(NaN), Ref(NaN)
                        @test ccall(f, Cint, (Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}, Ptr{Cdouble}, Ref{Cdouble}),
                                    y, length(y), t, out, dy, dt) == 0
                        @test y == before
                        @test out[] ≈ native(y, t)
                        gy, gt = Enzyme.gradient(Enzyme.Reverse, native, y, t)
                        @test dy ≈ gy
                        @test dt[] ≈ gt
                    end
                end
            end
        end
    end
end

end
