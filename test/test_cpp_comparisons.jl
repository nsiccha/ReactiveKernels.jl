module CppComparisonTests

using ReactiveKernels, Test, Libdl, Enzyme

@kernel bounded_score(value::Float64, lower::Float64, upper::Float64) =
    lower <= value <= upper ? -value * value : -Inf

@kernel mixed_chain(lower::Int64, value::UInt64, upper::Float64) =
    lower < value <= upper

@kernel checked_chain(value::Float64, tail::Vector{Float64}) =
    0.0 <= value < 2.0 <= log(tail[1]) < tail[2]

@kernel counted_chain(value::Float64, lower::Float64, upper::Float64) = begin
    result = begin
        counts = zeros(3)
        selected = (counts[1] += 1; lower) <= (counts[2] += 1; value) <=
            (counts[3] += 1; upper)
        1000.0 * selected + counts[1] + 10.0 * counts[2] + 100.0 * counts[3]
    end
end

# The bounds and every row remain runtime inputs. One emitted loop handles
# empty and changing lengths, with ordinary reverse through the selected arm.
@kernel bounded_density(u::Vector{Float64}, lower::Float64, upper::Float64) = begin
    lp = begin
        total = 0.0
        for i in eachindex(u)
            total += lower <= u[i] <= upper ? -u[i] * u[i] : -Inf
        end
        total
    end
end

const VALUES = (-Inf, -1.0, -0.0, 0.0, 0.5, 1.0, 2.0, Inf, NaN)
const BOUNDS = ((0.0, 1.0), (-Inf, Inf), (1.0, 0.0), (NaN, 1.0), (0.0, NaN))
const DENSITY_INPUTS = (Float64[], [0.25], [-1.0], [NaN], [0.0, 0.5, 1.0],
                        fill(0.25, 31), [0.25, 2.0])

@testset "C++ chained comparisons preserve Julia values and lazy checks" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        native_score, native_counted = prepare(bounded_score), prepare(counted_chain)
        native_mixed, native_checked = prepare(mixed_chain), prepare(checked_chain)
        native_density = prepare(bounded_density)
        for runtime in (:exceptions, :portable)
            sources = [cpp_source(spec; name, runtime) for (spec, name) in
                ((bounded_score, :score), (mixed_chain, :mixed),
                 (checked_chain, :checked), (counted_chain, :counted),
                 (bounded_density, :density))]
            @test occursin("for (", sources[5])
            wrappers = runtime === :portable ? "" : raw"""
            extern "C" int checked_status(double x, const double* tail, int64_t n, bool* out) {
              try { *out = checked(x, tail, n); return 0; }
              catch (const std::out_of_range&) { return 3; }
              catch (const std::domain_error&) { return 4; }
            }
            """
            mktempdir() do dir
                file, library = joinpath(dir, "comparison.cpp"), joinpath(dir, "comparison." * Libdl.dlext)
                write(file, join(sources, "\n") * wrappers)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O2 -Wall -Werror -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    score = Libdl.dlsym(handle, :score)
                    counted = Libdl.dlsym(handle, :counted)
                    mixed = Libdl.dlsym(handle, :mixed)
                    checked = Libdl.dlsym(handle, runtime === :portable ? :checked : :checked_status)
                    density = Libdl.dlsym(handle, :density)
                    for value in VALUES, (lo, hi) in BOUNDS
                        out = Ref(91.0)
                        if runtime === :portable
                            @test ccall(score, Cint, (Float64, Float64, Float64, Ref{Float64}), value, lo, hi, out) == 0
                        else
                            out[] = ccall(score, Float64, (Float64, Float64, Float64), value, lo, hi)
                        end
                        @test isequal(out[], native_score(value, lo, hi))
                        if runtime === :portable
                            @test ccall(counted, Cint, (Float64, Float64, Float64, Ref{Float64}), value, lo, hi, out) == 0
                        else
                            out[] = ccall(counted, Float64, (Float64, Float64, Float64), value, lo, hi)
                        end
                        @test out[] == native_counted(value, lo, hi)
                    end
                    for lo in (-1, 0, typemax(Int64)), value in (UInt64(0), UInt64(1), typemax(UInt64)),
                        hi in (0.0, 1.0, Float64(typemax(UInt64)), Inf, NaN)
                        out = Ref(false)
                        if runtime === :portable
                            @test ccall(mixed, Cint, (Int64, UInt64, Float64, Ref{Bool}), lo, value, hi, out) == 0
                        else
                            out[] = ccall(mixed, Bool, (Int64, UInt64, Float64), lo, value, hi)
                        end
                        @test out[] == native_mixed(lo, value, hi)
                    end
                    for value in (-1.0, 0.5, 2.0, NaN), tail in
                        (Float64[], [-1.0], [1.0], [exp(3.0)], [exp(3.0), 4.0], [exp(3.0), 2.0])
                        expected = try native_checked(value, tail) catch err; err end
                        before, out = copy(tail), Ref(true)
                        status = ccall(checked, Cint, (Float64, Ptr{Float64}, Int64, Ref{Bool}), value, tail, length(tail), out)
                        @test status == (expected isa BoundsError ? 3 : expected isa DomainError ? 4 : 0)
                        @test out[] == (expected isa Exception ? true : expected)
                        @test isequal(tail, before)
                    end
                    for u in DENSITY_INPUTS
                        before, out = copy(u), Ref(91.0)
                        if runtime === :portable
                            @test ccall(density, Cint, (Ptr{Float64}, Int64, Float64, Float64, Ref{Float64}), u, length(u), 0.0, 1.0, out) == 0
                        else
                            out[] = ccall(density, Float64, (Ptr{Float64}, Int64, Float64, Float64), u, length(u), 0.0, 1.0)
                        end
                        @test isequal(out[], native_density(u, 0.0, 1.0))
                        @test isequal(u, before)
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

@testset "C++ comparison density: native and static ordinary reverse" begin
    f = prepare(bounded_density)
    gradients = [only(Enzyme.gradient(Enzyme.Reverse, x -> f(x, 0.0, 1.0), u))
                 for u in DENSITY_INPUTS]
    for (u, du) in zip(DENSITY_INPUTS, gradients)
        @test du ≈ [0.0 <= x <= 1.0 ? -2x : 0.0 for x in u]
    end
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        source = cpp_source(bounded_density; name=:density_ad, runtime=:portable, gradient=:u)
        mktempdir() do dir
            file, ll, ell, bc, library = (joinpath(dir, "comparison" * ext)
                for ext in (".cpp", ".ll", ".e.ll", ".bc", "." * Libdl.dlext))
            write(file, source)
            run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
            run(`$opt -passes=default\<O2\> $ell -o $bc`)
            run(`$clang -shared -fPIC $bc -o $library`)
            handle = Libdl.dlopen(library)
            try
                entry = Libdl.dlsym(handle, :density_ad_gradient)
                for (u, expected) in zip(DENSITY_INPUTS, gradients)
                    before, out, du = copy(u), Ref(91.0), fill(7.0, length(u))
                    status = ccall(entry, Cint,
                        (Ptr{Float64}, Int64, Float64, Float64, Ref{Float64}, Ptr{Float64}),
                        u, length(u), 0.0, 1.0, out, du)
                    @test status == 0
                    @test isequal(out[], f(u, 0.0, 1.0))
                    @test du ≈ expected
                    @test isequal(u, before)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

end
