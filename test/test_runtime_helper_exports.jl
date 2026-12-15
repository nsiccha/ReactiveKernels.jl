module RuntimeHelperExportTests
using ReactiveKernels, Test, Libdl
import Enzyme
include("jax_python.jl")

function totals(shift)
    @kernel shifted(offset::Float64, xs::Vector{Float64}) = begin
        ys = shift(xs; offset)
        total = sum(ys)
        return total
    end
end

function centered(center)
    @kernel absolute_total(xs::Vector{Float64}) = begin
        total = center(xs)
        return total
    end
end

function programs()
    shift = compile_helper(:(function shift(x; offset) return leaf(x) .+ offset end);
                           mod = @__MODULE__, bindings = (; leaf = identity))
    center = compile_helper(:(function center(x) let f = bound; sum(v -> f(v), x) end end);
                            mod = @__MODULE__, bindings = (; bound = abs))
    totals(shift), centered(center)
end

reference(offset, xs) = sum(xs .+ offset)
const CASES = [(1.0, [-2.0, 3.0]), (-2.0, Float64[]), (0.25, collect(-15.0:15.0))]

@testset "runtime helpers in prepared kernels" begin
    shifted, absolute = programs()
    f = prepare(shifted; type_stability = :error, type_stability_level = :all)
    g = prepare(absolute; type_stability = :error, type_stability_level = :all)
    for (offset, xs) in CASES
        @test (@inferred f(offset, xs)) ≈ reference(offset, xs)
        @test only(Enzyme.gradient(Enzyme.Reverse, t -> f(t, xs), offset)) ≈ length(xs)
    end
    xs = [-2.0, 3.0]
    @test (@inferred g(xs)) == 5.0
    @test only(Enzyme.gradient(Enzyme.Reverse, g, xs)) == sign.(xs)
    @test map(g, [xs, [-1.0]]) == [5.0, 1.0]
end

@testset "the same runtime helper source in JAX" begin
    shifted, absolute = programs()
    source = jax_source(shifted; have = (:offset, :xs), want = :total)
    callback = jax_source(absolute; have = :xs, want = :total)
    @test occursin("jnp.sum", string(source))
    @test occursin("jnp.sum", string(callback))
    @test !occursin("<function ", string(callback))
    if rk_jax_available()
        for (offset, xs) in CASES
            result = rk_jax_evaluate(source, :kernel, (offset, xs); grad = true)
            @test result.value ≈ reference(offset, xs)
            @test only(result.grad) ≈ length(xs)
        end
        xs = [-2.0, 3.0]
        result = rk_jax_evaluate(callback, :kernel, (xs,); grad = true)
        @test result.value == sum(abs, xs)
        @test result.grad ≈ sign.(xs)
    else
        @test_skip "RK_JAX_PYTHON is not configured"
    end
end

@testset "the same keyword call and callback in portable C++" begin
    shifted, absolute = programs()
    source = cpp_source(shifted; have = (:offset, :xs), want = :total,
                        runtime = :portable, name = :shifted_total)
    callback = cpp_source(absolute; have = :xs, want = :total,
                          runtime = :portable, name = :absolute_total)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "C++17 compiler unavailable"
    else
        mktempdir() do dir
            file = joinpath(dir, "shifted.cpp")
            lib = joinpath(dir, "shifted." * Libdl.dlext)
            write(file, source, "\n", callback)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $lib`)
            Libdl.dlopen(lib) do handle
                fn = Libdl.dlsym(handle, :shifted_total)
                output = Ref(0.0)
                for (offset, xs) in CASES
                    @test ccall(fn, Cint, (Cdouble, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                                offset, xs, length(xs), output) == 0
                    @test output[] ≈ reference(offset, xs)
                    if !isempty(xs)
                        @test ccall(Libdl.dlsym(handle, :absolute_total), Cint,
                                    (Ptr{Cdouble}, Int64, Ref{Cdouble}), xs, length(xs), output) == 0
                        @test output[] ≈ sum(abs, xs)
                    end
                end
            end
        end
    end
end

@testset "the same keyword call and callback in JavaScript" begin
    shifted, absolute = programs()
    source = ReactiveKernels.js_source(shifted; have = (:offset, :xs), want = :total,
        types = (; offset = Float64, xs = Vector{Float64}), name = :shifted_total)
    callback = ReactiveKernels.js_source(absolute; have = (:xs,), want = :total,
        types = (; xs = Vector{Float64}), name = :absolute_total)
    if Sys.which("node") === nothing
        @test_skip "Node unavailable"
    else
        results = ReactiveKernels.js_run(source, :shifted_total, CASES)
        @test length(results) == length(CASES)
        for (result, args) in zip(results, CASES)
            @test result.error === nothing
            @test result.value ≈ reference(args...)
            @test !result.inputs_mutated
        end
        rows = [(xs,) for (_, xs) in CASES if !isempty(xs)]
        totals = ReactiveKernels.js_run(callback, :absolute_total, rows)
        @test length(totals) == length(rows)
        for (result, (xs,)) in zip(totals, rows)
            @test result.error === nothing
            @test result.value ≈ sum(abs, xs)
            @test !result.inputs_mutated
        end
    end
end
end
