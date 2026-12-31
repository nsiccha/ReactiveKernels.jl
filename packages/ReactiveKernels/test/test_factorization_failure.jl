module FactorizationFailureTests

# `ReactiveKernels.FactorizationFailure` (src/numerical_failure.jl): a matrix
# factorization that fails at the point although its inputs are valid is a
# `NumericalFailure`, as a failed ODE solve is, in every backend (snag
# rk-factorization-fa3a6450):
# - native Julia throws it, also under Enzyme reverse;
# - `jax_source` translates it as a rejecting check: the functions `rejecting`
#   names answer -inf, the others raise with its message;
# - `cpp_source` gives it status 11 in the portable runtime and
#   `rk_cpp::factorization_failure`, a `rk_cpp::numerical_failure`, in the
#   exception runtime;
# - `js_source` throws a `JuliaError` named `FactorizationFailure`.
# At a positive-definite point every backend agrees with the same kernel
# whose failure is `ArgumentError`, factored by the `_cholesky_lower` that
# ReactiveKernelsPPL's laws call.

import ReactiveKernelsJAX
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl, LinearAlgebra
import ReactiveKernelsJS
using ReactiveKernels: FactorizationFailure, NumericalFailure, ODESolveFailure,
    cpp_source, js_source, js_run
using DifferentiationInterface: AutoEnzyme, gradient
import Enzyme, Eigen_jll
include("../../ReactiveKernelsJAX/test/jax_python.jl")

const EIGEN_INCLUDE = let override = get(ENV, "RK_CPP_EIGEN_INCLUDE", "")
    isempty(override) ? joinpath(Eigen_jll.artifact_dir, "include", "eigen3") : override
end

# A covariance computed from two log scales, `s1^2 .* I + s2^2 .* J` with `J`
# a block of ones: positive definite mathematically, but at log s1 = -25 or
# log s2 = 20 its identity part is lost to rounding and the matrix is the
# rank-one `J` scaled, whose second pivot is not positive.
@kernel factored_density(u::Vector{Float64}, y::Vector{Float64}, E::Matrix{Float64},
                         J::Matrix{Float64}) = begin
    A = exp(2 * u[1]) .* E .+ exp(2 * u[2]) .* J
    F = rk_cholesky_lower(A, FactorizationFailure("the covariance is not positive definite"))
    z = F \ y
    total = -0.5 * sum(abs2, z) - sum(log(F[i, i]) for i in 1:size(F, 1))
    return total
end
# The same kernel with the failure callers passed before this type existed.
@kernel argument_density(u::Vector{Float64}, y::Vector{Float64}, E::Matrix{Float64},
                         J::Matrix{Float64}) = begin
    A = exp(2 * u[1]) .* E .+ exp(2 * u[2]) .* J
    F = ReactiveKernels._cholesky_lower(A, ArgumentError("the covariance is not positive definite"))
    z = LowerTriangular(F) \ y
    total = -0.5 * sum(abs2, z) - sum(log(F[i, i]) for i in 1:size(F, 1))
    return total
end

# A pivot checked directly, as a runtime check and as an authored throw.
@traceable function checked_pivot(p)
    p > 0 || throw(FactorizationFailure("the pivot is not positive"))
    p
end
@kernel thrown_pivot(x::Float64) = begin
    p = checked_pivot(1.0 - exp(x))
    total = log(p) - x * x
    return total
end
@kernel checked_pivot_density(x::Float64) = begin
    p = begin
        c = 1.0 - exp(x)
        ReactiveKernels._runtime_check(c > 0, FactorizationFailure("the pivot is not positive"))
        c
    end
    total = log(p) - x * x
    return total
end

@kernel plain_square(x::Float64) = begin
    total = x * x
    return total
end

const K = 3
const Y = [0.3, -0.2, 0.5]
const E = Matrix{Float64}(I, K, K)
const J = ones(K, K)
const GOOD = [0.1, -0.3]
const BAD = ([-25.0, 0.0], [0.0, 20.0])
const MESSAGE = "the covariance is not positive definite"

@testset "FactorizationFailure is a NumericalFailure with its message" begin
    e = FactorizationFailure(MESSAGE)
    @test e isa NumericalFailure && e isa Exception
    @test sprint(showerror, e) == MESSAGE
    @test ODESolveFailure <: NumericalFailure
    @test_throws FactorizationFailure ReactiveKernels._runtime_check(false, e)
    @test ReactiveKernels._runtime_check(true, e) === nothing
    @test_throws FactorizationFailure ReactiveKernels._cholesky_lower([1.0 1.0; 1.0 1.0], e)
    @test ReactiveKernels._cholesky_lower([4.0 2.0; 2.0 5.0], e) ≈ [2.0 0.0; 1.0 2.0]
    A = [4.0 NaN; 2.0 5.0]
    @test (@inferred rk_cholesky_lower(A, e)) == rk_cholesky_lower(A)
    for bad in ([0.0;;], [NaN;;], [1.0 1.0; 1.0 1.0])
        @test_throws e rk_cholesky_lower(bad, e)
        @test_throws PosDefException rk_cholesky_lower(bad)
    end
    # The wrong shape is a bug in the model, not the factorization's failure.
    @test_throws ArgumentError rk_cholesky_lower(zeros(2, 3), e)
end

@testset "native: the failed point throws, the others agree with today's kernel" begin
    native = prepare(factored_density; have = (:u, :y, :E, :J), want = :total)
    before = prepare(argument_density; have = (:u, :y, :E, :J), want = :total)
    value = native(GOOD, Y, E, J)
    @test isfinite(value) && value == before(GOOD, Y, E, J)
    for u in BAD
        err = try native(u, Y, E, J); nothing catch e; e end
        @test err isa FactorizationFailure && sprint(showerror, err) == MESSAGE
        @test_throws ArgumentError before(u, Y, E, J)
    end
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    g = gradient(u -> native(u, Y, E, J), backend, GOOD)
    @test all(isfinite, g)
    @test g == gradient(u -> before(u, Y, E, J), backend, GOOD)
    # Against central differences of the closed form.
    closed(u) = (A = exp(2u[1]) .* E .+ exp(2u[2]) .* J;
                 -0.5 * dot(Y, A \ Y) - 0.5 * logdet(A))
    @test closed(GOOD) ≈ value rtol = 1e-12
    h = 1e-6
    fd = [(closed(GOOD .+ h .* (1:2 .== i)) - closed(GOOD .- h .* (1:2 .== i))) / 2h for i in 1:2]
    @test g ≈ fd rtol = 1e-6
    # Under Enzyme reverse the throw ends the evaluation, as for an ODE solve.
    for u in BAD
        @test_throws FactorizationFailure gradient(u -> native(u, Y, E, J), backend, u)
    end
    for k in (thrown_pivot, checked_pivot_density)
        f = prepare(k; have = (:x,), want = :total)
        @test f(-0.5) ≈ log(1 - exp(-0.5)) - 0.25
        @test_throws FactorizationFailure f(0.5)
    end
end

@testset "JAX: a rejecting function answers -inf, the others raise" begin
    source = jax_source(factored_density; have = (:u, :y, :E, :J),
                        functions = (density = :total, value = :total), rejecting = (:density,))
    text = string(source)
    # A rejecting check (`_rk_reject`), so the module runs through checkify.
    @test occursin("_rk_reject(", text) && occursin("_rk_rejecting(", text) &&
          occursin("_rk_raising(", text)
    # `ArgumentError` stays an ordinary check: no rejection.
    plain = string(jax_source(argument_density; have = (:u, :y, :E, :J),
                              functions = (density = :total,), rejecting = (:density,)))
    @test !occursin("_rk_reject(", plain)
    # A module that runs through checkify names its requirement on import.
    fork = first(jax_requirements(source))
    @test occursin(r"^jax @ git\+https://github\.com/nsiccha/jax@[0-9a-f]{40}$", fork)
    @test occursin("pip install '$fork'", text)
    @test jax_requirements(source) == [fork, "numpy", "scipy"]
    # Saved modules may predate the batched-loop or the checkpoint fix.
    for rev in ("d8e9d3cf8420675b93debd4d425b1028c0f96b7f", "d9060efacb6acdeebb650b6a57f6eb9b34c3f1e4")
        old_fork = "jax @ git+https://github.com/nsiccha/jax@" * rev
        saved = JAXSource(replace(text, fork => old_fork), source.functions)
        @test fork != old_fork
        @test jax_requirements(saved) == jax_requirements(source)
    end
    @test jax_requirements(jax_source(plain_square; have = (:x,), want = :total)) == ["jax"]
    @test ReactiveKernels._jax_text_requirements(ReactiveKernelsJAX._JAX_ODE_SOLVE) == ["jax", "diffrax", "equinox"]
    pivots = [jax_source(k; have = (:x,), functions = (density = :total, value = :total),
                         rejecting = (:density,)) for k in (thrown_pivot, checked_pivot_density)]
    @test all(s -> occursin("_rk_reject(", string(s)), pivots)
    in_band = jax_source(factored_density; have = (:u, :y, :E, :J),
                         functions = (density = :total,), rejecting = (:density,), runtime_checks = :nan)
    if rk_jax_available()
        native = prepare(factored_density; have = (:u, :y, :E, :J), want = :total)
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        got = rk_jax_evaluate(source, "density", (GOOD, Y, E, J); grad = :joint)
        @test got.value ≈ native(GOOD, Y, E, J) rtol = 1e-12
        @test got.joint_value ≈ got.value rtol = 1e-12
        @test got.grad ≈ gradient(u -> native(u, Y, E, J), backend, GOOD) rtol = 1e-10
        before = rk_jax_evaluate(jax_source(argument_density; have = (:u, :y, :E, :J),
                                            functions = (density = :total,)),
                                 "density", (GOOD, Y, E, J); grad = :joint)
        @test got.value ≈ before.value rtol = 1e-14
        @test got.grad ≈ before.grad rtol = 1e-14
        for u in BAD
            # -inf also from jax.value_and_grad, as a sampler evaluates it.
            failed = rk_jax_evaluate(source, "density", (u, Y, E, J); grad = :joint)
            @test failed.value == -Inf && failed.joint_value == -Inf
            @test_throws Regex(MESSAGE) rk_jax_evaluate(source, "value", (u, Y, E, J))
            @test rk_jax_evaluate(in_band, "density", (u, Y, E, J)).value == -Inf
        end
        @test rk_jax_evaluate(in_band, "density", (GOOD, Y, E, J)).value ≈ got.value rtol = 1e-12
        for s in pivots
            @test rk_jax_evaluate(s, "density", (-0.5,)).value ≈ log(1 - exp(-0.5)) - 0.25
            @test rk_jax_evaluate(s, "density", (0.5,)).value == -Inf
            @test_throws r"the pivot is not positive" rk_jax_evaluate(s, "value", (0.5,))
        end
    else
        @test_skip false
    end
end

# The portable record ABI: inputs in HAVE order, one scalar output.
struct MatrixIn; data::Ptr{Float64}; rows::Int64; cols::Int64; end
struct VectorIn; data::Ptr{Float64}; length::Int64; end
port(x::Matrix{Float64}) = MatrixIn(pointer(x), size(x)...)
port(x::Vector{Float64}) = VectorIn(pointer(x), length(x))

@testset "C++: status 11 and rk_cpp::factorization_failure" begin
    @test ReactiveKernelsCpp._cpp_exception_info(FactorizationFailure) ==
          (11, "rk_cpp::factorization_failure")
    # The R and WebAssembly bindings name each status (index status + 1).
    @test ReactiveKernelsCpp._CPP_STATUS_MEANINGS[10:12] ==
          ("ODE solve failure", "authored error", "factorization failure")
    portable = cpp_source(factored_density; want = :total, name = :factored, runtime = :portable)
    before = cpp_source(argument_density; want = :total, name = :before, runtime = :portable)
    # The factor's failure is the exception's status: 11, where `ArgumentError` is 1.
    failure_status(source) = match(r"auto (\w+) = (\d+);\n\s*auto \w+ = rk_cpp::linalg_cholesky<double>\(rk_context, \w+, \1\);",
                                   source)[2]
    @test failure_status(portable) == "11" && failure_status(before) == "1"
    # An authored throw, and the same failure of a direct `_runtime_check`.
    pivots = [cpp_source(thrown_pivot; want = :total, name = :pivot, runtime)
              for runtime in (:portable, :exceptions)]
    checked = [cpp_source(checked_pivot_density; want = :total, name = :checked, runtime)
               for runtime in (:portable, :exceptions)]
    @test occursin(r"auto \w+ = 11;", pivots[1])
    @test occursin("throw rk_cpp::factorization_failure(", pivots[2]) &&
          occursin("struct numerical_failure : std::runtime_error", pivots[2]) &&
          occursin("struct factorization_failure : numerical_failure", pivots[2])
    # Only a translation that throws one defines the exception runtime's types.
    @test !occursin("numerical_failure", cpp_source(plain_square; want = :total, runtime = :exceptions))
    @test !occursin("numerical_failure", portable)
    compiler = Sys.which("c++")
    if compiler === nothing || !isdir(EIGEN_INCLUDE)
        @test_skip "a C++17 compiler and Eigen's headers are needed for numerical checks"
        return
    end
    native = prepare(factored_density; have = (:u, :y, :E, :J), want = :total)
    mktempdir() do dir
        file = joinpath(dir, "portable.cpp")
        library = joinpath(dir, "portable." * Libdl.dlext)
        write(file, join([portable, before, pivots[1], checked[1]], "\n"))
        run(`$compiler -std=c++17 -O2 -fPIC -shared -fno-exceptions -isystem $EIGEN_INCLUDE $file -o $library`)
        handle = Libdl.dlopen(library)
        call(name, args...) = GC.@preserve args begin
            out = Ref(NaN)
            inputs = Ref(map(port, args))
            status = ccall(Libdl.dlsym(handle, name), Cint, (Ptr{Cvoid}, Ptr{Cdouble}), inputs, out)
            status, out[]
        end
        s, v = call(:factored, GOOD, Y, E, J)
        @test s == 0
        @test v ≈ native(GOOD, Y, E, J) rtol = 1e-12
        @test call(:before, GOOD, Y, E, J) == (s, v)
        for u in BAD
            @test first(call(:factored, u, Y, E, J)) == 11
            @test first(call(:before, u, Y, E, J)) == 1
        end
        for name in (:pivot, :checked)
            f = Libdl.dlsym(handle, name)
            out = Ref(NaN)
            @test ccall(f, Cint, (Cdouble, Ptr{Cdouble}), -0.5, out) == 0
            @test out[] ≈ log(1 - exp(-0.5)) - 0.25
            @test ccall(f, Cint, (Cdouble, Ptr{Cdouble}), 0.5, out) == 11
        end
        Libdl.dlclose(handle)
    end
    mktempdir() do dir
        file = joinpath(dir, "exceptions.cpp")
        library = joinpath(dir, "exceptions." * Libdl.dlext)
        driver = raw"""
            #include <cstring>
            // A caller that rejects a numerical failure catches its base type.
            template<class F> double rejected(F f, double x, int* kind) {
              *kind = 0;
              try { return f(x); }
              catch (const rk_cpp::numerical_failure& e) {
                *kind = std::strcmp(e.what(), "the pivot is not positive") == 0 ? 11 : -1;
                return -std::numeric_limits<double>::infinity();
              }
            }
            extern "C" double rejecting(double x, int* kind) { return rejected(pivot, x, kind); }
            extern "C" double rejecting_check(double x, int* kind) { return rejected(checked, x, kind); }
            """
        write(file, join([pivots[2], checked[2], driver], "\n"))
        run(`$compiler -std=c++17 -O2 -fPIC -shared $file -o $library`)
        handle = Libdl.dlopen(library)
        for name in (:rejecting, :rejecting_check)
            kind = Ref(Cint(-2))
            f = Libdl.dlsym(handle, name)
            @test ccall(f, Cdouble, (Cdouble, Ptr{Cint}), -0.5, kind) ≈ log(1 - exp(-0.5)) - 0.25
            @test kind[] == 0
            @test ccall(f, Cdouble, (Cdouble, Ptr{Cint}), 0.5, kind) == -Inf
            @test kind[] == 11
        end
        Libdl.dlclose(handle)
    end
end

@testset "JavaScript: a JuliaError named FactorizationFailure" begin
    node = ReactiveKernelsJS.default_node()
    for k in (thrown_pivot, checked_pivot_density)
        source = js_source(k; have = (:x,), want = :total, name = :density)
        @test occursin("FactorizationFailure", source)
        if node === nothing
            @test_skip false
            continue
        end
        good, bad = js_run(source, :density, [(-0.5,), (0.5,)])
        @test good.error === nothing && good.value ≈ log(1 - exp(-0.5)) - 0.25
        @test bad.value === nothing && bad.julia_error && bad.error == "FactorizationFailure" &&
              bad.message == "the pivot is not positive"
    end
end

end
