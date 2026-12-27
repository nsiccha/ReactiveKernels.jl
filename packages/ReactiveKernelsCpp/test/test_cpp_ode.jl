# `cpp_source` translates `rk_ode_rk45_tol` into Boost.odeint's Dormand–Prince
# 5(4) dense-output solve (`src/cpp_ode.jl`), in both runtimes. The emitted
# sources are compiled and called here:
# - the two runtimes give the same numbers bit for bit and the same status;
# - values match closed forms within the requested tolerance;
# - invalid input, a wrong right-hand side length, a domain error inside the
#   right-hand side and a failed solve are told apart;
# - where the native bridge is loaded (the ReactiveKernelsPPLExamples suite
#   includes this file with OrdinaryDiffEq's DP5), values agree with native
#   within the tolerance and each failure is the one native throws.
#
# Compiling needs a C++17 compiler and the Boost headers. They are found on
# the compiler's own include path or in the directory `RK_CPP_BOOST_INCLUDE`
# names; without them the compiled checks are skipped and the emission checks
# still run.
module CppOdeTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: cpp_source, CppEmissionError
include("../../ReactiveKernels/test/cpp_test_helpers.jl")

const NATIVE = Base.get_extension(ReactiveKernels, :ReactiveKernelsLowOrderRKExt) !== nothing

@traceable cpp_ode_decay(t, y, rate) = [-rate * y[1]]
@traceable cpp_ode_oscillator(t, y, w) = [y[2], -w * w * y[1]]
# A transit chain as long as its state, with an input that switches off at
# `stop`: a loop over a runtime length, fresh storage in every evaluation, a
# vector parameter and a branch on time.
# Storage of the type of a product of the inputs: the form that also serves
# native Julia's bridge, which evaluates a right-hand side on dual numbers.
@traceable function cpp_ode_chain(t, y, rates, stop)
    dy = fill(zero(rates[1] * y[1]), length(y))
    input = t < stop ? 1.0 : 0.0
    dy[1] = input - rates[1] * y[1]
    for i in 2:length(y)
        dy[i] = rates[i - 1] * y[i - 1] - rates[i] * y[i]
    end
    dy
end
@traceable cpp_ode_blowup(t, y) = [y[1] * y[1]]
@traceable cpp_ode_nan_after(t, y, at) = t > at ? [NaN] : [-y[1]]
@traceable cpp_ode_wrong_length(t, y) = [y[1], y[1]]
@traceable cpp_ode_log(t, y) = [log(y[1])]
@traceable cpp_ode_scalar(t, y) = -y[1]
# Plain functions, not `@traceable`, are translated from their lowered code:
# a branch-free one since 0.2.94, one with a branch since 0.2.111.
cpp_ode_plain(t, y) = [-y[1]]
cpp_ode_branch(t, y) = y[1] > 0 ? [-y[1]] : [y[1]]
# A plain function with a loop is refused: the lowered-code reader rebuilds no
# structured loop, and a loop whose trip count is data is never unrolled
# (CONTRIBUTING.md, "Data-dependent iteration").
function cpp_ode_untraced(t, y)
    dy = similar(y)
    for i in eachindex(y)
        dy[i] = -y[i]
    end
    dy
end

# Every entry of the solution in Julia's column order, read by linear index.
@traceable function cpp_ode_flat(values)
    out = zeros(length(values))
    for k in eachindex(out)
        out[k] = values[k]
    end
    out
end

@kernel cpp_ode_scalars(y0::Float64, t1::Float64, rate::Float64) = begin
    values = rk_ode_rk45_tol(cpp_ode_decay, [y0], 0.0, [t1], 1e-8, 1e-8, 100000, rate)
    result = values[1, 1]
end
@kernel cpp_ode_oscillation(initial::Vector{Float64}, start::Float64, times::Vector{Float64},
                            w::Float64, rtol::Float64, atol::Float64, mx::Int64) = begin
    values = rk_ode_rk45_tol(cpp_ode_oscillator, initial, start, times, rtol, atol, mx, w)
    flat = cpp_ode_flat(values)
end
# The solve inside a recorded helper that returns the matrix.
@traceable cpp_ode_solve(initial, times, w) =
    rk_ode_rk45_tol(cpp_ode_oscillator, initial, 0.0, times, 1e-8, 1e-8, 100000, w)
@kernel cpp_ode_shape(initial::Vector{Float64}, times::Vector{Float64}, w::Float64) = begin
    values = cpp_ode_solve(initial, times, w)
    summary = begin
        rows, cols = size(values)
        total = 0.0
        for value in values
            total += value
        end
        [Float64(rows), Float64(cols), Float64(size(values, 1)), Float64(size(values, 2)),
         Float64(size(values, 3)), Float64(length(values)), values[end, end], values[end],
         values[end, 1], values[1, end], sum(values), total]
    end
end
@kernel cpp_ode_transit(initial::Vector{Float64}, times::Vector{Float64}, rates::Vector{Float64},
                        stop::Float64, tol::Float64, mx::Int64) = begin
    values = rk_ode_rk45_tol(cpp_ode_chain, initial, 0.0, times, tol, tol, mx, rates, stop)
    flat = cpp_ode_flat(values)
end
@kernel cpp_ode_integer_inputs(initial::Vector{Int64}, n::Int64, rate::Float64) = begin
    values = rk_ode_rk45_tol(cpp_ode_decay, initial, 0, 1:n, 1e-8, 1e-8, 100000, rate)
    flat = cpp_ode_flat(values)
end
@kernel cpp_ode_failing(times::Vector{Float64}, mx::Int64) = begin
    values = rk_ode_rk45_tol(cpp_ode_blowup, [1.0], 0.0, times, 1e-8, 1e-8, mx)
    flat = cpp_ode_flat(values)
end
@kernel cpp_ode_nan(times::Vector{Float64}, at::Float64) = begin
    values = rk_ode_rk45_tol(cpp_ode_nan_after, [1.0], 0.0, times, 1e-8, 1e-8, 10000, at)
    flat = cpp_ode_flat(values)
end
@kernel cpp_ode_wrong(times::Vector{Float64}) = begin
    values = rk_ode_rk45_tol(cpp_ode_wrong_length, [1.0], 0.0, times, 1e-8, 1e-8, 10000)
    flat = cpp_ode_flat(values)
end
@kernel cpp_ode_domain(initial::Vector{Float64}, times::Vector{Float64}) = begin
    values = rk_ode_rk45_tol(cpp_ode_log, initial, 0.0, times, 1e-8, 1e-8, 10000)
    flat = cpp_ode_flat(values)
end
@kernel cpp_ode_row(times::Vector{Float64}, row::Int64, column::Int64) = begin
    values = rk_ode_rk45_tol(cpp_ode_oscillator, [1.0, 0.0], 0.0, times, 1e-8, 1e-8, 10000, 1.0)
    result = values[row, column]
end
@kernel cpp_ode_none(times::Vector{Float64}) = begin
    total = sum(times)
end

# Kernels the emitter refuses, each with the reason it gives.
@kernel cpp_ode_bdf(times::Vector{Float64}) = begin
    values = rk_ode_bdf_tol(cpp_ode_decay, [1.0], 0.0, times, 1e-8, 1e-8, 10000, 1.0)
    result = values[1, 1]
end
@kernel cpp_ode_untraced_rhs(times::Vector{Float64}) = begin
    values = rk_ode_rk45_tol(cpp_ode_untraced, [1.0], 0.0, times, 1e-8, 1e-8, 10000)
    result = values[1, 1]
end
@kernel cpp_ode_plain_rhs(times::Vector{Float64}) = begin
    values = rk_ode_rk45_tol(cpp_ode_plain, [1.0], 0.0, times, 1e-8, 1e-8, 10000)
    result = values[1, 1]
end
@kernel cpp_ode_branch_rhs(times::Vector{Float64}) = begin
    values = rk_ode_rk45_tol(cpp_ode_branch, [1.0], 0.0, times, 1e-8, 1e-8, 10000)
    result = values[1, 1]
end
@kernel cpp_ode_scalar_rhs(times::Vector{Float64}) = begin
    values = rk_ode_rk45_tol(cpp_ode_scalar, [1.0], 0.0, times, 1e-8, 1e-8, 10000)
    result = values[1, 1]
end
@kernel cpp_ode_float_limit(times::Vector{Float64}) = begin
    values = rk_ode_rk45_tol(cpp_ode_decay, [1.0], 0.0, times, 1e-8, 1e-8, 1e4, 1.0)
    result = values[1, 1]
end
@kernel cpp_ode_scalar_state(times::Vector{Float64}) = begin
    values = rk_ode_rk45_tol(cpp_ode_decay, 1.0, 0.0, times, 1e-8, 1e-8, 10000, 1.0)
    result = values[1, 1]
end
@kernel cpp_ode_slice(times::Vector{Float64}) = begin
    values = rk_ode_rk45_tol(cpp_ode_decay, [1.0], 0.0, times, 1e-8, 1e-8, 10000, 1.0)
    column = values[:, 1]
end
@kernel cpp_ode_write(times::Vector{Float64}) = begin
    result = begin
        values = rk_ode_rk45_tol(cpp_ode_decay, [1.0], 0.0, times, 1e-8, 1e-8, 10000, 1.0)
        values[1, 1] = 2.0
        values[1, 1]
    end
end
@kernel cpp_ode_copy(times::Vector{Float64}) = begin
    values = rk_ode_rk45_tol(cpp_ode_decay, [1.0], 0.0, times, 1e-8, 1e-8, 10000, 1.0)
    result = copy(values)[1, 1]
end
@kernel cpp_ode_vector_size(times::Vector{Float64}) = begin
    result = times[size(times, 1)] + size(times, 2)
end

const VECTOR = (Ptr{Cdouble}, Int64)
const RESULT = (Ptr{Cdouble}, Int64, Ref{Int64})
# (kernel, WANT, C name, C argument types, C++ argument list of the checked wrapper)
const KERNELS = (
    (cpp_ode_scalars, :result, "scalars", (Cdouble, Cdouble, Cdouble),
        "double y0, double t1, double rate", "y0, t1, rate"),
    (cpp_ode_oscillation, :flat, "oscillation", (VECTOR..., Cdouble, VECTOR..., Cdouble, Cdouble, Cdouble, Int64),
        "const double* y, int64_t n, double start, const double* ts, int64_t m, double w, double rtol, double atol, int64_t mx",
        "y, n, start, ts, m, w, rtol, atol, mx"),
    (cpp_ode_shape, :summary, "shape", (VECTOR..., VECTOR..., Cdouble),
        "const double* y, int64_t n, const double* ts, int64_t m, double w", "y, n, ts, m, w"),
    (cpp_ode_transit, :flat, "transit", (VECTOR..., VECTOR..., VECTOR..., Cdouble, Cdouble, Int64),
        "const double* y, int64_t n, const double* ts, int64_t m, const double* rates, int64_t k, double stop, double tol, int64_t mx",
        "y, n, ts, m, rates, k, stop, tol, mx"),
    (cpp_ode_integer_inputs, :flat, "integers", (Ptr{Int64}, Int64, Int64, Cdouble),
        "const int64_t* y, int64_t n, int64_t count, double rate", "y, n, count, rate"),
    (cpp_ode_failing, :flat, "failing", (VECTOR..., Int64),
        "const double* ts, int64_t m, int64_t mx", "ts, m, mx"),
    (cpp_ode_nan, :flat, "nan", (VECTOR..., Cdouble), "const double* ts, int64_t m, double at", "ts, m, at"),
    (cpp_ode_wrong, :flat, "wrong", VECTOR, "const double* ts, int64_t m", "ts, m"),
    (cpp_ode_domain, :flat, "domain", (VECTOR..., VECTOR...),
        "const double* y, int64_t n, const double* ts, int64_t m", "y, n, ts, m"),
    (cpp_ode_row, :result, "row", (VECTOR..., Int64, Int64),
        "const double* ts, int64_t m, int64_t row, int64_t column", "ts, m, row, column"),
    (cpp_ode_write, :result, "write", VECTOR, "const double* ts, int64_t m", "ts, m"),
    (cpp_ode_plain_rhs, :result, "plain", VECTOR, "const double* ts, int64_t m", "ts, m"),
    (cpp_ode_branch_rhs, :result, "branch", VECTOR, "const double* ts, int64_t m", "ts, m"),
    (cpp_ode_copy, :result, "copy", VECTOR, "const double* ts, int64_t m", "ts, m"),
    (cpp_ode_slice, :column, "slice", VECTOR, "const double* ts, int64_t m", "ts, m"),
    (cpp_ode_vector_size, :result, "vector_size", VECTOR, "const double* ts, int64_t m", "ts, m"),
)
scalar_want(want) = want === :result

# The exceptions runtime behind the portable runtime's ABI: each exception a
# status, numbered as the portable runtime numbers the same condition.
function checked_wrapper(name, want, parameters, arguments)
    call = scalar_want(want) ?
        "*checked_result = ode_$name($arguments); return 0;" :
        "*checked_count = ode_$name($arguments, checked_result, checked_capacity); return 0;"
    result = scalar_want(want) ? "double* checked_result" :
        "double* checked_result, int64_t checked_capacity, int64_t* checked_count"
    """
    extern "C" int checked_$name($parameters, $result) {
      try { $call }
      catch (const rk_cpp::ode_solve_failure&) { return 9; }
      catch (const std::overflow_error&) { return 8; }
      catch (const std::length_error&) { return 6; }
      catch (const std::out_of_range&) { return 3; }
      catch (const std::domain_error&) { return 4; }
      catch (const std::invalid_argument&) { return 1; }
    }
    """
end

# One C argument per C type: a vector spreads into its pointer and length.
spread(args) = Any[x for a in args for x in (a isa AbstractVector ? (a, length(a)) : (a,))]

# (status, value) of one call; the value is `nothing` unless the status is 0.
function call(pointer, types, want, args; capacity = 256)
    arguments = spread(args)
    if scalar_want(want)
        output = Ref(-99.0)
        status = eval(:(ccall($pointer, Cint, ($(types...), Ref{Cdouble}), $(arguments...), $output)))
        return status, status == 0 ? output[] : nothing
    end
    output, count = fill(-99.0, capacity), Ref(Int64(-1))
    status = eval(:(ccall($pointer, Cint, ($(types...), $(RESULT...)), $(arguments...), $output, $capacity, $count)))
    status == 0 || return status, nothing
    status, output[1:count[]]
end

native_status(e) = e isa ReactiveKernels.ODESolveFailure ? 9 : e isa DomainError ? 4 :
    e isa Union{ArgumentError,DimensionMismatch} ? 1 : e isa BoundsError ? 3 : rethrow(e)
function native(kernel, want, args)
    value = try
        prepare(kernel; want)(args...)
    catch e
        return native_status(e), nothing
    end
    0, value
end

@testset "C++ rk_ode_rk45_tol" begin
    @testset "emission" begin
        for runtime in (:exceptions, :portable)
            source = cpp_source(cpp_ode_oscillation; want = :flat, name = :ode, runtime)
            @test count("#include <boost/numeric/odeint.hpp>", source) == 1
            @test occursin("rk_cpp::ode_rk45(", source)
            @test !occursin("__RK_CPP_ERROR_RETURN__", source)
            # One solver text serves every kernel that calls it; a kernel that
            # makes no ODE call carries neither it nor the Boost include.
            @test !occursin("boost", cpp_source(cpp_ode_none; want = :total, name = :none, runtime))
            for (kernel, want, reason) in (
                    (cpp_ode_bdf, :result, "`rk_ode_bdf_tol` (FBDF) has no C++ translation yet"),
                    (cpp_ode_untraced_rhs, :result, ("`cpp_ode_untraced` has loops", "the right-hand side of `rk_ode_rk45_tol`")),
                    (cpp_ode_scalar_rhs, :result, "it returns a `Float64`"),
                    (cpp_ode_float_limit, :result, "the step limit of `rk_ode_rk45_tol` has type `Float64`"),
                    (cpp_ode_scalar_state, :result, "the initial state of `rk_ode_rk45_tol` has type `Float64`"))
                error = try
                    cpp_source(kernel; want, name = :refused, runtime)
                    nothing
                catch e
                    e
                end
                @test error isa CppEmissionError
                @test error isa CppEmissionError && all(r -> occursin(r, error.message), reason isa String ? (reason,) : reason)
            end
        end
    end

    compiler = Sys.which("c++")
    include_flags, boost = cpp_boost("boost/numeric/odeint.hpp"; compiler)
    if !boost
        @test_skip "a C++17 compiler and the Boost headers are needed to compile the emitted ODE solve"
    else
        mktempdir() do dir
            exceptions = String[]
            portable = String[]
            for (kernel, want, name, _, parameters, arguments) in KERNELS
                push!(exceptions, cpp_source(kernel; want, name = Symbol("ode_", name), runtime = :exceptions),
                      checked_wrapper(name, want, parameters, arguments))
                push!(portable, cpp_source(kernel; want, name = Symbol("ode_", name), runtime = :portable))
            end
            libraries = map((("exceptions", exceptions, ``), ("portable", portable, `-fno-exceptions`))) do (label, sources, flags)
                file, library = joinpath(dir, label * ".cpp"), joinpath(dir, label * "." * Libdl.dlext)
                write(file, join(sources, "\n"))
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $include_flags $file -o $library`)
                Libdl.dlopen(library)
            end
            try
                pointers = Dict(name => (Libdl.dlsym(libraries[1], Symbol("checked_", name)),
                                         Libdl.dlsym(libraries[2], Symbol("ode_", name)))
                                for (_, _, name, _, _, _) in KERNELS)
                entry(name) = only(k for k in KERNELS if k[3] == name)
                # Both runtimes, compared with each other and, where it is
                # loaded, with the native bridge. `accuracy` bounds the
                # difference from native in units of the tolerance scale.
                function both(name, args...; tolerance = 1e-8, accuracy = 200, capacity = 256, native_too = true)
                    kernel, want, _, types, _, _ = entry(name)
                    a = call(pointers[name][1], types, want, args; capacity)
                    b = call(pointers[name][2], types, want, args; capacity)
                    @test a[1] == b[1]
                    @test a[2] == b[2]
                    if NATIVE && native_too
                        status, value = native(kernel, want, args)
                        @test status == b[1]
                        if status == 0 && b[1] == 0
                            scale = tolerance * accuracy
                            @test all(abs.(b[2] .- value) .<= scale .* (1 .+ abs.(value)))
                        end
                    end
                    b
                end

                @testset "closed forms" begin
                    for (y0, t1, rate) in ((1.0, 1.0, 0.5), (2.0, 3.0, 1.5), (1.0, 10.0, 0.1), (-3.0, 0.25, 4.0))
                        status, value = both("scalars", y0, t1, rate)
                        @test status == 0
                        @test isapprox(value, y0 * exp(-rate * t1); rtol = 1e-6)
                    end
                    for w in (0.5, 1.0, 3.0), m in (1, 2, 7)
                        times = m == 1 ? [6.0] : collect(range(0.4, 6.0; length = m))
                        status, value = both("oscillation", [1.0, 0.0], 0.0, times, w, 1e-9, 1e-9, 100000;
                                             tolerance = 1e-9)
                        @test status == 0
                        @test length(value) == 2m
                        @test isapprox(value, [cos.(w .* times); -w .* sin.(w .* times)]; atol = 2e-6)
                    end
                    # A start other than zero, and tolerances of different sizes.
                    times = [1.5, 2.0, 4.0]
                    status, value = both("oscillation", [0.0, 2.0], 1.0, times, 2.0, 1e-7, 1e-10, 100000;
                                         tolerance = 1e-7)
                    @test status == 0
                    @test isapprox(value, [sin.(2.0 .* (times .- 1.0)); 2.0 .* cos.(2.0 .* (times .- 1.0))]; atol = 1e-4)
                    status, value = both("integers", [2], 4, 0.5)
                    @test status == 0
                    @test isapprox(value, 2.0 .* exp.(-0.5 .* (1:4)); rtol = 1e-6)
                end

                @testset "matrix reads" begin
                    times = [0.5, 1.0, 2.0]
                    @test both("write", times) == (0, 2.0)
                    for name in ("plain", "branch")
                        rhs_status, rhs_value = both(name, times)
                        @test rhs_status == 0
                        @test isapprox(rhs_value, exp(-0.5); rtol = 1e-6)
                    end
                    copy_status, copy_value = both("copy", times)
                    @test copy_status == 0
                    @test isapprox(copy_value, exp(-0.5); rtol = 1e-6)
                    # A column of the solution is a fresh vector, as in Julia.
                    slice_status, column = both("slice", times)
                    @test slice_status == 0
                    @test isapprox(column, exp.(-times); rtol = 1e-6)
                    @test both("vector_size", times) == (0, 3.0)
                    status, flat = both("oscillation", [1.0, 0.0], 0.0, times, 1.5, 1e-8, 1e-8, 100000)
                    status, summary = both("shape", [1.0, 0.0], times, 1.5)
                    @test status == 0
                    @test summary[1:6] == [3.0, 2.0, 3.0, 2.0, 1.0, 6.0]
                    @test summary[7:10] == [flat[6], flat[6], flat[3], flat[4]]
                    @test summary[11] == foldl(+, flat; init = 0.0)
                    @test summary[12] == foldl(+, flat; init = 0.0)
                    status, unit = both("oscillation", [1.0, 0.0], 0.0, times, 1.0, 1e-8, 1e-8, 10000)
                    for (row, column, expected) in ((1, 1, 0), (2, 1, 0), (3, 2, 0), (0, 1, 3), (4, 1, 3), (1, 0, 3), (1, 3, 3))
                        status, value = both("row", times, row, column)
                        @test status == expected
                        expected == 0 && @test value == unit[(column - 1) * 3 + row]
                    end
                end

                @testset "runtime-sized state" begin
                    for n in (1, 2, 5, 12), tol in (1e-6, 1e-9)
                        rates = [0.3 + 0.1i for i in 1:n]
                        times = [0.5, 1.0, 2.5, 4.0, 8.0]
                        status, value = both("transit", zeros(n), times, rates, 3.0, tol, 100000;
                                             tolerance = tol, accuracy = 2000, capacity = 5n)
                        @test status == 0
                        @test length(value) == 5n
                        status, reference = both("transit", zeros(n), times, rates, 3.0, 1e-12, 1000000;
                                                 tolerance = 1e-12, accuracy = 1e6, capacity = 5n)
                        @test status == 0
                        @test all(abs.(value .- reference) .<= 2000 * tol)
                    end
                end

                @testset "failures and invalid input" begin
                    oscillation(; initial = [1.0, 0.0], start = 0.0, times = [1.0, 2.0], w = 1.0,
                                rtol = 1e-8, atol = 1e-8, mx = 100000, native_too = true) =
                        first(both("oscillation", initial, start, times, w, rtol, atol, mx; native_too))
                    @test oscillation() == 0
                    @test oscillation(initial = Float64[]) == 1
                    @test oscillation(times = Float64[]) == 1
                    @test oscillation(initial = [1.0, NaN]) == 4
                    @test oscillation(start = Inf) == 4
                    @test oscillation(times = [1.0, 1.0]) == 4
                    @test oscillation(times = [2.0, 1.0]) == 4
                    @test oscillation(times = [0.0, 1.0]) == 4
                    @test oscillation(times = [1.0, Inf]) == 4
                    @test oscillation(rtol = 0.0, atol = 0.0) == 4
                    @test oscillation(rtol = -1e-8) == 4
                    @test oscillation(atol = NaN) == 4
                    @test oscillation(mx = 0) == 4
                    @test oscillation(rtol = 0.0) == 0
                    @test oscillation(initial = [1.0, 0.5], atol = 0.0) == 0
                    # A relative tolerance alone, from a state with a zero in
                    # it. Boost starts with a step of 0.1 and solves this;
                    # OrdinaryDiffEq chooses its first step from the state
                    # over the tolerance, 0/0 here, and fails with a NaN step.
                    @test oscillation(atol = 0.0, native_too = false) == 0
                    NATIVE && @test first(native(cpp_ode_oscillation, :flat,
                        ([1.0, 0.0], 0.0, [1.0, 2.0], 1.0, 1e-8, 0.0, 100000))) == 9
                    # The step budget between two outputs, the same budget
                    # again after an output, and a solve that needs more.
                    @test oscillation(times = [50.0], mx = 40) == 9
                    @test oscillation(times = collect(1.0:50.0), mx = 40) == 0
                    # A solution that leaves every finite range, a right-hand
                    # side that turns NaN, one of the wrong length, and one
                    # that leaves its own domain.
                    @test first(both("failing", [0.5], 10000)) == 0
                    @test first(both("failing", [2.0], 10000)) == 9
                    @test first(both("failing", [2.0], 1000000)) == 9
                    @test first(both("nan", [0.5, 1.0], 5.0)) == 0
                    @test first(both("nan", [0.5, 1.0], 0.7)) == 9
                    @test first(both("wrong", [1.0])) == 1
                    @test first(both("domain", [2.0], [1.0])) == 0
                    @test first(both("domain", [-1.0], [1.0])) == 4
                end
            finally
                foreach(Libdl.dlclose, libraries)
            end
        end
    end
end

end
