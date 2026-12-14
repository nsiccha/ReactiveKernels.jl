module CppLogExpFunctionsTests

using ReactiveKernels, Test, Libdl, Enzyme
using ReactiveKernels: LogExpFunctions

# The reported public path: an ordinary call inside a captured helper.
@traceable transform_logistic(x) = LogExpFunctions.logistic(x)
@traceable transform_logit(x) = LogExpFunctions.logit(x)
@traceable transform_logsubexp(x, y) = LogExpFunctions.logsubexp(x, y)
@kernel logistic_kernel(x) = result = transform_logistic(x)
@kernel logit_kernel(x) = result = transform_logit(x)
@kernel logsubexp_kernel(x, y) = result = transform_logsubexp(x, y)
@kernel atanh_kernel(x) = result = atanh(x)
@kernel selected_kernel(x::Float64, on::Bool) = result = on ? transform_logit(x) : x
@kernel loop_kernel(x::Vector{Float64}) = result = begin
    total = 0.0
    for i in eachindex(x)
        total += transform_logistic(x[i])
    end
    total
end

# `logsumexp` of an array, of a tuple and along a matrix's `dims`, called in a
# graph, in a captured helper and on a plate's cells (snag
# `cpp-logsumexp-ve-4eed3801`).
const logsumexp = LogExpFunctions.logsumexp
@traceable transform_logsumexp(x) = logsumexp(x)
@kernel lse_vector(x::Vector{Float64}) = result = logsumexp(x)
@kernel lse_helper(x::Vector{Float64}) = result = transform_logsumexp(x)
@kernel lse_dotted(x::Vector{Float64}) = result = logsumexp(2.0 .* x)
@kernel lse_range(x::Vector{Float64}) = result = logsumexp(1:length(x))
@kernel lse_plate(x::Vector{Float64}) = begin
    cells = plate(eachindex(x)) do i
        x[i] / 2
    end
    result = logsumexp(cells)
end
@kernel lse_tuple(x::Vector{Float64}) = result = logsumexp((x[1], x[2], Float32(x[3])))
@kernel lse_triple(x::Vector{Float64}) = result = logsumexp((x[1], x[2], x[3]))
@kernel lse_float32(x::Vector{Float32}) = result = logsumexp(x)
@kernel lse_integers(x::Vector{Int64}) = result = logsumexp(x)
# A matrix's value, and one lane's along each dimension.
@kernel lse_matrix(x::Vector{Float64}, rows::Int64, cols::Int64, lane::Int64) =
    result = logsumexp(reshape(x, rows, cols)) + zero(lane)
@kernel lse_columns(x::Vector{Float64}, rows::Int64, cols::Int64, lane::Int64) =
    result = logsumexp(reshape(x, rows, cols); dims = 1)[1, lane]
@kernel lse_rows(x::Vector{Float64}, rows::Int64, cols::Int64, lane::Int64) =
    result = logsumexp(reshape(x, rows, cols); dims = 2)[lane, 1]

const LOGSUMEXP_VECTOR = (
    (:lse_vector, lse_vector, logsumexp), (:lse_helper, lse_helper, logsumexp),
    (:lse_dotted, lse_dotted, x -> logsumexp(2.0 .* x)), (:lse_plate, lse_plate, x -> logsumexp(x ./ 2)),
    (:lse_range, lse_range, x -> logsumexp(1:length(x))))
const LOGSUMEXP_MATRIX = (
    (:lse_matrix, lse_matrix, (A, lane) -> logsumexp(A)),
    (:lse_columns, lse_columns, (A, lane) -> logsumexp(A; dims = 1)[1, lane]),
    (:lse_rows, lse_rows, (A, lane) -> logsumexp(A; dims = 2)[lane, 1]))
# No entries, one, ties, a value near zero (the rest's exponential sum is the
# whole value), a large common offset, and non-finite entries.
const LOGSUMEXP_POINTS = [Float64[], [2.5], [0.0, -40.0], [-40.0, 0.0], [0.0, -30.0, -35.0],
    [-1.0e-9, -25.0], [3.0, 3.0, 3.0], [1000.0, 1000.0, 999.0], [-1000.0, -1000.5, -1002.0],
    [-Inf, 2.0, -Inf], [-Inf, -Inf, -Inf], [Inf, 1.0, Inf], [NaN, 1.0, 2.0], [1.0, NaN, 2.0],
    [Inf, NaN, 1.0], collect(range(-20.0; step = 0.5, length = 97))]

logsumexp_call(::Val{:portable}, fn, x::Vector{Float64}) =
    (out = Ref(NaN); (ccall(fn, Cint, (Ptr{Float64}, Int64, Ref{Float64}), x, length(x), out), out[]))
logsumexp_call(::Val{:exceptions}, fn, x::Vector{Float64}) =
    (0, ccall(fn, Float64, (Ptr{Float64}, Int64), x, length(x)))
logsumexp_call(::Val{:portable}, fn, x::Vector{Float32}) =
    (out = Ref(NaN32); (ccall(fn, Cint, (Ptr{Float32}, Int64, Ref{Float32}), x, length(x), out), out[]))
logsumexp_call(::Val{:exceptions}, fn, x::Vector{Float32}) =
    (0, ccall(fn, Float32, (Ptr{Float32}, Int64), x, length(x)))
logsumexp_call(::Val{:portable}, fn, x::Vector{Int64}) =
    (out = Ref(NaN); (ccall(fn, Cint, (Ptr{Int64}, Int64, Ref{Float64}), x, length(x), out), out[]))
logsumexp_call(::Val{:exceptions}, fn, x::Vector{Int64}) =
    (0, ccall(fn, Float64, (Ptr{Int64}, Int64), x, length(x)))
logsumexp_call(::Val{:portable}, fn, x::Vector{Float64}, rows, cols, lane) = (out = Ref(NaN);
    (ccall(fn, Cint, (Ptr{Float64}, Int64, Int64, Int64, Int64, Ref{Float64}),
        x, length(x), rows, cols, lane, out), out[]))
logsumexp_call(::Val{:exceptions}, fn, x::Vector{Float64}, rows, cols, lane) =
    (0, ccall(fn, Float64, (Ptr{Float64}, Int64, Int64, Int64, Int64), x, length(x), rows, cols, lane))

const OPERATIONS = ((:logistic, logistic_kernel, LogExpFunctions.logistic, 1),
                    (:logit, logit_kernel, LogExpFunctions.logit, 1),
                    (:logsubexp, logsubexp_kernel, LogExpFunctions.logsubexp, 2))
const VALUE_OPERATIONS = (OPERATIONS..., (:atanh, atanh_kernel, atanh, 1))

call_checked(fn, out::Ref{Float64}, x::Float64) = ccall(fn, Cint, (Float64, Ref{Float64}), x, out)
call_checked(fn, out::Ref{Float32}, x::Float32) = ccall(fn, Cint, (Float32, Ref{Float32}), x, out)
call_checked(fn, out::Ref{Float64}, x::Float64, y::Float64) =
    ccall(fn, Cint, (Float64, Float64, Ref{Float64}), x, y, out)
call_checked(fn, out::Ref{Float32}, x::Float32, y::Float32) =
    ccall(fn, Cint, (Float32, Float32, Ref{Float32}), x, y, out)

function operands(name, T)
    if name === :logistic
        lo, hi = LogExpFunctions._logistic_bounds(zero(T))
        return [(x,) for x in T[-Inf, -800, prevfloat(lo), lo, nextfloat(lo),
            -40, -1, -0.0, 0.0, 1, prevfloat(hi), hi, nextfloat(hi), 800, Inf, NaN]]
    elseif name === :logit
        return [(x,) for x in T[-Inf, -1, -nextfloat(zero(T)), -0.0, 0.0,
            nextfloat(zero(T)), floatmin(T), 0.01, prevfloat(T(0.25)), 0.25,
            nextfloat(T(0.25)), prevfloat(T(0.5)), 0.5, nextfloat(T(0.5)),
            prevfloat(one(T)), 1, nextfloat(one(T)), 2, Inf, NaN]]
    elseif name === :atanh
        return [(x,) for x in T[-Inf, -2, prevfloat(-one(T)), -1,
            nextfloat(-one(T)), -0.5, -0.0, 0.0, 0.5, prevfloat(one(T)),
            1, nextfloat(one(T)), 2, Inf, NaN]]
    end
    points = T[-Inf, -800, -40, -1, -0.0, 0.0, 1, 40, 800, Inf, NaN]
    pairs = [(x, y) for x in points for y in points]
    for x in T[-800, -1, 0, 1, 800], y in (prevfloat(x), x, nextfloat(x))
        push!(pairs, (x, y))
    end
    # Both sides of log1mexp's branch boundary, in both operand orders.
    h = T(-log(big(2)))
    append!(pairs, [(x, zero(T)) for x in (prevfloat(h), h, nextfloat(h))])
    append!(pairs, [(zero(T), x) for x in (prevfloat(h), h, nextfloat(h))])
    pairs
end

agrees(x, y) = isfinite(y) && !iszero(y) ?
    isapprox(x, y; rtol = 8eps(typeof(y)), atol = 2nextfloat(zero(y))) : isequal(x, y)

# Ordinary reverse arithmetic can cancel even when the primal is stable.
# Bound roundoff by its intermediate magnitudes, rather than a fixed absolute
# tolerance that would accept a zero derivative in the small negative tail.
function reverse_roundoff(name, xs)
    x = first(xs)
    if name === :logistic
        lo, hi = LogExpFunctions._logistic_bounds(x)
        (x < lo || x > hi) && return 0.0
        p = LogExpFunctions.logistic(x)
        # Reverse of e/(1+e) subtracts terms of sizes p and p^2.
        return 4eps() * (p + p^2)
    elseif name === :logit && Base.pkgversion(LogExpFunctions) >= v"1.0" && x >= 0.25
        z = 2x - 1
        d = 1 - z^2
        # atanh's 1/(1-z^2) and 1/((1-z)*(1+z)) have different
        # cancellation near |z|=1. Propagate a few ulps of the denominator.
        return 4eps() * (4abs(z^2) / d^2 + 4 / abs(d))
    end
    0.0
end

function analytic_reverse(name, xs)
    x = BigFloat(first(xs))
    if name === :logistic
        lo, hi = LogExpFunctions._logistic_bounds(first(xs))
        (x < lo || x > hi) && return (0.0,)
        e = exp(x)
        return (Float64(e / (1 + e)^2),)
    elseif name === :logit
        return (Float64(inv(x * (1 - x))),)
    end
    y = BigFloat(last(xs))
    q = exp(-abs(x - y))
    larger, smaller = inv(1 - q), -q / (1 - q)
    Float64.(x > y ? (larger, smaller) : (smaller, larger))
end

function checked_source(name, spec, T, arity, runtime)
    symbol = Symbol(name, T === Float64 ? "64" : "32")
    types = arity == 1 ? (; x = T) : (; x = T, y = T)
    source = cpp_source(spec; want = :result, name = symbol, types, runtime)
    runtime === :portable && return source, symbol
    cppT = T === Float64 ? "double" : "float"
    arguments = arity == 1 ? "$cppT x" : "$cppT x, $cppT y"
    values = arity == 1 ? "x" : "x, y"
    wrapper = """
    extern "C" int checked_$symbol($arguments, $cppT* out) {
      try { *out = $symbol($values); return 0; }
      catch (const std::domain_error&) { return 4; }
    }
    """
    source * wrapper, Symbol(:checked_, symbol)
end

@testset "C++ LogExpFunctions values and domains" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        for runtime in (:exceptions, :portable)
            mktempdir() do dir
                sources, cases = String[], []
                for (name, spec, f, arity) in VALUE_OPERATIONS, T in (Float64, Float32)
                    source, symbol = checked_source(name, spec, T, arity, runtime)
                    push!(sources, source)
                    push!(cases, (name, symbol, f, T))
                end
                source = joinpath(dir, "logexp.cpp")
                library = joinpath(dir, "logexp." * Libdl.dlext)
                write(source, join(sources, "\n"))
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O2 -Wall -pedantic -Werror -fPIC -shared $flags $source -o $library`)
                handle = Libdl.dlopen(library)
                try
                    for (name, symbol, f, T) in cases
                        fn = Libdl.dlsym(handle, symbol)
                        @testset "$name $T $runtime" for xs in operands(name, T)
                            expected = try
                                f(xs...)
                            catch err
                                err isa DomainError || rethrow()
                                err
                            end
                            out = Ref(T(123))
                            status = call_checked(fn, out, xs...)
                            if expected isa DomainError
                                @test status == 4
                                @test out[] == T(123)
                            else
                                @test status == 0
                                @test agrees(out[], expected)
                            end
                        end
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

@testset "C++ LogExpFunctions lazy calls and runtime lengths" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
    else
        mktempdir() do dir
            loop = cpp_source(loop_kernel; want = :result, name = :loop, runtime = :portable)
            @test occursin("for (", loop)
            selected = cpp_source(selected_kernel; want = :result, name = :selected, runtime = :portable)
            mixed = cpp_source(logsubexp_kernel; want = :result, name = :mixed,
                types = (; x = Float32, y = Float64), runtime = :portable)
            unsigned = cpp_source(atanh_kernel; want = :result, name = :unsigned_atanh,
                types = (; x = UInt64), runtime = :portable)
            source, library = joinpath(dir, "calls.cpp"), joinpath(dir, "calls." * Libdl.dlext)
            write(source, loop * selected * mixed * unsigned)
            run(`$compiler -std=c++17 -O2 -fno-exceptions -fPIC -shared $source -o $library`)
            handle = Libdl.dlopen(library)
            try
                fn = Libdl.dlsym(handle, :loop)
                # The same compiled source handles every length, including empty.
                for n in (0, 1, 4, 97)
                    x = collect(range(-20.0; step = 0.5, length = n))
                    original = copy(x)
                    out = Ref(123.0)
                    @test ccall(fn, Cint, (Ptr{Float64}, Int64, Ref{Float64}), x, n, out) == 0
                    @test out[] ≈ sum(LogExpFunctions.logistic, x; init = 0.0) rtol = 8eps()
                    @test x == original
                end
                fn = Libdl.dlsym(handle, :selected)
                out = Ref(123.0)
                @test ccall(fn, Cint, (Float64, Bool, Ref{Float64}), -1.0, false, out) == 0
                @test out[] == -1.0
                out[] = 123.0
                @test ccall(fn, Cint, (Float64, Bool, Ref{Float64}), -1.0, true, out) == 4
                @test out[] == 123.0
                fn = Libdl.dlsym(handle, :mixed)
                @test ccall(fn, Cint, (Float32, Float64, Ref{Float64}), 0.2f0, 0.4, out) == 0
                @test agrees(out[], LogExpFunctions.logsubexp(0.2f0, 0.4))
                fn = Libdl.dlsym(handle, :unsigned_atanh)
                for x in UInt64[0, 1, 2, typemax(UInt64)]
                    out[] = 123.0
                    status = ccall(fn, Cint, (UInt64, Ref{Float64}), x, out)
                    if x <= 1
                        @test status == 0
                        @test isequal(out[], atanh(x))
                    else
                        @test status == 4
                        @test out[] == 123.0
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "C++ LogExpFunctions ordinary reverse" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
    else
        mktempdir() do dir
            sources = String[]
            for (name, spec, _, arity) in OPERATIONS
                types = arity == 1 ? (; x = Float64) : (; x = Float64, y = Float64)
                gradient = arity == 1 ? :x : (:x, :y)
                push!(sources, cpp_source(spec; want = :result, name, types, gradient, runtime = :portable))
            end
            source = joinpath(dir, "reverse.cpp")
            primal, reverse, library = source * ".ll", source * ".bc", source * "." * Libdl.dlext
            write(source, join(sources, "\n"))
            run(`$clang -std=c++17 -O2 -fno-exceptions -fPIC -S -emit-llvm $source -o $primal`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme $primal -o $reverse`)
            run(`$clang -O2 -shared -fPIC $reverse -o $library`)
            handle = Libdl.dlopen(library)
            try
                for (name, spec, _, arity) in OPERATIONS
                    fn = Libdl.dlsym(handle, Symbol(name, :_gradient))
                    native = prepare(spec; want = :result)
                    points = name === :logistic ? [(-800.0,), (-40.0,), (-1.0,), (0.0,), (1.0,), (30.0,), (40.0,), (800.0,)] :
                        name === :logit ? [(1e-10,), (0.1,), (0.25,), (0.5,), (0.9,), (1 - 1e-10,)] :
                        [(0.3, -1.2), (-1.2, 0.3), (0.0, -40.0), (-800.0, -800.1), (1.0, 1.0 - 1e-8)]
                    @testset "$name at $xs" for xs in points
                        value, dx, dy = Ref(123.0), Ref(123.0), Ref(123.0)
                        status = arity == 1 ?
                            ccall(fn, Cint, (Float64, Ref{Float64}, Ref{Float64}), xs[1], value, dx) :
                            ccall(fn, Cint, (Float64, Float64, Ref{Float64}, Ref{Float64}, Ref{Float64}),
                                xs[1], xs[2], value, dx, dy)
                        expected = Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                            map(Enzyme.Active, xs)...)[1]
                        exact = analytic_reverse(name, xs)
                        allowance = reverse_roundoff(name, xs)
                        @test status == 0
                        @test agrees(value[], native(xs...))
                        @test dx[] ≈ expected[1] rtol = 2e-13 atol = allowance
                        @test dx[] ≈ exact[1] rtol = 2e-13 atol = allowance
                        @test expected[1] ≈ exact[1] rtol = 2e-13 atol = allowance
                        if arity == 2
                            @test dy[] ≈ expected[2] rtol = 2e-13 atol = allowance
                            @test dy[] ≈ exact[2] rtol = 2e-13 atol = allowance
                            @test expected[2] ≈ exact[2] rtol = 2e-13 atol = allowance
                        end
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "C++ logsumexp values in $runtime" for runtime in (:exceptions, :portable)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
        continue
    end
    cases = (LOGSUMEXP_VECTOR..., LOGSUMEXP_MATRIX..., (:lse_tuple, lse_tuple, nothing),
        (:lse_float32, lse_float32, nothing), (:lse_integers, lse_integers, nothing))
    mktempdir() do dir
        source, library = joinpath(dir, "logsumexp.cpp"), joinpath(dir, "logsumexp." * Libdl.dlext)
        write(source, join((cpp_source(spec; want = :result, name, runtime) for (name, spec, _) in cases), "\n"))
        flags = runtime === :portable ? ["-fno-exceptions"] : String[]
        run(`$compiler -std=c++17 -O2 -Wall -pedantic -Werror -fPIC -shared $flags $source -o $library`)
        handle = Libdl.dlopen(library)
        try
            check(name, expected, x, shape...) = begin
                original = copy(x)
                status, actual = logsumexp_call(Val(runtime), Libdl.dlsym(handle, name), x, shape...)
                @test status == 0
                @test typeof(actual) === typeof(expected)
                agrees(actual, expected) || @info "C++ differs from native" name x shape actual expected
                @test agrees(actual, expected)
                @test isequal(x, original)
            end
            # The same compiled source handles every length, including none.
            for (name, _, f) in LOGSUMEXP_VECTOR, x in LOGSUMEXP_POINTS
                check(name, f(x), x)
            end
            for x in LOGSUMEXP_POINTS
                check(:lse_float32, logsumexp(Float32.(x)), Float32.(x))
                length(x) >= 3 && check(:lse_tuple, logsumexp((x[1], x[2], Float32(x[3]))), x)
            end
            for x in ([4, 2, -40], [7], Int64[])
                check(:lse_integers, logsumexp(x), x)
            end
            for (rows, cols) in ((2, 3), (3, 2), (1, 4), (4, 1), (3, 0), (0, 3))
                for x in (Float64.(1:(rows * cols)) ./ 3, [isodd(k) ? 0.0 : -40.0 - k for k in 1:(rows * cols)],
                          [k == 1 ? -Inf : k == 2 ? NaN : 1.0 for k in 1:(rows * cols)])
                    A = reshape(x, rows, cols)
                    for (name, _, f) in LOGSUMEXP_MATRIX
                        for lane in 1:(name === :lse_columns ? cols : name === :lse_rows ? rows : 1)
                            check(name, f(A, lane), x, rows, cols, lane)
                        end
                    end
                end
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "C++ logsumexp ordinary reverse" begin
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme checks need RK_CPP_ENZYME_PLUGIN, clang++-21 and opt-21"
        return
    end
    whole = ((:lse_vector, lse_vector), (:lse_triple, lse_triple), LOGSUMEXP_MATRIX[1])
    # A loop that clang vectorizes along a matrix's columns or rows gets an
    # overlap check on whose address sum libEnzyme's type analysis stops (Enzyme
    # snag type-analysis-ad-981b5f73). `export.py` passes the scalar flags too.
    scalar = `-fno-vectorize -fno-slp-vectorize`
    @testset "$(isempty(flags) ? "-O2" : "scalar IR")" for (flags, cases) in
            ((``, whole), (scalar, (whole..., LOGSUMEXP_MATRIX[2:end]...)))
        matrix = filter(case -> length(case) == 3, cases)
        mktempdir() do dir
            source = joinpath(dir, "reverse.cpp")
            primal, reverse, library = source * ".ll", source * ".bc", source * "." * Libdl.dlext
            write(source, join((cpp_source(case[2]; want = :result, name = case[1], gradient = :x,
                runtime = :portable) for case in cases), "\n"))
            run(`$clang -std=c++17 -O2 $flags -fno-exceptions -fPIC -S -emit-llvm $source -o $primal`)
            run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme $primal -o $reverse`)
            run(`$clang -O2 -shared -fPIC $reverse -o $library`)
            handle = Libdl.dlopen(library)
            try
                gradient(name, x) = begin
                    value, dx = Ref(NaN), fill(NaN, length(x))
                    @test ccall(Libdl.dlsym(handle, Symbol(name, :_gradient)), Cint,
                        (Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}), x, length(x), value, dx) == 0
                    value[], dx
                end
                gradient(name, x, rows, cols, lane) = begin
                    value, dx = Ref(NaN), fill(NaN, length(x))
                    @test ccall(Libdl.dlsym(handle, Symbol(name, :_gradient)), Cint,
                        (Ptr{Float64}, Int64, Int64, Int64, Int64, Ref{Float64}, Ptr{Float64}),
                        x, length(x), rows, cols, lane, value, dx) == 0
                    value[], dx
                end
                # The derivative is the softmax, shared equally at a tie, and 0 for
                # impossible entries alone.
                softmax(x) = all(==(-Inf), x) ? zero(x) :
                    (e = exp.(big.(x) .- maximum(x)); Float64.(e ./ sum(e)))
                for x in ([0.3, -1.2, 0.8], [0.0, -40.0, -41.0], [3.0, 3.0, 3.0], [1.0, -2.0, 1.0],
                          [1000.0, 999.0, 1000.0], [-Inf, 2.0, 1.0], [-Inf, -Inf, -Inf])
                    for name in (:lse_vector, :lse_triple)
                        value, dx = gradient(name, x)
                        @test agrees(value, logsumexp(x))
                        @test dx ≈ softmax(x) rtol = 1e-14
                    end
                end
                rows, cols = 2, 3
                for x in ([0.3, -1.2, 0.8, 0.8, 2.0, -50.0], [-Inf, -Inf, 1.0, 1.0, 4.0, -Inf])
                    A = reshape(x, rows, cols)
                    for (name, _, f) in matrix
                        for lane in 1:(name === :lse_columns ? cols : name === :lse_rows ? rows : 1)
                            value, dx = gradient(name, x, rows, cols, lane)
                            @test agrees(value, f(A, lane))
                            expected = zeros(rows, cols)
                            part = name === :lse_columns ? (:, lane) : name === :lse_rows ? (lane, :) : (:, :)
                            expected[part...] = softmax(A[part...])
                            @test dx ≈ vec(expected) rtol = 1e-14
                        end
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "C++ logsumexp refuses what it does not translate" begin
    @kernel lse_runtime_dims(x::Vector{Float64}, d::Int64) =
        result = sum(logsumexp(reshape(x, 1, length(x)); dims = d))
    @test_throws r"logsumexp.*dims.*written as 1 or 2" cpp_source(lse_runtime_dims; want = :result, name = :refused)
end

end
