module CppStableRewritesTests
# `cpp_source` computes a fragile composition in the stable form a prepared
# program computes (`../../ReactiveKernels/src/stable_rewrites.jl`), through the adapter every
# source-reading target shares (`../../ReactiveKernels/src/stable_recipes.jl`), and `simplify =
# false` keeps the literal arithmetic. The literal `log(exp(u))` is -Inf below
# u = -745 and its reverse is NaN (snag `cpp-source-skips-2a29579b`). Values
# are checked against native Julia in both runtimes; gradients, through static
# Enzyme, against their closed forms. The compiled gradient checks run only
# when `RK_CPP_ENZYME_PLUGIN` names an LLVM 21 Enzyme plugin, as in
# test_cpp_gradient_entry.jl.
using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
using ReactiveKernels: LogExpFunctions

const RK = ReactiveKernels
const logistic = LogExpFunctions.logistic
const logit = LogExpFunctions.logit

@kernel cs_log_exp(u::Float64) = begin out::Float64 = log(exp(u)) end
# Across statements: the rewrite reads the producer's operand.
@kernel cs_two(u::Float64) = begin
    s = exp(u)
    out = log(s)
end
# In a lazy branch's arms, beside a producer outside it.
@kernel cs_branch(u::Float64) = begin
    s = exp(u)
    out::Float64 = u > 0.0 ? log(s) : log1p(s)
end
@kernel cs_scale(u::Float64, y::Float64) = begin
    sigma = exp(u)
    z = y / sigma
    out = -0.5 * z * z - log(sigma)
end
# Helpers that compute in their operands' float type (`_rw_float`, `convert`),
# a literal power (`Val{2}`, a `where` parameter), the tie-exact logaddexp and
# LogExpFunctions' log-logistic functions.
@kernel cs_log1p_exp(u::Float64) = begin out::Float64 = log(1 + exp(u)) end
@kernel cs_log_add(u::Float64) = begin out::Float64 = log(exp(u) + exp(2.0 * u)) end
@kernel cs_pow2(u::Float64) = begin out::Float64 = exp(u)^2 end
@kernel cs_log_sigmoid(u::Float64) = begin out::Float64 = log(1 / (1 + exp(-u))) end
@kernel cs_log1m_logistic(u::Float64) = begin out::Float64 = log1p(-logistic(u)) end
@kernel cs_logit_logistic(u::Float64) = begin out::Float64 = logit(logistic(u)) end
@kernel cs_log_exp32(u::Float32) = begin out::Float32 = log(1 + exp(u)) end
# A broadcast endpoint, and the log-sum-exp of a vector.
@kernel cs_dot(x::Vector{Float64}) = begin out::Float64 = sum(log.(exp.(x))) end
@kernel cs_log_sum(x::Vector{Float64}) = begin out::Float64 = log(sum(exp.(x))) end
@kernel cs_log_sum32(x::Vector{Float32}) = begin out::Float32 = log(sum(exp.(x))) end

# An array only `a` holds, which the stable form of a later statement reads
# after `exp.(a)` did: portable C++ may not write that result over it (snag
# `cpp-portable-mod-3e444921`: `cs_held` was `sum(exp.(x))`).
@kernel cs_held(x::Vector{Float64}) = begin
    a::Vector{Float64} = x .* 1.0
    b::Vector{Float64} = exp.(a)
    c::Vector{Float64} = log.(b)
    out::Float64 = sum(c)
end
@kernel cs_held_log1p(x::Vector{Float64}) = begin
    a = x .* 1.0
    b = exp.(a)
    c = log1p.(b)
    out::Float64 = sum(c)
end
# Read again inside a difference, and through a second name of the result.
@kernel cs_held_shift(x::Vector{Float64}) = begin
    a = x .* 1.0
    d = x .* 0.5
    b = exp.(a .- d)
    out::Float64 = sum(log.(b))
end
@kernel cs_held_renamed(x::Vector{Float64}) = begin
    a = x .* 1.0
    b = logistic.(a)
    p::Vector{Float64} = b
    c = log1p.(.-p)
    out::Float64 = sum(c)
end
# The input of a called kernel, which that call alone holds, and a plate's cell.
@kernel cs_held_inner(a::Vector{Float64}) = begin
    b = exp.(a)
    c = log.(b)
    r::Vector{Float64} = c .* 2.0
end
@kernel cs_held_called(x::Vector{Float64}) = begin
    r::Vector{Float64} = cs_held_inner(x .* 1.0)
    out::Float64 = sum(r)
end
@kernel cs_held_cell(x::Vector{Float64}) = begin
    r = plate(x, Ref(x)) do _, v
        a = v .* 0.5
        b = exp.(a)
        c = log.(b)
        sum(c)
    end
    out::Float64 = sum(r)
end
# Read again by two statements, one of them beside another array.
@kernel cs_held_mixed(x::Vector{Float64}) = begin
    a = x .* 1.0
    b = exp.(a)
    c = sqrt.(b)
    d = log.(1.0 .+ b) .+ x
    out::Float64 = sum(c) + sum(d)
end
# Read again in the arms of a branch.
@kernel cs_held_branch(x::Vector{Float64}) = begin
    a = x .* 1.0
    b = exp.(a)
    c = length(x) > 2 ? log.(b) : log1p.(b)
    out::Float64 = sum(c)
end
# Nothing reads `b` once `log.(b)` is computed from `x`, so C++ leaves `exp.(x)`
# out: its reverse is `0 * Inf` where it overflows (snag `cpp-gradient-nan-5bd73959`).
@kernel cs_direct(x::Vector{Float64}) = begin
    b::Vector{Float64} = exp.(x)
    c::Vector{Float64} = log.(b)
    out::Float64 = sum(c)
end
# With both producers left out, one form reads `a` under two names, so its loop
# may not write over `a`.
@kernel cs_two_names(x::Vector{Float64}) = begin
    a = x .* 1.0
    b = exp.(a)
    p = logistic.(a)
    c = log.(b) .- 2.0 .* log1p.(.-p)
    out::Float64 = sum(c)
end
# `tanh.(b)` reads `b` too, so `exp.(x)` stays.
@kernel cs_read_too(x::Vector{Float64}) = begin
    b = exp.(x)
    c = log.(b)
    d = tanh.(b)
    out::Float64 = sum(c) + sum(d)
end
# A local that rounds the value defines nothing, so `log.(b)` reads `b`.
@kernel cs_rounds(x::Vector{Float64}) = begin
    b::Vector{Float32} = exp.(x)
    c = log.(b)
    out::Float64 = sum(c)
end
# The plate's cells read the exponential of its shared work, whose logarithm does not.
@kernel cs_shared_work(x::Vector{Float64}) = begin
    t::Float64 = sum(x)
    r = plate(x, Ref(t)) do xi, u
        s = exp(u)
        l = log(s)
        xi / s - l
    end
    out::Float64 = sum(r)
end
# No rule reads through `tanh`, so `tanh.(a)` does write over `a`.
@kernel cs_handed(x::Vector{Float64}) = begin
    a = x .* 1.0
    b = tanh.(a)
    c = b .* 2.0
    out::Float64 = sum(c)
end

const SCALAR = (:cs_log_exp, :cs_two, :cs_branch, :cs_log1p_exp, :cs_log_add, :cs_pow2,
                :cs_log_sigmoid, :cs_log1m_logistic, :cs_logit_logistic)
const HELD = (:cs_held, :cs_held_log1p, :cs_held_shift, :cs_held_called, :cs_held_cell, :cs_held_mixed,
              :cs_held_branch)
const VECTOR = (:cs_dot, :cs_log_sum, HELD..., :cs_handed, :cs_direct, :cs_two_names, :cs_read_too,
                :cs_rounds, :cs_shared_work)
# Only the portable runtime gives an owned array a second name.
vector_names(runtime) = runtime === :portable ? (VECTOR..., :cs_held_renamed) : VECTOR
# At -720 and -709.9 `exp(u)` is not zero and `exp(-u)` overflows.
const POINTS = (-800.0, -745.5, -720.0, -709.9, -40.0, -1.0, -1.0e-9, 0.0, 0.5, 30.0, 709.9, 800.0)

kernel(name) = getfield(@__MODULE__, name)
emit(name, runtime; simplify = true, symbol = name) = RK._with_simplify(simplify) do
    cpp_source(kernel(name); want = :out, name = symbol, runtime)
end
literal_name(name) = Symbol(name, :_literal)

# ccall's types must be literal, so each signature has its own method.
call(::Val{:portable}, fn, u::Float64) =
    (out = Ref(NaN); (ccall(fn, Cint, (Float64, Ref{Float64}), u, out), out[]))
call(::Val{:exceptions}, fn, u::Float64) = (0, ccall(fn, Float64, (Float64,), u))
call(::Val{:portable}, fn, u::Float32) =
    (out = Ref(NaN32); (ccall(fn, Cint, (Float32, Ref{Float32}), u, out), out[]))
call(::Val{:exceptions}, fn, u::Float32) = (0, ccall(fn, Float32, (Float32,), u))
call(::Val{:portable}, fn, u::Float64, y::Float64) =
    (out = Ref(NaN); (ccall(fn, Cint, (Float64, Float64, Ref{Float64}), u, y, out), out[]))
call(::Val{:exceptions}, fn, u::Float64, y::Float64) = (0, ccall(fn, Float64, (Float64, Float64), u, y))
call(::Val{:portable}, fn, x::Vector{Float64}) =
    (out = Ref(NaN); (ccall(fn, Cint, (Ptr{Float64}, Int64, Ref{Float64}), x, length(x), out), out[]))
call(::Val{:exceptions}, fn, x::Vector{Float64}) = (0, ccall(fn, Float64, (Ptr{Float64}, Int64), x, length(x)))
call(::Val{:portable}, fn, x::Vector{Float32}) =
    (out = Ref(NaN32); (ccall(fn, Cint, (Ptr{Float32}, Int64, Ref{Float32}), x, length(x), out), out[]))
call(::Val{:exceptions}, fn, x::Vector{Float32}) = (0, ccall(fn, Float32, (Ptr{Float32}, Int64), x, length(x)))

# The C library and Julia round independently.
agrees(actual, expected) = isfinite(expected) ?
    isapprox(actual, expected; rtol = 8eps(typeof(expected)), atol = 8floatmin(typeof(expected))) :
    isequal(actual, expected)

# Empty, non-finite, tied and underflowing entries beside the points.
vectors(T) = vcat([T[u, u / 4, -2] for u in POINTS],
    [T[], T[-Inf, -Inf], T[Inf, 1], T[NaN, 1], T[1, NaN], T[-800, -800.5], T[3, 3, 3]])

@testset "cpp_source emits the stable form" begin
    for runtime in (:exceptions, :portable)
        # The rewrite computes `u`: the literal takes the logarithm of its
        # exponential, the stable form neither. Across statements nothing
        # reads the producer `s = exp(u)` then, so it is left out, as is the
        # vector `b = exp.(x)`.
        for name in (:cs_log_exp, :cs_two, :cs_direct)
            stable = emit(name, runtime)
            literal = emit(name, runtime; simplify = false)
            @test count("rk_cpp::log(", stable) == 0 && count("rk_cpp::log(", literal) == 1
            @test count("std::exp(", stable) == 0 && count("std::exp(", literal) == 1
            @test !occursin("[[maybe_unused]]", stable)
        end
        # One that another statement reads stays, and so does a rounded one.
        @test count("std::exp(", emit(:cs_read_too, runtime)) == 1
        @test count("std::exp(", emit(:cs_rounds, runtime)) == 1
        # The setting enclosing `cpp_source` reaches its emission, as it reaches `prepare`'s.
        @test emit(:cs_log_exp, runtime) != emit(:cs_log_exp, runtime; simplify = false)
    end
end

@kernel cs_scale_left(x::Vector{Float64}) = begin
    a = 1.0 .* x
    b = exp.(a)
    out = sum(log.(b))
end
@kernel cs_scale_rounded(x::Vector{Float64}) = begin
    a::Vector{Float32} = x .* 1.0
    b = exp.(a)
    out = sum(log.(b))
end

@testset "only the selected scale proves the broadcast operand" begin
    unread(p, kept = ()) = ReactiveKernelsCpp._cpp_plan_reads(p, kept).unread
    for spec in (cs_held, cs_held_log1p, cs_two_names, cs_scale_left)
        p = plan(spec; want = :out)
        dropped = unread(p)
        @test spec.b.id in dropped
        @test !(spec.a.id in dropped)
        @test !(spec.b.id in unread(plan(spec; have = :a, want = :out)))
        @test !(spec.b.id in unread(plan(spec; want = (:out, :b))))
        @test !(spec.b.id in unread(p, (spec.b,)))
    end
    @test cs_two_names.p.id in unread(plan(cs_two_names; want = :out))
    for spec in (cs_read_too, cs_rounds, cs_scale_rounded)
        @test !(spec.b.id in unread(plan(spec; want = :out)))
    end
    # A check of b keeps it live. Without the check of x, its declared
    # type alone is insufficient to elide the typed exponential.
    p = plan(cs_direct; want = :out)
    b = cs_direct.b
    checked(checks) = RK.Plan(p.graph, p.have, p.want, p.recipes, p.producer,
                              p.cost, p.candidates, checks)
    check = RK.InputCheck(b.id, RK._AuthoredInputCheck{Vector{Float64},:b}(), (b,))
    @test b.id in unread(p)
    @test !(b.id in unread(checked([p.checks; check])))
    @test !(b.id in unread(checked(RK.InputCheck[])))
end

# A loop that takes the storage of an array it reads for the last time.
const REUSE = r"rk_broadcast_output\w* = rk_\w+\.n == rk_broadcast_length\w* \? rk_\w+ :"
@testset "an array a stable form reads again keeps its storage" begin
    # `exp.(a)` takes the storage of `a` only in the literal program, whose
    # `log.(b)` does not read `a` and in turn takes the storage of `b`. The
    # stable program leaves `exp.(a)` out, and its one loop over `a` takes
    # that storage.
    for name in (:cs_held, :cs_held_log1p)
        @test count(REUSE, emit(name, :portable)) == 1
        @test count(REUSE, emit(name, :portable; simplify = false)) == 2
    end
    # One form reads `a` under two names, so its loop may not take it.
    @test count(REUSE, emit(:cs_two_names, :portable)) == 0
    @test count(REUSE, emit(:cs_handed, :portable)) == 2
    @test !occursin(REUSE, emit(:cs_handed, :exceptions))
end

# Each distinct C++ compiler of the host among these names.
function compilers()
    found = Dict{String,String}()
    for name in ("c++", "clang++")
        path = Sys.which(name)
        path === nothing || get!(found, realpath(path), path)
    end
    sort!(collect(values(found)))
end

# A rewrite can leave a local unread, such as an argument a spliced helper
# reads only the type of (`zero(x)` in `log1pexp`). Such a local is `[[maybe_unused]]`, so the emitted C++
# compiles without a warning under -Wall -pedantic, the flags CRAN checks an
# R package's `src/` with (test_cpp_warnings.jl).
@testset "cpp_source's stable forms compile without a warning" begin
    available = compilers()
    if isempty(available)
        @test_skip "a C++17 compiler is needed to compile the emitted sources"
        return
    end
    mktempdir() do dir
        for runtime in (:exceptions, :portable)
            names = (SCALAR..., :cs_scale, :cs_log_exp32, vector_names(runtime)..., :cs_log_sum32)
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            file = joinpath(dir, "stable_$runtime.cpp")
            write(file, join((emit(name, runtime) for name in names), "\n"))
            for compiler in available
                log = joinpath(dir, "stable_$runtime.log")
                compiled = success(pipeline(
                    `$compiler -std=c++17 -O2 -fPIC -Wall -pedantic -Werror $flags -c $file -o $file.o`;
                    stdout = log, stderr = log))
                compiled || println(compiler, ":\n", read(log, String))
                @test compiled
            end
        end
    end
end

@testset "cpp_source's stable forms compute native Julia's values" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical ABI checks"
        return
    end
    for runtime in (:exceptions, :portable)
        names = (SCALAR..., :cs_scale, :cs_log_exp32, vector_names(runtime)..., :cs_log_sum32)
        sources = String[emit(name, runtime) for name in names]
        # Literal exponential compositions as overflow/underflow controls.
        for name in (:cs_log_exp, :cs_log_sum)
            push!(sources, emit(name, runtime; simplify = false, symbol = literal_name(name)))
        end
        mktempdir() do dir
            source = joinpath(dir, "stable.cpp")
            library = joinpath(dir, "stable." * Libdl.dlext)
            write(source, join(sources, "\n"))
            flags = runtime === :portable ? ["-fno-exceptions"] : String[]
            run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $source -o $library`)
            handle = Libdl.dlopen(library)
            rt = Val(runtime)
            try
                compare(name, args...) = begin
                    status, actual = call(rt, Libdl.dlsym(handle, name), args...)
                    @test status == 0
                    expected = prepare(kernel(name))(args...)
                    agrees(actual, expected) || @info "C++ differs from native" runtime name args actual expected
                    @test agrees(actual, expected)
                    actual
                end
                for name in SCALAR, u in POINTS
                    compare(name, u)
                end
                for u in POINTS, y in (-2.0, 0.0, 1.5)
                    compare(:cs_scale, u, y)
                end
                @test compare(:cs_scale, -709.9, 0.0) == 709.9
                for u in Float32.((-120, -104.5, -1, 0, 0.5, 30, 90))
                    compare(:cs_log_exp32, u)
                end
                for name in vector_names(runtime), x in vectors(Float64)
                    compare(name, x)
                end
                for x in vectors(Float32)
                    compare(:cs_log_sum32, x)
                end
                # The literal composition this replaces, as a control.
                _, literal = call(rt, Libdl.dlsym(handle, literal_name(:cs_log_exp)), -800.0)
                @test literal == -Inf
                @test compare(:cs_log_exp, -800.0) == -800.0
                _, literal = call(rt, Libdl.dlsym(handle, literal_name(:cs_log_sum)), [-800.0, -800.5])
                @test literal == -Inf
                @test isfinite(compare(:cs_log_sum, [-800.0, -800.5]))
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "cpp_source's stable forms keep finite gradients" begin
    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
        return
    end
    entries = [(:cs_log_exp, :u), (:cs_two, :u), (:cs_log_add, :u), (:cs_dot, :x), (:cs_log_sum, :x),
               (:cs_held, :x), (:cs_direct, :x), (:cs_two_names, :x)]
    sources = String[]
    for (name, port) in entries, simplify in (true, false)
        push!(sources, RK._with_simplify(simplify) do
            cpp_source(kernel(name); want = :out, name = simplify ? name : literal_name(name),
                       runtime = :portable, gradient = port)
        end)
    end
    mktempdir() do dir
        handle = Libdl.dlopen(cpp_library(join(sources, "\n"); dir))
        try
            scalar(name, u) = begin
                value, du = Ref(NaN), Ref(NaN)
                @test ccall(Libdl.dlsym(handle, Symbol(name, :_gradient)), Cint,
                    (Float64, Ref{Float64}, Ref{Float64}), u, value, du) == 0
                value[], du[]
            end
            vector(name, x) = begin
                value, dx = Ref(NaN), fill(NaN, length(x))
                @test ccall(Libdl.dlsym(handle, Symbol(name, :_gradient)), Cint,
                    (Ptr{Float64}, Int64, Ref{Float64}, Ptr{Float64}), x, length(x), value, dx) == 0
                value[], dx
            end
            for u in POINTS
                for name in (:cs_log_exp, :cs_two)
                    value, du = scalar(name, u)
                    @test value == u && du == 1
                end
                # d/du log(exp(u) + exp(2u)) = 1 + logistic(u).
                value, du = scalar(:cs_log_add, u)
                @test agrees(value, prepare(cs_log_add)(u))
                @test du ≈ 1 + logistic(u) rtol = 1e-14
                x = [u, u / 4, -2.0]
                # In `cs_held` and `cs_direct` nothing reads `exp`, whose
                # reverse would be 0 * Inf where it overflows.
                for name in (:cs_dot, :cs_held, :cs_direct)
                    value, dx = vector(name, x)
                    @test value ≈ sum(x)
                    @test dx == ones(3)
                end
                # d/dx (x - 2 log(1 - logistic(x))) = 1 + 2 logistic(x).
                value, dx = vector(:cs_two_names, x)
                @test agrees(value, prepare(cs_two_names)(x))
                @test dx ≈ 1 .+ 2 .* logistic.(x) rtol = 1e-14
                value, dx = vector(:cs_log_sum, x)
                @test agrees(value, prepare(cs_log_sum)(x))
                @test dx ≈ exp.(x .- maximum(x)) ./ sum(exp.(x .- maximum(x))) rtol = 1e-14
            end
            # The literal compositions break beyond the edges: `log(exp(u))` is
            # -Inf with a NaN reverse below u = -745, and +Inf with a reverse
            # other than its derivative 1 above 709 (NaN, or 0 where the
            # libEnzyme keeps the zero adjoint 1/Inf through exp's Inf).
            value, du = scalar(literal_name(:cs_log_exp), -800.0)
            @test value == -Inf && isnan(du)
            value, du = scalar(literal_name(:cs_log_exp), 800.0)
            @test value == Inf && !(du == 1)
            @test any(isnan, last(vector(literal_name(:cs_log_sum), [-800.0, -800.5, -801.0])))
        finally
            Libdl.dlclose(handle)
        end
    end
end

end
