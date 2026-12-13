# `cpp_source` of kernels that pass a function written in source (`v -> a * v`,
# a call's `do` block, `function (v) … end`) to another kernel, a recorded
# helper or a Base reduction. The function is known while translating: its body
# is emitted where it is called and what it captures stays a runtime value.
# Both runtimes are compiled and compared with the native kernels; the gradient
# entries run only when `RK_CPP_ENZYME_PLUGIN` names an LLVM 21 Enzyme plugin
# (see `test_cpp_gradient_entry.jl`).
module CppFunctionArgumentTests

using ReactiveKernels, Test, Libdl
import Enzyme
using ReactiveKernels: cpp_source, CppEmissionError

# The kernels and helpers that call the functions, in a module of their own:
# a function's names resolve where it is written. Both modules define `shift`.
module Callee
using ReactiveKernels
shift(v) = error("the caller's `shift` is meant")
@kernel apply_each(f, x) = begin
    y = plate(eachindex(x)) do i
        f(x[i])
    end
    return y
end
@kernel forward(f, x) = begin
    y = apply_each(f, x)
    return y
end
@kernel wrap(f, x) = begin
    y = apply_each(v -> f(v) + f(1.0), x)
    return y
end
@kernel weighted(f, x, n) = begin
    s = sum(f(i) * x[i] for i in 1:n; init = 0.0)
    return s
end
@traceable function helper_sum(f, x)
    s = 0.0
    for i in eachindex(x)
        s += f(x[i])
    end
    return s
end
@traceable twice(f, v) = f(f(v))
# A renewal recurrence whose day is decided by the caller's rule.
@kernel ruled(mass, R, past, G, rule) = begin
    H = length(past)
    S0 = sum(past)
    path = scan(R, eachindex(R); init = S0, history = past) do S, Rt, t, earlier
        force = sum(mass(s) * earlier[H + t - s] for s in 1:min(G, H + t - 1); init = 0.0)
        pressure = Rt * force
        new = rule(pressure, S, t)
        (S + new, new)
    end
    I = path[(H + 1):end]
    return I
end
# The same over several groups: the carry holds one value per group.
@kernel ruled_groups(R, P, rule) = begin
    T = div(length(R), P)
    start = plate(1:P) do g
        0.5 * g
    end
    path = scan(1:(T * P); init = start) do S, cell
        t = div(cell - 1, P) + 1
        g = cell - (t - 1) * P
        left = S[g]
        new = rule(R[cell] * left, left, t, g)
        next = plate(1:P) do j
            j == g ? left + new : S[j]
        end
        (next, new)
    end
    return path
end
@kernel delayed(pmf, I, D) = begin
    Y = plate(eachindex(I)) do t
        sum(pmf(d) * I[t - d] for d in 0:min(D - 1, t - 1); init = 0.0)
    end
    return Y
end
end
using .Callee: apply_each, forward, wrap, weighted, helper_sum, twice, ruled, ruled_groups, delayed

@traceable shift(v) = v - 0.25
@traceable scaled_by(a) = v -> a * v
@kernel square_plus(v) = begin
    r = v * v + 1.0
    return r
end

@kernel arrow(x::Vector{Float64}, a::Float64, n::Int64) = begin
    y = apply_each(v -> a * v, x)
    lp = sum(y)
end
@kernel do_block(x::Vector{Float64}, a::Float64, n::Int64) = begin
    y = apply_each(x) do v
        b = a + n
        c = b * v
        c > 0.0 ? c : 0.5 * c
    end
    lp = sum(y)
end
# The anonymous `function` form, with a declared parameter type and returns.
@kernel long_form(x::Vector{Float64}, a::Float64, n::Int64) = begin
    y = apply_each(function (v::Float64)
        if v > a
            return v - a
        end
        return a * v
    end, x)
    lp = sum(y)
end
# A function the program names, and a function that calls a kernel.
@kernel named(x::Vector{Float64}, a::Float64, n::Int64) = begin
    y = apply_each(abs, x)
    z = apply_each(v -> square_plus(v), x)
    lp = a * sum(y) + sum(z)
end
# One source with two sets of captured values, through a nested kernel, and a
# parameter named as a captured name of the function around it.
@kernel nested(x::Vector{Float64}, a::Float64, n::Int64) = begin
    b = a + 1.0
    y = forward(v -> a * v, x)
    z = forward(v -> b * v, x)
    w = wrap(a -> a * b, x)
    lp = sum(y) + 10.0 * sum(z) + 100.0 * sum(w)
end
# One function source, called with one and with three captured values.
@kernel scaled_once(x::Vector{Float64}, a::Float64, n::Int64) = begin
    y = apply_each(scaled_by(a), x)
    lp = sum(y)
end
@kernel scaled_thrice(x::Vector{Float64}, a::Float64, n::Int64) = begin
    y = apply_each(scaled_by(a), x)
    z = apply_each(scaled_by(2.0 * a), x)
    w = apply_each(scaled_by(a + n), x)
    lp = sum(y) + 10.0 * sum(z) + 100.0 * sum(w)
end
# Functions that other code returns after statements of its own: a helper, a
# `let`, and the arm that the argument types select.
@traceable function doubled_at(w)
    u = 2.0 .* w
    return i -> u[i]
end
@traceable pick(v) = v isa Float64 ? (u -> u * v) : (u -> u - v)
@kernel made(x::Vector{Float64}, a::Float64, n::Int64) = begin
    u = x .+ a
    s = weighted(doubled_at(u), x, length(x))
    t = begin
        f = let b = 2.0 * a
            v -> b * v
        end
        f(1.5) + pick(a)(2.0) + pick(n)(2.0)
    end
    lp = s + t + sum(u)
end
# Captured arrays, and names of both modules.
@kernel arrays(x::Vector{Float64}, a::Float64, n::Int64) = begin
    w = x .+ a
    s = weighted(i -> w[i] * shift(x[i]), x, length(x))
    lp = s + sum(w)
end
# Recorded helpers, Base reductions, a broadcast, a local that holds a function
# and a helper that returns one.
@kernel helpers(x::Vector{Float64}, a::Float64, n::Int64) = begin
    p = helper_sum(v -> a * v + n, x)
    q = twice(v -> v * a + 1.0, a)
    r = sum(v -> v^2 * a, x)
    t = sum((v -> v + a).(x))
    u = begin
        g = v -> a * v
        h = scaled_by(a + 1.0)
        g(2.0) + g(3.0) + h(2.0)
    end
    lp = p + q + r + t + u
end
# A function written inside a plate's cell captures the cell's values.
@kernel in_cell(x::Vector{Float64}, a::Float64, n::Int64) = begin
    y = plate(eachindex(x)) do i
        b = x[i] + a
        helper_sum(v -> b * v, x)
    end
    lp = sum(y)
end
# What a function captured is read at each call, as in Julia: `b` after its new
# assignment, and `w` as it was although `clobber` writes a copy of it.
@traceable function clobber(w)
    b = copy(w)
    for i in eachindex(b)
        b[i] = 100.0
    end
    sum(b)
end
@kernel captured_later(x::Vector{Float64}, a::Float64, n::Int64) = begin
    p = begin
        b = a
        w = x .* a
        f = v -> b * v
        g = i -> w[i]
        first_call = f(1.0)
        b = 3.0 * a
        s = clobber(w)
        for i in eachindex(x)
            s += g(i)
        end
        first_call + 10.0 * f(1.0) + s
    end
    w = x .* a
    y = apply_each(v -> v * w[1], x)
    q = clobber(w)
    z = apply_each(v -> v + w[1], x)
    lp = p + q + sum(y) + sum(z)
end
# Functions bound in a loop, one that calls another, and names of their own
# bodies that a local around them also has.
@kernel bound_in_loop(x::Vector{Float64}, a::Float64, n::Int64) = begin
    lp = begin
        s = 0.0
        t = 5.0
        for i in eachindex(x)
            g = v -> x[i] * v + i
            h = t -> g(t) + g(2.0 * t)
            k = v -> (local t = 2.0 * v; t + a)
            s += h(a) + k(x[i])
            w = x .* s
            s += 0.01 * helper_sum(v -> v * w[i], x)
        end
        s + t
    end
end
# The rule of a day: an early local, `max`, `expm1` and a conditional, reading
# a parameter (`a`) and data (`n`).
@kernel renewal_rule(x::Vector{Float64}, a::Float64, n::Int64) = begin
    I = ruled(x, [1.0 + a, 2.0], 3, (pressure, used, t) -> begin
        early = t < n
        left = max(50.0 * a - used, 0.0)
        share = pressure / (50.0 * a)
        early ? pressure : (share > 0.0 ? left * -expm1(-share) : 0.0)
    end) do s
        exp(-a * s)
    end
    lp = sum(log.(1.0 .+ I))
end
# Guards that return early, and a return from a loop.
@kernel guarded(x::Vector{Float64}, a::Float64, n::Int64) = begin
    y = apply_each(v -> begin
        v < 0.0 && return a
        v < 1.0 || n < 2 || return -v
        for i in 1:n
            a * i > v && return 1.0 * i
        end
        2.0 * v
    end, x)
    lp = sum(y)
end
@kernel groups_rule(x::Vector{Float64}, a::Float64, n::Int64) = begin
    I = ruled_groups(x, 2, (pressure, left, t, g) -> t > n ? a * pressure : pressure / (g + left))
    lp = sum(I)
end
@kernel delay_mass(x::Vector{Float64}, a::Float64, n::Int64) = begin
    Y = delayed(x, n) do d
        a^d / (1.0 + d)
    end
    lp = sum(abs2.(Y))
end

# What Julia or this emission refuses.
@kernel assigns_outer(x::Vector{Float64}, a::Float64) = begin
    lp = begin
        total = 0.0
        helper_sum(v -> (total = total + v; a * v), x) + total
    end
end
@kernel writes_captured(x::Vector{Float64}, a::Float64) = begin
    lp = begin
        w = x .* a
        helper_sum(v -> (w[1] = v; v), x) + w[1]
    end
end
@kernel destructures(x::Vector{Float64}, a::Float64) = begin
    lp = helper_sum(((p, q),) -> p * q, x)
end
@kernel miscounts(x::Vector{Float64}, a::Float64) = begin
    lp = helper_sum((p, q) -> p * q, x)
end
@kernel mistypes(x::Vector{Float64}, a::Float64) = begin
    lp = helper_sum((p::Int64) -> a * p, x)
end
@kernel two_functions(x::Vector{Float64}, a::Float64) = begin
    lp = begin
        g = v -> a * v
        if a > 0.0
            g = v -> a + v
        end
        g(x[1])
    end
end
@kernel either_function(x::Vector{Float64}, a::Float64) = begin
    lp = begin
        if a > 0.0
            g = v -> a + v
        else
            g = v -> a * v
        end
        g(x[1])
    end
end
@kernel chooses_function(x::Vector{Float64}, a::Float64) = begin
    lp = helper_sum(a > 0.0 ? abs : (v -> a * v), x)
end
@kernel writes_tuple(x::Vector{Float64}, a::Float64) = begin
    lp = begin
        functions = (v -> a * v, v -> v)
        functions[1](x[1])
    end
end
@kernel hands_out(x::Vector{Float64}, a::Float64) = begin
    f = scaled_by(a)
    lp = f(x[1])
end

const MODELS = (; arrow, do_block, long_form, named, nested, scaled_thrice, made, arrays, helpers,
                in_cell, captured_later, bound_in_loop, renewal_rule, guarded, groups_rule, delay_mass)
# The exception runtime does not carry arrays through a scan, with or without
# a function argument.
const PORTABLE_ONLY = (:groups_rule,)
const INPUTS = (([0.5, -1.0, 2.0, 1.5], 0.7, 2), ([0.25, 3.0], 1.3, 1), (Float64[], 0.4, 3))
entry(name, runtime; kw...) = cpp_source(MODELS[name]; want = :lp, name, runtime, kw...)
# A function definition is found by its parameter list.
definitions(src) = count(_ -> true, eachmatch(r"^static [^\n(]+ rk_\w+\(rk_cpp::context& rk_context"m, src))

@testset "cpp_source translates a function argument where it is called" begin
    src = entry(:arrow, :portable)
    # `a` stays an input: no value of it is in the source.
    @test occursin("extern \"C\" int arrow(const double* rk_x_data, int64_t rk_x_size, double rk_a, ", src)
    # Two calls that differ only in what the function captured share every
    # emitted function.
    once = cpp_source(scaled_once; want = :lp, name = :scaled, runtime = :portable)
    thrice = cpp_source(scaled_thrice; want = :lp, name = :scaled, runtime = :portable)
    @test definitions(thrice) >= 1
    @test count("plate_index = 1;", thrice) == count("plate_index = 1;", once) == 1
    # The text is a function of the program alone.
    for name in keys(MODELS), runtime in (:portable, :exceptions)
        runtime === :exceptions && name in PORTABLE_ONLY && continue
        @test entry(name, runtime) == entry(name, runtime)
    end
end

@testset "cpp_source refuses what it cannot translate of a function" begin
    refusal(k) = try
        cpp_source(k; want = :lp, runtime = :portable)
        "no refusal"
    catch e
        e isa CppEmissionError || rethrow()
        sprint(showerror, e)
    end
    @test occursin("assigns `total`, a local of the scope around it", refusal(assigns_outer))
    @test refusal(writes_captured) != "no refusal"
    @test occursin("the parameter `(p, q)` of the function", refusal(destructures))
    @test occursin("of 2 arguments is called with 1", refusal(miscounts))
    @test occursin("must have type Int64; got Float64", refusal(mistypes))
    @test occursin("translates a local that keeps one function", refusal(two_functions))
    @test occursin("translates a local that keeps one function", refusal(either_function))
    @test occursin("emission translates a function only where it is called", refusal(writes_tuple))
    @test occursin("CppEmissionError", refusal(chooses_function))
    @test occursin("emission translates a function only where it is called",
        (try cpp_source(hands_out; want = :f, runtime = :portable); "no refusal" catch e; sprint(showerror, e) end))
end

# `name(x, a, n)` of the library `handle`, or `nothing` where it returns an error.
function call(handle, name, runtime, x, a, n)
    f = Libdl.dlsym(handle, name)
    runtime === :exceptions &&
        return ccall(f, Cdouble, (Ptr{Cdouble}, Int64, Cdouble, Int64), x, length(x), a, n)
    out = Ref(NaN)
    status = ccall(f, Cint, (Ptr{Cdouble}, Int64, Cdouble, Int64, Ref{Cdouble}), x, length(x), a, n, out)
    status == 0 ? out[] : nothing
end

@testset "a function argument computes what native does ($runtime)" for (runtime, flags) in
        ((:portable, ["-fno-exceptions"]), (:exceptions, String[]))
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to run the emitted source"
        continue
    end
    names = filter(name -> runtime === :portable || !(name in PORTABLE_ONLY), keys(MODELS))
    mktempdir() do dir
        file, library = joinpath(dir, "functions.cpp"), joinpath(dir, "functions." * Libdl.dlext)
        write(file, join((entry(name, runtime) for name in names), "\n"))
        run(`$compiler -std=c++17 -O1 -fPIC -shared -Wall $flags $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            for name in names
                native = prepare(MODELS[name]; want = :lp)
                @testset "$name" for (x, a, n) in INPUTS
                    if name === :helpers && isempty(x)
                        # `sum(f, x)` of no elements: Julia throws, and C++
                        # returns an error status (or throws its exception,
                        # which must not cross into Julia).
                        @test_throws "empty collection" native(x, a, n)
                        runtime === :portable && @test call(handle, name, runtime, x, a, n) === nothing
                        continue
                    end
                    @test call(handle, name, runtime, x, a, n) ≈ native(x, a, n) rtol = 1e-13
                end
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

# Reverse through the functions, in what they capture and what they are given.
@testset "the gradient through a function argument is native's" begin
    sources = [entry(name, :portable; gradient = (:x, :a)) for name in keys(MODELS)]
    @test all(src -> occursin("_gradient(", src), sources)
    plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", "")
    clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21"))
    opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21"))
    if isempty(plugin) || clang === nothing || opt === nothing
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
        return
    end
    mktempdir() do dir
        file, ll, ell, bc = (joinpath(dir, "gradients" * ext) for ext in (".cpp", ".ll", ".e.ll", ".bc"))
        library = joinpath(dir, "gradients." * Libdl.dlext)
        write(file, join(sources, "\n"))
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions -S -emit-llvm $file -o $ll`)
        run(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme,preserve-nvvm-end -S $ll -o $ell`)
        run(`$opt -passes=default\<O2\> $ell -o $bc`)
        run(`$clang -shared -fPIC $bc -o $library`)
        handle = Libdl.dlopen(library)
        try
            for name in keys(MODELS)
                native = prepare(MODELS[name]; want = :lp)
                gradient = Libdl.dlsym(handle, Symbol(name, :_gradient))
                @testset "$name" for (x, a, n) in INPUTS
                    name === :helpers && isempty(x) && continue
                    value, dx, da = Ref(NaN), fill(NaN, length(x)), Ref(NaN)
                    @test ccall(gradient, Cint,
                        (Ptr{Cdouble}, Int64, Cdouble, Int64, Ref{Cdouble}, Ptr{Cdouble}, Ref{Cdouble}),
                        x, length(x), a, n, value, dx, da) == 0
                    expected_dx = zero(x)
                    expected_da = Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                        Enzyme.Duplicated(copy(x), expected_dx), Enzyme.Active(a), Enzyme.Const(n))[1][2]
                    @test value[] ≈ native(x, a, n) rtol = 1e-13
                    @test dx ≈ expected_dx rtol = 1e-12 atol = 1e-13
                    @test da[] ≈ expected_da rtol = 1e-12 atol = 1e-13
                end
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end
end
