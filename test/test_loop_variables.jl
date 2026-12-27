module LoopVariableTests

# A loop's body may assign the loop's variable. Julia binds it anew for the next
# pass, and `for i in a, j in b` binds both `i` and `j` anew in every pass. A name
# the body declares `local` ends with the pass, whatever it names outside the
# loop. The JAX and C++ of each program give the numbers of `prepare`.

using ReactiveKernels, ReactiveKernelsCpp, Test, Libdl
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

const PROGRAMS = Pair{Symbol,Any}[]
macro program(name, body)
    esc(quote
        @kernel $name(x::Vector{Float64}) = begin
            out = begin
                $body
            end
        end
        push!(PROGRAMS, $(QuoteNode(name)) => $name)
    end)
end

@program two_loops begin
    out = zeros(3)
    for i in 1:3, j in 1:3
        w = i .* x
        out[i] += sum(w) + j
        i = 1
    end
    out
end
@program three_loops begin
    out = zeros(4)
    for i in 1:2, j in 1:2, k in 1:2
        out[i + j] += k * sum(x) * i
        i = 2
        j = 1
    end
    out
end
@program left_early begin
    out = zeros(3)
    for i in 1:3, j in 1:3
        if i + j > 4
            break
        end
        out[j] += i * x[1]
        i = 3
    end
    out
end
# The range of an inner loop reads the variables of the outer ones.
@program inner_ranges begin
    out = zeros(6)
    for i in 1:3, j in i:3, k in j:3
        out[i + j] += k * x[2]
        i = 1
        j = 2
        k = 7
    end
    out
end
@program taken_apart begin
    out = zeros(3)
    for (i, v) in enumerate(x), j in 1:2
        out[i] += v * j
        v = 10.0
    end
    out
end
@program updated begin
    out = zeros(9)
    for i in 1:3, j in 1:3
        i += j
        out[i] += x[1]
        j += 1
        out[j] -= x[2]
    end
    out
end
@program one_loop begin
    out = zeros(3)
    for i in 1:3
        i = 4 - i
        out[i] += i * x[1]
    end
    out
end
# What an inner loop runs over assigns an outer loop's variable, and so does the body.
# The body of each pass begins with what the range left.
@program assigned_by_a_range begin
    out = zeros(3)
    for i in 1:3, j in (i = 4 - i; 1:2)
        out[i] += i * j * x[1]
        i = 1
    end
    out
end
# The innermost range runs anew for each `j`, and begins with the `i` it left before.
@program assigned_by_two_ranges begin
    out = zeros(3)
    for i in 1:2, j in (i += 1; 1:3), k in (i = i % 3 + 1; 1:2)
        if i + j + k > 7
            break
        end
        out[i] += j * k * x[2]
        i = 1
    end
    out
end
@program taken_apart_by_a_range begin
    out = zeros(3)
    for (i, v) in enumerate(x), j in (v = 2.0 * v; 1:2)
        v += j
        out[i] += v
    end
    out
end
# Another variable of the same name around the loop keeps its value.
@program outer_name begin
    i = 2
    out = zeros(3)
    for i in 1:3, j in 1:2
        out[i] += j * x[1]
        i = 1
    end
    out[i] += 100.0
    out
end
@program outer_name_of_another_type begin
    i = 2.5
    out = zeros(3)
    for i in 1:3, j in 1:3
        if i + j > 4
            break
        end
        out[j] += i * x[1]
        i = 3
    end
    out[1] += i
    out
end
@program nest_in_a_nest begin
    out = zeros(3)
    for i in 1:2, j in 1:2
        for i in 1:2, k in 1:2
            out[i] += k * x[1]
            i = 3
        end
        out[i] += x[2]
        i = 3
    end
    out
end
@program declared_again begin
    out = zeros(3)
    for i in 1:3, j in 1:2
        local i = j
        out[i] += x[1]
    end
    out
end
@program local_in_for begin
    t = 2.0
    out = zeros(3)
    for i in 1:3
        local t = x[i]
        out[i] += t
    end
    out[1] += t
    out
end
# The loop's condition reads the outer `t`.
@program local_in_while begin
    i = 1
    t = 3.0
    out = zeros(3)
    while i <= 3 && t > 0
        local t = -1.0 - i
        out[i] += t
        i += 1
    end
    out[1] += t
    out
end
@program local_in_an_inner_loop begin
    t = 2.0
    out = zeros(3)
    for i in 1:3
        for j in 1:2
            local t = x[i] * j
            out[i] += t
        end
        out[i] += t
        t += 1.0
    end
    out[1] += t
    out
end

# Each step writes its own entry of `out`; `a` is another array there.
@program local_array begin
    a = [1.0, 2.0, 3.0]
    out = zeros(3)
    for i in 1:3
        local a = i .* x
        a[i] += 1.0
        out[i] = sum(a)
    end
    out .+ a
end

# Loops over data known before the kernel runs, which JAX prints as Python loops.
@traceable function known_nest()
    i = 2
    out = zeros(3)
    for i in 1:3, j in 1:2
        out[i] += j
        i = 1
    end
    out[i] += 100.0
    out
end
@traceable function known_range()
    out = zeros(3)
    for i in 1:3, j in (i = 4 - i; 1:2)
        out[i] += i * j
        i = 1
    end
    out
end
@traceable function known_local()
    t = 2.0
    out = zeros(3)
    for i in 1:3
        local t = 1.0 * i
        out[i] += t
    end
    out[1] += t
    out
end
@kernel prepared_nest(x::Float64) = begin
    c = known_nest()
    value = x * (c[1] + 10.0 * c[2] + 1000.0 * c[3])
    return value
end
@kernel prepared_range(x::Float64) = begin
    c = known_range()
    value = x * (c[1] + 10.0 * c[2] + 1000.0 * c[3])
    return value
end
@kernel prepared_local(x::Float64) = begin
    c = known_local()
    value = x * (c[1] + 10.0 * c[2] + 1000.0 * c[3])
    return value
end

const X = [0.5, 2.0, -1.25]

# A loop that leaves its variables alone needs no names of its own.
@testset "unassigned loop variables" begin
    rewritten = ReactiveKernels._nested_loop_iterations
    loop = :(for i in a, j in b(i)
        out[i] += j
        local k = i
        f(i -> (i = 2; i), out)
    end)
    inner = Expr(:for, :(j = b(i)), loop.args[2])
    for last in (false, true)
        @test rewritten(loop; last) == Expr(:for, :(i = a), inner)
        single = Expr(:for, :(i = a), loop.args[2])
        @test rewritten(single; last) === single
    end
    @test !occursin("nest_", string(rewritten(:(for i in a, j in b; j = 1; end))))
    @test occursin("nest_", string(rewritten(:(for i in a, j in b; j = 1; end); last = true)))
end

# A generator, a comprehension, or what an inner loop or a `let` runs over or binds
# assigns the loop's variable too. Julia runs each loop as written and rewritten.
@testset "loop variables that a generator in the body assigns" begin
    rewritten = ReactiveKernels._nested_loop_iterations
    for (loop, last) in (
            :(for i in x, j in 1:2; s += sum((i = i + 1; i * k) for k in 1:2) * j; end) => false,
            :(for i in x, j in 1:2; s += sum([(i = i + 1; i * k) for k in 1:2]) * j; end) => false,
            :(for i in x, j in 1:2; s += sum(i * k for k in 1:2 if (i = i + 1; true)) * j; end) => false,
            :(for i in x, j in 1:2; for k in (i = i + 1; 1:2); s += i * k * j; end; end) => false,
            :(for i in x, j in 1:2; let k = (i = i + 1; i); s += k * j; end; end) => false,
            :(for i in x; s += sum((i = i + 1; i * k) for k in 1:2) + i; end) => true)
        new = rewritten(loop; last)
        @test occursin("nest_", string(new))
        written, renamed = (@eval(x -> (s = 0.0; $l; s)) for l in (loop, new))
        @test Base.invokelatest(renamed, [2.0, 3.0]) == Base.invokelatest(written, [2.0, 3.0])
    end
    # The generator's own `i` is another variable, and nothing assigns the loop's.
    loop = :(for i in x; s += sum(k * i for k in 1:2) + i; end)
    @test rewritten(loop; last = true) === loop
end

# The ranges of inner loops and the body assign the variable of an outer loop. An emitter
# rewrites the loops it gets until nothing changes.
@testset "loop variables that a range and the body assign" begin
    function rewritten(ex, last)
        ex isa Expr || return ex
        new = ReactiveKernels._nested_loop_iterations(ex; last)
        new === ex || return rewritten(new, last)
        Expr(ex.head, Any[rewritten(a, last) for a in ex.args]...)
    end
    ranges = (:(v = v + 1.0; 1:2), :(1:(v = v + 1.0; 2)), :([v, (v = v * 2.0; v)]))
    bodies = (:(v += 1.0; s += v * u), :(s += v; v = v * 2.0; v > 5.0 && break; s += v * u),
              :(v > 3.0 && continue; u += 1; v += u; s += v * u),
              :(s += sum((v = v + 1.0; v * q) for q in 1:2) * u))
    loops = Any[]
    for body in bodies, range in ranges
        push!(loops, :(for v in x, u in $range; $body; end),
              :(for v in x, w in 1:2, u in $range; $body; s += w; end),
              :(for v in x, w in $range, u in 1:2; $body; s += w; end),
              :(for v in x, w in $range, u in $range; $body; s += w; end),
              :(for (w, v) in enumerate(x), u in $range; $body; s += w; end))
    end
    @testset "$loop" for loop in loops
        new = Any[rewritten(loop, last) for last in (false, true)]
        written, renamed... = (@eval(x -> (s = 0.0; $l; s)) for l in (loop, new...))
        value = Base.invokelatest(written, [1.0, 2.0, -0.5])
        @test all(f -> Base.invokelatest(f, [1.0, 2.0, -0.5]) == value, renamed)
    end
    # A range that only reads the variable needs no second name for it.
    @test !occursin("left_", string(rewritten(:(for v in x, u in 1:v; v += u; end), true)))
end

@testset "assigned loop variables in JAX" begin
    if rk_jax_available()
        @testset "$name" for (name, kernel) in PROGRAMS
            source = jax_source(kernel; want = :out)
            @test rk_jax_evaluate(source, "kernel", (X,)).value == prepare(kernel; want = :out)(X)
        end
        @testset "before the kernel runs: $name" for (name, kernel) in (:nest => prepared_nest, :range => prepared_range,
                                                                      :local => prepared_local)
            source = jax_source(kernel; data = NamedTuple(), functions = (value = :value,))
            @test rk_jax_evaluate(source, :value, (0.5,); prepare = true).value == prepare(kernel; want = :value)(0.5)
        end
    else
        @test_skip "JAX is not available"
    end
end

@testset "assigned loop variables in C++" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
            sources = [cpp_source(kernel; want = :out, name, runtime = :portable) for (name, kernel) in PROGRAMS]
            write(file, join(sources, "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -fno-exceptions -Wall -Werror -shared $file -o $library`)
            handle = Libdl.dlopen(library)
            @testset "$name" for (name, kernel) in PROGRAMS
                out, len = fill(-99.0, 16), Ref(Int64(-1))
                status = ccall(Libdl.dlsym(handle, name), Cint, (Ptr{Float64}, Int64, Ptr{Float64}, Int64, Ref{Int64}),
                               X, length(X), out, length(out), len)
                @test status == 0
                @test out[1:len[]] == prepare(kernel; want = :out)(X)
            end
            Libdl.dlclose(handle)
        end
    end
end

end
