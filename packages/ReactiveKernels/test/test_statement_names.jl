module StatementNamesTests

using ReactiveKernels, Test

const expansions = Ref(0)
macro tick(x)
    expansions[] += 1
    esc(x)
end

@testset "looking for assignments expands an executable macro once" begin
    f = :(x -> @tick x)
    original = copy(f)
    expansions[] = 0
    plain = macroexpand(@__MODULE__, f)
    @test expansions[] == 1
    expansions[] = 0
    closure = ReactiveKernels._statement_locals(f, @__MODULE__)
    @test macroexpand(@__MODULE__, closure) == plain
    @test expansions[] == 1
    @test f == original

    expansions[] = 0
    spec = Core.eval(@__MODULE__, :(@kernel defaulted(x = @tick(2.0)) = begin
        out::Float64 = x + 1
    end))
    @test expansions[] == 1
    @test Base.invokelatest(prepare(spec)) == 3.0
end

# Yield after the write so that three calls of the *same* closure overlap even
# on one thread. In the broken expansion all three read the last value written.
function make_kernel(scale)
    column = :outside
    spec = @kernel nested(x::Float64, active::Bool) = begin
        (term, column) = if active
            column = x * scale
            yield()
            (column + x, column)
        else
            (x, x)
        end
        score::Float64 = term + column
    end
    spec, () -> column
end

@testset "a kernel statement has its own variables on each call" begin
    spec, outside = make_kernel(2.0)
    k = prepare(spec; want = :score)
    @test k(1.0, false) == 2.0
    @test k(1.0, true) == 5.0
    @test outside() === :outside
    calls = [@async(k(x, true)) for x in (1.0, 10.0, 100.0)]
    @test fetch.(calls) == [5.0, 50.0, 500.0]
    @test outside() === :outside
end

# Keep the matrix case that exposed the race. A single call suffices to
# detect the capture, regardless of how Julia schedules the calls above.
function column_sums()
    column = "unchanged"
    kernel = @kernel sums(x::Matrix{Float64}, y::Vector{Float64}, n::Int) = begin
        (terms, column) = if n == 0
            (2.0 .* y, 3.0 .* y)
        else
            column = vec(sum(x .* x; dims = 1))
            (column .* sin.(y), column)
        end
        score::Float64 = sum(terms) + sum(column)
    end
    prepare(kernel; want = :score), () -> column
end

@testset "a name returned by a branch belongs to the branch" begin
    k, outside = column_sums()
    x = [0.2 -1.0 0.3; 1.5 0.1 2.0]
    y = [0.4, -2.0, 1.0]
    @test k(x, y, 1) ≈ sum([2.29, 1.01, 4.09] .* (1 .+ sin.(y)))
    @test outside() == "unchanged"
    @test k(x, y, 0) ≈ 5 * sum(y)
    @test outside() == "unchanged"
end

function make_defaults()
    t = :outside
    from_input = @kernel later(x::Float64, y = (t = x + 1; t * t)) = begin
        out::Float64 = y
    end
    constant = @kernel fixed(x::Float64, y = (t = 3.0; 2t)) = begin
        out::Float64 = x + y
    end
    from_input, constant, () -> t
end

@testset "argument defaults have the same scope as statements" begin
    from_input, constant, outside = make_defaults()
    @test prepare(from_input)(2.0) == 9.0
    @test prepare(constant)(2.0) == 8.0
    @test outside() === :outside
end

function make_readers()
    t = 3.0
    read = @kernel captured(x::Float64) = begin
        out::Float64 = t * x
    end
    local_read = @kernel shadow(x::Float64) = begin
        out::Float64 = begin
            t = t + x
            t
        end
    end
    read, local_read, x -> (t = x), () -> t
end

@testset "reading a captured variable versus assigning a local" begin
    read, local_read, set, outside = make_readers()
    k = prepare(read)
    @test k(2.0) == 6.0
    set(4.0)
    @test k(2.0) == 8.0
    # Julia reads an uninitialized local here, exactly as at module scope.
    @test_throws UndefVarError prepare(local_read)(1.0)
    @test outside() == 4.0
end

# Each body is compiled where the caller has none of the local names, then
# inside a builder whose variables would otherwise get captured.
macro compare_scopes(body)
    esc(quote
        let alone = @kernel(reference(x::Float64) = begin
                    result::Float64 = $body
                end)
            function build()
                t = u = f = total = :outside
                spec = @kernel inside(x::Float64) = begin
                    result::Float64 = $body
                end
                spec, () -> (t, u, f, total)
            end
            nested, outside = build()
            @test prepare(nested)(3.0) === prepare(alone)(3.0)
            @test outside() == (:outside, :outside, :outside, :outside)
        end
    end)
end

@compare_scopes begin
    t::Int = x
    t + 1
end
@compare_scopes begin
    t, u... = (x, x + 1, x + 2)
    t + sum(u)
end
@compare_scopes begin
    (; t, u) = (t = x, u = 2x)
    u - t
end
@compare_scopes begin
    total = 0.0
    for i in 1:3
        t = i * x
        total += t
    end
    total
end
@compare_scopes begin
    total = 0.0
    f(z) = (t = z * x; total += t)
    f(1) + f(2)
end
@compare_scopes begin
    @inbounds t = x
    t
end
@compare_scopes let t = x
    u = t + 1
    t * u
end
@compare_scopes try
    t = x
    t
catch u
    0.0
end
@compare_scopes sum((t = x * i; t) for i in 1:3)

@compare_scopes sum((t = i; u = t * x; u) for i in 1:3 if (t = i + x; t > 1))

# The nested for comprehensions have a scope between the pattern and the
# term. Returning closures makes accidentally sharing the last rest visible.
@testset "destructuring, labels and scope boundaries" begin
    for (body, expected) in (
            (:(sum(t -> t(), [() -> sum(u) for z in 1:2 for (t,u...) in x])), 24),
            (:(sum(sum(u) for z in 1:2 for (t,u...) in x if sum(u) > 5)), 14),
            # The predicate's local u gets the rest. The term's pattern
            # updates an existing statement variable, never the caller's u.
            (:(begin
                s = [t for z in 1:2 for (t,u...) in x if (local u; sum(u) > 5)]
                (s, (() -> u)())
            end), ([2, 2], 99)),
            (:(begin
                u = 98
                s = [t for z in 1:2 for (t,u...) in x if (local u; sum(u) < 6)]
                (s, u)
            end), ([1, 1], (2, 3))),
            (:(sum(Int[sum(u) for z in 1:2, (t,u...) in x])), 24),
            (:(let (t,u...) = first(x), y; sum(u) end), 5),
            (:(let t = 0, u = (t += 1; t); u + t end), 2),
            (:(begin t = 4; f() = (t += 2); f(); t end), 6),
            (:(begin f(t, y = (u = t; 2u)) = y; f(4) end), 8),
            (:(begin f((t,u...)) = sum(u); f(first(x)) end), 5),
            (:(begin f(y::T) where {T<:Real} = (t = T(y); t); f(2) end), 2),
            (:(begin f(y) = (t += y); t = 3; f(4); t end), 7),
            (:(begin t = 0; for outer t in 1:2; end; t end), 2),
            (:(begin try error() catch u; 42 end end), 42),
            (:(begin let; t = 0; end; t end), 99),
            (:(begin (; t = 1, u = 2); t + u end), 198),
            (:(begin quote t = 1 end; t end), 99))
        f = :(x -> $body)
        before = copy(f)
        code = ReactiveKernels._statement_locals(f, @__MODULE__)
        @test f == before
        run, outside = Base.invokelatest(Core.eval(@__MODULE__, :(() -> begin
            t = u = 99
            ($code, () -> (t, u))
        end)))
        @test Base.invokelatest(run, [(1, 2, 3), (2, 3, 4)]) == expected
        @test Base.invokelatest(outside) == (99, 99)
    end
end

end
