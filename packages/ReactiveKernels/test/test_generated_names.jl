module GeneratedNameTests
using ReactiveKernels, Test

# The timing and module of each definition are part of these cases.
fresh() = (m = Module(:Author); Core.eval(m, :(using ReactiveKernels)); m)
function kernel(m, body, T = :Float64)
    k = gensym(:k)
    Core.eval(m, :(@kernel $k(x::Vector{Float64}) = begin
        q::$T = $body
    end))
    Base.invokelatest(getglobal, m, k)
end
# Some cases deliberately prepare before a definition or read a mutable global.
function build(spec)
    @test_logs min_level = Base.CoreLogging.Error Base.invokelatest(
        prepare, spec; unbound_names = :warn, type_stability = :warn)
end
runone(p) = Base.invokelatest(p, [1.0])

module SharedMacros
macro from_f(z)
    esc(:(f($z)))
end
macro from_scale()
    esc(:scale)
end
end

@testset "a shared macro reads globals in the caller's nested method" begin
    for factors in ((2.0, 3.0), (3.0, 2.0), (2.0, 2.0))
        same = first(factors) == last(factors)
        mods = map(factors) do factor
            m = fresh()
            Core.eval(m, :(const SharedMacros = $SharedMacros))
            Core.eval(m, :(using .SharedMacros: @from_f, @from_scale))
            Core.eval(m, :(const scale = $factor))
            if same
                Core.eval(m, :(const f = first))
            else
                Core.eval(m, :(@noinline f(v) = $factor * v[1]))
            end
            m
        end
        calls = map(m -> build(kernel(m, :(begin; h(z) = @from_f(z); h(x); end))), mods)
        reads = map(m -> build(kernel(m, :(begin; h(z) = @from_scale() * z[1]; h(x); end))), mods)
        @test map(runone, calls) == (same ? (1.0, 1.0) : factors)
        @test map(runone, reads) == factors
        if same
            @test typeof(calls[1]) === typeof(calls[2])
            @test typeof(reads[1]) === typeof(reads[2])
        end
    end
end

@testset "same source in different modules" begin
    body = :(begin; h(z) = f(z) + 0.0; h(x); end)
    for order in ((1, 2), (2, 1))
        mods = (fresh(), fresh())
        specs = map(i -> kernel(mods[i], body), order)
        for (m, factor) in zip(mods, (2.0, 3.0))
            Core.eval(m, :(@noinline f(v) = $factor * v[1]))
        end
        @test map(s -> runone(build(s)), specs) == map(i -> i + 1.0, order)

        for m in mods
            Core.eval(m, :(scale = 2.0))
        end
        ps = map(i -> build(kernel(mods[i], :(begin; h(z) = scale * z[1]; h(x); end))), order)
        @test map(runone, ps) == (2.0, 2.0)
        Core.eval(mods[2], :(scale = 3.0))
        @test map(runone, ps) == map(i -> i + 1.0, order)
    end
end

@testset "same path, different module objects" begin
    libs = (Module(:Lib), Module(:Lib))
    for (m, factor) in zip(libs, (2.0, 3.0))
        Core.eval(m, :(@noinline f(v) = $factor * v[1]))
    end
    for how in (m -> GlobalRef(m, :f), m -> :($m.f), m -> Base.invokelatest(getglobal, m, :f))
        @test map(libs) do lib
            fn = how(lib)
            runone(build(kernel(fresh(), :(begin; h(z) = $fn(z) + 0.0; h(x); end))))
        end == (2.0, 3.0)
    end
    @test map((2.0, 3.0)) do factor
        m = fresh()
        fn = Core.eval(m, :(z -> $factor * z[1]))
        runone(build(kernel(m, :(begin; h(z) = $fn(z); h(x); end))))
    end == (2.0, 3.0)

    # Replacing a module leaves both definitions with the same parent.
    m = fresh()
    @test map((2.0, 3.0)) do factor
        Core.eval(m, Expr(:module, true, :Lib, Expr(:block, :(@noinline f(v) = $factor * v[1]))))
        runone(build(kernel(m, :(begin; h(z) = Lib.f(z) + 0.0; h(x); end))))
    end == (2.0, 3.0)
end

@testset "the defining module and a type used only in a method signature" begin
    @test map((2.0, 3.0)) do factor
        m = fresh()
        s = kernel(m, :(begin; h(z) = getglobal(@__MODULE__, :scale) * z[1]; h(x); end))
        Core.eval(m, :(const scale = $factor))
        runone(build(s))
    end == (2.0, 3.0)

    m = fresh()
    @test map((:Int, :Float64)) do t
        Core.eval(m, :(T = $t))
        runone(build(kernel(m, :(begin; h(::T) = 1.0; h(::Any) = 2.0; h(x[1]); end))))
    end == (2.0, 1.0)
end

@testset "a local name is also free elsewhere" begin
    for body in (f -> :(let $f = $f; h(z) = $f(z); h(x); end),
                 f -> :(begin; h(z; $f = $f) = $f(z); h(x); end),
                 f -> :(begin; h($f) = $f; h($f(x)); end),
                 f -> :(sum($f for $f in ($f(x),))),
                 f -> :(begin; g($f) = $f; h(z) = $f(z); g(0.0) + h(x); end),
                 f -> :(begin; h(z) = sum([$f for $f in z]) - sum(z) + $f(z); h(x); end),
                 f -> :(begin; h(z) = $f(z); map([0.0]) do $f; $f + h(x); end[1]; end))
        m = fresh()
        @test map((2.0, 3.0)) do factor
            f = gensym(:f)
            p = build(kernel(m, body(f)))
            Core.eval(m, :(@noinline $f(v) = $factor * v[1]))
            runone(p)
        end == (2.0, 3.0)
    end
end

@testset "same bindings still share a closure type" begin
    ps = map(1:2) do i
        m = fresh()
        Core.eval(m, :(const shift = abs))
        Core.eval(m, :(const x = $i))
        h, z = gensym(:h), gensym(:z)
        build(kernel(m, :(begin; $h($z) = shift($z[1]); $h(x); end)))
    end
    @test typeof(ps[1]) === typeof(ps[2])
    @test runone.(ps) == [1.0, 1.0]
end

@testset "a generated keyword default and a local with its name" begin
    m = fresh()
    ps = map(1:2) do _
        a = gensym(:param)
        build(kernel(m, :(begin
            h(v; $a = v[1]) = let $a = $a + 1.0; $a; end
            h(x)
        end)))
    end
    @test runone.(ps) == [2.0, 2.0]
    @test typeof(ps[1]) === typeof(ps[2])
    @test map((5.0, 6.0)) do value
        a = gensym(:param)
        p = build(kernel(m, :(begin
            h(v; $a = $a) = let $a = $a + 1.0; $a; end
            h(x)
        end)))
        Core.eval(m, :(const $a = $value))
        runone(p)
    end == (6.0, 7.0)
end

@testset "generated keyword and field names survive compilation" begin
    m = fresh()
    Core.eval(m, :(key(; kws...) = first(keys(kws))))
    for a in (gensym(:a), gensym(:a))
        f = gensym(:f)
        Core.eval(m, :(@noinline $f(v; $a) = v[1] + $a))
        @test runone(build(kernel(m, :($f(x; $a = 1.0) + 0.0)))) == 2.0
        for expr in (:(key(; $a = x[1])), :(key($a = x[1])),
                     :(let $a = x[1]; key(; $a); end),
                     :(first(keys((; $a = x[1])))), :(first(keys(($a = x[1],)))))
            @test runone(build(kernel(m, expr, :Symbol))) === a
        end
        k = gensym(:k)
        Core.eval(m, :(@kernel $k(x::Vector{Float64}) = begin
            t = (; $a = x[1])
            q::Float64 = t.$a
        end))
        @test runone(build(Base.invokelatest(getglobal, m, k))) == 1.0

        # The program an image compiles goes through hygiene and numbering
        # a second time. A local of the same name must still be renamed.
        rk = ReactiveKernels
        ast = Expr(:->, Expr(:tuple, a), :(key(; $a = $a)))
        ast = rk._canonical_locals(ast)
        @test only(ast.args[1].args) !== a
        qualified = rk._qualified_program(ast, rk, GlobalRef(rk, Symbol("@_native_context")))
        for program in (ast, qualified)
            kw = only(program.args[2].args[2].args)
            @test kw.args[1] === a
            @test kw.args[2] === only(program.args[1].args)
        end
    end
end

end
