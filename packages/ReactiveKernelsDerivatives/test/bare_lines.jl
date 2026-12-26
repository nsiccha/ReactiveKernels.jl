# A line that is one bare call, such as `lp = q + v`. The core keeps no module for it, so the
# methods of every module that is loaded can be the author's. A method that the author has for
# Julia's `+` or `sum` computes what that method says: a rule for Julia's own would give a wrong slope.
module BareLines
using Test, LinearAlgebra
using ReactiveKernels, ReactiveKernelsDerivatives

# In a module of its own at the top, as a package is, and once more in this one, which stands under `Main`.
const LINES = quote
    using LinearAlgebra, ReactiveKernels
    struct Five <: Real end
    Base.:+(a::Float64, ::Five) = 2a
    Base.:*(a::Float64, ::Five) = 7a
    # Without memory. What Julia's `p' * x` runs is `dot(p, x)`.
    struct Ones <: AbstractVector{Float64}
        n::Int
    end
    Base.size(p::Ones) = (p.n,)
    Base.getindex(::Ones, ::Int) = 1.0
    LinearAlgebra.dot(::Ones, x::Vector{Float64}) = 3sum(x)
    LinearAlgebra.dot(x::Vector{Float64}, ::Ones) = 3sum(x)
    Base.:+(::Int, ::Five) = 100.0
    # The reverse of the first writes a `dot`. In a loop the second makes a `Float64` of a counter that is an `Int`.
    scaled(q, p, y) = sum(abs2.(y .- q .* p))
    beside_a_counter(q, c, v) = q * (c + v)
    function extended end
    @kernel scaled_in_a_kernel(q::Float64, p::Ones, y::Vector{Float64}) = begin
        lp::Float64 = 1.0 * sum(abs2, y - q * p)
    end
    twice(q) = 2q
    side(q, r, v) = hypot(q, r + v)
    @kernel plus(q::Float64, v::Five) = begin
        lp::Float64 = q + v
    end
    @kernel plus_and_more(q::Float64, v::Five) = begin
        lp::Float64 = (q + v) * 1.0
    end
    @kernel two_lines(q::Float64, v::Five) = begin
        a::Float64 = q * v
        lp::Float64 = a * a
    end
    @kernel one_of_two(q::Float64, v::Five) = begin
        a::Float64 = q + v
        lp::Float64 = 3a + exp(a)
    end
    @kernel adjoint_times(q::Vector{Float64}, p::Ones) = begin
        a::Adjoint{Float64,Ones} = adjoint(p)
        lp::Float64 = a * q
    end
    @kernel own_dot(q::Vector{Float64}, p::Ones) = begin
        lp::Float64 = dot(p, q)
    end
    @kernel twice_the_sum(q::Float64, v::Five) = begin
        a::Float64 = q + v
        lp::Float64 = 2.0 * (a + v)
    end
    @kernel plate_alone(q::Vector{Float64}, v::Five) = begin
        lp::Float64 = sum(plate(q) do a; a + v; end)
    end
    @kernel plate_and_sum(q::Vector{Float64}, v::Five) = begin
        a::Vector{Float64} = plate(q) do a
            b = a + v
            b
        end
        lp::Float64 = sum(a)
    end
    @kernel scan_alone(q::Vector{Float64}, v::Five) = begin
        s = scan(q; init = 1.0) do a, x
            b = a * x + v
            (b, b)
        end
        lp::Float64 = sum(s)
    end
    @kernel long_side(q::Float64, r::Float64, v::Five) = begin
        a::Float64 = r + v
        lp::Float64 = hypot(q, a)
    end
    @kernel shifted(v::Five) = begin
        logpdf(x::Float64)::Float64 = begin
            density::Float64 = x + v
            density
        end
    end
    @kernel own_function(q::Float64) = begin
        lp::Float64 = twice(q)
    end
    @kernel total(q::Vector{Float64}) = begin
        lp::Float64 = sum(q)
    end
    @kernel product(q::Vector{Float64}, y::Vector{Float64}) = begin
        lp::Float64 = dot(q, y)
    end
    @kernel largest(q::Vector{Float64}) = begin
        lp::Float64 = maximum(q)
    end
end
const Elsewhere = Core.eval(Base.__toplevel__, Expr(:module, true, :BareLinesOfAPackage, LINES))
@eval module Here
    $(LINES.args...)
end
# A kernel of the other package, whose lines have a module, and one bare line of this one.
module Between
using ReactiveKernels
using ..BareLines: Elsewhere
struct Three <: Real end
Base.:+(a::Float64, ::Three) = 5a
const more = Elsewhere.plus_and_more
@kernel with_a_part(q::Float64, v::Elsewhere.Five, w::Three) = begin
    a::Float64 = more(q, v)
    lp::Float64 = a + w
end
const bare = Elsewhere.plus
@kernel around_a_bare_part(q::Float64, v::Elsewhere.Five) = begin
    a::Float64 = bare(q, v)
    lp::Float64 = 3a + a^2
end
# A kernel called inside an expression, whose own line has a module.
@kernel a_bare_part_inside(q::Float64, v::Elsewhere.Five) = begin
    lp::Float64 = 2.0 * bare(q, v)
end
@kernel a_part_inside(q::Float64, v::Elsewhere.Five) = begin
    lp::Float64 = 2.0 * more(q, v)
end
@kernel in_a_loop(q::Float64, v::Elsewhere.Five) = begin
    lp::Float64 = begin
        s = 0.0
        for k in 1:3
            s += k * bare(q, v)
        end
        s
    end
end
const some_lines = Elsewhere.twice_the_sum
@kernel lines_in_a_loop(q::Float64, v::Elsewhere.Five) = begin
    lp::Float64 = begin
        s = 0.0
        for k in 1:3
            s += k * some_lines(q, v)
        end
        s
    end
end
@kernel more_in_a_loop(q::Float64, v::Elsewhere.Five) = begin
    lp::Float64 = begin
        s = 0.0
        for k in 1:3
            s += k * more(q, v)
        end
        s
    end
end
@kernel in_a_branch(q::Float64, v::Elsewhere.Five) = begin
    lp::Float64 = q > 0 ? more(q, v) : 0.5 * q
end
@kernel own_dot_behind(q::Float64, p::Elsewhere.Ones, y::Vector{Float64}) = begin
    lp::Float64 = 1.0 * Elsewhere.scaled(q, p, y)
end
@kernel own_dot_behind_a_branch(q::Float64, p::Elsewhere.Ones, y::Vector{Float64}) = begin
    lp::Float64 = q > 0 ? Elsewhere.scaled(q, p, y) : 1.0 * q
end
@kernel own_plus_behind(q::Float64, v::Elsewhere.Five) = begin
    lp::Float64 = begin
        s = 0.0
        c = 0
        for k in 1:2
            s += Elsewhere.beside_a_counter(q, c, v)
            c += 0.5
        end
        s
    end
end
const scaled_in_a_kernel = Elsewhere.scaled_in_a_kernel
@kernel own_dot_behind_a_kernel(q::Float64, p::Elsewhere.Ones, y::Vector{Float64}) = begin
    lp::Float64 = q > 0 ? scaled_in_a_kernel(q, p, y) : 1.0 * q
end
# The function is of this package, and its method for `Five` of the other one.
function added end
Core.eval(Elsewhere, :((::$(typeof(added)))(q, v::Five) = q + v))
# As in a package extension: the function and `Ones` are of one package, and the method of another.
const Extension = Core.eval(Base.__toplevel__, Expr(:module, true, :BareLinesOfAnExtension, quote end))
Core.eval(Extension, :((::$(typeof(Elsewhere.extended)))(q, p, y) = sum(abs2.(y .- q .* p))))
@kernel own_dot_behind_an_extension(q::Float64, p::Elsewhere.Ones, y::Vector{Float64}) = begin
    lp::Float64 = 1.0 * Elsewhere.extended(q, p, y)
end
@kernel by_a_method_of_the_other(q::Float64, v::Elsewhere.Five) = begin
    lp::Float64 = 1.0 * added(q, v)
end
@kernel side_by_a_function(q::Float64, r::Float64, v::Elsewhere.Five) = begin
    lp::Float64 = 2.0 * Elsewhere.side(q, r, v)
end
const law = Elsewhere.shifted
@kernel of_a_law(q::Float64, v::Elsewhere.Five) = begin
    lp::Float64 = 2.0 * law(v).logpdf(q)
end
@kernel of_a_dotted_law(q::Vector{Float64}, v::Elsewhere.Five) = begin
    lp::Float64 = 2.0 * sum(law(v).logpdf.(q))
end
@kernel of_two_modules(q::Float64, v::Elsewhere.Five, w::Three) = begin
    a::Float64 = more(q, v)
    lp::Float64 = (a + w) * 2.0
end
end

gradient(k, args...) = prepare(gradient_kernel(k; active = :q, want = :lp))(args...)
answer(k, args...) = try
    gradient(k, args...)
catch e
    e isa GradientError ? e.message : rethrow()
end

@testset "a bare line in a module at the top, and in one under `Main`" begin
    @test Base.moduleroot(Elsewhere) === Elsewhere && Base.moduleroot(Here) === Main
    @testset "$M" for M in (Elsewhere, Here)
        # `q + v` is `2q` and `q * v` is `7q` by the author's methods.
        @test gradient(M.plus, 3.0, M.Five()) == (6.0, 2.0)
        @test gradient(M.plus_and_more, 3.0, M.Five()) == (6.0, 2.0)
        @test gradient(M.two_lines, 3.0, M.Five()) == (441.0, 294.0)
        @test all(gradient(M.one_of_two, 0.5, M.Five()) .≈ (3 + exp(1.0), 6 + 2exp(1.0)))
        @test gradient(M.own_dot, [3.0, 4.0], M.Ones(2)) == (21.0, [3.0, 3.0])
        @test gradient(M.plate_alone, [3.0, 4.0], M.Five()) == (14.0, [2.0, 2.0])
        @test gradient(M.plate_and_sum, [3.0, 4.0], M.Five()) == (14.0, [2.0, 2.0])
        # `b = 2(a * x)` in each pass, so `6 + 48`, or refused as a whole.
        @test answer(M.scan_alone, [3.0, 4.0], M.Five()) == (54.0, [18.0, 12.0])
        # Julia's code hands both on to the author's `dot`, which gives 21.
        @test occursin("Julia's code may hand both to another method of yours", answer(M.adjoint_times, [3.0, 4.0], M.Ones(2)))
    end
    @test gradient(Between.with_a_part, 3.0, Elsewhere.Five(), Between.Three()) == (30.0, 10.0)
    @test gradient(Between.around_a_bare_part, 3.0, Elsewhere.Five()) == (54.0, 30.0)
    @test gradient(Between.a_bare_part_inside, 3.0, Elsewhere.Five()) == (12.0, 4.0)
    @test gradient(Between.a_part_inside, 3.0, Elsewhere.Five()) == (12.0, 4.0)
    @test gradient(Between.in_a_loop, 3.0, Elsewhere.Five()) == (36.0, 12.0)
    @test gradient(Between.more_in_a_loop, 3.0, Elsewhere.Five()) == (36.0, 12.0)
    @test gradient(Between.lines_in_a_loop, 3.0, Elsewhere.Five()) == (144.0, 48.0)
    @test gradient(Between.in_a_branch, 3.0, Elsewhere.Five()) == (6.0, 2.0)
    @test gradient(Between.in_a_branch, -3.0, Elsewhere.Five()) == (-1.5, 0.5)
    @test gradient(Between.of_a_law, 3.0, Elsewhere.Five()) == (12.0, 4.0)
    @test gradient(Between.of_a_dotted_law, [3.0, 4.0], Elsewhere.Five()) == (28.0, [4.0, 4.0])
    @test gradient(Between.of_two_modules, 3.0, Elsewhere.Five(), Between.Three()) == (60.0, 20.0)
end

# The reverse is written, and the types in a loop are compared, when the function of the other package is closed again.
@testset "a method of another package counts to the end of the kernel" begin
    for k in (Between.own_dot_behind, Between.own_dot_behind_a_branch, Between.own_dot_behind_a_kernel, Between.own_dot_behind_an_extension)
        @test gradient(k, 2.0, Elsewhere.Ones(2), [5.0, 6.0]) == (25.0, -14.0)
    end
    @test_throws "its passes compute with different types" gradient_kernel(Between.own_plus_behind; active = :q, want = :lp)
    @test gradient(Between.by_a_method_of_the_other, 3.0, Elsewhere.Five()) == (6.0, 2.0)
end

@testset "the gradient of a gradient" begin
    # `hypot(q, r + v)` is one line there, and carries the module of this package, since no line of the kernel had one.
    once = gradient_kernel(Elsewhere.long_side; active = :q, want = :lp)
    twice = prepare(gradient_kernel(once; active = :r, want = :lp))
    @test all(twice(2.0, 0.5, Elsewhere.Five()) .≈ (sqrt(5.0), 2 / sqrt(5.0)))
    # The lines of the first gradient carry the module of this kernel, and `side` comes from another package.
    once = gradient_kernel(Between.side_by_a_function; active = :q, want = :lp)
    value, slope = prepare(gradient_kernel(once; active = :r, want = :lp))(2.0, 0.5, Elsewhere.Five())
    @test value ≈ 2sqrt(5.0)
    @test_broken slope ≈ 4 / sqrt(5.0)
end

@testset "a bare line without a method of the author's is taken" begin
    q, y = [3.0, 4.0], [0.5, -2.0]
    for M in (Elsewhere, Here)
        @test gradient(M.own_function, 3.0) == (6.0, 2.0)
        @test gradient(M.total, q) == (7.0, [1.0, 1.0])
        @test gradient(M.product, q, y) == (-6.5, y)
        @test gradient(M.largest, q) == (4.0, [0.0, 1.0])
    end
end

@testset "a method of the author's for a type of Julia's" begin
    q = [3.0, 4.0]
    for M in (Elsewhere, Here), (f, k) in ((sum, :total), (maximum, :largest))
        before = Set(methods(f))
        Core.eval(M, :(Base.$(nameof(f))(::Vector{Float64}) = 77.0))
        try
            kernel = getglobal(M, k)
            @test Base.invokelatest(gradient, kernel, q) == (77.0, [0.0, 0.0])
        finally
            foreach(Base.delete_method, setdiff(Base.invokelatest(methods, f), before))
        end
    end
end
end
