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

# Packages have methods for Julia's functions that need an object of their own, as StructArrays has `similar(::Type{<:StructArray}, dims)` beside StaticArrays, and
# Julia's `sum` may call `similar`. All of them count beside a line whose module is not known, so nearly every plate and `scan` was refused. One module here
# stands for the package with the types, and another for an extension with methods for them.
import LogExpFunctions, MutatingFunctions
const HAS_THE_TYPES, EXTENDS_IT = LogExpFunctions, MutatingFunctions
Core.eval(HAS_THE_TYPES, :(module BesideTheKernel
    struct Theirs{T} <: AbstractVector{T}
        v::Vector{T}
    end
    Base.size(a::Theirs) = size(a.v)
    Base.getindex(a::Theirs, i::Int) = a.v[i]
    struct Axis
        n::Int
    end
    struct Num <: Real
        v::Float64
    end
    struct Style <: Base.Broadcast.BroadcastStyle end
    unchanged(x) = x
end))
const P = HAS_THE_TYPES.BesideTheKernel
module BesideAPackage
using ReactiveKernels, LinearAlgebra
import ..P
const V, M = Vector{Float64}, Matrix{Float64}
@kernel plate_with_for(q::V, y::V) = begin
    @plate for i in eachindex(y)
        cells[i] = -(y[i] - q[1])^2 / 2
    end
    lp::Float64 = sum(cells) - q[1]^2 / 2
end
@kernel plate_with_do(q::V, y::V) = begin
    cells = plate(y) do yi
        -(yi - q[1])^2 / 2
    end
    lp::Float64 = sum(cells) - q[1]^2 / 2
end
@kernel with_a_scan(q::V, X::M) = begin
    seen::V = scan(eachrow(X); init = q[1]) do s, row
        (s * q[2] + row[1], sin(s) + row[2])
    end
    lp::Float64 = sum(seen)
end
@kernel sum_alone(q::V) = begin; lp = sum(q); end
# The gradient writes `sum(f, x)` as the sum of `f.(x)`, and the sum of `q'` as that of `q`.
# In these two it is the only sum. The bare `sin` leaves the author's module open, without which no other package is asked.
@kernel squares_alone(q::V) = begin
    x = q[1]
    bare = sin(x)
    lp::Float64 = sum(abs2, q) * bare
end
@kernel lying_alone(q::V) = begin
    x = q[1]
    bare = sin(x)
    lp::Float64 = sum(q') * bare
end
@kernel squares_beside_cells(q::V, y::V) = begin
    cells = plate(y) do yi; -(yi - q[1])^2 / 2; end
    lp::Float64 = sum(cells) - sum(abs2, q) / 2
end
@kernel cells_twice(q::V, y::V) = begin
    cells = plate(y) do yi; yi > 0 ? log(yi) * q[1] : q[2]^2 * yi; end
    lp::Float64 = sum(cells) + sum(abs2, cells)
end
@kernel lying_down(q::V, y::V) = begin
    cells = plate(y) do yi; -(yi - q[1])^2 / 2; end
    lp::Float64 = sum(cells) - sum(q') * sum(transpose(q))
end
@kernel squares_of_data(q::V, y::V) = begin
    cells = plate(y) do yi; -(yi - q[1])^2 / 2; end
    lp::Float64 = sum(cells) * sum(abs2, y) - q[2]
end
# The way back of a product with a number adds up a whole matrix, and a row or a column of one is a view.
@kernel matrix_alone(q::V, X::M) = begin
    x = q[2]
    bare = sin(x)
    lp::Float64 = sum(q[1] .* X) * bare
end
@kernel row_alone(q::V, X::M) = begin
    x = q[2]
    bare = sin(x)
    A = q[1] .* X
    lp::Float64 = sum(view(A, 2, :)) * bare
end
@kernel column_alone(q::V, X::M) = begin
    x = q[2]
    bare = sin(x)
    A = q[1] .* X
    lp::Float64 = sum(view(A, :, 2)) * bare
end
@kernel matrix_by_a_number(q::V, X::M) = begin
    A = X .* q[1]
    rows = eachrow(A)
    lp::Float64 = sum(plate(1:size(X, 1)) do k; sum(sin.(rows[k])) * q[2]; end)
end
@kernel row_by_row(q::V, X::M) = begin
    A = X .* q[1]
    s = scan(eachrow(A); init = 0.0) do carry, row
        next = carry * 0.5 + sum(row) * row[1]
        next, next
    end
    lp::Float64 = sum(s) * q[2]
end
@kernel of_a_triangle(q::V, y::V) = begin
    cells = plate(y) do yi; -(yi - q[1])^2 / 2; end
    lp::Float64 = sum(cells) - sum(UpperTriangular(q * q'))
end
@kernel sum_over_an_axis(q::V, X::M) = begin
    seen::V = scan(eachrow(X); init = q[1]) do s, row
        (s * q[2] + row[1], sin(s) + row[2])
    end
    lp::Float64 = sum(sum(seen .* X; dims = 1) .* q')
end
@kernel normal(x::V, mean::V, precision::M) = begin
    d = x .- mean
    value::Float64 = -dot(d, precision * d) / 2
end
@kernel curve(q::V, times::V) = begin; level::V = q[1] .* exp.(-q[2] .* times) .+ q[3] .* tanh.(times); end
@kernel calls_two_kernels(q::V, times::V, y::V, precision::M) = begin
    level = curve(q, times)
    fit = normal(y, level, precision)
    lp::Float64 = fit - sum(cos, q) - sum(q .^ 2) / 2
end
times((a, b)) = a * b
weighted((i, a)) = i * a
@kernel over_a_zip(q::V, x::V) = begin; lp = sum(times, zip(x, q)); end
@kernel over_an_enumerate(q::V) = begin; lp = sum(weighted, enumerate(q)); end
@kernel holds_one(q::V, held::P.Theirs{Float64}) = begin; lp = sum(q); end
@kernel holds_a_list(q::V, held::Vector{Tuple{Int,P.Theirs{Float64}}}) = begin; lp = sum(q); end
# What is in here does not get into the `sum`.
@kernel holds_anything(q::V, held::Vector{Any}) = begin; lp = sum(q); end
@kernel dots_in32(q::V, w::Vector{Float32}) = begin
    a = q[1] .* w
    lp = sum(a)
end
# What these give is an object of a package that their names do not show.
twice(x) = P.Num(2x)
at_times(x) = x > 0 ? P.Num(x) : x
anything(x) = Base.inferencebarrier(x)
ours(x) = 2x
of_a_pair((a, b)) = P.Num(a * b)
# Asked about the vector, this gives a number of Julia's.
of_an_entry(x) = 1.0
of_an_entry(x::Float64) = P.Num(x)
@kernel maps_twice(q::V) = begin; a = map(twice, q); lp = sum(q); end
@kernel maps_in_place(q::V) = begin; a = map(v -> twice(v), q); lp = sum(q); end
const Numbers, Lengths = Union{Int,Float64}, Union{Float64,P.Num}
@kernel dots_of_a_union(q::V) = begin; lp = sum(Numbers.(q)); end
@kernel dots_of_an_own_union(q::V) = begin; lp = sum(Lengths.(q)); end
@kernel calls_a_union(q::V) = begin; lp = 2 * Numbers(q[1]); end
end
"What `ask()` gives while `package` has the `methods`, each for one of Julia's functions."
function beside(ask, package, methods...)
    added = Method[]
    try
        for (f, method) in methods
            before = collect(Base.methods(f))
            Core.eval(package, method)
            append!(added, setdiff(collect(Base.methods(f)), before))
        end
        length(added) == length(methods) || error("a method has taken the place of another")
        return Base.invokelatest(ask)
    finally
        foreach(Base.delete_method, added)
    end
end
const FOR_THEIR_ARRAY = similar => :(Base.similar(::Type{<:$(P.Theirs){T}}, n::Tuple{Vararg{Union{Integer,$(P.Axis)}}}) where {T} = $(P.Theirs)(zeros(T, 1)))
const FOR_THEIR_NUMBER = similar => :(Base.similar(x::Vector{Float64}, ::Type{<:$(P.Num)}, n::Dims{1}) = Vector{$(P.Num)}(undef, n))
const PLAIN = (:plate_with_for => ([0.3], [1.0, 2.0]), :plate_with_do => ([0.3], [1.0, 2.0]), :with_a_scan => ([0.3, 0.8], [1.0 2.0; 0.5 0.1]), :sum_alone => ([0.3, 0.8],),
    :sum_over_an_axis => ([0.3, 0.8], [1.0 2.0; 0.5 0.1]), :calls_two_kernels => ([1.1, 0.4, -0.3], [0.5, 1.5], [0.2, 0.7], [2.0 0.3; 0.3 1.0]),
    :over_a_zip => ([0.3, 0.8], [0.5, 2.0]), :over_an_enumerate => ([0.3, 0.8],), :holds_anything => ([0.3, 0.8], Any[1.0]))
of_plain() = Any[try Base.invokelatest(gradient, getglobal(BesideAPackage, name), args...) catch e; e isa GradientError ? sprint(showerror, e) : rethrow() end for (name, args) in PLAIN]
@testset "a method that needs an object of a package does not make the gradient refuse a kernel without one" begin
    alone, by_an_extension = of_plain(), beside(of_plain, EXTENDS_IT, FOR_THEIR_ARRAY, FOR_THEIR_NUMBER)
    @testset "$name" for (k, (name, (q, data...))) in enumerate(PLAIN)
        kernel = getglobal(BesideAPackage, name)
        moved(i, by) = kernel([q[j] + (j == i) * by for j in eachindex(q)], data...)
        @test alone[k][1] ≈ kernel(q, data...)
        @test alone[k][2] ≈ [(moved(i, 1e-5) - moved(i, -1e-5)) / 2e-5 for i in eachindex(q)] rtol = 1e-7
        @test by_an_extension[k] == alone[k]
    end
end
why_not(name) = try Base.invokelatest(gradient_kernel, getglobal(BesideAPackage, name); active = :q); "taken" catch e; e isa GradientError ? sprint(showerror, e) : rethrow() end
@testset "but it does where the kernel has such an object" begin
    @test gradient(BesideAPackage.holds_one, [0.3, 0.8], P.Theirs([1.0])) == gradient(BesideAPackage.holds_a_list, [0.3, 0.8], [(1, P.Theirs([1.0]))]) == (1.1, [1.0, 1.0])
    for (package, method) in ((HAS_THE_TYPES, FOR_THEIR_ARRAY), (EXTENDS_IT, FOR_THEIR_NUMBER))
        # The same call, first in a kernel without one.
        without, with... = beside(() -> map(why_not, (:sum_alone, :holds_one, :holds_a_list)), package, method)
        @test without == "taken"
        @test all(contains("may come to a method of yours for `similar`"), with)
    end
end
@testset "a similar for other axes beside a scalar sum" begin
    @kernel sum_alone32(q::Vector{Float32}) = begin; lp = sum(q); end
    # The bare sin leaves the author's module open. Only the reverse needs sum(y).
    @kernel sum_in_reverse(q::Vector{Float64}, y::Vector{Float64}) = begin
        x = q[1]
        shift = sin(x)
        lp::Float64 = dot(y .- shift, y)
    end
    # The names in a program end in numbers that go on from one program to the next.
    function numbered(text)
        seen = Dict{String,Int}()
        replace(text, r"#\d+\b" => n -> "#$(get!(seen, String(n), length(seen) + 1))")
    end
    program() = numbered(string(code_expr(gradient_kernel(BesideAPackage.with_a_scan; active = :q, want = :lp))))
    alone = program()
    axis = Union{Integer,Base.OneTo,UnitRange{Int}}
    shape = Tuple{axis,Vararg{axis}}
    by_type = similar => :(Base.similar(::Type{T}, ::$shape) where {T<:AbstractArray} = error("other axes"))
    by_value = similar => :(Base.similar(::AbstractArray, ::Type{T}, ::$shape) where {T} = error("other axes"))
    D, own = ReactiveKernelsDerivatives, BesideAPackage
    beside(EXTENDS_IT, by_type, by_value) do
        for (T, kernel, order) in ((Float64, own.sum_alone, (true, false, true)), (Float32, sum_alone32, (false, true, false)))
            V = Vector{T}
            for args in ((Type{V},), (V, Type{T}))
                @test which(similar, (args..., Tuple{Int})).module === Base
                @test which(similar, (args..., Tuple{Base.OneTo{Int}})).module === Base
                @test which(similar, (args..., Tuple{UnitRange{Int}})).module === EXTENDS_IT
            end
            # A question about a possible rewrite and one about a refusal share the same operand types.
            task_local_storage(D.AUTHORS, D.authors_of(Any[own, nothing])) do
                b = D.Builder(own)
                for scalar_sum in order
                    answer = D.own_way(b, sum, typeof(identity), Any[V]; scalar_sum)
                    @test scalar_sum ? answer === nothing : answer !== nothing && answer.f === similar
                end
            end
            run = prepare(gradient_kernel(kernel; active = :q, want = :lp))
            for n in (0, 1, 15, 16, 1024, 1025)
                q = fill(T(0.5), n)
                @test run(q) == (sum(q), ones(T, n))
            end
        end
        q, y = [0.3], [1.0, 2.0]
        value, slope = gradient(own.plate_with_do, q, y)
        @test value ≈ own.plate_with_do(q, y)
        @test slope ≈ [sum(y .- q[1]) - q[1]]
        @test gradient(sum_in_reverse, [0.0], y) == (5.0, [-3.0])
        # The loop adds up what it would store, with such a package too.
        @test program() == alone && !contains(alone, r"\bsum\(")
    end
    two = ([0.3, 0.8], [1.0, 2.0])
    rewritten = (:squares_alone => ([0.3, 0.8],), :lying_alone => ([0.3, 0.8],), :squares_beside_cells => two, :cells_twice => two, :lying_down => two, :calls_two_kernels => ([1.1, 0.4, -0.3], [0.5, 1.5], [0.2, 0.7], [2.0 0.3; 0.3 1.0]))
    wide = ([0.3, 0.8], [1.0 2.0; 0.5 0.1; 0.2 0.4])
    of_matrices = (:matrix_alone => wide, :row_alone => wide, :column_alone => wide, :matrix_by_a_number => wide, :row_by_row => wide)
    of_each(kernels) = [gradient(getglobal(own, name), args...) for (name, args) in kernels]
    with_data = (rewritten..., of_matrices..., :squares_of_data => two)
    without = of_each(with_data)
    for ((name, (q, data...)), (value, slopes)) in zip(with_data, without)
        kernel = getglobal(own, name)
        moved(i, by) = kernel([q[j] + (j == i) * by for j in eachindex(q)], data...)
        @test value ≈ kernel(q, data...)
        @test slopes ≈ [(moved(i, 1e-5) - moved(i, -1e-5)) / 2e-5 for i in eachindex(q)] rtol = 1e-7
    end
    beside(EXTENDS_IT, by_type, by_value) do
        @test of_each(with_data) == without
        # Julia's sum of a triangle goes over the whole matrix, which this is not about.
        @test contains(why_not(:of_a_triangle), "may come to a method of yours for `similar`")
    end
    wins = similar => :(Base.similar(::Type{Vector{Float64}}, n::Tuple{Base.OneTo{Int}}) = Vector{Float64}(undef, length(only(n))))
    first_entry = Base.mapreduce_first => :(Base.mapreduce_first(::typeof(identity), ::typeof(Base.add_sum), x::Float64) = 2x)
    beside(EXTENDS_IT, by_type, wins) do
        @test which(similar, (Type{Vector{Float64}}, Tuple{Base.OneTo{Int}})).module === EXTENDS_IT
        @test contains(why_not(:sum_alone), "may come to a method of yours for `similar`")
        @test all(((name, _),) -> contains(why_not(name), "may come to a method of yours for `similar`"), rewritten)
    end
    wins_for_a_matrix = similar => :(Base.similar(::Type{Matrix{Float64}}, n::NTuple{2,Base.OneTo{Int}}) = Matrix{Float64}(undef, map(length, n)))
    wins_for_a_view = similar => :(Base.similar(::Type{<:SubArray{Float64,1}}, n::Tuple{Base.OneTo{Int}}) = Vector{Float64}(undef, length(only(n))))
    for (method, name) in ((wins_for_a_matrix, :matrix_alone), (wins_for_a_view, :row_alone), (wins_for_a_view, :column_alone))
        @test beside(() -> contains(why_not(name), "may come to a method of yours for `similar`"), EXTENDS_IT, by_type, method)
    end
    beside(EXTENDS_IT, by_type, by_value, first_entry) do
        @test sum([1.0]) == 2.0
        @test contains(why_not(:sum_alone), "may come to a method of yours for `mapreduce_first`")
        @test all(((name, _),) -> contains(why_not(name), "may come to a method of yours for `mapreduce_first`"), (rewritten..., of_matrices...))
        reason = answer(sum_in_reverse, [0.0], [1.0, 2.0])
        @test reason isa String && contains(reason, "may come to a method of yours for `mapreduce_first`")
    end
end
# CategoricalArrays has such a method. Julia has no module for a union, and asking for it stopped the gradient of nearly every kernel with a `MethodError`.
const FOR_THEIR_UNION = similar => :(Base.similar(x::Vector, ::Type{Union{$(P.Theirs){T},Missing}}, n::Dims) where {T} = Vector{Union{$(P.Theirs){T},Missing}}(undef, n))
@testset "a method for the type of a union" begin
    asked() = map(why_not, (:sum_alone, :plate_with_do, :holds_one)), gradient(BesideAPackage.sum_alone, [0.3, 0.8])
    @test beside(asked, EXTENDS_IT, FOR_THEIR_UNION) == (("taken", "taken", "taken"), (1.1, [1.0, 1.0]))
    # A union as the callee: taken or refused, and no other error, which `why_not` would throw.
    @test all(name -> why_not(name) isa String, (:dots_of_a_union, :dots_of_an_own_union, :calls_a_union))
    # Julia chooses which part of a union comes first. One of the standard library must not hide one of a package.
    is_read, of_a_library = ReactiveKernelsDerivatives.is_read, Test.FallbackTestSet
    @test Union{of_a_library,P.Num}.a === Union{of_a_library,P.Theirs{Int}}.a === of_a_library
    @test all(U -> is_read(Type{U}), (Union{Missing,P.Num}, Union{of_a_library,P.Num}, Union{of_a_library,P.Theirs{Int}}, Union{Missing,Type{P.Num}}))
    @test !any(U -> is_read(Type{U}), (Union{Int,Float64}, Union{Missing,of_a_library}, VecOrMat))
end
# `map(twice, x)` runs `similar(x, Num, dims)`. The kernel is not whole yet where this is asked, and nothing in it shows the `Num`.
@testset "and where the function of the call gives one, or something that is not known" begin
    D, own, V = ReactiveKernelsDerivatives, BesideAPackage, Vector{Float64}
    may_meet(f, g, types...) = task_local_storage(D.AUTHORS, D.authors_of(Any[own, nothing])) do
        D.own_way(D.Builder(own), f, g, Any[types...]) !== nothing
    end
    pairs_of, counted = Base.Iterators.Zip{Tuple{V,V}}, Base.Iterators.Enumerate{V}
    plain = [typeof(identity), typeof(abs2), typeof(own.ours), Type{Float64}]
    gives_one = [typeof(own.twice), typeof(own.at_times), typeof(own.anything), Function, typeof(P.unchanged), Type{P.Num}]
    holds_one = [Vector{P.Num}, Vector{Real}, Vector{Any}, Vector{P.Theirs{Float64}}, Vector{Union{Float64,P.Num}}]
    asked = beside(EXTENDS_IT, FOR_THEIR_NUMBER, FOR_THEIR_ARRAY) do
        [may_meet(f, g, V) for f in (map, sum), g in plain], [may_meet(f, g, V) for f in (map, sum), g in gives_one], [may_meet(sum, typeof(identity), T) for T in holds_one], map(why_not, (:maps_twice, :maps_in_place)),
            [may_meet(sum, typeof(own.times), pairs_of), may_meet(sum, typeof(own.weighted), counted), may_meet(sum, typeof(identity), Tuple{UInt8,Float64}), may_meet(copyto!, typeof(identity), V, V)],
            [may_meet(sum, typeof(own.of_a_pair), pairs_of), may_meet(sum, typeof(own.of_a_pair), counted), may_meet(sum, typeof(own.of_an_entry), Union{V,Nothing}), may_meet(sum, typeof(identity), Vector{Union{}}),
                may_meet(copyto!, typeof(identity), V, Vector{P.Num}), may_meet(sum, typeof(identity), Tuple{P.Num,Float64})]
    end
    @test !any(asked[1])
    @test asked[2] == trues(2, length(gives_one))
    @test all(asked[3])
    # The gradient takes neither of these two in any case.
    @test all(!=("taken"), asked[4])
    # The function of a `sum` gets one pair of a `zip`, and not all of it.
    @test !any(asked[5])
    @test all(asked[6])
end
# One that gives an object of the package without having been given one is refused itself, and so is a style for the dots.
@testset "a second method, for what a first one gives" begin
    gives = Base.mapreduce_first => :(Base.mapreduce_first(::typeof(identity), ::typeof(Base.add_sum), x::Float64) = $(P.Num)(x))
    takes = Base.add_sum => :(Base.add_sum(a::$(P.Num), b::Float64) = 7.0)
    @test beside(() -> why_not(:sum_alone), EXTENDS_IT, takes) == "taken"
    @test contains(beside(() -> why_not(:sum_alone), EXTENDS_IT, gives, takes), "may come to a method of yours for `mapreduce_first`")
    style = Base.Broadcast.BroadcastStyle => :(Base.Broadcast.BroadcastStyle(::Type{Vector{Float32}}) = $(P.Style)())
    made = similar => :(Base.similar(bc::Base.Broadcast.Broadcasted{$(P.Style)}, ::Type{T}) where {T} = fill(T(7), 2))
    @test gradient(BesideAPackage.dots_in32, [0.5, 0.0], Float32[1, 2]) == (1.5, [3.0, 0.0])
    @test beside(() -> why_not(:dots_in32), EXTENDS_IT, made) == "taken"
    @test beside(() -> why_not(:dots_in32), EXTENDS_IT, style, made) != "taken"
end
# Julia's own `convert` to a union goes on to the one for `Kept`, which writes into the data that the gradient reads again on the way back.
# Such a `convert` breaks the rule for authors (docs/src/inputs.md): without `@traceable` or a `!` in its name a function must not write into its arguments.
# The gradient refuses it where it sees it.
module ConvertsToAUnion
using ReactiveKernels
const V = Vector{Float64}
struct Kept
    v::V
end
Base.convert(::Type{Kept}, y::V) = (y[1] = 7.0; Kept(y))
struct Other
    v::V
end
struct Holds
    k::Kept
end
second_of(y) = (k::Union{Nothing,Kept} = y; k.v[2])
# From Julia 1.12 on the constructor hands `convert` a variable that is a `Kept` or a vector.
in_its_field(y) = Holds(y).k.v[2]
one_of_two(y) = (T = y[1] > 0 ? Kept : Other; convert(T, y).v[2])
@kernel in_a_helper(q::V, y::V) = begin; s = sum(q .* y); c = second_of(y); lp::Float64 = s * c; end
@kernel in_the_line(q::V, y::V) = begin; s = sum(q .* y); k = convert(Union{Nothing,Kept}, y); lp::Float64 = s * k.v[2]; end
@kernel in_a_field(q::V, y::V) = begin; s = sum(q .* y); c = in_its_field(y); lp::Float64 = s * c; end
@kernel to_one_of_two(q::V, y::V) = begin; s = sum(q .* y); c = one_of_two(y); lp::Float64 = s * c; end
end
@testset "a conversion to a union that writes into the data gives no wrong slope: $name" for name in (:in_a_helper, :in_the_line, :in_a_field, :to_one_of_two)
    kernel, q = getglobal(ConvertsToAUnion, name), [0.3, 0.8]
    slopes = try gradient(kernel, q, [1.0, 2.0])[2] catch e; e isa GradientError ? :refused : rethrow() end
    @test slopes in (:refused, [2.0, 4.0])
end
@testset "a conversion to a union with an own type may write: $f" for f in (convert, getindex)
    (; Kept, Other, V) = ConvertsToAUnion
    why(T) = ReactiveKernelsDerivatives.why_it_writes(Tuple{typeof(f),T,V})
    @test why(Type{Union{Nothing,Kept}}) !== nothing
    @test why(Type{Union{Nothing,Float64}}) === nothing
    # One of two types.
    @test why(Union{Type{Kept},Type{Other}}) !== nothing
    @test why(Union{Type{Float64},Type{Float32}}) === nothing
end
# Julia's code converts what it puts into a list, a tuple or a pair of a given type. By the author's `convert`, which writes, the slopes were [14.0, 4.0].
# One that only wraps the array is right, and is taken.
module ConvertsWhatItHolds
using ReactiveKernels
const V = Vector{Float64}
for T in (:Writes, :Reads)
    @eval struct $T
        v::V
    end
    of_a_dict = Symbol(T, :ADict)
    @eval struct $of_a_dict <: AbstractDict{Int,V}
        d::Dict{Int,V}
        $of_a_dict(d::Dict{Int,V}) = $(T === :Writes ? :((d[1][1] = 7.0; new(d))) : :(new(d)))
    end
    @eval Base.length(x::$of_a_dict) = length(x.d)
    @eval Base.getindex(x::$of_a_dict, k::Int) = x.d[k]
end
Base.convert(::Type{Writes}, y::V) = (y[1] = 7.0; Writes(y))
Base.convert(::Type{Reads}, y::V) = Reads(y)
struct Other
    v::V
end
Base.convert(::Type{Other}, y::V) = Other(y)
const FORMS = [:in_a_list => T -> :($T[y][1].v[2]), :collected => T -> :(collect($T, [y])[1].v[2]), :a_list_converted => T -> :(convert(Vector{$T}, [y])[1].v[2]),
    :a_list_made => T -> :(Vector{$T}([y])[1].v[2]), :or_nothing_in_a_list => T -> :(convert(Vector{Union{Nothing,$T}}, [y])[1].v[2]),
    :or_nothing => T -> :(convert(Union{Nothing,$T}, y).v[2]), :one_of_two => T -> :((S = y[1] > 0 ? $T : Other; S[y][1].v[2])), :in_some => T -> :(Some{$T}(y).value.v[2]),
    :in_a_pair => T -> :(Pair{Int,$T}(1, y).second.v[2]), :in_a_tuple => T -> :(convert(Tuple{$T}, (y,))[1].v[2]), :in_a_named_tuple => T -> :(NamedTuple{(:a,),Tuple{$T}}((y,)).a.v[2]),
    :by_a_dot => T -> :(convert.($T, [y])[1].v[2]), :by_a_held_function => T -> :(map(Base.Fix1(convert, $T), [y])[1].v[2]),
    :by_the_constructor => T -> :(convert($(Symbol(T, :ADict)), Dict(1 => y))[1][2])]
# What these hand to the conversion is not known to the gradient, so it refuses also the one that only wraps.
const REFUSED = (:by_a_dot, :by_a_held_function, :by_the_constructor)
for (form, text) in FORMS, T in (:Writes, :Reads)
    helper = Symbol(form, :_, T)
    @eval $helper(y) = $(text(T))
    @eval @kernel $(Symbol(:k_, helper))(q::V, y::V) = begin; s = sum(q .* y); c = $helper(y); lp::Float64 = s * c; end
end
@kernel line_Writes(q::V, y::V) = begin; s = sum(q .* y); l = Writes[y]; lp::Float64 = s * l[1].v[2]; end
@kernel line_Reads(q::V, y::V) = begin; s = sum(q .* y); l = Reads[y]; lp::Float64 = s * l[1].v[2]; end
end
# Julia 1.14 has other types for types than the versions before. Where they are not seen, the slopes are wrong there again.
@testset "the types that a call may convert to, asked by the type of the type, $asked" for asked in (Core.Typeof, T -> Type{T})
    (; Writes, Other) = ConvertsWhatItHolds
    makes(T) = ReactiveKernelsDerivatives.types_to_make(asked(T))
    for T in (Writes, Vector{Writes}, Union{Nothing,Writes}, Some{Writes}, Pair{Int,Writes}, Tuple{Writes}, NamedTuple{(:a,),Tuple{Writes}})
        @test Writes in makes(T)
    end
    @test issubset((Writes, Other), ReactiveKernelsDerivatives.types_to_make(Union{asked(Writes),asked(Other)}))
    @test isempty(ReactiveKernelsDerivatives.types_to_make(Vector{Float64}))
end
@testset "a conversion by the author's own method is refused where it writes into the data: $form" for form in [first.(ConvertsWhatItHolds.FORMS); :line]
    kernel(T) = getglobal(ConvertsWhatItHolds, form === :line ? Symbol(:line_, T) : Symbol(:k_, form, :_, T))
    outcome(T) = try gradient(kernel(T), [0.25, 0.75], [1.0, 2.0]) catch e; e isa GradientError ? :refused : rethrow() end
    @test outcome(:Writes) === :refused
    form in ConvertsWhatItHolds.REFUSED ? (@test outcome(:Reads) in (:refused, (3.5, [2.0, 4.0]))) : @test outcome(:Reads) == (3.5, [2.0, 4.0])
end
# An operand of an open type may be an array of any package that is loaded, and such a package may convert its own by writing. Nothing in these kernels
# names one. They stand in a module of their own at the top: under `Main` the other types of this file would count as theirs.
const OpenOperands = Core.eval(Base.__toplevel__, Expr(:module, true, :BareLinesWithOpenOperands, quote
    using ReactiveKernels
    const V = Vector{Float64}
    of_a_vector(y) = convert(V, Base.inferencebarrier(y)::AbstractVector{Float64})[2]::Float64
    of_anything(y) = convert(V, Base.inferencebarrier(y))[2]::Float64
    @kernel a_vector(q::V, y::V) = begin; s = sum(q .* y); c = of_a_vector(y); lp::Float64 = s * c; end
    @kernel anything(q::V, y::V) = begin; s = sum(q .* y); c = of_anything(y); lp::Float64 = s * c; end
end))
@testset "a conversion that another package has for its own arrays, and that writes: $name" for name in (:a_vector, :anything)
    writes = convert => :(Base.convert(::Type{Vector{Float64}}, x::$(P.Theirs){Float64}) = (x.v[1] = 7.0; x.v))
    asked() = try gradient(getglobal(OpenOperands, name), [0.25, 0.75], [1.0, 2.0]) catch e; e isa GradientError ? sprint(showerror, e) : rethrow() end
    alone = asked()
    @test beside(asked, EXTENDS_IT, writes) == alone
    @test alone == (3.5, [2.0, 4.0])
end
# `x in v` calls the author's `==`, which writes into `x`. With entries of the type `Union{A{T},B{T}} where T` the slopes were half of the right ones, without an error.
# Such an `==` breaks the rule for authors, as the `convert` above does. The gradient refuses it where it sees it.
module HoldsAUnion
using ReactiveKernels
const V = Vector{Float64}
for S in (:A, :B)
    @eval struct $S{T}
        v::Vector{T}
    end
    @eval Base.:(==)(x::V, ::$S) = (x .= 2 .* x; false)
    @eval Base.:(==)(::$S, x::V) = (x .= 2 .* x; false)
    @eval Base.isequal(x::V, ::$S) = (x .= 2 .* x; false)
    @eval Base.convert(::Type{$S{Float64}}, x::V) = (x .= 2 .* x; $S(x))
end
const PLAIN = Union{A{Float64},B{Float64}}
const OPEN = Union{A{T},B{T}} where T
Base.convert(::Type{OPEN}, x::V) = (x .= 2 .* x; A(x))
within(x, v) = (x in v) + sum(abs2, x)
set(x, v) = (w = similar(v); w[1] = x; sum(abs2, x))
pushed(x, v) = (w = empty(v); push!(w, x); sum(abs2, x))
listed(x, v) = (w = eltype(v)[x]; sum(abs2, x))
same(x, v) = ([x] == v) + sum(abs2, x)
alike(x, v) = isequal([x], v) + sum(abs2, x)
in_a_tuple(x, v) = ((x,) == (v[1],)) + sum(abs2, x)
counted(x, v) = count(==(x), v) + sum(abs2, x)
const CALLS = (:within, :set, :pushed, :listed, :same, :alike, :in_a_tuple, :counted)
for (h, U) in [(:within, :PLAIN); [(h, :OPEN) for h in CALLS]]
    @eval @kernel $(Symbol(h, :_, U))(q::V, v::Vector{$U}) = begin
        y::V = 3.0 .* q
        lp::Float64 = $h(y, v)
    end
end
end
@testset "a list whose entries are of a union, with a method that writes: $h, $U" for (h, U) in [(:within, :PLAIN); [(h, :OPEN) for h in HoldsAUnion.CALLS]]
    q, v = [0.5, -1.0, 2.0], getglobal(HoldsAUnion, U)[HoldsAUnion.A([1.0])]
    answer = try gradient(getglobal(HoldsAUnion, Symbol(h, :_, U)), q, v) catch e; e isa GradientError ? :refused : rethrow() end
    @test answer in (h === :within ? (:refused,) : (:refused, (189.0, 72q)))
end
@testset "the types of the author's that a union with a `where` names" begin
    (; A, B, OPEN) = HoldsAUnion
    own(T) = ReactiveKernelsDerivatives.own_data_in(T)
    @test Set(own(Vector{OPEN})) == Set(own(OPEN)) == Set([A, B])
    @test Set(own(Vector{Union{Missing,OPEN}})) == Set([A, B])
    @test isempty(own(Vector{Union{Vector{T},Matrix{T}} where T}))
end

# The callable has the same name as LinearAlgebra.norm, and compares equal to sum.
# Neither of those is what the author wrote.
module SameName
using ReactiveKernels
const calls = zeros(Int, 3)
struct norm <: Function end
(::norm)(x) = 2.0 * sum(x)
Base.:(==)(a::norm, f::Function) = (calls[1] += 1; a === f || f === sum)
Base.:(==)(f::Function, a::norm) = a == f
Base.:(==)(a::norm, b::norm) = (calls[1] += 1; a === b)
Base.isequal(a::norm, f::Function) = (calls[2] += 1; a === f || f === sum)
Base.isequal(f::Function, a::norm) = isequal(a, f)
Base.isequal(a::norm, b::norm) = (calls[2] += 1; a === b)
Base.hash(::norm, h::UInt) = (calls[3] += 1; hash(sum, h))
const twice = norm()
@kernel on_data(q::Vector{Float64}, x::Vector{Float64}) = begin
    s = twice(x)
    lp::Float64 = q[1] * s
end
end

@testset "a function is recognized by identity alone" begin
    f = SameName.twice
    @test nameof(f) === nameof(LinearAlgebra.norm) && f !== LinearAlgebra.norm
    @test f !== sum && f == sum && isequal(f, sum) && hash(f) == hash(sum)
    q, x = [2., 3.], [3., 4.]
    k = SameName.on_data
    @test k(q, x) == 28
    fill!(SameName.calls, 0)
    g = gradient_kernel(k; active = :q)
    @test all(iszero, SameName.calls)
    prepared = prepare(g)
    @test prepared(q, x) == (28., [14., 0.])
    @test prepared(q, [1., 2.]) == (12., [6., 0.])
end
end
