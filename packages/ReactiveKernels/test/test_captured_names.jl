# A kernel reads the variables of the code around it as Julia does, also where one hides another of
# the same name. Julia calls the captured variable `#614#a` there, and the source says `a`.
module CapturedNames
using ReactiveKernels, Test

const a, T, N = 5.0, Float64, 9      # a kernel must not read these in place of the captured ones
macro inside(value)
    :(let a = $(esc(value))
        @kernel made(q::Float64) = begin; y::Float64 = a * q; end
    end)
end

# Here a variable of the macro hides another one of the macro, and Julia puts two prefixes before its name.
macro in_two_lets(value)
    :(let a = 9.0; let a = $(esc(value)); @kernel(made(q::Float64) = begin; y::Float64 = a * q; end); end; end)
end
macro in_its_loop(value)
    :(let a = 9.0, k = nothing; for a in ($(esc(value)),); k = @kernel(made(q::Float64) = begin; y::Float64 = a * q; end); end; k; end)
end
macro defines(name)
    :(function $(esc(name))(a); let a = 1.0 * a; @kernel(made(q::Float64) = begin; y::Float64 = a * q; end); end; end)
end
@defines from_a_macro

in_a_let(c) = (a = 9.0; k = let a = c; @kernel one(q::Float64) = begin; y::Float64 = a * q; end; end; (k, a)[1])
of_an_argument(a) = (k = let a = 2a; @kernel one(q::Float64) = begin; y::Float64 = a * q; end; end; (k, a)[1])
in_a_loop(c) = (a = 9.0; ks = Any[]; for a in (c, 7.0); push!(ks, @kernel(one(q::Float64) = begin; y::Float64 = a * q; end)); end; (ks[1], a)[1])
three_deep(c) = (a = 9.0; k = let a = c + 1; let a = a - 1; @kernel one(q::Float64) = begin; y::Float64 = a * q; end; end; end; (k, a)[1])
two_of_them(c) = (a = 9.0; b = 8.0; k = let a = c, b = 0.0; @kernel one(q::Float64) = begin; y::Float64 = a * q + b; end; end; (k, a, b)[1])
by_a_macro(c) = @inside(c)
lets_of_a_macro(c) = @in_two_lets(c)
loop_of_a_macro(c) = @in_its_loop(c)
named_like_julias(c) = (var"#5#x" = c; @kernel one(q::Float64) = begin; y::Float64 = var"#5#x" * q; end)
without_a_global(c) = (other = 9.0; k = let other = c; @kernel one(q::Float64) = begin; y::Float64 = other * q; end; end; (k, other)[1])
with_a_function(c) = (a = 9.0; k = let a = c; @kernel one(q::Float64) = begin; y::Float64 = sum(x -> a * x, [q]); end; end; (k, a)[1])
with_a_loop(c) = (a = 9.0; k = let a = c; @kernel one(q::Float64) = begin; y::Float64 = begin; s = 0.0; for t in 1:2; s += a * q / 2; end; s; end; end; end; (k, a)[1])
with_its_own(c) = (a = 9.0; k = let a = c; @kernel one(q::Float64) = begin; y::Float64 = begin; s = a * q; let a = 100.0; s += 0.0 * a; end; s; end; end; end; (k, a)[1])
hides_nothing(c) = let a = c; @kernel one(q::Float64) = begin; y::Float64 = a * q; end; end
the_global(c) = @kernel one(q::Float64) = begin; y::Float64 = a * q; end

@testset "a kernel reads the captured variable, not another of its name: $(nameof(f))" for (f, given) in (in_a_let => 2.0, of_an_argument => 1.0, in_a_loop => 2.0,
        three_deep => 2.0, two_of_them => 2.0, by_a_macro => 2.0, lets_of_a_macro => 2.0, loop_of_a_macro => 2.0, from_a_macro => 2.0, named_like_julias => 2.0,
        without_a_global => 2.0, with_a_function => 2.0, with_a_loop => 2.0, with_its_own => 2.0, hides_nothing => 2.0)
    @test prepare(f(given))(3.0) == 6.0
end
# A type parameter of the function around the kernel is in the closure's type, not in a field of it.
of_a_type(x::T) where {T} = @kernel one(q::Float64) = begin; y::Float64 = sizeof(T) * q; end
of_an_unknown_name(x::S) where {S} = @kernel one(q::Float64) = begin; y::Float64 = sizeof(S) * q; end
of_a_length(x::NTuple{N,Float64}) where {N} = @kernel one(q::Float64) = begin; y::Float64 = N * q; end
beside_a_value(x::T) where {T} = @kernel one(q::Float64) = begin; y::Float64 = sizeof(T) * q * x; end
in_a_function(x::T) where {T} = @kernel one(q::Float64) = begin; y::Float64 = sum(z -> sizeof(T) * z, [q]); end
converting(x::T) where {T} = @kernel one(q::Float64) = begin; y = T(2) * T(q); end
@testset "a kernel reads the type parameter of the function around it: $(nameof(f))" for (f, given, right) in ((of_a_type, 1f0, 12.0), (of_an_unknown_name, 1f0, 12.0),
        (of_a_length, (1.0, 2.0), 6.0), (beside_a_value, 1f0, 12.0), (in_a_function, 1f0, 12.0), (converting, 1f0, 6f0))
    kernel = prepare(f(given))
    @test kernel(3.0) === right
    @test @inferred(kernel(3.0)) === right
end
# A default that writes is refused, or gets a copy where that is not known: the function it calls is looked up by its name.
@traceable stores(x, v) = (x[1] += v; x[1])
stores_too!(x, v) = (x[1] += v; x[1])
only_reads(x, v) = x[1] + v
harmless(x, v) = x[1] + v            # not this one, which the captured `harmless` hides
default_of(f) = (g = sum; let g = f; @kernel(d(x::Vector{Float64}, s::Float64 = g(x, 1.0)) = begin; t::Float64 = sum(x); return s, t; end); end)
default_over(f) = (harmless = sum; let harmless = f; @kernel(d(x::Vector{Float64}, s::Float64 = harmless(x, 1.0)) = begin; t::Float64 = sum(x); return s, t; end); end)
@testset "a default that calls a hidden function keeps the caller's array: $(nameof(make)), $(nameof(f))" for make in (default_of, default_over), f in (stores_too!, only_reads)
    x, kernel = [3.0, 1.0, 2.0], make(f)
    @test prepare(kernel)(x) == (4.0, 6.0)
    @test x == [3.0, 1.0, 2.0]
    @test any(d -> d isa ReactiveKernels._OwnedFunction, getfield(kernel, :call_signature).defaults) == (f !== only_reads)
end
@testset "a default that calls a hidden function that writes is refused: $(nameof(make))" for make in (default_of, default_over)
    @test_throws r"writes into `x`.*\(copy\(x\), 1\.0\)"s make(stores)
end
@testset "a variable that is not captured is the module's" begin
    @test prepare(the_global(2.0))(3.0) == 15.0
end
@testset "the name of `gensym` stays as it is" begin
    name = gensym(:a)
    alone = Core.eval(@__MODULE__, :(let $name = 2.0; @kernel one(q::Float64) = begin; y::Float64 = $name * q; end; end))
    hidden = Core.eval(@__MODULE__, :((function (); $name = 9.0; k = let $name = 2.0; @kernel one(q::Float64) = begin; y::Float64 = $name * q; end; end; (k, $name)[1]; end)()))
    @test prepare(alone)(3.0) == 6.0
    @test prepare(hidden)(3.0) == 6.0
end

# One source, whose variables Julia keeps in a box in one function and as values in another. Each
# kernel has a source of its own here: which function comes first decides whose type is kept.
boxed_first(c) = (b = 1.0; b = c; @kernel one(q::Float64) = begin; y::Float64 = sum(x -> b * x + 0.0 * 1, [q]); end)
then_a_value(c) = (b = c; @kernel one(q::Float64) = begin; y::Float64 = sum(x -> b * x + 0.0 * 1, [q]); end)
value_first(c) = (b = c; @kernel one(q::Float64) = begin; y::Float64 = sum(x -> b * x + 0.0 * 2, [q]); end)
then_boxed(c) = (b = 1.0; b = c; @kernel one(q::Float64) = begin; y::Float64 = sum(x -> b * x + 0.0 * 2, [q]); end)
one_of_two_boxed(c) = (b = 1.0; b = c; d = 0.0; @kernel one(q::Float64) = begin; y::Float64 = sum(x -> b * x + d * 3, [q]); end)
then_none(c) = (b = c; d = 0.0; @kernel one(q::Float64) = begin; y::Float64 = sum(x -> b * x + d * 3, [q]); end)
the_other_boxed(c) = (b = c; d = 1.0; d = 0.0; @kernel one(q::Float64) = begin; y::Float64 = sum(x -> b * x + d * 3, [q]); end)
@testset "one source with boxed and plain variables: $(join(map(nameof, fs), ", "))" for fs in ((boxed_first, then_a_value), (value_first, then_boxed), (one_of_two_boxed, then_none, the_other_boxed))
    kernels = [f(2.0) for f in fs]
    @test all(k -> prepare(k)(3.0) == 6.0, kernels)
    # Another value in the same function gives the same type, and its own result.
    again = [f(4.0) for f in fs]
    @test all(k -> prepare(k)(3.0) == 12.0, again)
    @test all(k -> prepare(k)(3.0) == 6.0, kernels)
end
end
