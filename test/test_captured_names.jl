# A kernel reads the variables of the code around it as Julia does, also where one hides another of
# the same name. Julia calls the captured variable `#614#a` there, and the source says `a`.
module CapturedNames
using ReactiveKernels, Test

const a = 5.0                       # a kernel must not read this one in place of the captured `a`
macro inside(value)
    :(let a = $(esc(value))
        @kernel made(q::Float64) = begin; y::Float64 = a * q; end
    end)
end

in_a_let(c) = (a = 9.0; k = let a = c; @kernel one(q::Float64) = begin; y::Float64 = a * q; end; end; (k, a)[1])
of_an_argument(a) = (k = let a = 2a; @kernel one(q::Float64) = begin; y::Float64 = a * q; end; end; (k, a)[1])
in_a_loop(c) = (a = 9.0; ks = Any[]; for a in (c, 7.0); push!(ks, @kernel(one(q::Float64) = begin; y::Float64 = a * q; end)); end; (ks[1], a)[1])
three_deep(c) = (a = 9.0; k = let a = c + 1; let a = a - 1; @kernel one(q::Float64) = begin; y::Float64 = a * q; end; end; end; (k, a)[1])
two_of_them(c) = (a = 9.0; b = 8.0; k = let a = c, b = 0.0; @kernel one(q::Float64) = begin; y::Float64 = a * q + b; end; end; (k, a, b)[1])
by_a_macro(c) = @inside(c)
without_a_global(c) = (other = 9.0; k = let other = c; @kernel one(q::Float64) = begin; y::Float64 = other * q; end; end; (k, other)[1])
with_a_function(c) = (a = 9.0; k = let a = c; @kernel one(q::Float64) = begin; y::Float64 = sum(x -> a * x, [q]); end; end; (k, a)[1])
with_a_loop(c) = (a = 9.0; k = let a = c; @kernel one(q::Float64) = begin; y::Float64 = begin; s = 0.0; for t in 1:2; s += a * q / 2; end; s; end; end; end; (k, a)[1])
with_its_own(c) = (a = 9.0; k = let a = c; @kernel one(q::Float64) = begin; y::Float64 = begin; s = a * q; let a = 100.0; s += 0.0 * a; end; s; end; end; end; (k, a)[1])
hides_nothing(c) = let a = c; @kernel one(q::Float64) = begin; y::Float64 = a * q; end; end
the_global(c) = @kernel one(q::Float64) = begin; y::Float64 = a * q; end

@testset "a kernel reads the captured variable, not another of its name: $(nameof(f))" for (f, given) in (in_a_let => 2.0, of_an_argument => 1.0, in_a_loop => 2.0,
        three_deep => 2.0, two_of_them => 2.0, by_a_macro => 2.0, without_a_global => 2.0, with_a_function => 2.0, with_a_loop => 2.0, with_its_own => 2.0, hides_nothing => 2.0)
    @test prepare(f(given))(3.0) == 6.0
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
end
