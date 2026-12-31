# The names of a scope inside a kernel's block. The stable rewrites
# (`src/stable_rewrites.jl`) read `log(e)` with `e = exp(a)` as `a`, which holds
# only where `a` is still the variable that `e` was computed from, with the value
# it had then. `let a = exp(a); log(a); end` gave `exp(a)` without an error, and
# a bare `let a` or `local a` stopped with an `UndefVarError`
# (snag `ReactiveKernels/stable-rewrites-bf729547`).
#
# The oracle is the same block run by Julia as written.
module StableScopesTest

using ReactiveKernels
using Test

const RK = ReactiveKernels
throws(x) = throw(x)
const Q = [0.5, -1.0]
_block(statements...) = Expr(:block, statements...)
const A, E = :(a = q[1]), :(e = exp(a))

# Blocks over `q`. Each reads through a name that a scope of its own hides, or that
# gets another value.
const HIDDEN = [
    # A `let` whose value reads the name that it binds.
    "a `let` of the name itself" => _block(A, :(let a = exp(a); log(a); end)),
    "the same with dots" => _block(:(x = 2 .* q), :(let x = exp.(x); sum(log.(x)); end)),
    "the same after a write" => _block(A, :(y = copy(q)), :(y[1] = 3.0), :(let a = exp(a); log(a) + 0 * y[1]; end)),
    # A name without a value.
    "`let a`" => _block(A, E, :(let a; log(e); end)),
    "`let a::T`" => _block(A, E, :(let a::Float64; log(e); end)),
    "`let a` before another binding" => _block(A, E, :(let a, r = log(e); r; end)),
    "`let a` after another binding" => _block(A, :(let r = exp(a), a; log(r); end)),
    "`let a(x) = x`" => _block(A, E, :(let a(x) = x; log(e); end)),
    "`local a`" => _block(A, E, :(let; local a; log(e); end)),
    "`local a, b`" => _block(A, E, :(let; local a, b; log(e); end)),
    "`local a::T`" => _block(A, E, :(let; local a::Float64; log(e); end)),
    "`local a` after the read" => _block(A, E, :(let; t = log(e); local a; t; end)),
    "`local a` in a branch of the scope" => _block(A, E, :(let; if q[2] > 0; local a; end; log(e); end)),
    "`local a` after a write" => _block(A, E, :(y = copy(q)), :(y[1] = 3.0), :(let; local a; log(e) + 0 * y[1]; end)),
    "`local a` in a `for`" => _block(A, E, :(t = 0.0), :(for i in 1:3; local a; t += log(e); end), :(t)),
    "`local a` in a `while`" => _block(A, E, :(t = 0.0), :(i = 0), :(while i < 2; i += 1; local a; t += log(e); end), :(t)),
    "`local a` in a `try`" => _block(A, E, :(try; local a; log(e); catch; 9.0; end)),
    "`local a` in a `catch`" => _block(A, E, :(try; throws(1); catch; local a; log(e); end)),
    "`local a` in a `finally`" => _block(A, E, :(t = 0.0), :(try; 1; finally; local a; t = log(e); end), :(t)),
    # `catch a` assigns to the `a` of the block, so it counts after the `try` as well.
    "`catch a`" => _block(A, E, :(try; throws(7.0); catch a; log(e); end)),
    "`catch a`, through two definitions" => _block(A, E, :(c = 1.0 + e), :(try; throws(7.0); catch a; log(c); end)),
    "`catch a`, read after the `try`" => _block(A, E, :(try; throws(7.0); catch a; end), :(log(e))),
    "`catch a`, whose own definition is read" => _block(:(a = exp(q[1])), :(try; throws(7.0); catch a; log(a); end)),
    "`catch a` in a `let` that binds it" => _block(:(let a = exp(q[1]); try; throws(7.0); catch a; end; log(a); end)),
    "`catch a` in a function" => _block(A, E, :(f() = (try; throws(7.0); catch a; end; nothing)), :(f()), :(log(e))),
    "`catch x`, with dots" => _block(:(x = 2 .* q), :(e = exp.(x)), :(try; throws([7.0, 8.0]); catch x; sum(log.(e)); end)),
]
# Blocks that Julia stops, for the name has no value where it is read.
const UNDEFINED = [
    "`let a`" => _block(:(a = exp(q[1])), :(let a; log(a); end)),
    "`local a`" => _block(:(a = exp(q[1])), :(let; local a; log(a); end)),
    "a division in a loop" => _block(A, :(t = 0.0), :(for i in 1:2; local a; t += q[i] / exp(a); end), :(t)),
]
# Blocks over a number `a`, a parameter of the program, which no statement gives its first value.
const PARAMETER = [
    "a `let` of the name itself" => _block(:(let a = exp(a); log(a); end)),
    "`let a` after another binding" => _block(:(let r = exp(a), a; log(r); end)),
    "`local a`" => _block(E, :(let; local a; log(e); end)),
    "`local a = 7`" => _block(E, :(let; local a = 7.0; log(e) + 0 * a; end)),
    "`catch a`" => _block(E, :(try; throws(7.0); catch a; log(e); end)),
    "assigned" => _block(E, :(a = 7.0), :(log(e) + 0 * a)),
    "assigned from itself" => _block(:(a = exp(a)), :(log(a))),
    "assigned in a branch" => _block(E, :(if a > 0; a = 7.0; end), :(log(e))),
    "assigned in a loop" => _block(E, :(t = 0.0), :(for i in 1:2; t += log(e); a = 7.0; end), :(t)),
]
# At `q[1] = -800` the plain logarithm of the underflowed exponential is `-Inf`. A
# scope that hides nothing of `e = exp(a)` keeps the rewrite, inside and after it.
const KEPT = [
    "another name" => _block(A, E, :(let b; log(e); end)),
    "another name in a loop" => _block(A, E, :(t = 0.0), :(for i in 1:1; local b; t += log(e); end), :(t)),
    "another name of a `catch`" => _block(A, E, :(try; throws(7.0); catch err; log(e); end)),
    "after a scope with a bare `local a`" => _block(A, E, :(let; local a; nothing; end), :(log(e))),
    "after a `let` of the name itself" => _block(A, E, :(r = let b = exp(a); log(b); end), :(r)),
    "a definition of the scope" => _block(A, :(let; local e; e = exp(a); log(e); end)),
]

# The same for definitions that the caller supplies, here `held = exp(a)` and `a = given` of the
# parameters: they hold until the program assigns that `a`, not the `a` of a scope.
const SUPPLIED = [
    (-800.0, "after a `let` that binds the name", _block(:(r = let a = 7.0; a; end), :(log(held) + 0 * r))),
    (-800.0, "after a `let` with a `local a = 7`", _block(:(r = let; local a = 7.0; a; end), :(log(held) + 0 * r))),
    (-Inf, "after `a = 7`", _block(:(a = 7.0), :(log(held) + 0 * a))),
    (-Inf, "after a `catch a`", _block(:(try; throw(7.0); catch a; end), :(log(held)))),
]

_function(names, body) = :($(Expr(:tuple, names...)) -> $(deepcopy(body)))
function _rewritten(names, body; parts = true)
    view = RK._stable_view(Base.remove_linenums!(deepcopy(body)), collect(names), @__MODULE__)
    RK._stable_rewrites(Expr(:->, Expr(:tuple, names...), RK._stable_lazy(view)), (); parts)
end
_value(f, x) = Base.invokelatest(Core.eval(@__MODULE__, f), copy(x))

@testset "the pass: a name of a scope: $name" for (name, body) in HIDDEN
    @test _value(_rewritten((:q,), body), Q) ≈ _value(_function((:q,), body), Q) rtol = 1e-14
end
@testset "the pass: a parameter: $name" for (name, body) in PARAMETER
    @test _value(_rewritten((:a,), body), 0.5) ≈ _value(_function((:a,), body), 0.5) rtol = 1e-14
end
@testset "the pass: a name without a value: $name" for (name, body) in UNDEFINED
    @test_throws UndefVarError _value(_function((:q,), body), Q)
    @test_throws UndefVarError _value(_rewritten((:q,), body), Q)
end
@testset "the pass: the rewrite stays: $name" for (name, body) in KEPT
    x = [-800.0, 1.0]
    @test _value(_function((:q,), body), x) == -Inf
    @test _value(_rewritten((:q,), body), x) == -800.0
end

@testset "the pass: a supplied definition: $name" for (value, name, body) in SUPPLIED
    program = RK._stable_rewrites(_function((:a, :held), body), (), Dict{Symbol,Any}(:held => :(exp(a)), :a => :given))
    @test Base.invokelatest(Core.eval(@__MODULE__, program), -800.0, exp(-800.0)) == value
end

# The programs that the exporters translate (`js_source`, `jax_source`, `cpp_source`).
@testset "the pass for the exporters" begin
    for (port, input, blocks) in ((:q, Q, HIDDEN), (:a, 0.5, PARAMETER)), (name, body) in blocks
        value = _value(_rewritten((port,), body; parts = false), input)
        julia = _value(_function((port,), body), input)
        value ≈ julia || @info "The exporters' program differs from Julia" port name value julia
        @test value ≈ julia rtol = 1e-14
    end
    for (name, body) in KEPT
        @test _value(_rewritten((:q,), body; parts = false), [-800.0, 1.0]) == -800.0
    end
end

# The non-allocating program is tested where its extension is loaded
# (test_stable_rewrites_nonallocating.jl).
const PREPARERS = Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt) === nothing ?
    (prepare,) : (prepare, prepare_nonallocating)
_kernel(body, port) = Core.eval(@__MODULE__,
    :(@kernel $(gensym(:scoped))($port) = begin out::Float64 = $(deepcopy(body)) end))

@testset "a prepared kernel: a name of a scope" begin
    chosen = ("a `let` of the name itself", "the same with dots", "`let a`", "`let a` before another binding",
        "`local a`", "`local a` after the read", "`local a` in a `for`", "`catch a`", "`catch a`, read after the `try`")
    for (name, body) in HIDDEN
        name in chosen || continue
        kernel = _kernel(body, :(q::Vector{Float64}))
        julia = _value(_function((:q,), body), Q)
        @testset "$name with $p" for p in PREPARERS
            @test Base.invokelatest(k -> p(k)(copy(Q)), kernel) ≈ julia rtol = 1e-14
        end
    end
    kernel = _kernel(last(first(PARAMETER)), :(a::Float64))
    @testset "an input with $p" for p in PREPARERS
        @test Base.invokelatest(k -> p(k)(0.5), kernel) ≈ 0.5 rtol = 1e-14
    end
    kernel = _kernel(last(first(UNDEFINED)), :(q::Vector{Float64}))
    @testset "no value with $p" for p in PREPARERS
        @test_throws UndefVarError Base.invokelatest(k -> p(k)(copy(Q)), kernel)
    end
    kernel = _kernel(last(first(KEPT)), :(q::Vector{Float64}))
    @testset "the rewrite stays" begin
        @test Base.invokelatest(k -> prepare(k)([-800.0, 1.0]), kernel) == -800.0
    end
end

end # module
