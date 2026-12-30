# `@recipe x::T = rhs` where `x` is an input of the kernel too. A plan that
# computes `x` converts the value, as a typed assignment does in Julia
# (docs/src/graphs.md). A value the caller gives is checked.
using ReactiveKernels
using Test

@kernel _typed_matrix(u::Vector{Float64}, W::Matrix{Float64}, x::Vector{Float64}) = begin
    n::Int = length(x)
    @recipe W::Matrix{Float64} = reshape(view(u, 1:(2n)), 2, n)
    @recipe u::Vector{Float64} = vec(W)
    total::Float64 = sum(W * x)
end
@kernel _typed_vector(u::Vector{Float64}, v::Vector{Float64}) = begin
    @recipe v::Vector{Float64} = view(u, 2:3)
    @recipe u::Vector{Float64} = vcat(0.0, v)
    total::Float64 = sum(v .* v)
end
@kernel _typed_number(u::Vector{Float64}, s::Float64) = begin
    @recipe s::Float64 = length(u)
    @recipe u::Vector{Float64} = fill(1.0, Int(s))
    half::Float64 = s / 2
end
@kernel _typed_rounding(n::Int, x::Float64) = begin
    @recipe n::Int = x
    @recipe x::Float64 = n
    twice = 2n
end
# Two recipes of one input: only the typed one converts.
@kernel _typed_beside_untyped(u::Vector{Float64}, w::Vector{Float64}, v::Vector{Float64}) = begin
    @recipe v::Vector{Float64} = view(u, 2:3)
    @recipe v = view(w, 1:2)
    kind = typeof(v)
end
# The input's own line can come before or after its recipe, with a type or without.
@kernel _typed_before_line(u::Vector{Float64}) = begin
    @recipe v::Vector{Float64} = view(u, 2:3)
    v
    kind = typeof(v)
end
@kernel _untyped_before_line(u::Vector{Float64}) = begin
    @recipe v = view(u, 2:3)
    v::Vector{Float64}
    kind = typeof(v)
end
@kernel _untyped_declared_twice(u::Vector{Float64}, v::Vector{Float64}) = begin
    v::Vector{Float64}
    @recipe v = view(u, 2:3)
    kind = typeof(v)
end
@kernel _typed_from_name(u::Vector{Float64}, s::Float64, k::Int) = begin
    @recipe s::Float64 = k
    kind = typeof(s)
end
@kernel _viewed(u::Vector{Float64}) = begin
    part = view(u, 2:3)
end
@kernel _typed_from_child(u::Vector{Float64}, v::Vector{Float64}) = begin
    @recipe v::Vector{Float64} = _viewed(u)
    kind = typeof(v)
end
# Kernels to merge with those above: each computes `v` or `s` with another type.
@kernel _gives_view(w::Vector{Float64}, v::Vector{Float64}) = begin
    @recipe v = view(w, 1:2)
end
@kernel _reads_typed(u::Vector{Float64}, v::Vector{Float64}) = begin
    @recipe v::Vector{Float64} = view(u, 2:3)
    kind = typeof(v)
end
@kernel _reads_number(u::Vector{Float64}, s::Float64) = begin
    @recipe s::Float64 = length(u)
    kind = typeof(s)
end
@kernel _gives_integer(k::Int, s::Float64) = begin
    @recipe s = k + 1
end
# The untyped recipe first and the typed one last, after a statement that reads the input.
@kernel _untyped_then_typed(k::Int, u::Vector{Float64}, s::Float64) = begin
    double = s + s
    @recipe s = abs(k)
    @recipe s::Float64 = length(u)
end
# `v` is `w` itself where both are declared with one type, and a conversion of `part` where not.
@kernel _typed_as_input(w::Vector{Float64}, v::Vector{Float64}) = begin
    @recipe v::Vector{Float64} = w
    total::Float64 = sum(w)
end
@kernel _typed_as_view(u::Vector{Float64}, v::Vector{Float64}) = begin
    part = view(u, 2:3)
    @recipe v::Vector{Float64} = part
    kind = typeof(v)
end
# The same call for two inputs, of which one recipe converts.
_part(u) = view(u, 2:3)
@kernel _one_of_two_typed(u::Vector{Float64}, p::Vector{Float64}, q::Vector{Float64}) = begin
    @recipe q = _part(u)
    @recipe p::Vector{Float64} = _part(u)
    of_p = typeof(p)
    of_q = typeof(q)
end
@kernel _calls_one_of_two(u::Vector{Float64}) = begin
    p::Vector{Float64} = _part(u)
    q = _part(u)
    kinds = (typeof(p), typeof(q))
end
# The same call for an input's recipe with a type and for a typed local, which both convert.
const _mean_calls = Ref(0)
_mean(eta) = (_mean_calls[] += 1; exp(eta))
@kernel _mean_or_log(mu::Float64) = begin
    log_mu::Float64 = log(mu)
    @recipe mu::Float64 = _mean(log_mu)
    logpdf(y::Float64)::Float64 = y * log_mu - mu
end
@kernel _by_mean_and_log(y::Float64, eta::Float64) = begin
    mu::Float64 = _mean(eta)
    a::Float64 = _mean_or_log(mu).logpdf(y)
    b::Float64 = _mean_or_log(; log_mu = eta).logpdf(y)
    both::Float64 = a + b
end
@kernel _calls_both(y::Float64, eta::Float64) = begin
    total::Float64 = _by_mean_and_log(y, eta)
end
# The author says that the two are one, whatever the types say.
@kernel _one_by_key(eta::Float64, p::Float64, q::Float64) = begin
    @recipe (cse_key = :mean) p::Float64 = _mean(eta)
    @recipe (cse_key = :mean) q = _mean(eta)
    sum_pq::Float64 = p + q
end
@kernel _local_mean(eta::Float64) = begin
    mean::Float64 = _mean(eta)
    s::Float64 = 3mean
end
@kernel _input_mean(mu::Float64, eta::Float64) = begin
    @recipe mu::Float64 = _mean(eta)
    t::Float64 = 2mu
end
# The input is declared and its recipe is not: the value is checked, as before.
@kernel _untyped_recipe(u::Vector{Float64}, v::Vector{Float64}) = begin
    @recipe v = view(u, 2:3)
    @recipe u::Vector{Float64} = vcat(0.0, v)
    total::Float64 = sum(v)
end
@kernel _typed_child(v::Vector{Float64}) = begin
    total::Float64 = sum(v)
end
@kernel _typed_parent(u::Vector{Float64}) = begin
    part = view(u, 2:3)
    total::Float64 = _typed_child(part)
end

@testset "a typed recipe of an input converts its value" begin
    u, x = collect(1.0:6.0), [0.5, -1.0, 2.0]
    @test prepare(_typed_matrix; have = (:u, :x), want = :total)(u, x) === sum(reshape(u, 2, 3) * x)
    @test prepare(_typed_vector; have = (:u,), want = :total)(u) === 13.0
    @test prepare(_typed_number; have = (:u,), want = :half)(u) === 3.0
    @test prepare(_typed_matrix; have = (:u, :x), want = :W)(u, x) isa Matrix{Float64}
    @test prepare(_typed_vector; have = (:u,), want = :v)(u) isa Vector{Float64}
    @test prepare(_typed_number; have = (:u,), want = :s)(u) === 6.0
    # The conversion is Julia's, with its error.
    rounding = prepare(_typed_rounding; have = (:x,), want = :twice)
    @test rounding(3.0) === 6
    @test_throws InexactError rounding(3.5)
end

@testset "what the caller gives is checked" begin
    u, x = collect(1.0:6.0), [0.5, -1.0, 2.0]
    matrix = prepare(_typed_matrix; have = (:W, :x), want = :total)
    @test matrix(collect(reshape(u, 2, 3)), x) === sum(reshape(u, 2, 3) * x)
    @test_throws MethodError matrix(reshape(view(u, 1:6), 2, 3), x)
    @test_throws MethodError prepare(_typed_number; have = (:s,), want = :half)(3)
    @test_throws MethodError prepare(_typed_number; have = (:s,), want = :half, bound = (; s = 3))
end

@testset "an untyped recipe and a call's argument are checked" begin
    u = collect(1.0:6.0)
    @test_throws MethodError prepare(_untyped_recipe; have = (:u,), want = :total)(u)
    @test_throws MethodError prepare(_typed_parent; have = (:u,), want = :total)(u)
end

@testset "the recipe converts, not every value of its input" begin
    u = collect(1.0:6.0)
    both = _typed_beside_untyped
    @test prepare(both; have = (:u,), want = :kind)(u) === Vector{Float64}
    @test_throws MethodError prepare(both; have = (:w,), want = :kind)(u)
    @test prepare(_typed_before_line; have = (:u,), want = :kind)(u) === Vector{Float64}
    @test_throws MethodError prepare(_untyped_before_line; have = (:u,), want = :kind)(u)
    @test_throws MethodError prepare(_untyped_declared_twice; have = (:u,), want = :kind)(u)
    @test prepare(_typed_from_name; have = (:k,), want = :kind)(3) === Float64
    @test prepare(_typed_from_child; have = (:u,), want = :kind)(u) === Vector{Float64}
end

@testset "a value that another kernel gives is checked" begin
    u = collect(1.0:6.0)
    joined(a, b) = (merge(a, b), merge(b, a), compose(a, b))
    for kernel in joined(_reads_typed, _gives_view)
        @test_throws MethodError prepare(kernel; have = (:w,), want = :kind)(u)
        @test prepare(kernel; have = (:u,), want = :kind)(u) === Vector{Float64}
    end
    for kernel in joined(_reads_number, _gives_integer)
        @test_throws MethodError prepare(kernel; have = (:k,), want = :kind)(3)
        @test prepare(kernel; have = (:u,), want = :kind)(u) === Float64
    end
    renamed = ReactiveKernels.rename(_reads_typed, :v => :part)
    @test prepare(renamed; have = (:u,), want = :kind)(u) === Vector{Float64}
end

@testset "a typed local and a typed recipe share an equal call" begin
    calls(f, args...) = (_mean_calls[] = 0; f(args...); _mean_calls[])
    both = prepare(_calls_both)
    @test both(2.0, 0.5) ≈ 2 * (2.0 * 0.5 - exp(0.5))
    @test calls(both, 2.0, 0.5) == 1
    for kernel in (merge(_local_mean, _input_mean), merge(_input_mean, _local_mean))
        cut(have, want) = prepare(kernel; have, want)
        @test cut(:eta, (:s, :t))(0.5) == (3exp(0.5), 2exp(0.5))
        @test calls(cut(:eta, (:s, :t)), 0.5) == 1
        # One value under two names: either gives the other.
        @test cut(:mean, :t)(2.0) === 4.0
        @test cut(:mu, :s)(2.0) === 6.0
    end
    by_key = prepare(_one_by_key; have = :eta, want = :sum_pq)
    @test by_key(0.5) == 2exp(0.5)
    @test calls(by_key, 0.5) == 1
    @test prepare(_one_by_key; have = :p, want = :q)(3.0) === 3.0
end

@testset "the order of the recipes does not matter" begin
    u, kernel = collect(1.0:6.0), _untyped_then_typed
    for k in (kernel, compose(kernel), ReactiveKernels.rename(kernel, :u => :numbers))
        @test_throws MethodError prepare(k; have = (:k,), want = :double)(2^62)
        @test_throws MethodError prepare(k; have = (:k,), want = :double, bound = (; k = 3))()
        numbers = only(n for n in (:u, :numbers) if haskey(getfield(k, :ports), n))
        @test prepare(k; have = (numbers,), want = :double)(u) === 12.0
    end
end

@testset "a recipe that names another value" begin
    u = collect(1.0:6.0)
    @test prepare(_typed_as_input; have = (:v,), want = :total)(u) === 21.0
    @test prepare(_typed_as_input; have = (:w,), want = :v)(u) === u
    @test prepare(_typed_as_view; have = (:u,), want = :kind)(u) === Vector{Float64}
end

@testset "equal calls, of which one converts" begin
    u = collect(1.0:6.0)
    for k in (_one_of_two_typed, compose(_one_of_two_typed), merge(_one_of_two_typed, _typed_from_name))
        @test prepare(k; have = (:u,), want = :of_p)(u) === Vector{Float64}
        @test_throws MethodError prepare(k; have = (:u,), want = :of_q)(u)
    end
    for k in (_calls_one_of_two, compose(_calls_one_of_two))
        @test prepare(k; have = (:u,), want = :kinds)(u) == (Vector{Float64}, typeof(view(u, 2:3)))
    end
end

_taken(u) = u[2:3]
@kernel _takes_part(u::Vector{Float64}, v::Vector{Float64}) = begin
    @recipe v::Vector{Float64} = _taken(u)
    total::Float64 = sum(v)
end
@kernel _takes_two_ways(u::Vector{Float64}, v::Vector{Float64}) = begin
    @recipe v::Vector{Float64} = _taken(u)
    @recipe cost = 3.0 v::Vector{Float64} = view(u, 2:3)
    total::Float64 = sum(v)
end
@kernel _takes_ten(u::Vector{Float64}) = begin
    v::Vector{Float64} = 10 .* u
end
@kernel _takes_ten_typed(u::Vector{Float64}, v::Vector{Float64}) = begin
    @recipe v::Vector{Float64} = 10 .* u
end

@testset "`replace` cuts the recipe of an input" begin
    u = collect(1.0:6.0)
    for old in (_takes_part, _takes_two_ways), new in (_takes_ten, _takes_ten_typed),
            k in (old, compose(old))
        merged = merge(k, new; replace = (:v,))
        @test prepare(merged; have = (:u,), want = :total)(u) === 210.0
        @test prepare(merged; have = (:v,), want = :total)(u) === 21.0
    end
end

# Here the recipe with a type gives the input another name's value.
@kernel _takes_named(u::Vector{Float64}, w, v::Vector{Float64}) = begin
    @recipe w = _taken(u)
    @recipe v::Vector{Float64} = w
    total::Float64 = sum(v) + 100 * sum(w)
end
@kernel _takes_named_local(u::Vector{Float64}, v::Vector{Float64}) = begin
    w = _taken(u)
    @recipe v::Vector{Float64} = w
    total::Float64 = sum(v) + 100 * sum(w)
end
@kernel _takes_named_typed(u::Vector{Float64}, w::Vector{Float64}, v::Vector{Float64}) = begin
    @recipe w = 2 .* u
    @recipe v::Vector{Float64} = w
    total::Float64 = sum(v) + 100 * sum(w)
end

@testset "`replace` cuts such a recipe that reads one name" begin
    u = collect(1.0:6.0)
    for (old, first_total, total) in ((_takes_named, 505.0, 710.0), (_takes_named_local, 505.0, 710.0),
                                      (_takes_named_typed, 4242.0, 4410.0))
        @test prepare(old; have = (:u,), want = :total)(u) === first_total
        @test prepare(merge(old, _takes_ten; replace = (:v,)); have = (:u,), want = :total)(u) === total
    end
end

@testset "`rename` shows the recipe under the new name" begin
    renamed = ReactiveKernels.rename(_takes_part, :v => :part, :total => :v)
    shown = sprint(show, MIME"text/plain"(), plan(renamed; have = (:u,), want = :v))
    @test occursin("part", shown)
    @test !occursin(r"\bv = _taken", shown)
    @test prepare(renamed; have = (:u,), want = :v)(collect(1.0:6.0)) === 5.0
end

const _part_total = ReactiveKernels.extract(_takes_part; have = (:u,), want = :total)
@kernel _calls_part_total(u::Vector{Float64}) = begin
    a = _part_total(u)
    return a + 1.0
end
@kernel _part_total_local(u::Vector{Float64}) = begin
    v::Vector{Float64} = _taken(u)
    total::Float64 = sum(v)
    return total
end
@kernel _calls_part_total_local(u::Vector{Float64}) = begin
    a = _part_total_local(u)
    return a + 1.0
end

@testset "a called kernel's recipe costs no more than a typed local" begin
    recipes(k) = length(plan(k).recipes)
    @test recipes(_calls_part_total) == recipes(_calls_part_total_local)
    @test prepare(_calls_part_total)(collect(1.0:6.0)) === 6.0
end

_counted = Ref(0)
_counts(x) = (_counted[] += 1; 2x)
@kernel _counts_typed(x::Float64) = begin
    b::Float64 = _counts(x)
    r = b + 1
    return r
end
@kernel _doubles_number(t::Float64) = begin
    return 2t
end
@kernel _counts_untyped(x::Float64) = begin
    b = _counts(x)
    r = _doubles_number(b)
    return r
end
@kernel _counts_both(x::Float64) = begin
    p = _counts_typed(x)
    q = _counts_untyped(x)
    return p + q
end

@testset "equal calls without such a recipe are one, as before" begin
    k = prepare(_counts_both)
    _counted[] = 0
    @test k(0.5) === 4.0
    @test _counted[] == 1
end

@testset "a definition that is not evaluated" begin
    u = collect(1.0:6.0)
    kernel = KernelSpec(:(total_of_part(u::Vector{Float64}, v::Vector{Float64}) = begin
        @recipe v::Vector{Float64} = view(u, 2:3)
        total = sum(v)
        kind = typeof(v)
        return total
    end); mod = @__MODULE__)
    @test prepare(kernel; have = (:u,))(u) === 5.0
    @test prepare(kernel; have = (:u,), want = :kind)(u) === Vector{Float64}
    @test_throws MethodError prepare(kernel; have = (:v,))(view(u, 2:3))
end
