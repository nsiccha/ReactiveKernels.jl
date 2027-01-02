using ReactiveKernels
using MutatingFunctions
using DifferentiationInterface
using Enzyme
using LinearAlgebra: Diagonal
using Test
import LinearAlgebra

# `prepare_nonallocating` keeps the arrays a `@traceable` helper makes, however
# many it makes and wherever: returned in a tuple, made by a helper it calls, or
# made inside a loop or a branch. A buffer may stand in for a fresh array only
# while nothing can still read what it held.

const HA_BACKEND = AutoEnzyme(; mode = Enzyme.Reverse, function_annotation = Enzyme.Const)

@traceable function ha_double(x)
    y = zeros(length(x))
    for i in 1:length(x)
        y[i] = 2.0 * x[i]
    end
    y
end
# Two arrays, returned in a tuple.
@traceable function ha_pair(x)
    n = length(x)
    a, b = zeros(n), zeros(n)
    for i in 1:n
        a[i] = exp(x[i])
        b[i] = 2.0 * x[i]
    end
    (a, b)
end
# An array made by another helper, read and stored into.
@traceable function ha_nested(x)
    y = ha_double(x)
    z = zeros(length(x))
    for i in 1:length(x)
        z[i] = y[i] + 1.0
    end
    for i in 1:length(x)
        y[i] = y[i] * z[i]
    end
    y
end
# Arrays after a loop, a helper's result as another's argument, names on the
# results, a formal and a local bound again.
@traceable function ha_named(x, n)
    a = b = 0.0
    G, y = zeros(n, n), ha_double(ha_double(x))
    for i in 1:n, j in 1:i
        G[i, j] = x[i] * x[j]
        a += G[i, j]
        b -= 1
    end
    x = copy(x)
    y = copy(y)
    for i in 1:n
        x[i] = 0.5 * y[i]
        y[i] += a
    end
    (; G, x, y, total = a + b)
end
# An array made in every iteration, and dead at its end.
@traceable function ha_columns(L)
    K = size(L, 1)
    Y = zeros(K, K)
    for j in 1:K
        column = zeros(K)
        for i in 1:K
            column[i] = L[i, j]
        end
        y = ha_double(column)
        for i in 1:K
            Y[i, j] = y[i] * column[i]
        end
    end
    Y
end
# Arrays made in the arms of a branch and after an early return.
@traceable function ha_branch(x)
    q = copy(x)
    if x[1] > 0
        y = ha_double(q)
        for k in 1:length(x)
            q[k] = y[k] * y[k]
        end
    end
    x[2] > 0 && return q
    z = ones(length(x))
    for k in 1:length(x)
        z[k] = q[k] + z[k]
    end
    z
end
# The array of one iteration is read in the next.
@traceable function ha_previous(x, n)
    old = copy(x)
    for t in 1:n
        new = zeros(length(x))
        for i in 1:length(x)
            new[i] = old[length(x)+1-i] + x[i]
        end
        old = new
    end
    old
end
# A dotted expression beside a loop, which reads another input after it.
@traceable function ha_dotted(x, w)
    a = 2.0 .* x
    b = zeros(length(x))
    for i in 1:length(x)
        b[i] = a[i] * w[i]
    end
    (a, b)
end
# A loop whose steps read the array the same step made one iteration before.
@traceable function ha_iterated(A, v, n)
    b = zeros(length(v))
    for t in 1:n
        v = A * v
        u = v .+ 1.0
        v = u .* u[end]
    end
    for i in 1:length(v)
        b[i] = v[i]
    end
    (v, b)
end
# The matrix is made by the body, so no input tells the product's operand from
# the array the product made one iteration before.
@traceable function ha_powers(x, n)
    A = zeros(length(x), length(x))
    for i in 1:length(x), j in 1:length(x)
        A[i, j] = 1.0 / (i + j)
    end
    v = copy(x)
    for t in 1:n
        v = A * v
    end
    (v, A)
end
@traceable function ha_product(A, x)
    b = A * x
    c = zeros(length(b))
    for i in 1:length(b)
        c[i] = 2.0 * b[i]
    end
    (b, c)
end
# A product and a dotted array the helper does not return, so neither can come
# back as an input.
@traceable function ha_inside(A, x)
    b, d = A * x, 2.0 .* x
    c = zeros(length(b))
    for i in 1:length(b)
        c[i] = b[i] + d[i] * x[i]
    end
    c
end
# One array is passed to a function that keeps it.
const HA_KEPT = Vector{Float64}[]
ha_keep(x)::Float64 = (push!(HA_KEPT, x); 0.0)
@traceable function ha_kept(x)
    a, b = zeros(length(x)), zeros(length(x))
    for i in 1:length(x)
        a[i] = x[i]
        b[i] = 3.0 * x[i]
    end
    a[1] += ha_keep(a)
    (a, b)
end
# A store into an input stays in the call: the caller's array keeps its values.
@traceable function ha_store_input(x)
    a, b = zeros(length(x)), zeros(length(x))
    for i in 1:length(x)
        a[i] = x[i]
        b[i] = 1.0
        x[i] = 0.0
    end
    (a, b)
end

const HA_PAIR = @kernel ha_pair_kernel(x::Vector{Float64}) = begin
    y = ha_pair(x)
end
const HA_NESTED = @kernel ha_nested_kernel(x::Vector{Float64}) = begin
    y = ha_nested(x)
end
const HA_NAMED = @kernel ha_named_kernel(x::Vector{Float64}, n::Int) = begin
    y = ha_named(x, n)
end
const HA_COLUMNS = @kernel ha_columns_kernel(L::Matrix{Float64}) = begin
    y = ha_columns(L)
end
const HA_BRANCH = @kernel ha_branch_kernel(x::Vector{Float64}) = begin
    y = ha_branch(x)
end
const HA_PREVIOUS = @kernel ha_previous_kernel(x::Vector{Float64}, n::Int) = begin
    y = ha_previous(x, n)
end
const HA_DOTTED = @kernel ha_dotted_kernel(x::Vector{Float64}, w::Vector{Float64}) = begin
    y = ha_dotted(x, w)
end
const HA_ITERATED = @kernel ha_iterated_kernel(A::Matrix{Float64}, v::Vector{Float64}, n::Int) = begin
    y = ha_iterated(A, v, n)
end
const HA_POWERS = @kernel ha_powers_kernel(x::Vector{Float64}, n::Int) = begin
    y = ha_powers(x, n)
end
const HA_PRODUCT = @kernel ha_product_kernel(A::Matrix{Float64}, x::Vector{Float64}) = begin
    y = ha_product(A, x)
end
const HA_INSIDE = @kernel ha_inside_kernel(A::Matrix{Float64}, x::Vector{Float64}) = begin
    y = ha_inside(A, x)
end
const HA_KEEPING = @kernel ha_kept_kernel(x::Vector{Float64}) = begin
    y = ha_kept(x)
end
const HA_STORING = @kernel ha_storing_kernel(x::Vector{Float64}) = begin
    y = ha_store_input(x)
end
# The same body written in the kernel.
const HA_BLOCK = @kernel ha_block_kernel(x::Vector{Float64}) = begin
    y = begin
        a, b = zeros(length(x)), ha_double(x)
        for i in 1:length(x)
            a[i] = b[i] + x[i]
        end
        (a, b)
    end
end

function ha_allocations(k::K, args) where {K}
    k(args...)
    k(args...)
    @allocated k(args...)
end
ha_buffers(k) = count(!isnothing, k.caches)
ha_nodes(ex) = ex isa Expr ? 1 + sum(ha_nodes, ex.args; init = 0) : 1

@testset "arrays made by traceable helpers" begin
    x = [0.3, -0.7, 1.1]
    L = [1.5 0.0 0.0; 0.2 1.1 0.0; -0.3 0.4 0.9]
    @testset "$name: every array keeps a buffer, at any size" for (name, spec, calls) in (
            ("tuple", HA_PAIR, ((x,), (2x,), (collect(0.1:0.1:0.9),), (Float64[],))),
            ("nested", HA_NESTED, ((x,), (-x,), (collect(0.1:0.1:0.9),), (Float64[],))),
            ("named", HA_NAMED, ((x, 3), (2x, 3), (collect(0.1:0.1:0.9), 9), (Float64[], 0))),
            ("loop", HA_COLUMNS, ((L,), (2L,), (ones(5, 5),), (zeros(0, 0),))),
            ("branch", HA_BRANCH, ((x,), (-x,), ([1.0, 1.0],), ([-1.0, -1.0, 2.0, 3.0],))),
            ("block", HA_BLOCK, ((x,), (-x,), (collect(0.1:0.1:0.9),), (Float64[],))),
            ("inside", HA_INSIDE, ((L, x), (2L, -x), (ones(9, 9), collect(0.1:0.1:0.9)),
                                   (zeros(0, 0), Float64[]))))
        plain = prepare(spec)
        k = prepare_nonallocating(plain, first(calls)...)
        for args in (calls..., first(calls))
            given = deepcopy(args)
            @test isequal(k(args...), plain(args...))
            @test ha_allocations(k, args) == 0
            @test args == given
        end
    end

    @testset "a previous result passed back stays intact" begin
        # A result is borrowed: the next call may overwrite it, except for what
        # it is passed.
        pair = @kernel ha_pair_untyped(x) = begin
            y = ha_pair(x)
        end
        for entry in (y -> y[1], y -> y[2], y -> view(y[1], 3:-1:1), y -> view(y[2], 1:2))
            k = prepare_nonallocating(pair, entry(ha_pair(x)))
            again = entry(k(entry(ha_pair(x))))
            saved, expected = copy(again), ha_pair(copy(again))
            next = k(again)
            @test next == expected
            @test again == saved
            @test !any(a -> Base.mightalias(a, again), next)
        end
        # The nested helper's array is checked against the outer inputs too.
        for spec in (HA_NESTED, HA_BRANCH, HA_BLOCK)
            k, plain = prepare_nonallocating(spec, x), prepare(spec)
            last_array(y) = y isa Tuple ? y[2] : y
            again = last_array(k(x))
            saved, expected = copy(again), deepcopy(plain(copy(again)))
            next = k(again)
            @test next == expected
            @test again == saved
            @test !Base.mightalias(last_array(next), again)
        end
        k, plain = prepare_nonallocating(HA_NAMED, x, 3), prepare(HA_NAMED)
        for name in (:x, :y)
            again = getfield(k(x, 3), name)
            saved, expected = copy(again), plain(copy(again), 3)
            @test k(again, 3) == expected
            @test again == saved
        end
        k, plain = prepare_nonallocating(HA_INSIDE, L, x), prepare(HA_INSIDE)
        again = k(L, x)
        saved, expected = copy(again), plain(L, copy(again))
        @test k(L, again) == expected
        @test again == saved
        # Whichever argument the previous result comes back as.
        k, plain = prepare_nonallocating(HA_DOTTED, x, 2x), prepare(HA_DOTTED)
        for member in 1:2, pass in (y -> (y, 2x), y -> (3x, y), y -> (y, y))
            k(x, 2x)
            again = k(x, 2x)[member]
            expected = deepcopy(plain(map(copy, pass(again))...))
            @test k(pass(again)...) == expected
        end
        k, plain = prepare_nonallocating(HA_COLUMNS, L), prepare(HA_COLUMNS)
        again = k(L)
        saved, expected = copy(again), plain(copy(again))
        @test k(again) == expected
        @test again == saved
    end

    @testset "an array something may still read is made afresh" begin
        plain, k = prepare(HA_PREVIOUS), prepare_nonallocating(HA_PREVIOUS, x, 3)
        for (point, n) in ((x, 3), (2x, 4), (x, 0), (x, 1))
            @test k(point, n) == plain(point, n)
        end
        # `copy(x)` keeps its buffer. The array of the loop does not.
        @test ha_buffers(k) == 1

        plain, k = prepare(HA_ITERATED), prepare_nonallocating(HA_ITERATED, L, x, 3)
        for (point, n) in ((x, 3), (2x, 4), (x, 0), (x, 1), (-x, 3))
            @test k(L, point, n) == plain(L, point, n)
        end

        plain, k = prepare(HA_POWERS), prepare_nonallocating(HA_POWERS, x, 3)
        for (point, n) in ((x, 3), (2x, 4), (x, 0), (x, 1), (-x, 2))
            @test k(point, n) == plain(point, n)
        end
        plain, k = prepare(HA_PRODUCT), prepare_nonallocating(HA_PRODUCT, L, x)
        for member in 1:2
            k(L, x)
            again = k(L, x)[member]
            expected = plain(L, copy(again))
            @test k(L, again) == expected
        end

        k = prepare_nonallocating(HA_KEEPING, x)
        @test ha_buffers(k) == 1
        empty!(HA_KEPT)
        @test k(x) == (x, 3x)
        @test k(2x) == (2x, 6x)
        @test HA_KEPT == [x, 2x]

        k = prepare_nonallocating(HA_STORING, copy(x))
        given = copy(x)
        @test k(given) == (x, ones(3))
        @test given == x
        @test k(copy(2x)) == (2x, ones(3))
    end

    @testset "the emitted program does not grow with the data" begin
        for (spec, small, large) in ((HA_PAIR, (x,), (zeros(500),)),
                                     (HA_NAMED, (x, 3), (zeros(50), 50)),
                                     (HA_COLUMNS, (L,), (zeros(40, 40),)))
            a = prepare_nonallocating(spec, small...)
            b = prepare_nonallocating(spec, large...)
            @test ha_nodes(a.ast) == ha_nodes(b.ast)
            @test length(a.callables) == length(b.callables)
        end
    end
end

const HA_PAIR_SCORE = @kernel ha_pair_score(x::Vector{Float64}) = begin
    y = ha_pair(x)
    score = sum(y[1] .* y[2])
end
const HA_NESTED_SCORE = @kernel ha_nested_score(x::Vector{Float64}) = begin
    y = ha_nested(x)
    score = sum(y .* y)
end
const HA_COLUMNS_SCORE = @kernel ha_columns_score(x::Matrix{Float64}) = begin
    y = ha_columns(x)
    score = sum(y .* x)
end
const HA_BRANCH_SCORE = @kernel ha_branch_score(x::Vector{Float64}) = begin
    y = ha_branch(x)
    score = sum(y .* y)
end
const HA_PREVIOUS_SCORE = @kernel ha_previous_score(x::Vector{Float64}, n::Int) = begin
    y = ha_previous(x, n)
    score = sum(y .* y)
end

function ha_gradient_allocations(p::P, grad, args) where {P}
    ad_value_and_gradient!(p, grad, args...)
    ad_value_and_gradient!(p, grad, args...)
    @allocated ad_value_and_gradient!(p, grad, args...)
end

@testset "reverse through helpers that make several arrays" begin
    x = [0.3, -0.7, 1.1]
    L = [1.5 0.1 0.3; 0.2 1.1 0.7; -0.3 0.4 0.9]
    for (name, spec, args, points, bytes) in (
            ("tuple", HA_PAIR_SCORE, (x,), (2x, -x), 0),
            ("nested", HA_NESTED_SCORE, (x,), (2x, -x), 0),
            ("loop", HA_COLUMNS_SCORE, (L,), (2L, -L), 0),
            ("branch", HA_BRANCH_SCORE, (x,), (-x, [0.2, 0.5, 0.1]), 0),
            ("previous", HA_PREVIOUS_SCORE, (x, 3), (2x, -x), nothing))
        @testset "$name" begin
            plain = prepare(spec; want = :score)
            buffered = prepare_nonallocating(plain, args...)
            expected = prepare_ad(plain, HA_BACKEND, args...; active = :x)
            actual = prepare_ad(buffered, HA_BACKEND, args...; active = :x)
            grad, reference = similar(args[1]), similar(args[1])
            for point in (args[1], points..., args[1])
                rest = args[2:end]
                value, _ = ad_value_and_gradient!(actual, grad, point, rest...)
                oracle, _ = ad_value_and_gradient!(expected, reference, point, rest...)
                @test value ≈ oracle rtol = 1e-14
                @test grad ≈ reference
            end
            bytes === nothing || @test ha_gradient_allocations(actual, grad, args) == bytes
        end
    end
end

# A helper whose arrays depend on bound data only: the differentiated program
# holds what each step made at preparation, and a body that adds to its array
# must start from a new one on every call, not from the array it already filled.
@traceable function ha_accumulate(D, w)
    out = zeros(length(D))
    for i in eachindex(D)
        out[i] = out[i] + D[i]
        out[i] += w
    end
    out
end
@traceable ha_shifted(x, D) = (o = ha_accumulate(D, 1.0); o .* x)
@traceable function ha_accumulate_two(D, w)
    out, c = zeros(length(D)), copy(D)
    for i in eachindex(D)
        out[i] += D[i] + w
        c[i] += w
    end
    (out, c)
end
@traceable ha_shifted_two(x, D) = (o = ha_accumulate_two(D, 1.0); o[1] .* x .+ o[2])

@testset "a gradient repeats the stores into an array of bound data" begin
    one_array = @kernel ha_shifted_score(x::Vector{Float64}, D::Vector{Float64}) = begin
        y = ha_shifted(x, D)
        score = sum(y)
    end
    two_arrays = @kernel ha_shifted_two_score(x::Vector{Float64}, D::Vector{Float64}) = begin
        y = ha_shifted_two(x, D)
        score = sum(y)
    end
    x, D = [1.0, 2.0], [0.5, 0.25]
    for (spec, score) in ((one_array, 4.0), (two_arrays, 6.75))
        k = prepare_nonallocating(prepare(spec; want = :score, bound = (; D)), x)
        p = prepare_ad(k, HA_BACKEND, x; active = :x)
        grad = similar(x)
        for _ in 1:3
            value, _ = ad_value_and_gradient!(p, grad, x)
            @test value == k(x) == score
            @test grad == [1.5, 1.25]
        end
        @test ha_gradient_allocations(p, grad, (x,)) == 0
    end
    @test D == [0.5, 0.25]
end

# The walks that find these stores recurse as deep as an expression nests. In a
# kernel of thousands of operations they may not hold the operation table in
# every frame: preparing its gradient ran out of stack.
@testset "stores are found in deep expressions of a large kernel" begin
    ops = ntuple(identity, Val(3000))
    nested(leaf) = foldl((inner, _) -> Expr(:call, :f, inner), 1:1000; init = leaf)
    step = ReactiveKernels._step_call(2999, :x)
    body = Expr(:block, :(y = $(nested(step))), :(z = $(nested(:y))), nested(:(z[1] = 1.0)))
    buffers = ReactiveKernels._ad_na_buffers(body, length(ops))
    @test buffers == Dict(:y => Set([2999]), :z => Set([2999]))
    @test ReactiveKernels._ad_na_stored!(Set{Int}(), buffers, body, ops, Dict{Any,Any}()) == Set([2999])
end

# `zeros` and `ones` with the element type named: read only, in a kernel, and
# filled by the stores of a helper that returns them.
@kernel ha_weights(x, n::Int) = begin
    w = ones(eltype(x), length(x))
    m = zeros(eltype(x), n, length(x))
    c = ones(Int, n)
    b = zeros(Bool, size(x))
    total = sum(w .* x) + sum(m .+ transpose(x)) + sum(c) + sum(ifelse.(b, x, w))
end
@traceable function ha_typed(x, y)
    a = zeros(eltype(x), length(x))
    k = ones(Int, length(x))
    for i in eachindex(x)
        a[i] = 2 * x[i] + y[i]
        k[i] += i
    end
    (a, k)
end
@kernel ha_typed_pair(x, y) = begin
    out = ha_typed(x, y)
end
@kernel ha_typed_total(x, y) = begin
    pair = ha_typed(x, y)
    total = sum(pair[1] .* pair[2])
end
ha_bytes(f::F, args::Vararg{Any,N}) where {F,N} = (f(args...); f(args...); @allocated f(args...))

@testset "zeros and ones with their element type" begin
    for T in (Float64, Float32)
        x, y = T[1, 2, 3], T[4, 5, 6]
        plain = prepare(ha_weights; want = :total)
        kept = prepare_nonallocating(ha_weights, x, 2; want = :total)
        # Other sizes, and back.
        for (v, n) in ((x, 2), (T[7, 8], 3), (x, 2))
            @test kept(v, n) === plain(v, n)
            @test ha_bytes(kept, v, n) == 0
        end
        plain, kept = prepare(ha_typed_pair; want = :out), prepare_nonallocating(ha_typed_pair, x, y; want = :out)
        @test kept(x, y)::Tuple{Vector{T},Vector{Int}} == plain(x, y)
        @test ha_bytes(kept, x, y) == 0
        # The last result comes back in, as the input the stores read.
        once = copy(plain(x, y)[1])
        @test kept(x, kept(x, y)[1]) == plain(x, once)
        @test kept(kept(x, y)[1], y) == plain(once, y)
        @test x == T[1, 2, 3] && y == T[4, 5, 6]

        plain = prepare(ha_typed_total; want = :total)
        kept = prepare_nonallocating(ha_typed_total, x, y; want = :total)
        ad = prepare_ad(kept, HA_BACKEND, x, y; active = :x)
        grad = similar(x)
        for _ in 1:2
            value, _ = ad_value_and_gradient!(ad, grad, x, y)
            @test value == plain(x, y)
            @test grad == T[4, 6, 8]
        end
        @test ha_gradient_allocations(ad, grad, (x, y)) == 0
    end
end

# Sizes that are no integer: a tuple, also in a local, and a range.
@kernel ha_sized(x) = begin
    y = begin
        out = zeros(eltype(x), size(x))
        for i in eachindex(x)
            out[i] = 2 * x[i]
        end
        out
    end
end
@kernel ha_sized_single(x) = begin
    y = begin
        out = zeros(Float32, size(x))
        for i in eachindex(x)
            out[i] = 2 * x[i]
        end
        out
    end
end
@traceable function ha_sized_local(x)
    s = size(x)
    out = ones(Int, s)
    for i in eachindex(x)
        out[i] += i
    end
    out
end
@kernel ha_sized_locally(x) = begin
    y = ha_sized_local(x)
end
@kernel ha_sized_range(x) = begin
    y = begin
        out = zeros(Int, eachindex(x))
        for i in eachindex(x)
            out[i] = i
        end
        out
    end
end
# An element type whose reading can fail.
@kernel ha_first_type(x, n::Int) = begin
    total = n + sum(zeros(typeof(x[1]), n))
end

# One computed from two, in a helper.
@traceable function ha_wider(x, y)
    out = zeros(promote_type(eltype(x), eltype(y)), length(x))
    for i in eachindex(x)
        out[i] = x[i] + y[i]
    end
    2 .* out
end
@kernel ha_wider_sum(x, y) = begin
    total = sum(ha_wider(x, y))
end

@testset "sizes and element types of fills as Base reads them" begin
    x, y = Float32[1, 2, 3], [0.5, 1.5, 2.5]
    plain, kept = prepare(ha_wider_sum; want = :total), prepare_nonallocating(ha_wider_sum, x, y; want = :total)
    @test kept(x, y) === plain(x, y) === 21.0
    @test ha_bytes(kept, x, y) == 0
    for spec in (ha_sized, ha_sized_single, ha_sized_locally, ha_sized_range), T in (Float64, Float32)
        plain, kept = prepare(spec; want = :y), prepare_nonallocating(spec, T[1, 2, 3]; want = :y)
        for x in (T[1, 2, 3], T[4, 5], T[1, 2, 3])
            @test isequal(kept(x), plain(x)) && typeof(kept(x)) === typeof(plain(x))
        end
    end
    plain, kept = prepare(ha_first_type; want = :total), prepare_nonallocating(ha_first_type, [1.0], 2; want = :total)
    @test kept([1.0], 2) == plain([1.0], 2) == 2.0
    @test_throws BoundsError plain(Float64[], 2)
    @test_throws BoundsError kept(Float64[], 2)
end

# Helpers that call themselves with a larger argument type every time. The values
# end the recursion; by the types alone there is always another signature.
@traceable ha_nest(x, acc, n) = n == 0 ? sum(x) : ha_nest(x, (n, acc), n - 1)
@kernel ha_nests(x::Vector{Float64}, n::Int) = begin
    s::Float64 = ha_nest(x, (), n)
end
@traceable function ha_pile(x, acc, n)
    y = ha_double(x)
    n == 0 ? sum(y) : ha_pile(y, (n, acc), n - 1)
end
@kernel ha_piles(x::Vector{Float64}, n::Int) = begin
    s::Float64 = ha_pile(x, (), n)
end
@traceable function ha_stir(x, acc, n)
    y = copy(x)
    for i in 1:length(y)
        y[i] += n
    end
    n == 0 ? sum(y) : ha_stir(y, (n, acc), n - 1)
end
@kernel ha_stirs(x::Vector{Float64}, n::Int) = begin
    s::Float64 = ha_stir(x, (), n)
end
# Two calls of itself, two helpers that call each other, and more arguments each time.
@traceable ha_fork(x, a, n) =
    n == 0 ? sum(x) : ha_fork(x, (a, 1), n - 1) + ha_fork(x, (1, a), n - 1)
@kernel ha_forks(x::Vector{Float64}, n::Int) = begin
    s::Float64 = ha_fork(x, 1, n)
end
@traceable ha_even(x, a, n) = n == 0 ? sum(x) : ha_odd(x, (a,), n - 1)
@traceable ha_odd(x, a, n) = n == 0 ? -sum(x) : ha_even(x, (a, 1.0), n - 1)
@kernel ha_evens(x::Vector{Float64}, n::Int) = begin
    s::Float64 = ha_even(x, 1, n)
end
@traceable ha_spread(x, n, rest...) =
    n == 0 ? sum(x) + length(rest) : ha_spread(x, n - 1, 1.0, rest...)
@kernel ha_spreads(x::Vector{Float64}, n::Int) = begin
    s::Float64 = ha_spread(x, n)
end
# A counter in the types, in a helper that calls itself twice: 2^n calls to decompose.
ha_next(::Val{N}) where {N} = Val(N + 1)
@traceable ha_tree(x, v, n) =
    n == 0 ? sum(x) : ha_tree(x, ha_next(v), n - 1) + ha_tree(x, ha_next(v), n - 1)
@kernel ha_trees(x::Vector{Float64}, v::Val{0}, n::Int) = begin
    s::Float64 = ha_tree(x, v, n)
end

# Recursions that end by their types, one while another argument grows and one
# by a method for the last value of its counter.
@traceable function ha_shifted(x, c)
    y = zeros(length(x))
    for i in 1:length(x)
        y[i] = x[i] + c
    end
    y
end
@traceable ha_apart(x, ::Tuple{}) = sum(x)
@traceable ha_apart(x, t::Tuple) = ha_apart(ha_shifted(x, first(t)), Base.tail(t))
@kernel ha_aparts(x::Vector{Float64}, t::NTuple{6,Float64}) = begin
    s::Float64 = ha_apart(x, t)
end
@traceable ha_collected(x, acc, ::Tuple{}) = sum(x) + length(acc)
@traceable ha_collected(x, acc, t::Tuple) =
    ha_collected(ha_shifted(x, first(t)), (first(t), acc), Base.tail(t))
@kernel ha_collects(x::Vector{Float64}, t::NTuple{6,Float64}) = begin
    s::Float64 = ha_collected(x, (), t)
end
@traceable ha_climb(x, v) = ha_climb(ha_shifted(x, 1.0), ha_next(v))
ha_climb(x, ::Val{6}) = sum(x)
@kernel ha_climbs(x::Vector{Float64}, v::Val{0}) = begin
    s::Float64 = ha_climb(x, v)
end

# Snag `prepare-nonalloc-789ad49a`: preparation decomposed such a recursion for
# ever, or overflowed the stack.
@testset "a helper whose argument types grow at every call" begin
    x = [1.0, 2.0, 4.0]
    for spec in (ha_nests, ha_piles, ha_stirs, ha_forks, ha_evens, ha_spreads)
        plain, kept = prepare(spec), prepare_nonallocating(spec, x, 5)
        # Past the levels decomposed, the rest is the ordinary call.
        for n in (0, 1, 2, 3, 5, 6)
            @test kept(x, n) === plain(x, n)
        end
        @test x == [1.0, 2.0, 4.0]
    end
    plain, kept = prepare(ha_trees), prepare_nonallocating(ha_trees, x, Val(0), 5)
    @test all(n -> kept(x, Val(0), n) === plain(x, Val(0), n), 0:6)
    # The arrays of the first calls are reused.
    for spec in (ha_piles, ha_stirs)
        kept = prepare_nonallocating(spec, x, 1)
        @test 2 <= ha_buffers(kept) <= ReactiveKernels._CODE_FINDINGS_MAX_GROWTH
        @test ha_bytes(kept, x, 1) == 0
    end
    # One that ends by its types is decomposed to its end.
    t = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    for (spec, by) in ((ha_aparts, t), (ha_collects, t), (ha_climbs, Val(0)))
        plain, kept = prepare(spec), prepare_nonallocating(spec, x, by)
        @test kept(x, by) === plain(x, by)
        @test ha_buffers(kept) == 6
        @test ha_bytes(kept, x, by) == 0
    end
end

# --- the method a call runs --------------------------------------------------

# The value of an argument, whose type is not known, chooses the method.
const HA_METHOD_OPTIONS = Dict{Symbol,Any}(:n => 1)
ha_method_option(x) = HA_METHOD_OPTIONS[:n]
@traceable ha_method_called(x, n) = 2 .* x
ha_method_called(x, n::Int) = 3 .* x
@traceable ha_method_calling(x) = ha_method_called(x, ha_method_option(x))
# Two records fit, and the method between them has no record of that kind.
@traceable ha_method_result(x::AbstractVector, y)::Vector{Float64} = y .* x
@traceable ha_method_result(x, y::Int)::Vector{Float64} = y .* x
@traceable ha_method_result(x::AbstractVector, y::Int) = y .* x
@traceable ha_method_source(x::AbstractVector, y) = y .* x
@traceable ha_method_source(x, y::Int) = y .* x
ha_method_source(x::AbstractVector, y::Int) = 5 .* x
# A method defined anew, whose record is that of the first one.
@traceable ha_method_anew(x) = 2 .* x
@eval ha_method_anew(x) = 3 .* x
# A declared type that is no constant.
ha_method_type = Float32
@traceable ha_method_declared(x)::ha_method_type = ha_method_option(x)

# The symbol chooses the whole number, and that the method.
ha_method_pick(::Symbol) = 3
ha_method_pick(x) = 2.0
# In a helper's body, by a name for the symbol and in the kernel itself.
@traceable ha_method_whole(x, n) = n .* x
ha_method_whole(x, n::Int) = -x
@traceable ha_method_quoted_body(x) = ha_method_whole(x, ha_method_pick(:three))
@traceable ha_method_quoted_name(x) = (s = :three; ha_method_whole(x, ha_method_pick(s)))
# A more specific method that calls the general one: with a longer type, and twice.
@traceable ha_method_longer(x, t::Tuple{Int}) = ha_method_longer(x, (t, 1))
@traceable ha_method_longer(x, t) = 2 .* x
@traceable ha_method_twice(x, t::Tuple{Int}) = ha_method_twice(x, (t, 1)) .+ ha_method_twice(x, (t, 2))
@traceable ha_method_twice(x, t) = last(t) .* x

const HA_METHOD_CALLS = (
    :(ha_method_calling(x)), :(ha_method_result(x, 2)), :(ha_method_source(x, 2)),
    :(ha_method_anew(x)), :(ha_method_declared(x)),
    :(ha_method_quoted_body(x)), :(ha_method_quoted_name(x)), :(ha_method_whole(x, ha_method_pick(:three))),
    :(ha_method_longer(x, (1,))), :(ha_method_twice(x, (1,))))
for (k, call) in pairs(HA_METHOD_CALLS)
    @eval @kernel $(Symbol(:ha_method_kernel_, k))(x::Vector{Float64}) = begin
        y = $call
    end
    @eval $(Symbol(:ha_method_plain_, k))(x) = $call
end

@testset "a helper call runs the method Julia calls" begin
    x = [1.0, 2.0, 4.0]
    @testset "$call" for (k, call) in pairs(HA_METHOD_CALLS)
        f = getfield(@__MODULE__, Symbol(:ha_method_plain_, k))
        kept = prepare_nonallocating(getfield(@__MODULE__, Symbol(:ha_method_kernel_, k)), x)
        for v in (x, [3.0, 5.0], x)
            @test isequal(kept(v), f(v))
            @test typeof(kept(v)) === typeof(f(v))
        end
    end
end

# --- integer exponents -------------------------------------------------------

# Julia lowers `x^-1` to `literal_pow`, which gives a float. With `p = -1` it lowers `x^p`
# to `^`, which for a whole number gives a whole number or throws.
@traceable ha_power(x, p) = x[1]^p
@traceable function ha_power_loop(x, p)
    out, kept = zeros(length(x)), zeros(length(x))
    for i in 1:length(x)
        out[i] = ha_power(x, p) + x[i]^p
        kept[i] = out[i]
    end
    kept
end
# The source writes the integer in these.
@traceable ha_power_written(x) = x[1]^-1
@traceable ha_power_square(x) = x[1]^2
@traceable ha_power_written_dotted(x) = x .^ -1
@traceable ha_power_written_filled(x) = fill(x[1]^-1, 3)
@traceable ha_power_written_scaled(x) = x[1]^-1 .* x

const HA_POWER_CALLS = (
    :(ha_power(x, -1)), :(ha_power(x, 2)), :(ha_power_loop(x, -1)),
    :(ha_power_written(x)), :(ha_power_square(x)), :(ha_power_written_dotted(x)),
    :(ha_power_written_filled(x)), :(ha_power_written_scaled(x)), :(x[1]^-1), :(fill(x[1]^-1, 3)))
for (k, call) in pairs(HA_POWER_CALLS)
    @eval @kernel $(Symbol(:ha_power_kernel_, k))(x::Vector{Int}) = begin
        y = $call
    end
    @eval $(Symbol(:ha_power_plain_, k))(x) = $call
end

# The value and its type, or the type of the error.
ha_power_outcome(f, x) = try
    y = f(x)
    (typeof(y), copy(y))
catch err
    typeof(err)
end

@testset "an integer exponent, written in the source or behind a name" begin
    @test ha_power_outcome(ha_power_plain_1, [2, 3]) === DomainError
    @test ha_power_outcome(ha_power_written, [2, 3]) === (Float64, 0.5)
    @testset "$call" for (k, call) in pairs(HA_POWER_CALLS)
        f = getfield(@__MODULE__, Symbol(:ha_power_plain_, k))
        kept = prepare_nonallocating(getfield(@__MODULE__, Symbol(:ha_power_kernel_, k)))
        for x in ([2, 3], [1, -1], [4, 5, 6], [2, 3])
            @test isequal(ha_power_outcome(kept, x), ha_power_outcome(f, x))
        end
    end
end

# --- an axis behind a name ---------------------------------------------------

@traceable ha_axis_sum(x, d) = sum(x .* x'; dims = d)
@traceable ha_axis_local(x) = (d = 1; sum(x .* x'; dims = d))
@traceable ha_axis_twice(x) = (d = 1; a = sum(x .* x'; dims = d); d = 2; a .+ sum(x .* x'; dims = d)')
@traceable ha_axis_short(x, dims) = maximum(x .* x'; dims)
@traceable ha_axis_running(x, d) = cumsum(x .* x'; dims = d)
@traceable ha_axis_pair(x, a, b) = sum(x .* x'; dims = (a, b))
@traceable ha_axis_dropped(x, d) = dropdims(sum(x .* x'; dims = d); dims = d)
@traceable ha_axis_where(x, d) = argmax(x .* x'; dims = d)
@traceable ha_axis_inner(x, d) = 2 .* ha_axis_sum(x, d)
@traceable function ha_axis_loop(x, d)
    out, m = zeros(length(x)), sum(x .* x'; dims = d)
    for i in 1:length(x)
        out[i] = m[i]
    end
    out
end
# The values decide this one.
@traceable ha_axis_chosen(x) = (d = x[1] > 0 ? 1 : 2; sum(x .* x'; dims = d))

const HA_AXIS_CALLS = (
    :(ha_axis_sum(x, 1)), :(ha_axis_sum(x, 2)), :(ha_axis_sum(x, 3)), :(ha_axis_local(x)), :(ha_axis_twice(x)),
    :(ha_axis_short(x, 1)), :(ha_axis_running(x, 2)), :(ha_axis_pair(x, 1, 2)),
    :(ha_axis_dropped(x, 2)), :(ha_axis_where(x, 1)), :(ha_axis_inner(x, 1)), :(ha_axis_loop(x, 1)))
for (k, call) in pairs((HA_AXIS_CALLS..., :(ha_axis_chosen(x)), :(ha_axis_sum(x, 0))))
    @eval @kernel $(Symbol(:ha_axis_kernel_, k))(x::Vector{Float64}) = begin
        y = $call
    end
    @eval $(Symbol(:ha_axis_plain_, k))(x) = $call
end
@kernel ha_axis_given_kernel(x::Vector{Float64}, d::Int) = begin
    y = ha_axis_sum(x, d)
end

@testset "a name for an axis reuses the array" begin
    x = [1.0, 2.0, 4.0]
    @testset "$call" for (k, call) in pairs(HA_AXIS_CALLS)
        f = getfield(@__MODULE__, Symbol(:ha_axis_plain_, k))
        kept = prepare_nonallocating(getfield(@__MODULE__, Symbol(:ha_axis_kernel_, k)), x)
        for v in (x, [3.0, -5.0], x)
            @test isequal(kept(v), f(v))
            @test typeof(kept(v)) === typeof(f(v))
        end
        @test ha_allocations(kept, (x,)) == 0
    end
    chosen, wrong = length(HA_AXIS_CALLS) .+ (1, 2)
    kept = prepare_nonallocating(getfield(@__MODULE__, Symbol(:ha_axis_kernel_, chosen)), x)
    @test (size(kept(x)), size(kept(-x))) == ((1, 3), (3, 1))
    @test_throws ArgumentError getfield(@__MODULE__, Symbol(:ha_axis_plain_, wrong))(x)
    @test_throws ArgumentError prepare_nonallocating(getfield(@__MODULE__, Symbol(:ha_axis_kernel_, wrong)))(x)
    kept = prepare_nonallocating(ha_axis_given_kernel, x, 1)
    @test all(d -> kept(x, d) == ha_axis_sum(x, d), (1, 2, 1))
end

# A name that a branch sets belongs to the whole function, and hides the module's constant.
const ha_branch_m = 10
@traceable ha_branch_condition(x) = (ha_branch_m = x[1]; ha_branch_m > 0) ? ha_branch_m : 0.0
@traceable ha_branch_array(x) = (ha_branch_m = sum(x); ha_branch_m > 0) ? ha_branch_m .* x : x ./ 2
@traceable ha_branch_argument(x, s) = (s = x[1]; s > 0) ? s : 2s
@traceable ha_branch_chain(x) = if (ha_branch_m = x[1]; ha_branch_m > 1)
    1.0
elseif (k = ha_branch_m + 1; k > 1)
    ha_branch_m + k
else
    ha_branch_m - k
end
@traceable ha_branch_operand(x) = ((ha_branch_m = x[1]; ha_branch_m > 0) ? 1.0 : 2.0) + ha_branch_m
@traceable function ha_branch_later(x)
    y = x[1] > 0 ? (ha_branch_m = 2.0; 1.0) : (ha_branch_m = 3.0; 2.0)
    ha_branch_m * y
end
@traceable function ha_branch_again(x)
    k = 5.0
    y = x[1] > 0 ? (k = 2.0; 1.0) : 2.0
    k * y
end
@traceable ha_branch_function(x) = (ha_branch_double = x[1]; ha_branch_double > 0) ? ha_branch_double(x[1]) : 0.0
ha_branch_double(v) = 2v
@traceable function ha_branch_unset(x, v)
    if v === Val(:other)
        ha_branch_m = x[1]
    end
    ha_branch_m * x[1]
end
@traceable function ha_branch_before(x)
    y = x[1] * ha_branch_m
    ha_branch_m = 2.0
    y * ha_branch_m
end
# In a body with a loop: a name that is read after the expression or in a later pass, an
# argument, and a name of one expression alone, which keeps the arrays.
@traceable function ha_branch_loop(x)
    out = zeros(length(x))
    k = 5.0
    for i in eachindex(x)
        out[i] = 2x[i]
    end
    y = sum(x[1] > 0 ? (k = 2.0; out .* k) : out .* 3)
    (k * y) .* out
end
@traceable function ha_branch_pass(x)
    out = zeros(length(x))
    for i in eachindex(x)
        t = x .+ i
        out[i] = sum((ha_branch_m = x[i]; ha_branch_m > 0) ? ha_branch_m .* t : t .* 2.0)
    end
    out
end
@traceable function ha_branch_passes(x, s)
    out = zeros(length(x))
    for i in eachindex(x)
        out[i] = sum(x[i] > 2 ? (s = 2.0; x .* s) : x .* s)
    end
    out
end
@traceable function ha_branch_own(x)
    out = zeros(length(x))
    for i in eachindex(x)
        out[i] = 2x[i]
    end
    sum(x[1] > 0 ? (k = 2 .* out; k .+ 1) : out .* 3) .* out
end
@traceable ha_branch_each(x) = x[1] > 0 ? (k = 2 .* x; k .+ 1) : (k = 3 .* x; k .- 1)

const HA_BRANCH_CALLS = (
    :(ha_branch_condition(x)), :(ha_branch_array(x)), :(ha_branch_argument(x, 7.0)), :(ha_branch_chain(x)),
    :(ha_branch_operand(x)), :(ha_branch_later(x)), :(ha_branch_again(x)), :(ha_branch_function(x)),
    :(ha_branch_unset(x, Val(:one))), :(ha_branch_before(x)), :(ha_branch_loop(x)), :(ha_branch_pass(x)),
    :(ha_branch_passes(x, 3.0)), :(ha_branch_own(x)), :(ha_branch_each(x)),
    :((ha_branch_m = x[1]; ha_branch_m > 0) ? ha_branch_m .* x : x))
for (k, call) in pairs(HA_BRANCH_CALLS)
    @eval @kernel $(Symbol(:ha_branch_kernel_, k))(x::Vector{Float64}) = begin
        y = $call
    end
    @eval $(Symbol(:ha_branch_plain_, k))(x) = $call
end

@testset "a name that a branch sets" begin
    result(f, x) = try copy(f(x)) catch err; typeof(err) end
    inputs = ([0.5, 1.0], [-0.5, 3.0, 1.0], [2.5], [0.5, 1.0])
    @testset "$call" for (k, call) in pairs(HA_BRANCH_CALLS)
        f = getfield(@__MODULE__, Symbol(:ha_branch_plain_, k))
        kept = prepare_nonallocating(getfield(@__MODULE__, Symbol(:ha_branch_kernel_, k)), first(inputs))
        for x in inputs
            @test isequal(result(kept, x), result(f, x))
            @test typeof(result(kept, x)) === typeof(result(f, x))
        end
    end
    # Julia has no value for these, which is what the calls above compare.
    @test result(ha_branch_function, [0.5]) === MethodError
    @test result(x -> ha_branch_unset(x, Val(:one)), [0.5]) === result(ha_branch_before, [0.5]) === UndefVarError
    # Where no other part of the function reads the name, the arrays are reused.
    for spec in (ha_branch_kernel_14, ha_branch_kernel_15), x in ([0.5, 1.0], [-0.5, 1.0])
        @test ha_allocations(prepare_nonallocating(spec, x), (x,)) == 0
    end
end

# A name that a comprehension, the header of a loop or of a `let`, or another arm has too.
const ha_shared_length = 2
const HA_SHARED_NAMES = (
    # The variable of a comprehension is its own. In Julia, so is that of one inside of it.
    :(ha_shared_variable(x) = (y = x[1] > 0 ? (i = 2 .* x; i .+ 1) : x ./ 2; s = stack([i .* x for i in 1:3]); s[:, 1] .* y)) => true,
    :(ha_shared_nested(x) = (y = x[1] > 0 ? (w = 2 .* x; w .+ 1) : x; z = [sum([w * v for w in x]) for v in y]; z .* y)) => true,
    :(ha_shared_later(x) = (s = stack([i .* x for i in 1:3]); i = length(x); i .* s[:, 1])) => true,
    :(function ha_shared_loop(x)
        s = stack([i .* x for i in 1:3])
        out = zeros(length(x))
        for k in eachindex(x)
            out[k] = 2 * x[k]
        end
        i = length(x)
        i .* out .+ s[:, 1]
    end) => true,
    # An entry sets a name that has no value yet, one that has, and one that the next entry reads.
    :(ha_shared_entry(x) = (y = [begin d = v - 1.0; d * d end for v in x]; d = sum(y); d .* y)) => true,
    :(ha_shared_entry_set(x) = (t = x; s = stack([v > 0 ? (t = v .* x; t .+ 1) : x .+ v for v in x]); t .+ s[:, 1])) => false,
    :(ha_shared_entry_read(x) = (d = 0.0; y = [begin e = d; d = v; e + v end for v in x]; y .* d)) => false,
    # What a loop or a comprehension runs over, and the condition of a `while`, set names of the function.
    :(ha_shared_list(x) = (k = x; y = [2v for v in (x[1] > 0 ? (k = 3 .* x; k) : x)]; y .* k)) => false,
    :(function ha_shared_range(x)
        out = zeros(length(x))
        for k in (x[1] > 0 ? (ha_branch_m = 1; 1:ha_branch_m) : 1:min(ha_branch_m, 1))
            out[k] = 2 * x[k]
        end
        out .+ x
    end) => false,
    :(function ha_shared_while(x)
        out = zeros(5)
        k = 0
        while k < 2 ? (ha_branch_m = 2.0; true) : (k < 4 ? ha_branch_m > 5 : false)
            k += 1
            out[k] = 2 * k
        end
        out .+ sum(x)
    end) => false,
    # The first value in the header of a `let` belongs to the function, a later one to the `let`.
    :(function ha_shared_let(x)
        out = zeros(length(x))
        for k in eachindex(x)
            out[k] = 2 * x[k]
        end
        y = let a = (ha_branch_m = 2.0; ha_branch_m * x[1])
            (a + ha_branch_m) .* out
        end
        y .* ha_branch_m
    end) => true,
    :(function ha_shared_let_second(x)
        out = zeros(length(x))
        for k in eachindex(x)
            out[k] = 2 * x[k]
        end
        y = let a = 2.0, b = (ha_branch_m = 3.0; ha_branch_m * a)
            (b + ha_branch_m) .* out
        end
        y .* ha_branch_m
    end) => true,
    # An earlier value of the header reads what the module calls by that name.
    :(ha_shared_let_reads(x) = (y = let a = ha_branch_m * x[1], b = (ha_branch_m = 3.0; ha_branch_m * a)
        b .* x
    end; y .* 2)) => true,
    :(function ha_shared_let_reads_loop(x)
        out = zeros(length(x))
        let a = 2.0, c = ha_branch_m * a, b = (ha_branch_m = 3.0; ha_branch_m * c)
            for k in eachindex(x)
                out[k] = b * x[k]
            end
        end
        out .* ha_branch_m
    end) => true,
    # What a loop's body sets is gone after the loop, and apart from that of another loop.
    :(function ha_shared_after_loop(x)
        out = zeros(length(x))
        for k in eachindex(x)
            ha_branch_m = x[k]
            out[k] = 2 * ha_branch_m
        end
        out[1] = ha_branch_m
        out
    end) => true,
    :(function ha_shared_two_loops(x)
        out = zeros(length(x))
        for k in eachindex(x)
            t = x[k]
            out[k] = 2t
        end
        for k in eachindex(x)
            t = 3 * x[k]
            out[k] += t
        end
        out
    end) => true,
    # Only one of two `let`s sets the name before it reads it.
    :(function ha_shared_two_lets(x)
        out = zeros(length(x))
        let b = 1.0
            ha_branch_m = 3.0
            out[1] = ha_branch_m * b
        end
        let a = ha_branch_m * x[2]
            ha_branch_m = 4.0
            out[2] = ha_branch_m * a
        end
        out
    end) => false,
    :(function ha_shared_let_in_loop(x)
        out = zeros(length(x))
        for k in eachindex(x)
            let ha_branch_m = ha_branch_m * x[k]
                out[k] = 2 * ha_branch_m
            end
        end
        out
    end) => false,
    # The size of the array, the condition of a filter and the value of an entry read the
    # module's constant, which a loop has as a name of its own.
    :(function ha_shared_size(x)
        out = zeros(ha_shared_length)
        for k in eachindex(x)
            ha_shared_length = x[k]
            out[k] = 2 * ha_shared_length
        end
        out
    end) => false,
    :(function ha_shared_filter(x)
        out = zeros(length(x))
        for k in eachindex(x)
            ha_branch_m = x[k]
            out[k] = 2 * ha_branch_m
        end
        out[1] = sum(x[j] * j for j in 1:2 if j < ha_branch_m)
        out
    end) => false,
    :(ha_shared_entry_value(x) = [begin
        r = 0.0
        for j in 1:2
            ha_branch_m = x[j]
            r += ha_branch_m
        end
        r * ha_branch_m
    end for k in 1:3]) => false,
    # A `let` in an entry has a variable with the name of one of the helper.
    :(ha_shared_entry_let_later(x) = (s = stack([let d = v; d .* x end for v in x]); d = 2.0; s[:, 1] .* d)) => true,
    :(ha_shared_entry_let(x) = (d = 2.0; s = stack([let d = v; d .* x end for v in x]); s[:, 1] .* d)) => true,
    # Two arms that each set two names at once.
    :(function ha_shared_arm_pairs(x)
        out = zeros(length(x))
        for k in eachindex(x)
            out[k] = 2 * x[k]
        end
        a = sum(x[1] > 0 ? ((t, u) = (2.0, 3.0); (t * u) .* out) : out)
        b = sum(x[end] > 0 ? ((t, u) = (4.0, 5.0); (t * u) .* out) : out)
        out .* (a + b)
    end) => true,
    # Two arms that each set the name for themselves, and one inside an arm that reads it after.
    :(function ha_shared_arms(x)
        out = zeros(length(x))
        for k in eachindex(x)
            out[k] = 2 * x[k]
        end
        a = sum(x[1] > 0 ? (t = 2 .* out; t .+ 1) : out)
        b = sum(x[end] > 0 ? (t = 3 .* out; t .+ 1) : out)
        out .* (a + b)
    end) => true,
    :(function ha_shared_inner_arm(x)
        out, z = zeros(length(x)), 0.0
        for k in eachindex(x)
            out[k] = 2 * x[k]
        end
        if x[end] > 0
            t = 2 .* out
            a = sum(x[1] > 0 ? (t = 3 .* out; t .+ 1) : out)
            z = a + sum(t)
        end
        out .* z
    end) => false)
for (definition, _) in HA_SHARED_NAMES
    name = definition.args[1].args[1]
    @eval @traceable $definition
    @eval @kernel $(Symbol(name, :_kernel))(x::Vector{Float64}) = begin
        y = $name(x)
    end
end

@testset "a name that other code of a helper has too" begin
    result(f, x) = try copy(f(x)) catch err; typeof(err) end
    inputs = ([0.5, 1.0], [-0.5, 3.0], [2.5, 0.5], [0.5, 1.0])
    @testset "$(definition.args[1].args[1])" for (definition, kept) in HA_SHARED_NAMES
        name = definition.args[1].args[1]
        f, k = getfield(@__MODULE__, name), getfield(@__MODULE__, Symbol(name, :_kernel))
        program = prepare_nonallocating(k, first(inputs))
        for x in inputs
            @test isequal(result(program, x), result(f, x))
        end
        kept && @test all(x -> ha_allocations(prepare_nonallocating(k, x), (x,)) == 0, inputs)
    end
end

# A product that is no plain array: its second call has the first result to fill.
@traceable ha_symmetric_scaled(A, x) = (2.0 * LinearAlgebra.Symmetric(A, :L)) * x
@traceable ha_symmetric_right(A, x) = (LinearAlgebra.Symmetric(A) * 2.0) * x
@traceable ha_hermitian_scaled(A, x) = (2.0 * LinearAlgebra.Hermitian(A, :U)) * x
for name in (:ha_symmetric_scaled, :ha_symmetric_right, :ha_hermitian_scaled)
    @eval @kernel $(Symbol(name, :_kernel))(A::Matrix{Float64}, x::Vector{Float64}) = begin
        y = $name(A, x)
    end
end
@testset "a symmetric matrix times a number" begin
    for (f, k) in ((ha_symmetric_scaled, ha_symmetric_scaled_kernel), (ha_symmetric_right, ha_symmetric_right_kernel),
                   (ha_hermitian_scaled, ha_hermitian_scaled_kernel))
        A, x = [4.0 9.0; 0.5 3.0], [1.0, 2.0]
        program = prepare_nonallocating(k, A, x)
        for _ in 1:3
            @test program(A, x) == f(A, x)
            A, x = A .+ 1, x ./ 2
        end
    end
end

# --- an argument `Val(2)` -----------------------------------------------------

@traceable function ha_val_two(x, s, ::Val{2})
    out = zeros(length(x))
    for i in 1:length(x)
        out[i] = x[i] * s
    end
    out
end
@traceable function ha_val_number(x, s, ::Val{N}) where {N}
    out = zeros(length(x))
    for i in 1:length(x)
        out[i] = x[i] * s + N
    end
    out
end
# Another method for each value.
@traceable function ha_val_method(x, s, ::Val{:add})
    out = zeros(length(x))
    for i in 1:length(x)
        out[i] = x[i] + s
    end
    out
end
@traceable function ha_val_method(x, s, ::Val{:subtract})
    out = zeros(length(x))
    for i in 1:length(x)
        out[i] = x[i] - s
    end
    out
end
@traceable ha_val_call(x, s) = ha_val_two(x, s, Val(2))
@traceable ha_val_typed(x, s) = ha_val_two(x, s, Val{2}())
@traceable ha_val_qualified(x, s) = ha_val_two(x, s, Base.Val(2))
@traceable function ha_val_local(x, s)
    v = Val(2)
    ha_val_two(x, s, v)
end
@traceable ha_val_literals(x, s) =
    ha_val_number(x, s, Val(-3)) .+ ha_val_number(x, s, Val(true)) .+ ha_val_number(x, s, Val{4}())
@traceable ha_val_methods(x, s) =
    ha_val_method(x, s, Val(:add)) .* ha_val_method(x, s, Val{:subtract}())
@traceable function ha_val_loop(x, s)
    out = zeros(length(x))
    for _ in 1:3
        out .+= ha_val_two(x, s, Val(2))
    end
    out
end
for helper in (:call, :typed, :qualified, :local, :literals, :methods, :loop)
    @eval @kernel $(Symbol(:ha_val_, helper, :_kernel))(x::Vector{Float64}, s::Float64) = begin
        y = $(Symbol(:ha_val_, helper))(x, s)
    end
end
@kernel ha_val_kernel(x::Vector{Float64}, s::Float64) = begin
    y = ha_val_two(x, s, Val(2))
    score = sum(abs2, y)
end
@kernel ha_val_typed_line_kernel(x::Vector{Float64}, s::Float64) = begin
    y = ha_val_two(x, s, Val{2}())
end
@kernel ha_val_line_kernel(x::Vector{Float64}, s::Float64) = begin
    v = Val(2)
    y = ha_val_two(x, s, v)
end
# A number that only the call knows, and a `Val` that is not Julia's.
@traceable ha_val_runtime(x, s, n) = ha_val_number(x, s, Val(n))
@kernel ha_val_runtime_kernel(x::Vector{Float64}, s::Float64, n::Int) = begin
    y = ha_val_runtime(x, s, n)
end
@traceable ha_val_hidden(x, s, Val) = ha_val_number(x, s, Val(2))
ha_val_five(_) = Base.Val(5)
@kernel ha_val_hidden_kernel(x::Vector{Float64}, s::Float64) = begin
    y = ha_val_hidden(x, s, ha_val_five)
end
# A `Val` that the source passes to a dotted call is read by a `Diagonal`, and by a method
# of `broadcasted`.
ha_val_times(x, ::Val{N}) where {N} = N * x
@kernel ha_val_diagonal_kernel(D::Diagonal{Float64,Vector{Float64}}) = begin
    y = ha_val_times.(D, Val(2))
end
ha_val_dotted(x, ::Val) = x
Base.Broadcast.broadcasted(::typeof(ha_val_dotted), x::Vector{Float64}, ::Val{N}) where {N} = x .+ 100N
@kernel ha_val_dotted_kernel(x::Vector{Float64}) = begin
    y = ha_val_dotted.(x, Val(2))
end

@testset "a helper called with `Val` of a literal" begin
    x = [1.0, -2.0, 4.0]
    by_call = ((ha_val_kernel, ha_val_call), (ha_val_typed_line_kernel, ha_val_call),
               (ha_val_line_kernel, ha_val_call),
               (ha_val_call_kernel, ha_val_call), (ha_val_typed_kernel, ha_val_typed),
               (ha_val_qualified_kernel, ha_val_qualified), (ha_val_local_kernel, ha_val_local),
               (ha_val_literals_kernel, ha_val_literals), (ha_val_methods_kernel, ha_val_methods),
               (ha_val_loop_kernel, ha_val_loop))
    @testset "$(nameof(f)) $k" for (k, (spec, f)) in pairs(by_call)
        kept = prepare_nonallocating(prepare(spec; want = :y), x, 0.5)
        for v in (x, collect(0.1:0.1:0.9), Float64[], x)
            @test isequal(kept(v, 0.5), f(v, 0.5))
            @test ha_allocations(kept, (v, 0.5)) == 0
        end
        @test ha_buffers(kept) > 0
    end
    kept = @test_logs (:warn, r"not type stable") match_mode = :any prepare_nonallocating(ha_val_runtime_kernel, x, 0.5, 3)
    @test (kept(x, 0.5, 3), kept(x, 0.5, 7)) == (ha_val_runtime(x, 0.5, 3), ha_val_runtime(x, 0.5, 7))
    kept = prepare_nonallocating(ha_val_hidden_kernel, x, 0.5)
    @test kept(x, 0.5) == 0.5 .* x .+ 5
    D = Diagonal(x)
    @test prepare_nonallocating(ha_val_diagonal_kernel, D)(D) isa Diagonal
    @test prepare_nonallocating(ha_val_diagonal_kernel, D)(D) == Diagonal(2x)
    @test prepare_nonallocating(ha_val_dotted_kernel, x)(x) == x .+ 200

    plain = prepare(ha_val_kernel; want = :score)
    expected = prepare_ad(plain, HA_BACKEND, x, 0.5; active = :x)
    actual = prepare_ad(prepare_nonallocating(plain, x, 0.5), HA_BACKEND, x, 0.5; active = :x)
    for v in (x, collect(0.1:0.1:0.9), x)
        grad, reference = similar(v), similar(v)
        value, _ = ad_value_and_gradient!(actual, grad, v, 0.5)
        oracle, _ = ad_value_and_gradient!(expected, reference, v, 0.5)
        @test value == oracle
        @test grad ≈ reference ≈ 0.5 .* v
    end
end

# Two methods that are ambiguous for a whole number, called with an argument of any type.
@traceable ha_method_ambiguous(x, y::Int) = 1.0
ha_method_ambiguous(x::Int, y) = 2.0
@kernel ha_method_ambiguous_kernel(v) = begin
    y = ha_method_ambiguous(v, 1)
end
# A record of three entries, as the FourierTools extension writes it.
ha_method_short(x) = 2 .* x
ReactiveKernels._traceable_source(::Type{typeof(ha_method_short)}, ::Type{<:AbstractVector}) =
    ((:x,), :(2 .* x), @__MODULE__)
@kernel ha_method_short_kernel(x::Vector{Float64}) = begin
    y = ha_method_short(x)
end

@testset "two methods for a value, and a short record" begin
    x = [2.0, 3.0]
    kept = prepare_nonallocating(ha_method_ambiguous_kernel)
    @test kept(1.0) === 1.0
    @test_throws MethodError kept(1)
    @test prepare_nonallocating(ha_method_short_kernel)(x) == 2 .* x
end

# --- helpers that run as written ---------------------------------------------

@traceable function ha_declared_loop(x)::Vector{Float32}
    out = zeros(length(x))
    for i in 1:length(x)
        out[i] = x[i] / 3
    end
    out
end
@traceable ha_declared_dotted(x)::Vector{Float32} = x ./ 3
@traceable ha_declared_inside(x) = 3 .* ha_declared_loop(x)
@traceable function ha_default_scaled(x, n = length(x))
    out = zeros(n)
    for i in 1:n
        out[i] = n * x[i]
    end
    out
end
@traceable ha_default_inside(x) = ha_default_scaled(x) .+ ha_default_scaled(x, 1)
for helper in (:declared_loop, :declared_dotted, :declared_inside, :default_scaled, :default_inside)
    @eval @kernel $(Symbol(:ha_, helper, :_kernel))(x::Vector{Float64}) = begin
        y = $(Symbol(:ha_, helper))(x)
    end
end

@testset "a helper with a declared result type or a default argument" begin
    for (spec, f) in ((ha_declared_loop_kernel, ha_declared_loop), (ha_declared_dotted_kernel, ha_declared_dotted),
                      (ha_declared_inside_kernel, ha_declared_inside), (ha_default_scaled_kernel, ha_default_scaled),
                      (ha_default_inside_kernel, ha_default_inside))
        kept = prepare_nonallocating(spec, [1.0, 2.0, 4.0])
        for x in ([1.0, 2.0, 4.0], [3.0, 5.0], [1.0, 2.0, 4.0])
            @test kept(x) ≈ f(x)
            @test typeof(kept(x)) === typeof(f(x))
        end
    end
end
