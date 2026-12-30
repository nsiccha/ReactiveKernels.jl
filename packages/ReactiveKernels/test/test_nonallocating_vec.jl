module NonallocatingVecTests
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme
include(joinpath(@__DIR__, "fixtures", "enzyme_new_lengths.jl"))

nodes(x, f) = x isa Expr ? f(x) + sum(y -> nodes(y, f), x.args; init = 0) : 0
columns(k) = nodes(code_expr(k), x -> Meta.isexpr(x, :call) &&
    first(x.args) == GlobalRef(ReactiveKernels, :_LinearColumn))
grad_bytes(r, g, x, ids) = (ad_value_and_gradient!(r, g, x, ids);
                           @allocated ad_value_and_gradient!(r, g, x, ids))

@testset "linear reads through concatenation, gather and broadcast" begin
    spec = @kernel gathered_totals(x::Matrix{Float64}, ids::Matrix{Int}) = begin
        squares = x .* x
        totals = vec(sum(vcat(vec(squares), -0.5)[ids]; dims = 2)) .+ 0.25
        score = sum(abs2, totals)
    end
    have = (:x, :ids)
    k = prepare_nonallocating(spec; have, want = :score)
    @test columns(k) == 2
    backend = AutoEnzyme(mode = Enzyme.Reverse)
    x = [1.0 2.0 3.0; -1.0 0.5 -0.25]
    ids = [1 7 3; 4 4 6; 2 1 7]
    r = prepare_ad(k, backend, x, ids; active = :x, type_stability = :error,
                   type_stability_level = :all)
    for (a, ii) in ((x, ids), (x .+ 0.5, reverse(ids)), (x, ids),
                    (ones(1, 1), fill(1, 1, 1)), (zeros(0, 3), ones(Int, 2, 2)),
                    (x, zeros(Int, 3, 0)), (x, zeros(Int, 0, 4)))
        totals = vec(sum(vcat(vec(a .* a), -0.5)[ii]; dims = 2)) .+ 0.25
        ref = zeros(size(a))
        for j in axes(ii, 2), i in axes(ii, 1)
            p = ii[i, j]
            p <= length(a) && (ref[p] += 4 * a[p] * totals[i])
        end
        @test k(a, ii) == sum(abs2, totals)
        k(a .+ 1, ii)
        g = similar(a)
        result = try
            ad_value_and_gradient!(r, g, a, ii)
        catch err
            # The first broadcast squares a. The other shifts one total per row.
            if size(a) != size(x)
                mark_changed_axes(err, "gathered_totals squares", size(x), size(a)) || rethrow()
            else
                mark_changed_axes(err, "gathered_totals totals", (size(ids, 1),), (size(ii, 1),)) || rethrow()
            end
            continue
        end
        value, _ = result
        @test value == sum(abs2, totals)
        @test g == ref
        if size(a) == size(x) && size(ii) == size(ids)
            @test grad_bytes(r, g, a, ii) == 0
            @test g == ref
        end
    end
    for p in (0, length(x) + 2)
        @test_throws BoundsError k(x, fill(p, size(ids)))
    end
    small = prepare_nonallocating(spec, x; have, want = :score, bound = (; ids))
    large = prepare_nonallocating(spec, x; have, want = :score,
                                  bound = (; ids = repeat(ids, 20, 10)))
    @test columns(small) == columns(large) == 2
    @test nodes(code_expr(small), _ -> 1) == nodes(code_expr(large), _ -> 1)
end

square_shift(z) = z * z + z

@testset "a linear read beside a nested broadcast over a temporary" begin
    # Both the owned matrix and the gathered sibling depend on the active
    # input, so reverse must accumulate into the same gradient through both.
    spec = @kernel scaled_entries(x::Matrix{Float64}, ids::Vector{Int}) = begin
        terms = vec(x .* x) .* exp.(cos.(x[1, ids]))
        score = sum(terms)
    end
    x = [0.2 -1.0; 1.5 0.1]
    ids = [2, 1, 1, 2]
    have = (:x, :ids)
    k = prepare_nonallocating(spec; have, want = :score)
    @test columns(k) == 1
    r = prepare_ad(k, AutoEnzyme(mode = Enzyme.Reverse), x, ids; active = :x,
                   type_stability = :error, type_stability_level = :all)
    for (a, ii) in ((x, ids), (-x, reverse(ids)), (x, [1]),
                    (zeros(1, 0), Int[]), (x, ids))
        g = similar(a)
        weight = exp.(cos.(a[1, ii]))
        expected = sum(vec(a .* a) .* weight)
        ref = reshape(2 .* vec(a) .* weight, size(a))
        for i in eachindex(a)
            j = ii[mod1(i, length(ii))]
            t = a[1, j]
            ref[1, j] -= a[i]^2 * exp(cos(t)) * sin(t)
        end
        @test k(a, ii) ≈ expected
        value, dest = ad_value_and_gradient!(r, g, a, ii)
        @test value ≈ expected
        @test dest === g
        @test g ≈ ref
    end
    @test grad_bytes(r, similar(x), x, ids) == 0
    @test_throws DimensionMismatch k(x, [1, 2])
    @test_throws BoundsError k(x, [1, 3, 1, 1])
    small = prepare_nonallocating(spec, x; have, want = :score, bound = (; ids))
    large = prepare_nonallocating(spec, repeat(x, 8, 1); have, want = :score,
                                  bound = (; ids = repeat(ids, 8)))
    @test columns(small) == columns(large) == 1
    @test nodes(code_expr(small), _ -> 1) == nodes(code_expr(large), _ -> 1)

    # A user function in the sibling broadcast keeps ordinary dispatch.
    custom = @kernel shifted_entries(x::Matrix{Float64}, w::Vector{Float64}) = begin
        terms = vec(x .* x) .* square_shift.(w)
    end
    c = prepare_nonallocating(custom; have = (:x, :w), want = :terms)
    @test columns(c) == 0
    @test c(x, x[1, ids]) == vec(x .* x) .* square_shift.(x[1, ids])
end

@testset "vec identity and storage" begin
    spec = @kernel matrix_and_vector(x::Matrix{Float64}) = begin
        a = x .* x
        v = vec(a)
        w = vcat(v, 1.0)
    end
    k = prepare_nonallocating(spec; have = :x, want = (:a, :v, :w))
    x = [1.0 2.0; 3.0 4.0]
    a, v, w = k(x)
    @test v isa Vector{Float64}
    @test Base.mightalias(v, a)
    @test !Base.mightalias(w, a)
    @test w == vcat(vec(x .* x), 1.0)
    @test columns(k) == 0

    # A matrix beside the vector selects matrix concatenation. A vec of a
    # caller's own matrix has no owned slot. Both keep Base's vector.
    mixed = @kernel mixed_columns(x::Matrix{Float64}, y::Matrix{Float64}) = begin
        out = vcat(vec(x .* x), y)
        other = vcat(vec(x), 2.0)
    end
    m = prepare_nonallocating(mixed; have = (:x, :y), want = (:out, :other))
    y = ones(2, 1)
    out, other = m(x, y)
    @test out == vcat(vec(x .* x), y)
    @test other == vcat(vec(x), 2.0)
    @test columns(m) == 0
    @test_throws DimensionMismatch m(x, ones(2, 2))

    add = @kernel add_columns(x::Matrix{Float64}, y::Vector{Float64}) = begin
        out = y .+ vec(x .* x)
    end
    b = prepare_nonallocating(add; have = (:x, :y), want = :out)
    @test columns(b) == 1
    @test b(x, [0.5]) == vec(x .* x) .+ 0.5
    @test b(x, vec(x)) == vec(x) .+ vec(x .* x)
    @test_throws DimensionMismatch b(x, ones(2))

    # A destination alias must still force a fresh concatenation.
    column = ReactiveKernels._LinearColumn(x)
    dest = vec(x)
    @test Base.mightalias(column, dest)
    op = ReactiveKernels._ConcatenateStep(vcat)
    result = MutatingFunctions.apply!!(dest, op, column, Float64[])
    @test result == dest
    @test !Base.mightalias(result, x)
end

# The result includes a tuple. Discard it inside the specialized call so the
# allocation check measures only the work writing the caller's gradient.
function discard_gradient!(r::R, g::G, args::A) where {R,G,A}
    ad_value_and_gradient!(r, g, args...)
    nothing
end
function check_gradient(k, r, args, value, derivative; row_weight_size = nothing)
    saved = deepcopy(args)
    @test k(args...) ≈ value atol=1e-12
    g = fill(NaN, size(first(args)))
    for _ in 1:3
        pair = try
            ad_value_and_gradient!(r, g, args...)
        catch err
            row_weight_size !== nothing &&
                mark_changed_axes(err, "row_weight", row_weight_size, size(first(args))) || rethrow()
            @test args == saved
            return
        end
        v, result = pair
        @test v ≈ value atol=1e-12
        @test result === g
        @test g ≈ derivative
    end
    discard_gradient!(r, g, args)
    @test (@allocated discard_gradient!(r, g, args)) == 0
    @test g ≈ derivative
    @test args == saved
end

@testset "a single vec reader survives binding its broadcast sibling" begin
    spec = @kernel scaled_squares(x::Matrix{Float64}, w::Matrix{Float64}, ids::Vector{Int}) = begin
        terms = vec(x .* x) .* sin.(cos.(w[1, ids]))
        score = sum(terms)
    end
    have = (:x, :w, :ids)
    x = [0.2 -1.0; 1.5 0.1]
    w = [0.3 -0.5; -0.4 0.1]
    ids = [2, 1, 1, 2]
    backend = AutoEnzyme(mode = Enzyme.Reverse)
    live = prepare_nonallocating(spec; have, want = :score)
    r = prepare_ad(live, backend, x, w, ids; active = :x, type_stability = :error)
    @test columns(live) == 1
    sizes = Int[]
    for (a, b, j) in ((x, w, ids), (-x, -2w, [1, 2, 1, 1]),
                       (repeat(x, 8, 1), w, repeat(ids, 8)), (zeros(0, 2), w, Int[]))
        saved = (copy(b), copy(j))
        k = prepare_nonallocating(spec, a; have, want = :score, bound = (; w = b, ids = j))
        @test columns(k) == 1
        push!(sizes, nodes(code_expr(k), _ -> 1))
        bound = prepare_ad(k, backend, a; active = :x, type_stability = :error)
        weights = sin.(cos.(b[1, j]))
        for y in (a, a .+ 0.25)
            value = sum(vec(y .* y) .* weights)
            derivative = 2 .* y .* reshape(weights, size(y))
            check_gradient(k, bound, (y,), value, derivative)
            @test (b, j) == saved
            check_gradient(live, r, (y, b, j), value, derivative)
        end
    end
    @test allequal(sizes)
    @test_throws DimensionMismatch live(x, w, [1, 2])
end

# A reader may see the actual vector, including when a second use is an
# otherwise eligible broadcast.
kind(::Vector) = 1
kind(::AbstractVector) = 2
@testset "a named vec stays a vector at observable boundaries" begin
    spec = @kernel visible_column(x::Matrix{Float64}, y::Vector{Float64}) = begin
        squares = x .* x
        column = vec(squares)
        values = column .* y
        tag = kind(column)
    end
    x = [0.2 -1.0; 1.5 0.1]
    y = [2.0]
    k = prepare_nonallocating(spec; have = (:x, :y), want = (:squares, :column, :values, :tag))
    a, v, out, tag = k(x, y)
    @test v isa Vector{Float64} && Base.mightalias(v, a)
    @test tag == 1
    @test columns(k) == 0
    @test out == vec(x .* x) .* y
end

# The arms of `terms = if … end` hold steps like those of a branch that stands alone.
# `Vararg{Any,N}`: with `args...` alone the number that `k` returns is boxed, 16 bytes.
bytes(k::F, args::Vararg{Any,N}) where {F,N} = (k(args...); k(args...); @allocated k(args...))
# Outside the set, which has a variable `column` of its own: an arm that assigns `column` would share it.
@kernel chosen_totals(x::Matrix{Float64}, y::Vector{Float64}, n::Int) = begin
    terms = if n == 0
        2.0 .* y
    else
        vec(sum(x .* x; dims = 1)) .* sin.(y)
    end
    score::Float64 = sum(terms)
end
@kernel chosen_pair(x::Matrix{Float64}, y::Vector{Float64}, n::Int) = begin
    (terms, column) = if n == 0
        (2.0 .* y, 3.0 .* y)
    else
        column = vec(sum(x .* x; dims = 1))
        (column .* sin.(y), column)
    end
    score::Float64 = sum(terms) + kind(column) * sum(column)
end
@testset "a vec in a branch that gives a value keeps its header" begin
    x, y = [0.2 -1.0 0.3; 1.5 0.1 2.0], [0.4, -2.0, 1.0]
    totals(x) = [sum(abs2, x[:, j]) for j in axes(x, 2)]
    for (spec, chosen, other) in ((chosen_totals, (x, y) -> sum(totals(x) .* sin.(y)), y -> 2 * sum(y)),
                                  (chosen_pair, (x, y) -> sum(totals(x) .* sin.(y)) + sum(totals(x)), y -> 5 * sum(y)))
        k = prepare_nonallocating(spec, x, y, 1; have = (:x, :y, :n), want = :score)
        # Other entries, the other arm, other sizes, no entries, and the first ones again.
        for (a, b) in ((x, y), (-3 .* x, y), (ones(4, 5), collect(1.0:5)), (zeros(0, 2), ones(2)), (zeros(2, 0), Float64[]), (x, y))
            @test k(a, b, 1) ≈ chosen(a, b) atol = 1e-14
            @test k(a, b, 0) ≈ other(b) atol = 1e-14
            @test bytes(k, a, b, 1) == 0
            @test bytes(k, a, b, 0) == 0
        end
    end
    # Enzyme's gradient through the arm that keeps the header, and through the other one.
    k = prepare_nonallocating(chosen_totals; have = (:x, :y, :n), want = :score)
    r = prepare_ad(k, AutoEnzyme(mode = Enzyme.Reverse), x, y, 1; active = :x, type_stability = :error)
    g = similar(x)
    for a in (x, -3 .* x, x)
        check_gradient(k, r, (a, y, 1), sum(totals(a) .* sin.(y)), 2 .* a .* sin.(y)')
        value, slope = ad_value_and_gradient!(r, fill!(g, NaN), a, y, 0)
        @test value ≈ 2 * sum(y) atol = 1e-14
        @test slope == zero(a)
        # `2.0 .* y` does not read `x`, so Enzyme's kernel makes its array anew, and one for the slopes.
        @test_broken @allocated(discard_gradient!(r, g, (a, y, 0))) == 0
        check_gradient(k, r, (a, y, 1), sum(totals(a) .* sin.(y)), 2 .* a .* sin.(y)')
    end
    # What the kernel gave before stays a vector over its own storage.
    k = prepare_nonallocating(chosen_pair; have = (:x, :y, :n), want = (:terms, :column))
    terms, column = k(x, y, 1)
    @test column isa Vector{Float64} && column ≈ totals(x) && terms ≈ totals(x) .* sin.(y)
    @test last(k(2 .* x, y, 1)) ≈ 4 .* totals(x)
end

@testset "a runtime gather reads inactive inputs on every gradient" begin
    spec = @kernel row_weight(x::Vector{Float64}, w::Matrix{Float64}, ids::Vector{Int}) = begin
        terms = x .* w[1, ids]
        score = sum(terms)
    end
    have = (:x, :w, :ids)
    k = prepare_nonallocating(spec; have, want = :score)
    x = [0.2, 1.5, -1.0, 0.1]
    w = [0.3 -0.5; -0.4 0.1]
    ids = [2, 1, 1, 2]
    backend = AutoEnzyme(mode = Enzyme.Reverse)
    r = prepare_ad(k, backend, x, w, ids; active = :x, type_stability = :error)
    for (a, b, j) in ((x, w, ids), (x .+ 0.5, -w, [1, 2, 1, 1]),
                       (ones(3), ones(1, 4), [4, 1, 4]), (Float64[], w, Int[]), (x, w, ids))
        weights = b[1, j]
        check_gradient(k, r, (a, b, j), sum(a .* weights), weights; row_weight_size = size(x))
    end
    check_gradient(k, r, (x, w, [2]), sum(x .* w[1, 2]), fill(w[1, 2], length(x)))
    # Change the contents of the same inactive arguments used to prepare r.
    w[1, 1] = 2.0
    reverse!(ids, 1, 2)
    weights = w[1, ids]
    check_gradient(k, r, (x, w, ids), sum(x .* weights), weights)
    fixed = prepare_nonallocating(spec, x; have, want = :score, bound = (; w, ids))
    bound = prepare_ad(fixed, backend, x; active = :x, type_stability = :error)
    check_gradient(fixed, bound, (x,), sum(x .* weights), weights)

    # In the program Enzyme sees, the gather owns no differentiable slot.
    # Its index checks must still precede the broadcast's shape check.
    f, slots, constants, ops, _, _ = ReactiveKernels._ad_na_program(k, 1, (x, w, ids))
    gather = only(findall(op -> op isa ReactiveKernels._GatherStep, ops))
    @test slots[gather] === nothing
    driver = ReactiveKernels._ad_na_cache_driver(k.cache_apply)
    @test_throws BoundsError f(constants, ops, slots, driver, x, w, [0, 1])
    @test_throws BoundsError f(constants, ops, slots, driver, x, zeros(0, 2), ids)
    @test_throws DimensionMismatch f(constants, ops, slots, driver, x, w, [1, 2])
    @test_throws BoundsError k(x, w, [1, 1, 3, 2])
    @test_throws DimensionMismatch k(x, w, [1, 2])

    # A repeated index in a differentiable source gathers two contributions.
    rw = prepare_ad(k, backend, x, w, ids; active = :w)
    gw = similar(w)
    v, _ = ad_value_and_gradient!(rw, gw, x, w, ids)
    @test v ≈ sum(x .* w[1, ids]) atol=1e-12
    @test gw ≈ [x[1]+x[3] x[2]+x[4]; 0.0 0.0]
end

# A custom broadcast constructor can distinguish a gather from a view.
weighted(x, y) = x * y
Base.Broadcast.broadcasted(::typeof(weighted), x::Vector, y::AbstractVector) =
    Base.Broadcast.broadcasted(y isa Vector ? (*) : (+), x, y)
@testset "an observable inactive gather keeps vector dispatch" begin
    spec = @kernel custom_row(x::Vector{Float64}, w::Matrix{Float64}, ids::Vector{Int}) = begin
        terms = weighted.(x, w[1, ids])
        score = sum(terms)
    end
    x, w, ids = [2.0, 3.0], [1.0 4.0], [2, 1]
    k = prepare_nonallocating(spec; have = (:x, :w, :ids), want = :score)
    r = prepare_ad(k, AutoEnzyme(mode = Enzyme.Reverse), x, w, ids; active = :x)
    g = similar(x)
    v, _ = ad_value_and_gradient!(r, g, x, w, ids)
    @test v == k(x, w, ids) == 11.0
    @test g == [4.0, 1.0]
end
end
