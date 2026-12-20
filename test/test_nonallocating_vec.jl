module NonallocatingVecTests
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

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
        value, _ = ad_value_and_gradient!(r, g, a, ii)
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
function check_gradient(k, r, args, value, derivative)
    saved = deepcopy(args)
    @test k(args...) ≈ value atol=1e-12
    g = fill(NaN, size(first(args)))
    for _ in 1:3
        v, result = ad_value_and_gradient!(r, g, args...)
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
        end
    end
    @test allequal(sizes)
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
end
