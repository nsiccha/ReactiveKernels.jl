import ReactiveKernelsJAX
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, LinearAlgebra, Test
using Random: Xoshiro, randn!
import Enzyme

module NestedProductFixture
using ReactiveKernels
@kernel row_product(A, x) = begin
    v = ((A * x) ./ 2) .+ vec(transpose(x ./ 2) * A)
    loss = sum(abs2.(v))
end
@kernel inline_product(x, A, s, t) = begin
    z = (A * (x .* s) .+ A * x) .* t
    terms = plate(z) do v
        abs2(v)
    end
    total = sum(terms)
end
@kernel named_product(x, A, s, t) = begin
    scaled = A * (x .* s)
    direct = A * x
    z = (scaled .+ direct) .* t
    terms = plate(z) do v
        abs2(v)
    end
    total = sum(terms)
end
@kernel guarded_product(x, A, s, t, take) = begin
    z = t .* (take ? A * (x .* s) : A * x[1:1])
    terms = plate(z) do v
        abs2(v)
    end
    total = sum(terms)
end
end

# Count syntax, not the printed lengths of names or values in the tables.
# This measures RK emission; Julia may specialize its executable afterwards.
nested_product_nodes(ex) = ex isa Expr ? 1 + sum(nested_product_nodes, ex.args; init=0) : 0
function nested_product_reference(A, x, s, t)
    setprecision(BigFloat, 256) do
        total = BigFloat(0)
        for column in axes(x, 2), row in axes(A, 1)
            scaled = BigFloat(0)
            direct = BigFloat(0)
            for inner in axes(A, 2)
                a, b = BigFloat(A[row, inner]), BigFloat(x[inner, column])
                scaled += a * b * BigFloat(s[inner])
                direct += a * b
            end
            total += ((scaled + direct) * BigFloat(t[row]))^2
        end
        total
    end
end
function row_product_bytes(k, A, x)
    k(A, x)
    @allocated k(A, x)
end

@testset "a dense row product reuses its vector and preserves Julia arithmetic" begin
    spec = NestedProductFixture.row_product
    ordinary = prepare(spec; have=(:A, :x), want=:v)
    A = Matrix(SymTridiagonal(ones(8), fill(0.08, 7)))
    x = zeros(8)
    k = prepare_nonallocating(ordinary, A, x)
    result = k(A, x)
    rng = Xoshiro(9)
    for _ in 1:100
        randn!(rng, x)
        @test k(A, x) === result
        @test isequal(result, ordinary(A, x))
    end
    @test row_product_bytes(k, A, x) == 0
    source = jax_source(spec; have=(:A, :x), want=:v,
                        types=(A=Matrix{Float64}, x=Vector{Float64}))
    @test occursin("x / 2 @ A", string(source))
    larger = prepare_nonallocating(ordinary, ones(19, 19), ones(19))
    @test nested_product_nodes(code_expr(k)) == nested_product_nodes(code_expr(larger))

    # A raw graph recipe returns the row itself. Complex inputs distinguish
    # transpose from adjoint, including when the previous result is an input.
    for wrap in (transpose, adjoint)
        z = randn(rng, ComplexF64, 5)
        g = Graph()
        r = value!(g, :r, typeof(wrap(z)))
        m = value!(g, :m, Matrix{ComplexF64})
        y = value!(g, :y, typeof(wrap(z)))
        add!(g, (r, m) => y, *)
        product = prepare_nonallocating(g; have=(r, m), want=(y,))
        for n in (3, 0, 5)
            B = randn(rng, ComplexF64, 5, n)
            row = product(wrap(z), B)
            @test typeof(row) === typeof(wrap(z))
            @test parent(product(wrap(z), B)) === parent(row)
            @test isequal(row, wrap(z) * B)
            if n == 5
                saved = copy(parent(row))
                next = product(row, B)
                @test isequal(next, wrap(saved) * B)
                @test isequal(parent(row), saved)
            end
        end
        @test product(wrap(ComplexF64[]), zeros(ComplexF64, 0, 5)) == wrap(zeros(ComplexF64, 5))
        @test_throws DimensionMismatch product(wrap(z), zeros(ComplexF64, 4, 5))
    end

    # Differentiate the bound, buffered primal through ordinary Enzyme reverse.
    B = randn(rng, 8, 8)
    bound = prepare(spec; have=(:A, :x), want=:loss, bound=(A=B,))
    cached = prepare_nonallocating(bound, x)
    grad = prepare_ad(cached, AutoEnzyme(mode=Enzyme.Reverse), x; active=:x)
    g = similar(x)
    for point in (x, x .+ 0.25)
        v = ((B * point) ./ 2) .+ vec(transpose(point ./ 2) * B)
        loss, _ = ad_value_and_gradient!(grad, g, point)
        @test loss ≈ sum(abs2, v)
        @test g ≈ (B + transpose(B)) * v
    end
end
function nested_product_bytes(k, x, A, s, t)
    k(x, A, s, t)
    @allocated k(x, A, s, t)
end
@testset "inline products in cell broadcasts reuse their destinations" begin
    RK = ReactiveKernels
    F = NestedProductFixture
    @test Base.get_extension(RK, :ReactiveKernelsMutatingFunctionsExt) !== nothing
    @test Base.get_extension(RK, :ReactiveKernelsEnzymeExt) !== nothing
    backend = AutoEnzyme(mode=Enzyme.Reverse)
    for matrix in (false, true)
        syntax_sizes = Int[]
        for n in (0, 1, 7, 41)
            A = reshape(sin.(1.0:(3n)), n, 3)
            x = matrix ? reshape([0.2, -0.3, 0.5, 0.4, 0.1, -0.2], 3, 2) : [0.2, -0.3, 0.5]
            s = [1.0, 2.0, 3.0]
            t = cos.(1.0:n)
            originals = deepcopy((x, A, s, t))
            ks = map((F.inline_product, F.named_product)) do spec
                prepare_nonallocating(spec, x, A, s, t;
                    have=(:x, :A, :s, :t), want=:total)
            end
            k, named = ks
            @test count(op -> op isa RK._MatMulStep, k.callables) == 2
            k(x, A, s, t)
            buffers = [(i, slot[]) for (i, slot) in pairs(k.caches)
                if slot isa Base.RefValue && isassigned(slot) && slot[] isa AbstractArray]
            @test !isempty(buffers)
            push!(syntax_sizes, nested_product_nodes(code_expr(k)))
            for point in (x, x .+ 0.25, x)
                reference = sum(abs2, (A * (point .* s) .+ A * point) .* t)
                # Native reductions differ by a few ulps; also compare with
                # independent scalar MPFR algebra over the exact inputs.
                @test k(point, A, s, t) ≈ reference atol=1e-14 rtol=4eps(Float64)
                @test k(point, A, s, t) ≈ nested_product_reference(A, point, s, t) atol=1e-14 rtol=4eps(Float64)
                @test k(point, A, s, t) == named(point, A, s, t)
                @test all(k.caches[i][] === buffer for (i, buffer) in buffers)
            end
            @test (x, A, s, t) == originals
            @test nested_product_bytes(k, x, A, s, t) <= nested_product_bytes(named, x, A, s, t)

            # Binding data must retain the same steps. Differentiate the
            # authored primal with ordinary Enzyme Reverse, and compare to
            # Julia's native algebra for both vector and matrix parameters.
            bound = prepare(F.inline_product; have=(:x, :A, :s, :t),
                want=:total, bound=(; A, s, t))
            cached = prepare_nonallocating(bound, x)
            ad = prepare_ad(cached, backend, x; active=:x)
            ordinary = prepare_ad(bound, backend, x; active=:x)
            g, native = similar(x), similar(x)
            for point in (x, x .+ 0.1, x)
                z = (A * (point .* s) .+ A * point) .* t
                expected = 2 .* (transpose(A) * (t .* z)) .* (s .+ 1)
                v, _ = ad_value_and_gradient!(ad, g, point)
                vref, _ = ad_value_and_gradient!(ordinary, native, point)
                @test v ≈ vref atol=1e-14 rtol=4eps(Float64)
                @test g ≈ native atol=1e-13
                @test g ≈ expected atol=1e-13
            end
            @test (x, A, s, t) == originals
        end
        @test allequal(syntax_sizes)
    end

    # The primal's destination guards still accommodate a different row
    # count. No shape is copied into generated source by this decomposition.
    x, s = [0.2, -0.3, 0.5], [1.0, 2.0, 3.0]
    A, t = ones(2, 3), ones(2)
    k = prepare_nonallocating(F.inline_product, x, A, s, t;
        have=(:x, :A, :s, :t), want=:total)
    for n in (2, 5, 0, 1, 2)
        B, u = fill(0.5, n, 3), ones(n)
        @test k(x, B, s, u) ≈ sum(abs2, (B * (x .* s) .+ B * x) .* u)
    end

    guarded = prepare_nonallocating(F.guarded_product, x, A, s, t, true;
        have=(:x, :A, :s, :t, :take), want=:total)
    @test guarded(x, A, s, t, true) ≈ sum(abs2, t .* (A * (x .* s)))
    @test_throws DimensionMismatch guarded(x, A, s, t, false)
    @test guarded(x, A, s, t, true) ≈ sum(abs2, t .* (A * (x .* s)))
    guarded_ad = prepare_ad(guarded, backend, x, A, s, t, true; active=:x)
    g = similar(x)
    v, _ = ad_value_and_gradient!(guarded_ad, g, x, A, s, t, true)
    @test v ≈ sum(abs2, t .* (A * (x .* s)))
    @test g ≈ 2 .* (transpose(A) * (t .* t .* (A * (x .* s)))) .* s
end
