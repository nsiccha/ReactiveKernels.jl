using DifferentiationInterface, Distributions, Enzyme, ReactiveKernels,
    ReactiveKernelsPPL, Test
using LinearAlgebra: Symmetric

# A cell draws a multivariate law per slice of an array it owns, as a model
# states it for a declared array (rkppl-use §3, §12): `eachrow(v[i][1:n[i],
# 1:K]) .~ MvNormalCholesky(mu, F)` draws each row of `v[i]`. A per-cell
# submodel's `eachrow(b[1:n, 1:K]) .~ D(…)` reaches the cell in this form, so
# BRM's correlated collection-cell laws state each level's block as its law
# and merge their non-centred overlay afterwards (snag
# rkppl-per-cell-s-7b8699a7). Each index packs its block's coordinates; its
# cell adds the slices' density with that index's arguments.

const _CSL_L = [1.0 0.0; 0.2 0.8]
const _CSL_AD = AutoEnzyme(; mode = Enzyme.Reverse)

@rkppl _csl_rows(n, K, L) = begin
    eachrow(b[1:n, 1:K]) .~ MvNormalCholesky(zeros(K), L)
    return b
end
@rkppl _csl_rows_noncentred(n, K, L) = begin
    z[1:n, 1:K] .~ Normal.(0, 1)
    b = z * transpose(L)
    return b
end
@rkppl _csl_t_rows(n, K, nu, L) = begin
    eachrow(b[1:n, 1:K]) .~ MvTDistCholesky(nu, zeros(K), L)
    return b
end
@rkppl _csl_cols(n, K, L) = begin
    eachcol(b[1:K, 1:n]) .~ MvNormalCholesky(zeros(K), L)
    return b
end
# Per-slice arguments broadcast as for a declared array: row `r` has mean `M[r, :]`.
@rkppl _csl_row_means(n, K, M, L) = begin
    eachrow(b[1:n, 1:K]) .~ MvNormalCholesky.(eachrow(M), Ref(L))
    return b
end
# A collection of means broadcasts element by element: row `r` has mean `mus[r]`.
@rkppl _csl_listed_means(n, K, mus, L) = begin
    eachrow(b[1:n, 1:K]) .~ MvNormalCholesky.(mus, Ref(L))
    return b
end
@rkppl _csl_vector(K, S) = begin
    c[1:K] ~ MvNormal(zeros(K), S)
    return c
end
# A factor per index, from the index's own scales.
@rkppl _csl_scaled_rows(n, K, L) = begin
    tau[1:K] .~ Exponential.(1)
    eachrow(b[1:n, 1:K]) .~ MvNormalCholesky(zeros(K), tau .* L)
    return b
end
@rkppl _csl_scaled_noncentred(n, K, L) = begin
    tau[1:K] .~ Exponential.(1)
    z[1:n, 1:K] .~ Normal.(0, 1)
    b = z * transpose(tau .* L)
    return b
end
@rkppl _csl_dirichlet_rows(n, K) = begin
    eachrow(p[1:n, 1:K]) .~ Dirichlet(ones(K))
    return p
end

_csl_fd(f, u; h = cbrt(eps(Float64))) = [begin
        up, down = copy(u), copy(u)
        up[j] += h
        down[j] -= h
        (f(up) - f(down)) / (2h)
    end for j in eachindex(u)]

function _csl_build(model, data; conditioned = ())
    bound = bind_data(lower_rkppl(model, data; conditioned), data)
    return bound, build_kernel(bound)
end
_csl_value(built, bound, u) = Base.invokelatest(prepare_query(built, bound, :sampler), u)

# The index blocks of a packed array in plate order: rows-major per index for
# rows (`n × K`, column-major), and `K × n` for columns.
function _csl_blocks(u, n, K; cols = false)
    out, k = Matrix{Float64}[], 0
    for m in n
        B = reshape(u[(k + 1):(k + m * K)], cols ? (K, m) : (m, K))
        push!(out, cols ? permutedims(B) : B)
        k += m * K
    end
    return out
end
_csl_rows_logpdf(D, B) = sum((logpdf(D, collect(r)) for r in eachrow(B)); init = 0.0)

@testset "cell slice latents: a per-cell submodel's row law" begin
    D = MvNormal(zeros(2), Symmetric(_CSL_L * _CSL_L'))
    law = @rkppl begin
        @plate for i in eachindex(n)
            v[i] ~ _csl_rows(n[i], 2, L)
        end
    end
    # Ragged extents with an empty index, as BRM's record members have.
    data = (; n = [2, 0, 3], L = _CSL_L)
    bound, built = _csl_build(law, data)
    @test coordinate_names(built.layout) == Symbol.(["v.b.1.1.1", "v.b.1.2.1",
        "v.b.1.1.2", "v.b.1.2.2", "v.b.3.1.1", "v.b.3.2.1", "v.b.3.3.1", "v.b.3.1.2",
        "v.b.3.2.2", "v.b.3.3.2"])
    oracle = u -> sum(_csl_rows_logpdf(D, B) for B in _csl_blocks(u, data.n, 2))
    u = [0.3, -0.2, 0.5, 0.1, -0.7, 0.4, 0.2, -0.1, 0.6, -0.3]
    @test _csl_value(built, bound, u) ≈ oracle(u) rtol = 1e-14
    sampler = prepare_sampler(built, bound, u; backend = _CSL_AD)
    value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
    @test value ≈ oracle(u) rtol = 1e-14
    @test gradient ≈ _csl_fd(oracle, u) rtol = 1e-7 atol = 1e-9
    # The constrained value is one `n[i] × 2` matrix per index.
    @test map(size, constrain(built.layout, u).v.b) == [(2, 2), (0, 2), (3, 2)]

    # One lowering binds other cell counts and extents; the cells stay one
    # retained plate iteration each, whatever the binding's size.
    structure(spec) = [(e.kind, e.depth) for e in recipe_inventory(spec)]
    plan = lower_rkppl(law, data)
    structures = map(([1, 4], [3, 0, 2, 5, 1, 2, 4, 3])) do n
        d = (; n, L = _CSL_L)
        bound = bind_data(plan, d)
        built = build_kernel(bound)
        @test built.layout.total == 2 * sum(n)
        w = collect(range(-0.6, 0.7; length = built.layout.total))
        @test _csl_value(built, bound, w) ≈
            sum(_csl_rows_logpdf(D, B) for B in _csl_blocks(w, n, 2)) rtol = 1e-13
        structure(built.spec)
    end
    @test structures[1] == structures[2]
    @test any(s -> first(s) === :plate, structures[1])
end

@testset "cell slice latents: Student-t rows, columns, one vector, cell spellings" begin
    S = _CSL_L * _CSL_L'
    data = (; n = [2, 3], L = _CSL_L)
    u = collect(range(-0.8, 0.9; length = 10))
    cases = [
        (quote
            @plate for i in eachindex(n)
                v[i] ~ _csl_t_rows(n[i], 2, 4.0, L)
            end
        end, w -> sum(_csl_rows_logpdf(MvTDist(4.0, zeros(2), S), B)
            for B in _csl_blocks(w, data.n, 2))),
        (quote
            @plate for i in eachindex(n)
                v[i] ~ _csl_cols(n[i], 2, L)
            end
        end, w -> sum(_csl_rows_logpdf(MvNormal(zeros(2), Symmetric(S)), B)
            for B in _csl_blocks(w, data.n, 2; cols = true))),
        # Written in the cell itself, over the indexed value or a local.
        (quote
            @plate for i in eachindex(n)
                eachrow(v[i][1:n[i], 1:2]) .~ MvNormalCholesky(zeros(2), L)
            end
        end, w -> sum(_csl_rows_logpdf(MvNormal(zeros(2), Symmetric(S)), B)
            for B in _csl_blocks(w, data.n, 2))),
        (quote
            @plate for i in eachindex(n)
                eachrow(b[1:n[i], 1:2]) .~ MvNormalCholesky(zeros(2), L)
                v[i] = b
            end
        end, w -> sum(_csl_rows_logpdf(MvNormal(zeros(2), Symmetric(S)), B)
            for B in _csl_blocks(w, data.n, 2))),
    ]
    for (ast, oracle) in cases
        bound, built = _csl_build(RKPPLModel(ast, @__MODULE__), data)
        @test built.layout.total == 10
        @test _csl_value(built, bound, u) ≈ oracle(u) rtol = 1e-14
    end
    vector = RKPPLModel(quote
        @plate for i in eachindex(n)
            v[i] ~ _csl_vector(2, L * L')
        end
    end, @__MODULE__)
    bound, built = _csl_build(vector, data)
    w = [0.4, -0.3, 1.1, 0.2]
    @test coordinate_names(built.layout) == Symbol.(["v.c.1.1", "v.c.1.2", "v.c.2.1", "v.c.2.2"])
    @test _csl_value(built, bound, w) ≈ logpdf(MvNormal(zeros(2), Symmetric(S)), w[1:2]) +
        logpdf(MvNormal(zeros(2), Symmetric(S)), w[3:4]) rtol = 1e-14

    # Per-slice arguments: each row's own mean, through a submodel and in the cell.
    M = [[0.5 -0.2; 0.1 0.3], [1.0 0.0; -0.4 0.2; 0.3 0.7]]
    means = (; n = [2, 3], L = _CSL_L, M)
    means_oracle = w -> sum(sum(logpdf(MvNormal(M[c][r, :], Symmetric(S)), collect(B[r, :]))
        for r in axes(B, 1)) for (c, B) in enumerate(_csl_blocks(w, means.n, 2)))
    for ast in (quote
            @plate for i in eachindex(n)
                v[i] ~ _csl_row_means(n[i], 2, M[i], L)
            end
        end, quote
            @plate for i in eachindex(n)
                eachrow(v[i][1:n[i], 1:2]) .~ MvNormalCholesky.(eachrow(M[i]), Ref(L))
            end
        end)
        bound, built = _csl_build(RKPPLModel(ast, @__MODULE__), means)
        @test _csl_value(built, bound, u) ≈ means_oracle(u) rtol = 1e-14
    end
    # The same means as a vector of vectors per index.
    listed = (; n = [2, 3], L = _CSL_L, mus = [collect.(eachrow(m)) for m in M])
    for ast in (quote
            @plate for i in eachindex(n)
                v[i] ~ _csl_listed_means(n[i], 2, mus[i], L)
            end
        end, quote
            @plate for i in eachindex(n)
                eachrow(v[i][1:n[i], 1:2]) .~ MvNormalCholesky.(mus[i], Ref(L))
            end
        end)
        bound, built = _csl_build(RKPPLModel(ast, @__MODULE__), listed)
        @test _csl_value(built, bound, u) ≈ means_oracle(u) rtol = 1e-14
        sampler = prepare_sampler(built, bound, u; backend = _CSL_AD)
        @test last(sampler_value_and_gradient!(sampler, similar(u), u)) ≈
            _csl_fd(means_oracle, u) rtol = 1e-7 atol = 1e-9
    end

    # A later dotted latent of the cell reads the rows' shape at the index.
    shaped = RKPPLModel(quote
        @plate for i in eachindex(n)
            eachrow(v[i][1:n[i], 1:2]) .~ MvNormalCholesky(zeros(2), L)
            e[i] .~ Normal.(v[i], 1)
        end
    end, @__MODULE__)
    bound, built = _csl_build(shaped, data)
    w = collect(range(-0.5, 0.6; length = 20))
    nt = constrain(built.layout, w)
    @test map(size, nt.e) == [(2, 2), (3, 2)]
    D = MvNormal(zeros(2), Symmetric(S))
    @test _csl_value(built, bound, w) ≈ sum(_csl_rows_logpdf(D, B) for B in nt.v) +
        sum(sum(logpdf.(Normal.(B, 1), E)) for (B, E) in zip(nt.v, nt.e)) rtol = 1e-14
end

@testset "cell slice latents: a factor per index, and the non-centred overlay" begin
    # The scales are each index's own draws; the overlay `merge`s the standard
    # non-centred body in for every index (rkppl-use §12, per-cell edits) and
    # equals the hand-written non-centred program.
    law = @rkppl begin
        @plate for i in eachindex(n)
            v[i] ~ _csl_scaled_rows(n[i], 2, L)
            y[i] ~ Normal(sum(v[i]), 1)
        end
    end
    noncentred = @rkppl begin
        @plate for i in eachindex(n)
            v[i] ~ _csl_scaled_noncentred(n[i], 2, L)
            y[i] ~ Normal(sum(v[i]), 1)
        end
    end
    overlay = quote
        v[i].z[1:n[i], 1:2] .~ Normal.(0, 1)
        v[i].b = v[i].z * transpose(v[i].tau .* L)
    end
    data = (; n = [2, 0, 3], L = _CSL_L, y = [0.3, 0.1, -0.4])
    # Coordinates: every index's rows, then every index's log scales.
    function oracle(u)
        blocks = _csl_blocks(u, data.n, 2)
        k, total = 2 * sum(data.n), 0.0
        for (B, y) in zip(blocks, data.y)
            ltau = u[(k + 1):(k + 2)]
            k += 2
            tau = exp.(ltau)
            F = tau .* _CSL_L
            total += sum(logpdf.(Exponential(1), tau)) + sum(ltau) +
                _csl_rows_logpdf(MvNormal(zeros(2), Symmetric(F * F')), B) +
                logpdf(Normal(sum(B), 1), y)
        end
        return total
    end
    bound, built = _csl_build(law, data; conditioned = (:y,))
    u = [0.3, -0.2, 0.5, 0.1, -0.7, 0.4, 0.2, -0.1, 0.6, -0.3, 0.2, -0.4, 0.1, 0.3, -0.2, 0.5]
    sampler = prepare_sampler(built, bound, u; backend = _CSL_AD)
    value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
    @test value ≈ oracle(u) rtol = 1e-14
    @test gradient ≈ _csl_fd(oracle, u) rtol = 1e-7 atol = 1e-9

    a_bound, a_built = _csl_build(merge(law, overlay), data; conditioned = (:y,))
    b_bound, b_built = _csl_build(noncentred, data; conditioned = (:y,))
    @test coordinate_names(a_built.layout) == coordinate_names(b_built.layout)
    a = prepare_sampler(a_built, a_bound, u; backend = _CSL_AD)
    b = prepare_sampler(b_built, b_bound, u; backend = _CSL_AD)
    for w in (u, reverse(u), 0.5 .* u)
        va, ga = sampler_value_and_gradient!(a, similar(w), w)
        vb, gb = sampler_value_and_gradient!(b, similar(w), w)
        @test va == vb
        @test ga ≈ gb rtol = 1e-14 atol = 1e-14
    end
end

@testset "cell slice latents: refusals" begin
    data = (; n = [2, 3], L = _CSL_L, g = [1, 2])
    refused(ast) = try
        lower_rkppl(RKPPLModel(ast, @__MODULE__), data)
        ""
    catch err
        err isa ReactiveKernelsPPL.SurfaceLoweringError || rethrow()
        sprint(showerror, err)
    end
    # Only the normal and Student-t laws are built per index; a simplex per
    # slice needs its own constraint per block.
    @test occursin("`Dirichlet` slices of an array per index are not built yet",
        refused(quote
            @plate for i in eachindex(n)
                v[i] ~ _csl_dirichlet_rows(n[i], 2)
            end
        end))
    # Each slice is a vector: a scalar law is the elementwise `.~ D.(…)`.
    @test occursin("each slice is a vector, drawn by a multivariate distribution",
        refused(quote
            @plate for i in eachindex(n)
                eachrow(v[i][1:n[i], 1:2]) .~ Normal(0, 1)
            end
        end))
    # The extents of an index's array come from its declared `1:n` axes.
    @test occursin("declared with `1:n` axes", refused(quote
        @plate for i in eachindex(n)
            eachrow(v[i][n, 1:2]) .~ MvNormalCholesky(zeros(2), L)
        end
    end))
    # Arrays per index over `levels(…)` are not built (as for `v[k] .~ D.(…)`).
    @test occursin("over `levels(…)` are not built yet", refused(quote
        @plate for i in levels(g)
            eachrow(v[i][1:2, 1:2]) .~ MvNormalCholesky(zeros(2), L)
        end
    end))
end
