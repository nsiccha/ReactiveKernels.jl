module NonallocatingGatheredRowSumsTests
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
using ReactiveKernels: plate
import Enzyme

# A native program reads a single-use gather `rows = W[index, :]`, whose
# rows are multiplied by another matrix and summed over the second dimension,
# in place: one loop over the rows (`_lane_fuse_gathered_sums`,
# lane_sources.jl), in `prepare`, `prepare_nonallocating` and the Enzyme
# gradients of both. BayesianRegressionModels' grouped HSGP field has this
# shape: before, the gather copied the full rows × columns array on every
# value, and reverse mode taped it (snag `native-gradient-d1cad062`). Runs
# through `test/run_nonallocating_integration.jl`, whose environment has
# MutatingFunctions.

# A grouped field: each row reads its group's weighted coefficients.
@kernel function gathered_field(u::Vector{Float64}, s::Vector{Float64},
                                PHI::Matrix{Float64}, g::Vector{Int},
                                y::Vector{Float64})
    K = size(PHI, 2)
    G = length(u) ÷ K
    z = reshape(view(u, 1:(G * K)), G, K)
    scaled_z = z .* transpose(s)
    rows = scaled_z[g, :]
    value = vec(sum(PHI .* rows; dims=2))
    total = sum(y .* value) - 0.5 * sum(abs2, u)
    return total
end

# The same field computed by a kernel the density calls, as BRM's emitted
# definitions are, with the product on a line of its own.
@kernel function gathered_value(PHI, beta, g)
    rows = beta[g, :]
    scaled = PHI .* rows
    value = vec(sum(scaled; dims=2))
    return value
end
@kernel function gathered_caller(u::Vector{Float64}, s::Vector{Float64},
                                 PHI::Matrix{Float64}, g::Vector{Int},
                                 y::Vector{Float64})
    K = size(PHI, 2)
    G = length(u) ÷ K
    z = reshape(view(u, 1:(G * K)), G, K)
    beta = z .* transpose(s)
    value = gathered_value(PHI, beta, g)
    total = sum(y .* value) - 0.5 * sum(abs2, u)
    return total
end

# The gathered rows are also read elsewhere: the statements stay as written.
@kernel function gathered_twice(u::Vector{Float64}, s::Vector{Float64},
                                PHI::Matrix{Float64}, g::Vector{Int},
                                y::Vector{Float64})
    K = size(PHI, 2)
    G = length(u) ÷ K
    z = reshape(view(u, 1:(G * K)), G, K)
    rows = (z .* transpose(s))[g, :]
    value = vec(sum(PHI .* rows; dims=2))
    total = sum(y .* value) + sum(rows) - 0.5 * sum(abs2, u)
    return total
end

# A plate cell reads the field at its own rows (`_cell_pushdowns`): the
# statements stay there, so the cell computes its rows only.
@kernel gathered_density(z::Matrix{Float64}, s::Vector{Float64},
                         PHI::Matrix{Float64}, g::Vector{Int},
                         y::Vector{Float64}) = begin
    scaled_z = z .* transpose(s)
    rows = scaled_z[g, :]
    value = vec(sum(PHI .* rows; dims = 2))
    dens = plate(value, y) do v, yi
        yi * v - v^2 / 2
    end
    total = sum(dens)
    return total
end
const DENSITY_HAVE = (:z, :s, :PHI, :g, :y)

# The literal statements, as Julia evaluates them, and their gradient.
function literal_field(u, s, PHI, g, y)
    K = size(PHI, 2)
    z = reshape(u, length(u) ÷ K, K)
    sum(y .* vec(sum(PHI .* (z .* transpose(s))[g, :]; dims=2))) - 0.5 * sum(abs2, u)
end
function literal_gradient(u, s, PHI, g, y)
    K = size(PHI, 2)
    grad = zeros(length(u) ÷ K, K)
    for (r, k) in enumerate(g)
        grad[k, :] .+= y[r] .* PHI[r, :] .* s
    end
    vec(grad) .- u
end

function field_case(R, G, K; seed = 1)
    g = Int[mod1(3r + seed, G) for r in 1:R]
    PHI = reshape(sin.((1:R*K) .+ seed) .+ 0.1, R, K)
    s = collect(0.5 .+ 0.1 .* (1:K))
    y = cos.((1:R) .+ seed)
    u = 0.3 .* cos.((1:G*K) .* 0.7 .+ seed)
    (u, s, PHI, g, y)
end

# Several rows, repeated groups and a group no row reads; as many rows as
# groups; a single column; one row, which the literal operations sum; no rows.
const SHAPES = ((37, 4, 5), (4, 4, 3), (9, 5, 2), (12, 3, 1), (1, 2, 3), (0, 3, 4))

# The fused loop: inline in a lane's statement, or an operation-table entry.
fused(kernel) = occursin("_GatheredRowSum", string(code_expr(kernel))) ||
    any(op -> op isa ReactiveKernels._GatheredRowSum, getfield(kernel, :callables))
# A program's text without its generated names' counters.
program_text(kernel) = replace(string(code_expr(kernel)), r"##([^#\s]+)#\d+" => s"##\1")

@testset "native programs read single-use gathered rows in place" begin
    for spec in (gathered_field, gathered_caller)
        ordinary = prepare(spec)
        @test fused(ordinary) || spec === gathered_caller
        for (R, G, K) in SHAPES
            args = field_case(R, G, K)
            @test ordinary(args...) == literal_field(args...)
            nonalloc = prepare_nonallocating(spec, args...)
            @test nonalloc(args...) ≈ literal_field(args...) rtol = 1e-13
        end
        # The checks of the literal gather and product.
        u, s, PHI, g, y = field_case(6, 3, 2)
        @test_throws BoundsError ordinary(u, s, PHI, [1, 2, 3, 4, 1, 2], y)
        @test_throws BoundsError ordinary(u, s, PHI, [1, 2, 0, 1, 1, 2], y)
        @test_throws DimensionMismatch ordinary(u, s, PHI[1:5, :], g, y[1:5])
    end
    # A second reader of the gathered rows keeps the statements.
    kernel = prepare(gathered_twice)
    @test !fused(kernel)
    args = field_case(9, 3, 2)
    u, s, PHI, g, y = args
    z = reshape(u, 3, 2)
    @test kernel(args...) ≈ literal_field(args...) + sum((z .* transpose(s))[g, :])

    # Bound data: the residual program reads the bound table rows in place.
    for (R, G, K) in SHAPES
        args = field_case(R, G, K)
        u, s, PHI, g, y = args
        bound = (; s, PHI, g, y)
        for prepared in (prepare(gathered_field; bound),
                         prepare_nonallocating(gathered_field, u; bound))
            @test fused(prepared)
            @test prepared(u) ≈ literal_field(args...) rtol = 1e-13
            moved = u .+ 0.5
            @test prepared(moved) ≈ literal_field(moved, s, PHI, g, y) rtol = 1e-13
        end
    end
end

@testset "a plate cell reading the field at its rows keeps the statements" begin
    u, s, PHI, g, y = field_case(30, 4, 3)
    z = reshape(u, 4, 3)
    full = prepare(gathered_density; have = DENSITY_HAVE, want = :dens)
    @test fused(full)
    dens = full(z, s, PHI, g, y)
    value = vec(sum(PHI .* (z .* transpose(s))[g, :]; dims = 2))
    @test dens ≈ y .* value .- value .^ 2 ./ 2
    cell = prepare(plate_cell(gathered_density, :dens; index = :i, locality = :error);
                   have = (DENSITY_HAVE..., :i), want = :dens_cell)
    @test !fused(cell)
    @test all(cell(z, s, PHI, g, y, i) ≈ dens[i] for i in eachindex(dens))
end

# The indices come from a function passed in `bindings`. An index program would
# list the cell's positions in a new vector (ReactiveKernels 0.2.411 did).
@testset "a non-allocating cell that calls a passed function" begin
    kernel = kernel_from_expr(:(found(u::Vector{Float64}, rows::Vector{Int}, picks::Vector{Int}) = begin
        v = 2 .* u
        values = plate(rows) do r
            sum(v[near(r, j)] for j in 1:2; init = 0.0)
        end
        terms = plate(picks) do p
            exp(values[p])
        end
        return terms
    end); mod = @__MODULE__, bindings = (; near = (r, j) -> mod1(r + j, 4)))
    u = [0.1, 0.2, 0.3, 0.4]
    cell = prepare_nonallocating(plate_cell(kernel, :terms; index = :t), u, 1;
        have = (:u, :rows, :picks, :t), want = :terms_cell, bound = (; rows = [1, 2, 3], picks = [2, 1, 3]))
    bytes(k, u, t) = (k(u, t); k(u, t); @allocated k(u, t))
    @test [cell(u, t) for t in 1:3] ≈ exp.(2 .* [u[3] + u[4], u[2] + u[3], u[4] + u[1]])
    @test bytes(cell, u, 1) == 0
end

@testset "the non-allocating program reuses the sum's buffer" begin
    small, wide = field_case(40, 4, 3), field_case(4000, 40, 30)
    for spec in (gathered_field, gathered_caller)
        kernel = prepare_nonallocating(spec, small...)
        @test fused(kernel)
        kernel(wide...)
        @test kernel(wide...) ≈ literal_field(wide...) rtol = 1e-13
        # The literal gather alone copied 4000 × 30 values (960 KB).
        @test (@allocated kernel(wide...)) <= 1024
        # A loop over the rows: the program does not grow with them.
        @test program_text(prepare_nonallocating(spec, wide...)) == program_text(kernel)
    end
end

# The value a gradient call returns is the differentiated program's, whose
# whole-vector sums Enzyme compiles itself (`override_bc_mapreduce`): it agrees
# with the literal value to rounding, not bit for bit.
@testset "ordinary reverse adds each row's cotangent into its group's row" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for spec in (gathered_field, gathered_caller), (R, G, K) in SHAPES
        args = field_case(R, G, K)
        for kernel in (prepare(spec), prepare_nonallocating(spec, args...))
            ad = prepare_ad(kernel, backend, args...; active = :u)
            value, gradient = ad_value_and_gradient(ad, args...)
            @test value ≈ literal_field(args...)
            @test gradient ≈ literal_gradient(args...) atol = 1e-12
            # Another point of the same shape.
            moved = (args[1] .+ 0.25, Base.tail(args)...)
            value, gradient = ad_value_and_gradient(ad, moved...)
            @test value ≈ literal_field(moved...)
            @test gradient ≈ literal_gradient(moved...) atol = 1e-12
        end
    end
    # Allocation-free on a wide field: the gather and its tape were
    # 2 × 4000 × 30 values per gradient.
    args = field_case(4000, 40, 30)
    for spec in (gathered_field, gathered_caller)
        kernel = prepare_nonallocating(spec, args...)
        ad = prepare_ad(kernel, backend, args...; active = :u, warm = true)
        destination = similar(args[1])
        ad_value_and_gradient!(ad, destination, args...)
        @test destination ≈ literal_gradient(args...) atol = 1e-10
        @test (@allocated ad_value_and_gradient!(ad, destination, args...)) <= 4096
    end
    # With the data bound, as a sampler binds its model's data.
    u, s, PHI, g, y = args
    kernel = prepare_nonallocating(gathered_field, u; bound = (; s, PHI, g, y))
    @test fused(kernel)
    ad = prepare_ad(kernel, backend, u; active = :u, warm = true)
    destination = similar(u)
    value, _ = ad_value_and_gradient!(ad, destination, u)
    @test value ≈ literal_field(args...)
    @test destination ≈ literal_gradient(args...) atol = 1e-10
    @test (@allocated ad_value_and_gradient!(ad, destination, u)) <= 4096
end

# Mix the channels of selected palette entries, with independent gains
# on the channels and a different filter at each output pixel.
@kernel function mix_channels(palette::Matrix{Float64}, pixels::Vector{Int},
                              filters::Matrix{Float64}, gains::Vector{Float64})
    mixed = sum(filters .* (palette[pixels, :] .* gains'); dims=2)
    return mixed
end
@kernel function mix_energy(palette::Matrix{Float64}, pixels::Vector{Int},
                            filters::Matrix{Float64}, gains::Vector{Float64})
    mixed = vec(sum((palette[pixels, :] .* transpose(gains)) .* filters; dims=2))
    energy = sum(abs2, mixed)
    return energy
end
@kernel function mix_twice(palette::Matrix{Float64}, pixels::Vector{Int},
                           filters::Matrix{Float64}, gains::Vector{Float64})
    picked = palette[pixels, :]
    mixed = sum(filters .* (picked .* gains'); dims=2)
    return mixed, picked
end

function palette_case(n, k)
    palette = [cos(2i + j) for i in 1:5, j in 1:k]
    pixels = [mod1(3i + 1, 4) for i in 1:n]
    filters = [sin(i - 3j) for i in 1:n, j in 1:k]
    gains = cos.(1:k)
    (palette, pixels, filters, gains)
end
literal_mix(p, ids, f, g) = sum(f .* (p[ids, :] .* g'); dims=2)

@testset "a nested broadcast reads selected rows directly into the sum" begin
    args = palette_case(7, 3)
    mix = prepare_nonallocating(mix_channels, args...)
    @test occursin("_GatheredRows", string(code_expr(mix)))
    for (n, k) in ((7, 3), (0, 3), (6, 0), (1, 257), (5, 1), (1024, 17))
        p, ids, f, g = palette_case(n, k)
        @test mix(p, ids, f, g) == literal_mix(p, ids, f, g)
        reverse!(ids)
        @test mix(p, ids, f, g) == literal_mix(p, ids, f, g)
    end
    wide = palette_case(1024, 17)
    @test (@allocated mix(wide...)) <= 1024
    @test program_text(prepare_nonallocating(mix_channels, wide...)) == program_text(mix)
    p, ids, f, g = args
    bound = prepare_nonallocating(mix_channels, p; bound = (; pixels = ids, filters = f, gains = g))
    @test occursin("_GatheredRows", string(code_expr(bound)))
    @test bound(p) == literal_mix(args...)
    @test mix(p, [2], f, g) == literal_mix(p, [2], f, g)
    @test_throws DimensionMismatch mix(p, ids[2:end], f, g)
    @test_throws BoundsError mix(p, [0], f, g)
    @test_throws BoundsError mix(p[:, 1:0], [6], f[:, 1:0], Float64[])

    # Reuse the result as a source of the next call, with and without a gather.
    p, ids, f, g = palette_case(5, 1)
    old = mix(p, ids, f, g)
    saved = copy(old)
    @test mix(old, ids, f, g) == literal_mix(saved, ids, f, g)
    @test old == saved
    old = mix(p, ids, f, g)
    saved = copy(old)
    @test mix(p, ids, old, g) == literal_mix(p, ids, saved, g)
    @test old == saved

    p, ids, f, g = args
    both = prepare_nonallocating(mix_twice, args...)
    @test !occursin("_GatheredRows", string(code_expr(both)))
    @test both(args...) == (literal_mix(args...), p[ids, :])
end

@testset "reverse through selected rows and channel gains" begin
    args = palette_case(127, 41)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    active = (:palette, :gains)
    ordinary = prepare_ad(prepare(mix_energy), backend, args...; active)
    kernel = prepare_nonallocating(mix_energy, args...)
    @test occursin("_GatheredRows", string(code_expr(kernel)))
    reverse = prepare_ad(kernel, backend, args...; active)
    p, ids, f, g = args
    dest = (similar(p), similar(g))
    for point in (args, (p .+ 0.1, reverse!(copy(ids)), f, 2 .* g))
        value, gradient = ad_value_and_gradient(ordinary, point...)
        actual, _ = ad_value_and_gradient!(reverse, dest, point...)
        @test actual ≈ value
        @test dest[1] ≈ gradient[1]
        @test dest[2] ≈ gradient[2]
    end
    @test (@allocated ad_value_and_gradient!(reverse, dest, args...)) <= 4096
end
end
