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
            @test nonalloc(args...) == literal_field(args...)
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
            @test prepared(u) == literal_field(args...)
            moved = u .+ 0.5
            @test prepared(moved) == literal_field(moved, s, PHI, g, y)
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

@testset "the non-allocating program reuses the sum's buffer" begin
    small, wide = field_case(40, 4, 3), field_case(4000, 40, 30)
    for spec in (gathered_field, gathered_caller)
        kernel = prepare_nonallocating(spec, small...)
        @test fused(kernel)
        kernel(wide...)
        @test kernel(wide...) == literal_field(wide...)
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
end
