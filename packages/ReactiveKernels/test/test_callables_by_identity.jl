# An author's callable may have a `==` or a `hash` by which it equals a function of
# Julia's and still do something else. Preparation asks by identity which function a
# call names. `f in (zeros, ones)` compared with `==`: it took such a callable for the
# function it equals, and ran a method of the author's.
module CallablesByIdentityTests
using ReactiveKernels, Test

const ASKED = Ref(0)
macro equals(T, f)
    esc(quote
        Base.:(==)(::$T, ::typeof($f)) = (ASKED[] += 1; true)
        Base.:(==)(::typeof($f), ::$T) = (ASKED[] += 1; true)
        Base.hash(::$T, h::UInt) = (ASKED[] += 1; hash($f, h))
    end)
end
# Equals `zeros`, and numbers its rows. Equals `axes`, and counts the rows.
struct Numbered <: Function end
(::Numbered)(n::Int, m::Int) = [Float64(i) for i in 1:n, _ in 1:m]
@equals(Numbered, zeros)
struct Rows <: Function end
(::Rows)(x, d) = 1:size(x, 1)
@equals(Rows, axes)
# Equals `*`, and doubles the product.
struct Doubled <: Function end
(::Doubled)(a, b) = 2 * a * b
@equals(Doubled, *)
const numbered, rows, doubled = Numbered(), Rows(), Doubled()

function filled(X)
    out = numbered(size(X, 1), 2)
    for i in axes(X, 1)
        out[i, 1] += X[i, 1]
    end
    out
end
function counted(X)
    out = zeros(size(X, 1), 2)
    for i in axes(X, 1)
        for d in rows(X, 2)
            out[i, 1] += X[i, 1]
        end
    end
    out
end
@kernel reads_filled(z::Vector{Float64}, X::Matrix{Float64}, site::Vector{Int}, y::Vector{Float64}) = begin
    Z = X .* z[1]
    m = filled(Z)
    f = vec(m)
    density = plate(site, y) do s, v
        -(v - f[s])^2 / 2
    end
end
@kernel reads_counted(z::Vector{Float64}, X::Matrix{Float64}, site::Vector{Int}, y::Vector{Float64}) = begin
    Z = X .* z[1]
    m = counted(Z)
    f = vec(m)
    density = plate(site, y) do s, v
        -(v - f[s])^2 / 2
    end
end
@testset "a cell reads the rows of a helper that calls $name" for (name, kernel, helper) in (
        ("one equal to `zeros`", reads_filled, filled), ("one equal to `axes`", reads_counted, counted))
    X = [0.3i + 0.1d for i in 1:6, d in 1:2]
    site, y, z = [3, 1, 6, 2], [0.2, -0.1, 0.5, 0.3], [1.5]
    ASKED[] = 0
    @test ReactiveKernels._cell_position_proof(typeof(helper), Any[Matrix{Float64}]) === nothing
    k = prepare(plate_cell(kernel, :density; index = :cell, locality = :warn);
        have = (:z, :X, :site, :y, :cell), want = :density_cell, bound = (; X, site, y))
    f = vec(helper(X .* z[1]))
    @test [k(z, c) for c in eachindex(y)] ≈ [-(y[c] - f[site[c]])^2 / 2 for c in eachindex(y)]
    @test ASKED[] == 0
end

# Rows with a spread of their own: with bound data, such a sum is computed from
# statistics of the data, if each part of the cell is known. `*` is, `doubled` is not.
@kernel squares(x::Vector{Float64}, y::Vector{Float64}, w::Vector{Float64},
                a::Float64, b::Float64, sigma::Float64) = begin
    mu = a .+ b .* x
    sd = sigma .* w
    cells = plate(y, mu, sd) do yi, mi, si
        -0.5 * ((yi - mi) / si)^2 - log(si)
    end
    total::Float64 = sum(cells)
    return total
end
@kernel doubled_squares(x::Vector{Float64}, y::Vector{Float64}, w::Vector{Float64},
                        a::Float64, b::Float64, sigma::Float64) = begin
    mu = a .+ b .* x
    sd = sigma .* w
    cells = plate(y, mu, sd) do yi, mi, si
        doubled(-0.5, ((yi - mi) / si)^2) - log(si)
    end
    total::Float64 = sum(cells)
    return total
end
@testset "bound data and a callable equal to `*`" begin
    x, y = [sin(0.7i) for i in 1:200], [cos(1.3i) + 0.2 for i in 1:200]
    w = [1 + 0.5sin(i) for i in 1:200]
    a, b, sigma = 0.3, -0.8, 1.7
    rows(factor) = sum(@. -factor * ((y - a - b * x) / (sigma * w))^2 - log(sigma * w))
    statistics(k) = count(v -> v isa ReactiveKernels._LSWeightedStatistics, k.constants)
    ASKED[] = 0
    known = prepare(squares; bound = (; x, y, w))
    @test statistics(known) == 1
    @test known(a, b, sigma) ≈ rows(0.5)
    k = prepare(doubled_squares; bound = (; x, y, w))
    @test statistics(k) == 0
    @test k(a, b, sigma) ≈ rows(1.0)
    @test ASKED[] == 0
end

@testset "a lookup by identity asks nothing of the callable" begin
    ASKED[] = 0
    for items in ((*, +), Any[*, +])
        @test ReactiveKernels._identical_in(*, items)
        @test !ReactiveKernels._identical_in(-, items)
        @test !ReactiveKernels._identical_in(doubled, items)
    end
    @test ASKED[] == 0
    @test doubled in (*, +) && ASKED[] > 0
end
end
