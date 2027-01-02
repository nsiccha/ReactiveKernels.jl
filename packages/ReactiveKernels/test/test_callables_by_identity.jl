# An author's callable may have a `==` or a `hash` by which it equals a function of
# Julia's and still do something else. Preparation asks by identity which function a
# call names. `f in (zeros, ones)` compared with `==`: it took such a callable for the
# function it equals, and ran a method of the author's.
module CallablesByIdentityTests
using ReactiveKernels, MutatingFunctions, Test
using ReactiveKernels: data_split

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

# A kernel that another one calls is copied into it, and there two calls with one key
# are one call. These callables call themselves equal and compute different values. The
# keys are compared while `@kernel` defines the caller, so the count starts before that.
struct Shift <: Function
    by::Float64
end
(s::Shift)(x) = x + s.by
Base.:(==)(::Shift, ::Shift) = (ASKED[] += 1; true)
Base.hash(::Shift, h::UInt) = (ASKED[] += 1; hash(:Shift, h))
struct Tenfold <: Function end
(::Tenfold)(x) = 10x
@equals(Tenfold, sin)
const up, down, tenfold = Shift(1.0), Shift(-1.0), Tenfold()
const ASKED_BEFORE = ASKED[]
@kernel shifts(x::Float64) = begin; a::Float64 = up(x); b::Float64 = down(x); y::Float64 = a - 10b; end
@kernel beside_sin(x::Float64) = begin; a::Float64 = sin(x); b::Float64 = tenfold(x); y::Float64 = a - 10b; end
@kernel goes_up(x::Float64) = begin; y::Float64 = up(x); end
@kernel goes_up_too(x::Float64) = begin; y::Float64 = up(x); end
@kernel goes_down(x::Float64) = begin; y::Float64 = down(x); end
@kernel untyped_up(x::Float64) = begin; a = up(x); y::Float64 = 2a; end
@kernel calls_shifts(x::Float64) = begin; y::Float64 = shifts(x); end
@kernel calls_beside_sin(x::Float64) = begin; y::Float64 = beside_sin(x); end
@kernel calls_both(x::Float64) = begin; a::Float64 = goes_up(x); b::Float64 = goes_down(x); y::Float64 = a - 10b; end
@kernel calls_untyped(x::Float64) = begin; a::Float64 = untyped_up(x); b::Float64 = goes_down(x); y::Float64 = a - 10b; end
@kernel calls_twice(x::Float64) = begin; a::Float64 = goes_up(x); b::Float64 = goes_up(x); y::Float64 = a - 10b; end
const ASKED_BY_DEFINITIONS = ASKED[] - ASKED_BEFORE
@testset "calls of callables that call themselves equal stay apart" begin
    @test ASKED_BY_DEFINITIONS == 0
    ASKED[] = 0
    for (kernel, f) in ((calls_shifts, x -> (x + 1) - 10 * (x - 1)), (calls_beside_sin, x -> sin(x) - 100x),
            (calls_both, x -> (x + 1) - 10 * (x - 1)), (calls_untyped, x -> 2 * (x + 1) - 10 * (x - 1)),
            (calls_twice, x -> -9 * (x + 1)))
        @test prepare(kernel)(0.7) ≈ f(0.7)
        @test prepare_nonallocating(kernel, 0.7)(0.7) ≈ f(0.7)
    end
    # The same callable twice is still one call.
    calls(kernel, f) = count(r -> ReactiveKernels._kernel_operation_identity(r) === f, kernel.graph.recipes)
    @test calls(calls_twice, up) == 1
    @test calls(calls_both, up) == calls(calls_both, down) == 1
    # Two definitions of `y` that differ only in such a callable are two definitions.
    @test_throws "cannot merge kernels that compute one value differently" merge(goes_up, goes_down)
    @test prepare(merge(goes_up, goes_up_too))(0.7) ≈ 1.7
    same(a, b) = ReactiveKernels._kernel_same_operation(a, b)
    @test same(up, Shift(1.0)) && !same(up, down) && !same(sin, tenfold)
    @test same(Vector{T} where T<:Real, Vector{S} where S<:Real)
    @test ASKED[] == 0
end

# `data_split` keeps the repeated rows of a data table once, also behind steps that treat
# each row by itself (`compact_rows.jl`). `hcat` and `transpose` are such steps, these
# callables are not. The rows repeat in no regular order: in a periodic one, turning the
# distinct rows round and turning all rows round give the same.
struct Beside <: Function end
(::Beside)(a, b) = hcat(a, b)[end:-1:1, :]
@equals(Beside, hcat)
struct Column <: Function end
(::Column)(c) = reshape(c, :, 1)
@equals(Column, transpose)
struct Turned <: Function end
(::Turned)(M) = permutedims(M)[end:-1:1, :]
@equals(Turned, transpose)
const beside, column, turned = Beside(), Column(), Turned()
@kernel waves_by_hcat(x::Vector{Float64}, v::Vector{Float64}, c::Vector{Float64}, C::Matrix{Float64},
                      g::Vector{Int}, w::Vector{Float64}) = begin
    angles = [a * b for a in x, b in v]
    basis = hcat(cos.(angles), sin.(angles))
    out = basis * w
end
@kernel waves_beside(x::Vector{Float64}, v::Vector{Float64}, c::Vector{Float64}, C::Matrix{Float64},
                     g::Vector{Int}, w::Vector{Float64}) = begin
    angles = [a * b for a in x, b in v]
    basis = beside(cos.(angles), sin.(angles))
    out = basis * w
end
@kernel less_column(x::Vector{Float64}, v::Vector{Float64}, c::Vector{Float64}, C::Matrix{Float64},
                    g::Vector{Int}, w::Vector{Float64}) = begin
    angles = [a * b for a in x, b in v]
    moved = angles .- column(c)
    basis = hcat(moved, moved)
    out = basis * w
end
@kernel less_turned(x::Vector{Float64}, v::Vector{Float64}, c::Vector{Float64}, C::Matrix{Float64},
                    g::Vector{Int}, w::Vector{Float64}) = begin
    angles = [a * b for a in x, b in v]
    moved = angles .- turned(C[:, g])
    basis = hcat(moved, moved)
    out = basis * w
end
@testset "data_split and a callable equal to `hcat` or `transpose`" begin
    x, v, w = [0.1, 0.4, 0.1, 0.7, 0.4, 0.4], [1.0, 2.0], [0.3, -0.8, 0.5, 1.1]
    c, C, g = [0.1, 0.5, 0.2, 0.9, 0.3, 0.7], [0.5 0.1; 0.25 0.3], [1, 2, 1, 1, 2, 2]
    once = fill(0.4, 6)
    data = (:x, :v, :c, :C, :g)
    both(M) = hcat(M, M)
    for (kernel, x, joined, basis) in (
            (waves_by_hcat, x, true, hcat(cos.(x .* v'), sin.(x .* v'))),
            (waves_beside, x, false, hcat(cos.(x .* v'), sin.(x .* v'))[end:-1:1, :]),
            (less_column, once, false, both(once .* v' .- c)),
            (less_turned, x, false, both(x .* v' .- permutedims(C[:, g])[end:-1:1, :])))
        ASKED[] = 0
        split = data_split(kernel; data)
        @test any(name -> endswith(string(name), "_index"), split.prepared) == joined
        stored = prepare(split.data)(x, v, c, C, g)
        out = prepare(split.varying)(x, v, c, C, g, w, (stored isa Tuple ? stored : (stored,))...)
        @test out ≈ basis * w
        @test ASKED[] == 0
    end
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
