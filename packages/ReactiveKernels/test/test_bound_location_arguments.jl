module BoundLocationArgumentsTests
using ReactiveKernels, Test, Random, LinearAlgebra
const RK = ReactiveKernels
const F = Float64
const V = Vector{Float64}

# With q, change only the data tuple. With scalars, hold the 31 data slots
# fixed and add a live intercept for the 32nd live slot.
function make_location(name, nd, nl)
    xs = [Symbol(:x, j) for j in 1:nd]
    bs = [Symbol(:b, j) for j in 1:nl]
    args = nl == 1 ? [:(q::V)] : [:($b::F) for b in bs]
    terms = Any[nl == 1 ? :(q[$j] .* $(xs[j])) : :($(bs[j]) .* $(xs[j])) for j in 1:nd]
    nl > nd && push!(terms, last(bs))
    function part(lo, hi)
        lo == hi && return terms[lo]
        mid = (lo + hi) ÷ 2
        :($(part(lo, mid)) .+ $(part(mid + 1, hi)))
    end
    @eval @kernel $name($(args...), s::F, y::V, $((:($x::V) for x in xs)...)) = begin
        mu = $(part(1, length(terms)))
        v = plate(y, mu, s) do yi, mi, si
            -0.5 * ((yi - mi) / si)^2
        end
        value::F = sum(v)
    end
end
make_location(:data31, 31, 1)
make_location(:data32, 32, 1)
make_location(:live31, 31, 31)
make_location(:live32, 31, 32)
make_location(:data101, 101, 1)
make_location(:live101, 101, 101)

# The association of promote_type differs between Julia versions. With
# Float64 entries followed by Extra and Float32 the two orders disagree.
struct Extra <: Number end
Base.promote_rule(::Type{Extra}, ::Type{Float64}) = Extra
Base.promote_rule(::Type{Extra}, ::Type{Float32}) = Float32

function check_promotion(nd, nl)
    data = ntuple(i -> nl == 1 && i == nd ? [Extra()] : [1.0], nd)
    live = nl == 1 ? (Float32[1],) : (ntuple(_ -> 1.0, nl - 2)..., Extra(), 1f0)
    expected = promote_type(Float64, map(eltype, data)..., map(eltype, live)...)
    op = RK._LSLocationCall(:test, nd, nl, ())
    # The plan may pass the authored location after the live arguments.
    loc = op(nothing, [0.0], data..., live..., BigFloat[1])
    @test eltype(loc) === expected
    @test loc.data === data && loc.live === live
end

function check(k, nd, nl)
    n = 4096
    rng = MersenneTwister(1234)
    X, y = randn(rng, n, nd), randn(rng, n)
    q, s = sin.(1:nd) ./ nd, 2.0
    inputs = nl == 1 ? (q,) : nl == nd ? Tuple(q) : (q..., 0.125)
    names = ntuple(j -> Symbol(:x, j), nd)
    bound = (; y, NamedTuple{names}(ntuple(j -> X[:, j], nd))...)
    right = -0.5 * sum(abs2, (y .- X * q .- (nl > nd ? 0.125 : 0.0)) ./ s)
    @testset "data $nd live $nl" begin
        check_promotion(nd, nl)
        for enabled in (false, true)
            f = prepare(k; want=:value, bound, bound_statistics=enabled, type_stability=:error)
            if enabled
                region = only(r.op for r in f.plan.recipes if r.op isa RK._LSRegion)
                total = only(r for r in region.fast.recipes if r.op isa RK._LSWeightedTotal)
                guard = only(r for r in f.plan.recipes if r.op isa RK._LSScaleGuard)
                w = only(c for c in f.constants if c isa RK._LSWeightedStatistics)
                @test typeof(total.op).parameters[2] == nd
                @test length(total.inputs) == 3 + nd + nl
                @test length(guard.inputs) == 2 + nl
                @test guard.op(w, s, inputs...)
            end
            @test f(inputs..., s) ≈ right rtol=2.0^-40
        end
    end
end

@testset "bound columns and live arguments of a fitted mean" begin
    check(data31, 31, 1)
    check(data32, 32, 1)
    check(live31, 31, 31)
    check(live32, 31, 32)
    check(data101, 101, 1)
    check(live101, 101, 101)
end

@testset "entries and magnitudes of scalar and mixed sources" begin
    for n in (1, 31, 32, 33, 101)
        xs = ntuple(i -> isodd(i) ? -Float64(i) : Float64(i), n)
        @test all(i -> RK._ls_dense_entry(xs, i) === xs[i], eachindex(xs))
        @test RK._ls_magnitude(xs) === Float64(n)
        mixed = (xs..., [2.0, -103.0], 5.0)
        @test RK._ls_dense_entry(mixed, n + 2) === -103.0
        @test RK._ls_dense_entry(mixed, n + 3) === 5.0
        @test RK._ls_magnitude(mixed) === 103.0
    end
end
end
