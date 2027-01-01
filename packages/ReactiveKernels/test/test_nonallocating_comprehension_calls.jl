# A comprehension can keep its array even when its cell has no storage of its own.
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Test
import Enzyme

@kernel cc_add(x, w) = begin
    a = x + w
end
@kernel cc_typed(x::Float64, w::Float64) = begin
    a::Float64 = x + w
end
@kernel cc_multiply_add(x, w, z) = begin
    a = muladd(x, w, z)
end
@kernel cc_pair(x, w) = begin
    a = x + w
    b = x * w
    return a, b
end

@kernel cc_twice(v) = begin
    out = [cc_add(v[j], v[j]) for j in eachindex(v)]
end
@kernel cc_shift(v) = begin
    out = [cc_add(v[j], 1.5) for j in eachindex(v)]
end
@kernel cc_declared(v) = begin
    out = [cc_typed(v[j], 1.5) for j in eachindex(v)]
end
@kernel cc_three(v) = begin
    out = [cc_multiply_add(v[j], v[j], v[j]) for j in eachindex(v)]
end
@kernel cc_field(v) = begin
    out = [cc_pair(v[j], v[j]).a for j in eachindex(v)]
end

cc_bytes(k::K, v) where K = (k(v); k(v); @allocated k(v))

@testset "scalar kernel calls in comprehensions" begin
    v = [1.0, 2.0, 3.0]
    changed = [-2.0, 0.5, 4.0]
    for (spec, f) in ((cc_twice, x -> x + x), (cc_shift, x -> x + 1.5),
                      (cc_declared, x -> x + 1.5), (cc_three, x -> muladd(x, x, x)),
                      (cc_field, x -> x + x))
        k = prepare_nonallocating(spec, v; want = :out)
        out = k(v)
        @test out == f.(v)
        @test k(changed) === out
        @test out == f.(changed)
        @test cc_bytes(k, changed) == 0

        # A previous result passed back as an operand must survive the call.
        saved = copy(out)
        @test k(out) == f.(saved)
        @test out == saved
        @test k(Float64[]) isa Vector{Float64}
        @test isempty(k(Float64[]))
        @test k([v; changed]) == f.([v; changed])
    end
end

@kernel cc_ends(rows) = begin
    out = [isempty(row) ? 0.0 : cc_add(row[1], row[end]) for row in rows]
end
@kernel cc_total(v, offset) = begin
    shifted = [cc_add(v[j], offset) for j in eachindex(v)]
    products = [cc_pair(shifted[j], v[j]).b for j in eachindex(v)]
    total = sum(products)
end

@testset "guarded entries and derivatives of collected kernel calls" begin
    rows = [[1.0, 2.0, 3.0], Float64[], [-2.0]]
    ends = prepare_nonallocating(cc_ends, rows)
    @test ends(rows) == [4.0, 0.0, -4.0]
    @test ends(reverse(rows)) == [-4.0, 0.0, 4.0]

    x = [1.0, 2.0, 3.0]
    k = prepare_nonallocating(cc_total, x, 0.5; want = :total)
    ad = prepare_ad(k, AutoEnzyme(), x, 0.5; active = :v)
    for (v, offset) in ((x, 0.5), (reverse(x), -1.25))
        value, gradient = ad_value_and_gradient(ad, v, offset)
        @test value == sum((v .+ offset) .* v)
        @test gradient == 2 .* v .+ offset
    end
end
