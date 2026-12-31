module ADNamedStorageTests

using ReactiveKernels, MutatingFunctions, Enzyme, Test
using DifferentiationInterface: AutoEnzyme, Constant
const Ext = Base.get_extension(ReactiveKernels, :ReactiveKernelsEnzymeExt)

# Count the bound vector as one field. Use two scalar types to exercise
# heterogeneous storage across the 32-field boundary in Base.values.
macro stored_model(name, fields)
    inputs = [Symbol(:c, i) for i in 1:(fields - 1)]
    ports = [:($x::$(isodd(i) ? :Float64 : :Int)) for (i, x) in enumerate(inputs)]
    scale = Expr(:call, :+, [:($x * a) for x in inputs]...)
    esc(quote
        @kernel $name(y::Vector{Float64}, $(ports...), a::Float64, b::Float64,
                      d::Float64, e::Float64, f::Float64) = begin
            s = $scale
            v = y .* s .+ b .+ d .+ e .+ f
            total = sum(v)
            return total
        end
    end)
end
@stored_model at_limit 32
@stored_model over_limit 33

function example(spec, fields, active)
    y = collect(1.0:100.0)
    c = NamedTuple(Symbol(:c, i) => (isodd(i) ? Float64(i) : i) for i in 1:(fields - 1))
    args = (0.5, 0.25, 1.0, 2.0, 3.0)
    k = prepare_nonallocating(prepare(spec; want = :total, bound = merge((; y), c)), args...)
    g = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), args...; active)
    dest = map(_ -> Ref(NaN), active)
    da = sum(y) * sum(1:(fields - 1))
    expected = (0.5 * da + 625.0, (da, ntuple(_ -> 100.0, length(active) - 1)...))
    (; g, dest, args, expected)
end

function check_gradient(g, dest, args, expected)
    total, out = ad_value_and_gradient!(g, dest, args...)
    @test out === dest
    @test (total, map(getindex, dest)) == expected
    bytes = @allocated ad_value_and_gradient!(g, dest, args...)
    # Registered Enzyme can allocate an IdSet when zeroing a tuple point.
    if isdefined(Enzyme, :has_dogfood_repair) && Enzyme.has_dogfood_repair(:make_zero_tuple_points)
        @test bytes == 0
    end
end

@testset "reusing gradient storage with 32 and 33 bound values" begin
    for (spec, fields) in ((at_limit, 32), (over_limit, 33))
        for active in ((:a, :b), (:a, :b, :d, :e, :f))
            (; g, dest, args, expected) = example(spec, fields, active)
            check_gradient(g, dest, args, expected)
        end
    end
end

function check_context(work, point, dest, context, ok)
    contexts = (Constant(context),)
    @test Ext._structured_destinations(point, dest, contexts) == ok
    @test Ext._interval_destinations!(work, point, dest, contexts) == ok
    @test (@allocated Ext._structured_destinations(point, dest, contexts)) == 0
    @test (@allocated Ext._interval_destinations!(work, point, dest, contexts)) == 0
end

@testset "both checks reach the final named field" begin
    work = Ext._ShadowIntervals()
    point, dest = (ones(3),), (zeros(3),)
    head = NamedTuple(Symbol(:c, i) => (isodd(i) ? Float64(i) : i) for i in 1:32)
    check_context(work, point, dest, NamedTuple(), true)
    check_context(work, point, dest, merge(head, (; tail = ones(3))), true)
    check_context(work, point, dest, merge(head, (; tail = dest[1])), false)
    # Fields of one type, alone and beside a number. A loop over the names boxed
    # them all at each step on Julia 1.12 in the second form only. Beyond 64
    # fields each check is a call.
    for n in (2, 18, 32, 33, 45, 64, 65, 200)
        fields = NamedTuple(Symbol(:v, i) => ones(3) for i in 1:(n - 1))
        apart, shared = merge(fields, (; tail = ones(3))), merge(fields, (; tail = dest[1]))
        for beside in (identity, x -> (x, 2.5))
            check_context(work, point, dest, beside(apart), true)
            check_context(work, point, dest, beside(shared), false)
        end
    end
    # Fields of several types, on both sides of 32 and of 64 fields.
    for n in (8, 32, 33, 64, 65)
        fields = NamedTuple(Symbol(:v, i) => (isodd(i) ? ones(3) : i) for i in 1:(n - 1))
        check_context(work, point, dest, merge(fields, (; tail = ones(3))), true)
        check_context(work, point, dest, merge(fields, (; tail = dest[1])), false)
    end
end

# Without the rewrites every stored value of this model is a vector.
@kernel vectors_only(x1::Vector{Float64}, x2::Vector{Float64}, x3::Vector{Float64},
                     y::Vector{Float64}, w::Vector{Float64}, b::Vector{Float64}, s::Float64) = begin
    ws = w .* s
    mu = b[1] .* x1 .+ b[2] .* x2 .+ b[3] .* x3
    p = plate(y, mu, ws) do yi, mi, scale
        -0.5 * ((yi - mi) / scale)^2
    end
    total::Float64 = sum(p)
    return total
end

# A function of its own: in a testset the type of `g` is not known, and Julia 1.10 then returns the result of the call in a box.
gradient_bytes(g, dest, b, s) = @allocated ad_value_and_gradient!(g, dest, b, s)

@testset "a gradient whose stored values all have one type" begin
    n = 40
    x = [Float64.(mod.(1:n, j + 1)) for j in 1:3]
    b, s, w = [1.0, -2.0, 0.5], 2.0, repeat([0.5, 1.0], n ÷ 2)
    z = Float64.(mod.(1:n, 5)) .- 2.0          # (y - mu) / (w * s)
    y = b[1] .* x[1] .+ b[2] .* x[2] .+ b[3] .* x[3] .+ z .* w .* s
    bound = (; x1 = x[1], x2 = x[2], x3 = x[3], y, w)
    slopes = [sum(xj .* z ./ (w .* s)) for xj in x]
    for simplify in (nothing, false)
        k = prepare_nonallocating(prepare(vectors_only; bound, simplify), b, s; simplify)
        g = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), b, s; active = (:b, :s))
        dest = (fill(NaN, 3), Ref(NaN))
        ad_value_and_gradient!(g, dest, b, s)
        total, out = ad_value_and_gradient!(g, dest, b, s)
        @test out === dest
        @test total ≈ -sum(abs2, z) / 2 rtol = 1e-12
        @test dest[1] ≈ slopes rtol = 1e-12
        @test dest[2][] ≈ sum(abs2, z) / s rtol = 1e-12
        gradient_bytes(g, dest, b, s)
        bytes = gradient_bytes(g, dest, b, s)
        if isdefined(Enzyme, :has_dogfood_repair) && Enzyme.has_dogfood_repair(:make_zero_tuple_points)
            @test bytes == 0
        end
    end
end

end
