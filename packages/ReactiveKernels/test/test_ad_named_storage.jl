module ADNamedStorageTests

using ReactiveKernels, Enzyme, Test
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
    for n in (33, 200)
        fields = NamedTuple(Symbol(:v, i) => ones(3) for i in 1:(n - 1))
        check_context(work, point, dest, merge(fields, (; tail = ones(3))), true)
        check_context(work, point, dest, merge(fields, (; tail = dest[1])), false)
    end
end

end
