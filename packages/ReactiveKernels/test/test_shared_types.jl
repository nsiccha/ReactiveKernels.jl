module SharedTypesTest

# Plates and scans whose cells or steps build an array of a type that they share, as `T` with
# `T = eltype(x)`: Julia types the same loop, and so must the prepared kernel.

using ReactiveKernels, DifferentiationInterface, Enzyme, Test

@kernel sty_plate(x::Vector{Float64}) = begin
    T = eltype(x)
    cells = plate(x, Ref(T)) do v, S
        sum(S[v * v, 2.0])
    end
    y = sum(cells)
end
@kernel sty_captured(x::Vector{Float64}) = begin
    T = float(promote_type(eltype(x), Int))
    y = plate(x) do v
        sum(T[v * v, 2.0])
    end
end
@kernel sty_nested(x::Vector{Float64}) = begin
    T = eltype(x)
    cells = plate(x) do v
        sum(plate(x) do w
            sum(T[v * w, w])
        end)
    end
    y = sum(cells)
end
@kernel sty_given(x::Vector{Float64}, T::Type) = begin
    S = float(T)
    y = sum(plate(x) do v
        sum(S[v, 2])
    end)
end
@kernel sty_scan(x::Vector{Float64}) = begin
    T = eltype(x)
    y = scan(x; init = 0.0) do s, v
        u = s + sum(T[v * v, 2.0])
        (u, u)
    end
end
@kernel sty_scan_in_cells(x::Vector{Float64}) = begin
    T = eltype(x)
    cells = plate(x) do w
        t = scan(x; init = 0.0) do s, v
            u = s + sum(T[v, w])
            (u, u)
        end
        sum(t)
    end
    y = sum(cells)
end

pairs_of(x) = eltype(x)[v * v + 2.0 for v in x]
const REFERENCES = (
    sty_plate = (sty_plate, x -> sum(pairs_of(x))),
    sty_captured = (sty_captured, pairs_of),
    sty_nested = (sty_nested, x -> sum(Float64[sum(Float64[v * w + w for w in x]) for v in x])),
    sty_scan = (sty_scan, x -> cumsum(pairs_of(x))),
    sty_scan_in_cells = (sty_scan_in_cells, x -> sum(Float64[sum(cumsum(Float64[v + w for v in x])) for w in x])))

@testset "plates and scans that share a type" begin
    x = [1.5, -2.0, 0.25]
    @testset "$name" for (name, (spec, reference)) in pairs(REFERENCES)
        # A warning would say that Julia does not know the type of a value.
        kernel = @test_logs min_level = Base.CoreLogging.Warn prepare(spec; want = :y, type_stability_level = :values)
        for input in (x, x[1:1], Float64[])
            @test @inferred(kernel(input)) ≈ reference(input)
        end
    end
    given = prepare(sty_given; want = :y)
    @test given(x, Int) == sum(x) + 6 && given(Float64[], Int) === 0.0
    @testset "gradient of $name" for name in (:sty_plate, :sty_nested, :sty_scan_in_cells)
        kernel, h = prepare(REFERENCES[name][1]; want = :y), 1e-6
        ad = prepare_ad(kernel, AutoEnzyme(; mode = Enzyme.Reverse), x; active = :x)
        value, gradient = ad_value_and_gradient(ad, x)
        differences = [(kernel(x .+ h .* (1:3 .== i)) - kernel(x .- h .* (1:3 .== i))) / 2h for i in 1:3]
        @test value ≈ kernel(x)
        @test gradient ≈ differences rtol = 1e-6
    end
end

end
