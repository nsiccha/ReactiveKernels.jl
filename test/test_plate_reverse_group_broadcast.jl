module PlateReverseGroupBroadcastTests
using ReactiveKernels, DifferentiationInterface, Enzyme, MutatingFunctions, Test
const RK = ReactiveKernels

@testset "an extracted pointwise plate writes activity into its caller's buffer" begin
    producer = RK._PlateProgram(:(function (input, output, shape_only)
        for i in eachindex(input)
            output[i] = input[i] * length(shape_only)
        end
        nothing
    end), nothing, false)
    call = Expr(:call, producer, :source, :destination, :sizes)
    @test :destination in RK._pr_body_activity(call, Set([:source]))
    @test !(:destination in RK._pr_body_activity(call, Set([:sizes])))
end

@kernel group_bias(rows::Vector{Vector{Float64}}, ids::Vector{Int}, intercept::Float64,
                   effects::Vector{Float64}, weight::Float64) = begin
    offsets = intercept .+ effects
    totals = plate(ids) do i
        row = rows[i]
        offset = offsets[i]
        terms = plate(row) do x
            sin(x + offset)
        end
        subtotal::Float64 = sum(terms)
        subtotal
    end
    result = weight * sum(totals)
    return result
end

@testset "shared and indexed contributions to a nested broadcast" begin
    rows = [[0.1, 0.8], Float64[], [-0.2]]
    ids = [3, 1, 2, 1, 3]
    shift, effects, weight = 0.2, [-0.4, 0.9, 1.1], -1.7
    args = (rows, ids, shift, effects, weight)
    for enabled in (false, true)
        ad = with_plate_reverse(enabled) do
            k = prepare_nonallocating(group_bias, args...)
            prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), args...;
                       active = (:intercept, :effects))
        end
        for order in (ids, [2, 2], Int[]), intercept in (shift, -0.7)
            value = 0.0
            device = zero(effects)
            for i in order, x in rows[i]
                z = x + (intercept + effects[i])
                value += weight * sin(z)
                device[i] += weight * cos(z)
            end
            primal, (shared, indexed) =
                ad_value_and_gradient(ad, rows, order, intercept, effects, weight)
            @test primal ≈ value
            @test shared ≈ sum(device)
            @test indexed ≈ device
        end
    end
end

@kernel group_affine_bias(rows::Vector{Vector{Float64}}, ids::Vector{Int32},
                          intercept::Float64, scale::Float64,
                          effects::AbstractVector{Float64}, weight::Float64) = begin
    offsets = intercept .+ scale .* effects
    totals = plate(ids) do i
        row = rows[i]
        offset = offsets[i]
        terms = plate(row) do x
            sin(x + offset)
        end
        subtotal::Float64 = sum(terms)
        subtotal
    end
    result = weight * sum(totals)
    return result
end

@kernel group_commuted_diff(rows::Vector{Vector{Float64}}, ids::Vector{Int},
                            intercept::Float64, effects::Vector{Float64}, weight::Float64) = begin
    offsets = effects .- intercept
    totals = plate(ids) do i
        row = rows[i]
        offset = offsets[i]
        terms = plate(row) do x
            sin(x + offset)
        end
        subtotal::Float64 = sum(terms)
        subtotal
    end
    result = weight * sum(totals)
    return result
end

@testset "affine, commuted, difference, SubArray, and Int32 group broadcasts use generated reverse" begin
    rows = [[0.1, 0.8], Float64[], [-0.2, 0.4]]
    ids32 = Int32[3, 1, 2, 1, 3]
    mat = [-0.4 9.0; 0.9 8.0; 1.1 7.0]
    effects_view = view(mat, :, 1)
    intercept, scale, weight = 0.2, 1.5, -1.7

    for effects in ([-0.4, 0.9, 1.1], effects_view)
        args = (rows, ids32, intercept, scale, effects, weight)
        vals = map((false, true)) do enabled
            with_plate_reverse(enabled) do
                k = prepare_nonallocating(group_affine_bias, args...)
                ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), args...;
                                active = (:intercept, :scale, :effects))
                ad_value_and_gradient(ad, args...)
            end
        end
        @test vals[2][1] ≈ vals[1][1]
        @test vals[2][2][1] ≈ vals[1][2][1]
        @test vals[2][2][2] ≈ vals[1][2][2]
        @test vals[2][2][3] ≈ vals[1][2][3]
    end

    ids = Int[3, 1, 2, 1, 3]
    eff = [-0.4, 0.9, 1.1]
    cargs = (rows, ids, intercept, eff, weight)
    cvals = map((false, true)) do enabled
        with_plate_reverse(enabled) do
            k = prepare_nonallocating(group_commuted_diff, cargs...)
            ad = prepare_ad(k, AutoEnzyme(; mode = Enzyme.Reverse), cargs...;
                            active = (:intercept, :effects))
            ad_value_and_gradient(ad, cargs...)
        end
    end
    @test cvals[2][1] ≈ cvals[1][1]
    @test cvals[2][2][1] ≈ cvals[1][2][1]
    @test cvals[2][2][2] ≈ cvals[1][2][2]
end
end
