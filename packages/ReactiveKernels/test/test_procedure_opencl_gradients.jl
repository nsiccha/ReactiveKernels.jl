module ProcedureOpenCLGradientTests

using ReactiveKernels
using ReactiveKernels.Procedures
using ReactiveKernels.ProceduresDevice
import Enzyme, KernelAbstractions
using Test

const V = Vector{Float64}

@kernel steered(q::V, control::V, data::V, scale::Float64) = begin
    lp = -sum(abs2, q .* exp.(control) .- data) / 2 + 0.0 * scale
end
@kernel sine(q::V, control::V, data::V, scale::Float64) = begin
    lp = -sum(abs2, q .* control .- data) / 2 + sin(q[1]) + 0.0 * scale
end
@kernel exponential(q::V, control::V, data::V, scale::Float64) = begin
    lp = -sum(abs2, q .- data) / 2 + exp(q[1]) * scale
end
@kernel product(q::V, control::V, data::V, scale::Float64) = begin
    lp = -sum(abs2, (control * control') * q .- data) / 2 + 0.0 * scale
end
@kernel joined_density(q::V, y0::V) = begin
    x = plate(q, y0) do a, b
        b > 1 ? -b * a^2 : 3a
    end
    lp = sum(abs2, x)
end

first_item(x::Matrix) = x[:, 1]
first_item(x::Shared) = x.array
first_item(x::Number) = x

# All items here need the same storage. Reuse it with changed inputs and
# reset the status and outputs so a launch that writes nothing cannot pass.
function check_gradient(density, inputs, batches; bound = (;))
    have = Tuple(first.(inputs))
    outputs = (:value, :g)
    call = External(:slope; inputs = Tuple(last.(inputs)), outputs = (Float64, V))
    p = Procedure(:evaluate; inputs, outputs, body = [Call(outputs, call, have)])
    externals = (; slope = DeviceGradient(KernelCallee(density; have, want = :lp, bound)))
    storage = storage_needed(p, map(first_item, first(batches))...; externals)
    items = size(batches[1][1], 2)
    m = prepare_device(p, items; storage, externals, derivatives = true)
    for batch in batches
        plain = (fill(NaN, items), fill(NaN, size(first(batch))))
        device = map(copy, plain)
        status = fill(-1, items)
        launch!(m, status, plain, batch)
        @test all(iszero, status)
        launch!(KernelAbstractions.CPU(), m, fill!(status, -1), device, batch)
        @test all(iszero, status)
        for i in 1:items
            @test device[1][i] ≈ plain[1][i]
            @test device[2][:, i] ≈ plain[2][:, i]
        end
    end
end

# CPU() before 0.10 runs Julia, so it cannot exercise the OpenCL compiler.
const repairs = (:opencl_builtins, :exception_site_errors, :opencl_tape,
                 :opencl_private_additions, :device_constant_fields)
const opencl = pkgversion(KernelAbstractions) >= v"0.10" &&
    isdefined(Enzyme, :has_dogfood_repair) && all(Enzyme.has_dogfood_repair, repairs)

@testset "DeviceGradient on the OpenCL CPU backend" begin
    if opencl
        q = [1.0 2.0 3.0; 4.0 5.0 6.0]
        control = [0.1 0.2 0.3; 0.3 0.2 0.1]
        data = [0.5, 1.5]
        inputs = [:q => V, :control => V, :data => V, :scale => Float64]
        batches = ((q, control, Shared(data), 1.3), (-q, 2 .* control, Shared(data), 0.7))
        @testset "$name" for (name, density) in (("exp.(control)", steered), ("sin(q[1])", sine),
                                                ("exp(q[1])", exponential), ("matrix product", product))
            # The product stores its intermediate beside the constant input.
            if density === product && !Enzyme.has_dogfood_repair(:stored_ranges)
                @test_skip Enzyme.has_dogfood_repair(:stored_ranges)
            else
                check_gradient(density, inputs, batches)
            end
        end
        @testset "joined branches over bound data" begin
            y0 = [0.5, 1.5, 1.2]
            positions = [i + 3.0 * s for i in 1:3, s in 0:2]
            check_gradient(joined_density, [:q => V], ((positions,), (-positions ./ 2,)); bound = (; y0))
        end
    else
        @test_skip opencl
    end
end

end
