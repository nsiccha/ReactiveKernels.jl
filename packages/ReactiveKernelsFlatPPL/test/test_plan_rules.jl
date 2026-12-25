module FlatPPLPlanRules

using Test
import ReactiveKernels as RK
import ReactiveKernelsFlatPPL
using ReactiveKernels: @kernel, plate

# FlatPPL has no conversion to emit, so a local that would change its value is
# refused, and one that keeps it leaves no trace: here an integer that becomes
# the same real number.
@kernel same_type_local(x::Vector{Float64}, g::Vector{Int64}, b::Vector{Float64}) = begin
    y::Vector{Float64} = x
    z = plate(y, g) do xi, gi
        e::Float64 = xi - b[gi]
        e * e
    end
    return z
end

@kernel no_local(x::Vector{Float64}, g::Vector{Int64}, b::Vector{Float64}) = begin
    z = plate(x, g) do xi, gi
        e = xi - b[gi]
        e * e
    end
    return z
end

@kernel widened_half(n::Int64) = begin
    y::Float64 = n
    z = y / 2
    return z
end

@kernel half(n::Int64) = begin
    z = n / 2
    return z
end

@kernel integer_local(x::Float64) = begin
    y::Int64 = x
    z = y / 2
    return z
end

@kernel converted_cells(x::Vector{Float64}) = begin
    cells::Vector{Int64} = plate(x) do xi
        xi * 2.0
    end
    z = sum(cells)
    return z
end

@testset "a plan's shared rules in FlatPPL" begin
    data = (; x = [1.0, 2.0, 4.0], g = [2, 1, 2], b = [0.5, -1.0])
    @test RK.flatppl_source(same_type_local, data).text == RK.flatppl_source(no_local, data).text
    @test RK.flatppl_source(widened_half, (; n = 5)).text == RK.flatppl_source(half, (; n = 5)).text
    keeps = ReactiveKernelsFlatPPL._FlatPPL.keeps_value
    @test keeps(Vector{Int64}, Vector{Float64}) && keeps(typeof(view([1.0], 1:1)), Vector{Float64})
    @test !keeps(Vector{Float64}, Vector{Int64}) && !keeps(Float64, Float32)
    @test_throws "local conversion of y" RK.flatppl_source(integer_local, (; x = 2.0))
    @test_throws "local conversion of cells" RK.flatppl_source(converted_cells, (; x = [1.0, 2.5]))
end

end
