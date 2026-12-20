module PlateProgramMarkerTests
using ReactiveKernels, Test

# A plate that runs as a program of its own (`_PlateProgram`) takes as
# parameters the names it reads that the rest of the body binds. Its loop's
# `@inbounds` markers, `Expr(:inbounds, true)` and `Expr(:inbounds, :pop)`, read
# nothing; nor do `:meta` (`:inline`), `:loopinfo` or `:boundscheck`. A model
# value named `pop` that depends on an earlier plate was taken for a read of
# that plate, which then ran before `pop` was bound (`UndefVarError: pop not
# defined`, todo 0v70ahy, RKPPL's `pop ~ design_effects(Xm, 2)`).
@kernel marker_names(x::Vector{Float64}) = begin
    shifted = plate(x) do xi
        xi + 1.0
    end
    pop = sum(shifted)
    inline = pop + 1.0
    scaled = plate(shifted) do s
        s * pop + inline
    end
    total::Float64 = sum(scaled)
    return total
end

@testset "a value named like a loop marker is no read of an earlier plate" begin
    k = prepare(marker_names)
    for x in ([0.5, -1.0, 2.0], [3.0], Float64[])
        shifted = x .+ 1.0
        pop = sum(shifted; init = 0.0)
        @test k(x) ≈ sum(shifted .* pop .+ (pop + 1.0); init = 0.0)
    end
end

# On Julia 1.10 the expanded @simd loop called the input vector as zero(n).
@kernel observed(zero::AbstractVector{Float64}, a::Float64) = begin
    pw = plate(zero, a) do z, mu
        d::Float64 = (z - mu)^2
        d
    end
    loss::Float64 = sum(pw)
    return loss
end

@kernel renamed(target::AbstractVector{Float64}, a::Float64) = begin
    pw = plate(target, a) do z, mu
        d::Float64 = (z - mu)^2
        d
    end
    loss::Float64 = sum(pw)
    return loss
end

# The cell can reuse the input's name, and the next input can already have
# the spelling the lowering would choose for that first input.
@kernel reused(zero::AbstractVector{Float64}, zero_1::Float64) = begin
    pw = plate(zero, zero_1) do zero, mu
        (zero - mu)^2
    end
    loss::Float64 = sum(pw)
    return loss
end

@testset "a summed plate keeps its loop globals separate from inputs" begin
    k = prepare(observed)
    control = prepare(renamed)
    same = prepare(reused)
    for x in (Float64[], [0.0], [1.0, -0.5, 2.0])
        expected = sum(abs2, x .- 0.1)
        @test k(x, 0.1) == control(x, 0.1)
        @test k(x, 0.1) ≈ expected
        @test same(x, 0.1) ≈ expected
        @test prepare(observed; bound = (; zero = x))(0.1) ≈ expected
    end
end

end
