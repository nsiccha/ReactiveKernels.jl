module ADPreparationCompilesTests
using ReactiveKernels, MutatingFunctions, DifferentiationInterface, Enzyme, Test

# The frame of a derivative preparation hands a kernel, its exemplars and the
# program to differentiate from one phase to the next. It is compiled once, not
# once for every kernel a derivative is prepared for: compiled for a kernel's
# own types, each function of the frame had the operations over the kernel's
# whole argument list inlined into it.

const _PC = ReactiveKernels

@kernel _pc_ad_kernel_sin(x::Vector{Float64}, s::Float64) = begin
    cells = plate(x) do xi
        sin(s * xi)
    end
    total = sum(cells)
    return total
end

@kernel _pc_ad_kernel_cos(x::Vector{Float64}, s::Float64, t::Float64) = begin
    cells = plate(x) do xi
        cos(s * xi) + t
    end
    total = sum(cells)
    return total
end

@testset "the frame of a derivative preparation is compiled once for every kernel" begin
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    x = [0.3, -0.2, 0.5]
    first_kernel = prepare_nonallocating(prepare(_pc_ad_kernel_sin), x, 0.7)
    second_kernel = prepare_nonallocating(prepare(_pc_ad_kernel_cos), x, 0.7, 0.1)
    first_gradient = prepare_ad(first_kernel, backend, x, 0.7; active = (:x, :s))
    second_gradient = prepare_ad(second_kernel, backend, x, 0.7, 0.1; active = (:x, :s))
    value, (dx, ds) = ad_value_and_gradient(first_gradient, x, 0.7)
    @test value ≈ sum(sin, 0.7 .* x)
    @test dx ≈ 0.7 .* cos.(0.7 .* x)
    @test ds ≈ sum(x .* cos.(0.7 .* x))
    value, (dx, ds) = ad_value_and_gradient(second_gradient, x, 0.7, 0.1)
    @test value ≈ sum(cos, 0.7 .* x) + 3 * 0.1
    @test dx ≈ -0.7 .* sin.(0.7 .* x)
    @test ds ≈ -sum(x .* sin.(0.7 .* x))
    # The functions of the frame, and the one that holds the keyword body of
    # `_prepare_ad_operator`: Julia names it `#<function>#<number>`.
    frame = Any[_PC._ad_operator_attempt, _PC._ad_checked_preparation,
                _PC._ad_prepare_and_check, _PC._ad_check_derivative,
                _PC._ad_evaluation_report, _PC._pr_prepared_call,
                _PC._pr_checking_sites, _PC._pr_verified_preparation]
    bodies = [getfield(_PC, name) for name in names(_PC; all = true)
              if occursin(r"^#_prepare_ad_operator#\d+$", String(name))]
    @test length(bodies) == 1
    append!(frame, bodies)
    # None is compiled for a kernel's type, for the program to differentiate or
    # for the tuple of contexts handed to the backend.
    model_specific(T) = T isa Type && isconcretetype(T) &&
        (T <: _PC.PreparedKernel || T <: _PC.NonAllocatingKernel ||
         T <: _PC.PreparedADOperator || T <: Tuple{Vararg{DifferentiationInterface.Context}} && T !== Tuple{})
    for f in frame
        versions = [version for m in methods(f) for version in Base.specializations(m)]
        for version in versions
            @test !any(model_specific, Base.unwrap_unionall(version.specTypes).parameters)
        end
    end
    # One version for a gradient, whichever kernel: two kernels were prepared.
    for f in (_PC._ad_operator_attempt, _PC._ad_checked_preparation, _PC._ad_prepare_and_check)
        gradients = [version for m in methods(f) for version in Base.specializations(m)
                     if Val{:gradient} in Base.unwrap_unionall(version.specTypes).parameters]
        @test length(gradients) == 1
    end
end

end # module
