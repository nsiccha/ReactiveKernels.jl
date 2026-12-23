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

# The functions of the frame, and the one that holds the keyword body of
# `_prepare_ad_operator`: Julia names it `#<function>#<number>`.
const _PC_FRAME = Any[_PC._ad_operator_attempt, _PC._ad_checked_preparation,
                      _PC._ad_prepare_and_check, _PC._ad_check_derivative,
                      _PC._ad_evaluation_report, _PC._pr_prepared_call,
                      _PC._pr_checking_sites, _PC._pr_verified_preparation]
append!(_PC_FRAME, (getfield(_PC, name) for name in names(_PC; all = true)
                    if occursin(r"^#_prepare_ad_operator#\d+$", String(name))))

_pc_frame_versions(f) = [version.specTypes for m in methods(f) for version in Base.specializations(m)]

@testset "the frame of a derivative preparation is compiled once for every kernel" begin
    @test length(_PC_FRAME) == 9
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    x = [0.3, -0.2, 0.5]
    first_kernel = prepare_nonallocating(prepare(_pc_ad_kernel_sin), x, 0.7)
    second_kernel = prepare_nonallocating(prepare(_pc_ad_kernel_cos), x, 0.7, 0.1)
    first_gradient = prepare_ad(first_kernel, backend, x, 0.7; active = (:x, :s))
    before = map(_pc_frame_versions, _PC_FRAME)
    second_gradient = prepare_ad(second_kernel, backend, x, 0.7, 0.1; active = (:x, :s))
    value, (dx, ds) = ad_value_and_gradient(first_gradient, x, 0.7)
    @test value ≈ sum(sin, 0.7 .* x)
    @test dx ≈ 0.7 .* cos.(0.7 .* x)
    @test ds ≈ sum(x .* cos.(0.7 .* x))
    value, (dx, ds) = ad_value_and_gradient(second_gradient, x, 0.7, 0.1)
    @test value ≈ sum(cos, 0.7 .* x) + 3 * 0.1
    @test dx ≈ -0.7 .* sin.(0.7 .* x)
    @test ds ≈ -sum(x .* sin.(0.7 .* x))
    # The first preparation went through every function here, and the second one
    # compiled none of them again. (The report of a derivative needs an Enzyme
    # that gives one.)
    for (f, versions) in zip(_PC_FRAME, before)
        f === _PC._ad_evaluation_report && !(_PC._DERIVATIVE_REPORTER[] isa Function) && continue
        @test !isempty(versions)
        @test setdiff(_pc_frame_versions(f), versions) == []
    end
    # None is compiled for a kernel's type, for the program to differentiate or
    # for the tuple of contexts handed to the backend.
    model_specific(T) = T isa Type && isconcretetype(T) &&
        (T <: _PC.PreparedKernel || T <: _PC.NonAllocatingKernel ||
         T <: _PC.PreparedADOperator || T <: Tuple{Vararg{DifferentiationInterface.Context}} && T !== Tuple{})
    for f in _PC_FRAME, version in _pc_frame_versions(f)
        @test !any(model_specific, Base.unwrap_unionall(version).parameters)
    end
    # One version for a gradient, whichever kernel: two kernels were prepared.
    for f in (_PC._ad_operator_attempt, _PC._ad_checked_preparation, _PC._ad_prepare_and_check)
        gradients = [version for version in _pc_frame_versions(f)
                     if Val{:gradient} in Base.unwrap_unionall(version).parameters]
        @test length(gradients) == 1
    end
end

end # module
