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

# Two more for the preparation with generated plate rules, which takes a way of
# its own through the frame.
@kernel _pc_ad_kernel_tanh(x::Vector{Float64}, s::Float64) = begin
    cells = plate(x) do xi
        tanh(s * xi)
    end
    total = sum(cells)
    return total
end

@kernel _pc_ad_kernel_atan(x::Vector{Float64}, s::Float64, t::Float64) = begin
    cells = plate(x) do xi
        atan(s * xi) + t
    end
    total = sum(cells)
    return total
end

# The functions of the frame, the checks of a kernel's ports, and the functions
# that hold the keyword bodies of `_prepare_ad_operator`, `_ad_call` and
# `_ad_validate_kernel`: Julia names them `#<function>#<number>`.
const _PC_FRAME = Any[_PC._ad_operator_attempt, _PC._ad_checked_preparation,
                      _PC._ad_prepare_and_check, _PC._ad_check_derivative,
                      _PC._ad_evaluation_report, _PC._pr_prepared_call,
                      _PC._pr_checking_sites, _PC._pr_verified_preparation,
                      _PC._pr_collecting_marks, _PC._with_task_value,
                      _PC._ad_active_selector, _PC._ad_active_index,
                      _PC._ad_alias_index, _PC._ad_output_positions,
                      _PC._ad_active_downstream, _PC._ad_validate_constant_boundary]
append!(_PC_FRAME, (getfield(_PC, name) for name in names(_PC; all = true)
                    if occursin(r"^#(_prepare_ad_operator|_ad_call|_ad_validate_kernel)#\d+$", String(name))))

_pc_frame_versions(f) = [version.specTypes for m in methods(f) for version in Base.specializations(m)]

# Whether a type is a kernel's, a prepared operator's or the tuple of contexts
# handed to the backend, and whether one is anywhere in it, as in the type of a
# closure over a kernel.
_pc_model_specific(T) = T isa Type && isconcretetype(T) &&
    (T <: _PC.PreparedKernel || T <: _PC.NonAllocatingKernel ||
     T <: _PC.PreparedADOperator || T <: Tuple{Vararg{DifferentiationInterface.Context}} && T !== Tuple{})
_pc_holds_kernel(T) = T isa DataType &&
    any(p -> _pc_model_specific(p) || _pc_holds_kernel(p), T.parameters)

prepare_ad_of(kernel, backend, x) = prepare_ad(kernel, backend, x, 0.7, 0.1; active = (:x, :s))

@testset "the frame of a derivative preparation is compiled once for every kernel" begin
    @test length(_PC_FRAME) == 19
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    x = [0.3, -0.2, 0.5]
    first_kernel = prepare_nonallocating(prepare(_pc_ad_kernel_sin), x, 0.7)
    second_kernel = prepare_nonallocating(prepare(_pc_ad_kernel_cos), x, 0.7, 0.1)
    first_gradient = prepare_ad(first_kernel, backend, x, 0.7; active = (:x, :s))
    before = map(_pc_frame_versions, _PC_FRAME)
    settings_before = _pc_frame_versions(task_local_storage)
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
    for f in _PC_FRAME, version in _pc_frame_versions(f)
        @test !any(_pc_model_specific, Base.unwrap_unionall(version).parameters)
    end
    # Base's `task_local_storage(f, key, value)` is compiled for the type of `f`:
    # the frame gives it no closure that holds the kernel.
    @test _pc_holds_kernel(typeof(let kernel = second_kernel; () -> kernel; end))
    @test filter(_pc_holds_kernel, setdiff(_pc_frame_versions(task_local_storage), settings_before)) == []
    # One version for a gradient, whichever kernel: two kernels were prepared.
    for f in (_PC._ad_operator_attempt, _PC._ad_checked_preparation, _PC._ad_prepare_and_check)
        gradients = [version for version in _pc_frame_versions(f)
                     if Val{:gradient} in Base.unwrap_unionall(version).parameters]
        @test length(gradients) == 1
    end
end

@testset "nor with generated plate rules ($setting)" for (setting, kernels) in (
        (true, (_pc_ad_kernel_sin, _pc_ad_kernel_cos)),
        (:vector, (_pc_ad_kernel_tanh, _pc_ad_kernel_atan)))
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    x = [0.3, -0.2, 0.5]
    first_kernel, second_kernel = with_plate_reverse(setting) do
        prepare_nonallocating(prepare(kernels[1]), x, 0.7), prepare_nonallocating(prepare(kernels[2]), x, 0.7, 0.1)
    end
    first_gradient = with_plate_reverse(setting) do
        prepare_ad(first_kernel, backend, x, 0.7; active = (:x, :s))
    end
    frame = Any[_PC._pr_prepared_call, _PC._pr_collecting_marks, _PC._pr_checking_sites, _PC._with_task_value]
    before = map(_pc_frame_versions, frame)
    settings_before = _pc_frame_versions(task_local_storage)
    # Called without a closure over the kernel here, which would be one itself.
    second_gradient = _PC._with_task_value(prepare_ad_of, _PC._PLATE_REVERSE_SCOPE, setting,
                                           second_kernel, backend, x)
    plain = prepare_ad_of(second_kernel, backend, x)
    value, gradient = ad_value_and_gradient(second_gradient, x, 0.7, 0.1)
    reference, expected = ad_value_and_gradient(plain, x, 0.7, 0.1)
    @test value ≈ reference
    @test gradient[1] ≈ expected[1]
    @test gradient[2] ≈ expected[2]
    for (f, versions) in zip(frame, before)
        @test !isempty(versions)
        @test setdiff(_pc_frame_versions(f), versions) == []
    end
    @test filter(_pc_holds_kernel, setdiff(_pc_frame_versions(task_local_storage), settings_before)) == []
end

@testset "a task value holds during the call only" begin
    key = :_pc_task_value
    value() = get(task_local_storage(), key, :unset)
    call(args...) = (value(), args)
    @test _PC._with_task_value(call, key, 1, :a, 2) == (1, (:a, 2))
    @test value() === :unset
    @test _PC._with_task_value(key, 1) do
        inner = _PC._with_task_value(value, key, nothing)
        (inner, value())
    end == (nothing, 1)
    @test_throws ErrorException _PC._with_task_value(error, key, 1, "stop")
    @test value() === :unset
    # A value set outside comes back, `nothing` included.
    task_local_storage(key, nothing) do
        @test _PC._with_task_value(value, key, 2) == 2
        @test value() === nothing
    end
end

end # module
