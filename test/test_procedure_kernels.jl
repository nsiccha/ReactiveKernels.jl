module ProcedureKernelTests

# A kernel as a callee of a procedure, and a procedure as one kernel.

import ReactiveKernelsJAX
using ReactiveKernels, ReactiveKernelsCpp
using ReactiveKernels.Procedures
using Test

const RK = ReactiveKernels
const V = Vector{Float64}

include("procedure_cases.jl")

@kernel quadratic(q::Vector{Float64}, precision::Vector{Float64}) = begin
    scaled = precision .* q
    value = -sum(q .* scaled) / 2
    gradient = -scaled
end
@kernel moved(x::Vector{Float64}, v::Vector{Float64}, h::Float64) = begin
    y = x .+ h .* v
end
@kernel halved(h::Float64) = begin
    half = h / 2
end
@kernel constant() = begin
    three::Float64 = 3.0
end

# A leapfrog trajectory whose arithmetic is in kernels.
function trajectory(gradient)
    move = KernelCallee(moved)
    Procedure(:trajectory; inputs = [:q => V, :p => V, :precision => V, :h => Float64, :steps => Int],
        outputs = (:q, :p, :value), body = [
            Call(:half, KernelCallee(halved), :h),
            Call((:value, :g), gradient, (:q, :precision)),
            Repeat(:steps, [Call(:p, move, (:p, :g, :half)), Call(:q, move, (:q, :p, :h)),
                Call((:value, :g), gradient, (:q, :precision)), Call(:p, move, (:p, :g, :half))])])
end
const GRADIENT = KernelCallee(quadratic; want = (:value, :gradient))

function by_hand(q, p, precision, h, steps)
    gradient(q) = (s = precision .* q; (-sum(q .* s) / 2, -s))
    value, g = gradient(q)
    for _ in 1:steps
        p = p .+ (h / 2) .* g
        q = q .+ h .* p
        value, g = gradient(q)
        p = p .+ (h / 2) .* g
    end
    (; q, p, value)
end
const ARGUMENTS = ([0.3, -1.2, 0.7], [1.0, 0.5, -0.25], [1.0, 2.0, 0.5], 0.1)

@testset "a kernel is a callee" begin
    @test callee_name(GRADIENT) === :value_gradient
    @test output_types(GRADIENT, (V, V)) == (Float64, V)
    # One WANT is one output, whether it was named alone or in a tuple.
    @test output_types(KernelCallee(quadratic; want = :value), (V, V)) == (Float64,)
    @test output_types(KernelCallee(quadratic; want = (:value,)), (V, V)) == (Float64,)
    # The cut chooses the inputs and their order.
    cut = KernelCallee(quadratic; have = (:scaled, :q), want = :value)
    @test cut.prepared([2.0, 2.0], [1.0, 3.0]) == -4.0
    @test_throws "takes 2 values (q, precision), not 1" output_types(GRADIENT, (V,))
    @test_throws ProcedureError output_types(GRADIENT, (Int, V))
    # A kernel without inputs.
    p = Procedure(:three; inputs = [:x => Float64], outputs = :y, body = [Call(:y, KernelCallee(constant), ())])
    @test interpret(p, 1.0) === 3.0
    @test prepare(KernelSpec(p))(1.0) === 3.0
end

@testset "a procedure of kernels gives the results of the hand-written loop" begin
    p = trajectory(GRADIENT)
    kernel = prepare(KernelSpec(p); type_stability = :error)
    for steps in (0, 1, 7)
        expected = by_hand(ARGUMENTS..., steps)
        @test interpret(p, ARGUMENTS..., steps) == expected
        @test @inferred(kernel(ARGUMENTS..., steps)) == expected
    end
    @test_throws "repeat count must be nonnegative" kernel(ARGUMENTS..., -1)
end

@testset "an open call is supplied when the kernel is built" begin
    p = trajectory(External(:target; inputs = (V, V), outputs = (Float64, V)))
    expected = by_hand(ARGUMENTS..., 3)
    @test_throws "the open call `target` needs a kernel or a function" KernelSpec(p)
    child = extract(quadratic; want = (:value, :gradient))
    @test prepare(KernelSpec(p; externals = (; target = child)))(ARGUMENTS..., 3) == expected
    target = (q, precision) -> (-sum(q .* (precision .* q)) / 2, -(precision .* q))
    @test prepare(KernelSpec(p; externals = (; target)))(ARGUMENTS..., 3) == expected
end

@testset "every shared case as one kernel gives the reference results" begin
    for case in PROCEDURE_CASES, p in (case.procedure, update_in_place(case.procedure))
        kernel = prepare(KernelSpec(p; externals = CASE_FUNCTIONS))
        for arguments in case.arguments
            kept = deepcopy(arguments)
            expected = interpret(case.procedure, arguments...; externals = CASE_FUNCTIONS)
            @test same_results(kernel(arguments...), expected)
            @test arguments == kept
        end
        for (arguments, site) in case.failures
            @test_throws RK.Procedures.exception(site) kernel(arguments...)
        end
    end
end

@testset "a mapped kernel" begin
    p = Procedure(:columns; inputs = [:q => Matrix{Float64}, :precision => V], outputs = (:values, :gradients),
        body = [Call((:values, :gradients), Mapped(GRADIENT; mapped = (true, false)), (:q, :precision))])
    q, precision = [1.0 2; 3 4; 5 6], [1.0, 2.0, 0.5]
    each = [by_hand(q[:, j], zeros(3), precision, 0.0, 0).value for j in 1:2]
    @test interpret(p, q, precision) == (values = each, gradients = -(precision .* q))
    kernel = prepare(KernelSpec(p); type_stability = :error)
    @test @inferred(kernel(q, precision)) == (values = each, gradients = -(precision .* q))
end

@testset "a port needs a plain name" begin
    named(n) = KernelSpec(Procedure(:same; inputs = [n => Float64], outputs = n, body = Step[]))
    @test prepare(named(:x))(2.0) === 2.0
    for n in (Symbol("#x"), :result, :end)
        @test_throws "cannot name a kernel port" named(n)
    end
end

@testset "the kernel of a procedure is emitted by the source generators" begin
    p = trajectory(GRADIENT)
    spec = KernelSpec(p)
    @test occursin("def kernel", RK.jax_source(spec).text)
    @test occursin("int trajectory", RK.cpp_source(spec; want = :result, runtime = :portable, name = :trajectory))
end

@kernel single_scale(x::Float32) = begin
    y = 2x
    big = x > 1
end
@testset "a callee from a prepared kernel, and numbers of 32 bits per slice" begin
    @test KernelCallee(moved).prepared isa ReactiveKernels.PreparedKernel
    want = Tuple(moved.want_names)
    ready = prepare(moved; want = length(want) == 1 ? only(want) : want)
    callee = KernelCallee(moved; prepared = ready)
    @test callee.prepared === ready
    # Given types are taken as they are.
    known = KernelCallee(moved; prepared = ready, results = Tuple(Vector{Float64} for _ in want))
    @test Procedures.output_types(known, Tuple(Vector{Float64} for _ in known.inputs)) == known.results
    @test_throws "`prepared` is not `prepare` of that cut" KernelCallee(single_scale; prepared = ready)
    @test_throws "`results` has 1 types" KernelCallee(single_scale; results = (Float32,))
    mapped = Procedure(:mapped; inputs = [:xs => Vector{Float32}], outputs = (:y, :big),
        body = [Call((:y, :big), Mapped(KernelCallee(single_scale; want = (:y, :big)); mapped = (true,)), :xs)])
    @test values(interpret(mapped, Float32[0.5, 2.0])) == (Float32[1.0, 4.0], [false, true])
    @test values(prepare(KernelSpec(mapped))(Float32[0.5, 2.0])) == (Float32[1.0, 4.0], [false, true])
end

end
