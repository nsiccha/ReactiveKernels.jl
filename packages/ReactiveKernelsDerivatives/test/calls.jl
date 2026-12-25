# Called functions, owned rules and the laws of ReactiveKernelsDistributionKernels.
# Each gradient against Enzyme and against a central difference.

module Calls
using ReactiveKernels, ReactiveKernelsDerivatives, Test
using ReactiveKernels.Procedures, ReactiveKernels.ProceduresDevice
using DifferentiationInterface: AutoEnzyme
import Enzyme, ReactiveKernelsJS

module In64
const T = Float64
include("calling.jl")
end
module In32
const T = Float32
include("calling.jl")
end
module Laws
include("laws.jl")
end

central(f, x::Vector; step = cbrt(eps())) = map(eachindex(x)) do i
    h = step * max(1, abs(x[i]))
    up, down = copy(x), copy(x)
    up[i] += h
    down[i] -= h
    (f(up) - f(down)) / (up[i] - down[i])
end
function compare(kernel, q::Vector{T}, data...; step = cbrt(eps())) where {T}
    value, given = prepare(gradient_kernel(kernel; active = :q))(q, data...)
    theirs, expected = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)(q, data...)
    @test typeof(value) === typeof(theirs) && given isa Vector{T}
    @test value ≈ theirs rtol = 16eps(T)
    @test given ≈ expected rtol = 64eps(T)
    density = prepare(kernel)
    T === Float64 && @test given ≈ central(x -> density(x, data...), q; step) rtol = 1e-6
end

@testset "calls: $name, $(M.T)" for M in (In64, In32), name in (:recorded, :lowered, :default_argument, :early_return,
        :tuple_result, :last_arguments, :whole_arrays, :dotted_helper, :converted_result, :rounded_result, :shape_of_the_call, :loop_in_a_helper, :of_captured_data,
        :calls_a_kernel, :of_a_value, :of_a_closure)
    # A step that a value rounded to 32 bits still shows.
    step = name === :converted_result ? 2.0^-7 : cbrt(eps())
    foreach(q -> compare(getglobal(M, name), q, M.T[0.75, -0.5]; step), (M.T[0.5, 1.25], M.T[1.5, 0.25]))
end

@testset "calls: the method for the types it is written for" begin
    chosen(k) = prepare(gradient_kernel(In64.chooses; active = :q, types = (; k = typeof(k))); want = :q_bar)([0.5, 1.0], k)
    @test chosen(3.0) == [3.0, 0.0]
    @test chosen(Int32(3)) == [9.0, 0.0]
end

# One call of a gradient in the form that runs on a GPU, and what a second one allocates.
@noinline bytes(m, numbers, results, inputs) = @allocated launch!(m, numbers, results, inputs)
function on_device(g, q::V, y::Y) where {V,Y}
    once = Procedure(:once; inputs = Pair{Symbol,DataType}[:q => V, :y => Y], outputs = (:lp, :slope),
        body = [Call((:lp, :slope), KernelCallee(g; want = (:lp, :q_bar)), (:q, :y))])
    p = update_in_place(once)
    m = prepare_device(p, 1; storage = storage_needed(p, q, y))
    results, inputs = (zeros(1), zeros(length(q), 1)), (reshape(q, :, 1), y isa Number ? [y] : reshape(y, :, 1))
    numbers = [-1]
    @test all(iszero, launch!(m, numbers, results, inputs))
    bytes(m, numbers, results, inputs)
    @test bytes(m, numbers, results, inputs) == 0
    results[1][1], results[2][:, 1]
end
@testset "calls: other targets, $name" for (name, M, y) in ((:lowered, In64, [0.75, -0.5]), (:tuple_result, In64, [0.75, -0.5]),
        (:whole_arrays, In64, [0.75, -0.5]), (:dotted_helper, In64, [0.75, -0.5]), (:calls_a_kernel, In64, [0.75, -0.5]),
        (:of_normal, Laws, 0.5), (:of_poisson_log_rate, Laws, 3), (:of_binomial_logit, Laws, 3))
    g, q = gradient_kernel(getglobal(M, name); active = :q), [1.5, 0.75]
    value, slope = prepare(g)(q, y)
    close((v, s)) = isapprox(v, value; rtol = 8eps()) && isapprox(s, slope; rtol = 16eps())
    @test close(on_device(g, q, y))
    ReactiveKernelsJS.default_node() === nothing ||
        @test close(only(ReactiveKernels.js_run(ReactiveKernels.js_source(g; name = :f), :f, [(q, y)])).value)
end

@testset "calls: no entry, no call, $(M.T)" for M in (In64, In32)
    slope = prepare(gradient_kernel(M.only_for_entries; active = :q))
    @test slope(M.T[], M.T[-1]) == (0, M.T[])
    @test_throws DomainError slope(M.T[2], M.T[-1])
    compare(M.only_for_entries, M.T[1.5, 1.25], M.T[0.75, 0.5])
    compare(M.only_for_entries, M.T[1.5, 1.25], M.T[0.75, 0.5])
end

@testset "calls: refused by name" begin
    @test_throws "`rand` reads none of them" gradient_kernel(In64.draws; active = :q)
    @test_throws "`calls_itself` calls itself" gradient_kernel(In64.recursive; active = :q)
    @test_throws "`fills!` changes what it is given" gradient_kernel(In64.writes_an_array; active = :q)
    @test_throws "reads the bits" gradient_kernel(In64.reads_bits; active = :q)
    @test_throws "makes a number from its bits" gradient_kernel(In64.reads_far_bits; active = :q)
    @test_throws "`total_of`" gradient_kernel(In64.has_a_loop; active = :q)
end

@testset "laws: $name" for (name, points) in pairs(Laws.LAWS)
    for y in points, q in ([1.5, 0.75], [0.6, 2.0])
        compare(getglobal(Laws, name), q, y)
    end
end
end
