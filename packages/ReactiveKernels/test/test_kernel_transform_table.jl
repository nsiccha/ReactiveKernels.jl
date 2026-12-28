module KernelTransformTableTests

# What each transform of a kernel gives, alone and after another one: a kernel,
# which other kernels can call and every target prints, or a Julia function,
# which ends the chain. The text in `kernel_transform_table.txt` is what holds
# today, refusals included, and this test fails when a cell changes. `jax_source`
# and `cpp_source` take a kernel, or a plan of one, and no prepared function. What
# the printed JAX and C++ compute is tested in `test_derivative_kernels.jl`.
# The transforms of methods have a table of their own: `test_procedure_table.jl`.

import ReactiveKernelsJAX
using ReactiveKernels, ReactiveKernelsCpp
using DifferentiationInterface
import Enzyme
using MutatingFunctions
using Test

@kernel spring(x::Vector{Float64}, c::Vector{Float64}, s::Float64) = begin
    scaled = c .* s
    energy = sum(abs2, x .- scaled) / 2
end

const ONE, C, S = [1.0, 2.0], [0.5, 0.25], 2.0
const MANY = [1.0 3.0; 2.0 4.0]
energy(x) = sum(abs2, x .- C .* S) / 2
slope(x) = x .- C .* S

# A kernel that calls `inner` and returns what it returns.
function calling(inner, inputs, x)
    Core.eval(@__MODULE__, :(@kernel calls(x::$(typeof(x)), c::Vector{Float64}, s::Float64) = begin
        returned = $inner($(inputs...))
    end))
end

# Each transform takes what the one before gave, and the names of its inputs.
gradient(k, inputs) = ad_value_and_gradient_kernel(k, AutoEnzyme(); active = :x, want = :energy)
bind(k, inputs) = prepare(k; bound = (; c = C, s = S))
batch(k, inputs) = vectorize(k; batched = (:x,))
storage(k, inputs) = prepare_nonallocating(k, map(n -> (; x = ONE, c = C, s = S)[n], inputs)...)

const CHAINS = [(), (gradient,), (bind,), (batch,), (storage,),
    (gradient, bind), (gradient, batch), (gradient, storage), (gradient, bind, batch), (gradient, bind, storage),
    (bind, gradient), (bind, batch), (bind, storage), (batch, gradient), (batch, bind), (batch, storage)]

const Refusal = Union{ArgumentError,MethodError,ReactiveKernels.CppEmissionError,ReactiveKernels.JAXEmissionError}
refusal(e) = string("refused: ", nameof(typeof(e)))
printed(source, k) = try
    Base.invokelatest(source, k)
    "printed"
catch e
    e isa Refusal || rethrow()
    refusal(e)
end
# C++ takes a gradient in the portable form only.
portable(k) = cpp_source(k; runtime = :portable)

function row(chain)
    name = isempty(chain) ? "none" : join(nameof.(chain), ", ")
    k, inputs = spring, (:x, :c, :s)
    for transform in chain
        k = try
            Base.invokelatest(transform, k, inputs)
        catch e
            e isa Refusal || rethrow()
            return [name, refusal(e), "-", "-", "-", "-"]
        end
        transform === bind && (inputs = (:x,))
        # The gradient is a callable with its text: a kernel calls it like any other.
        transform === gradient && (k = calling(k, inputs, ONE))
    end
    x = batch in chain ? MANY : ONE
    f = isempty(chain) || chain == (gradient,) ? prepare(k) : k
    result = Base.invokelatest(f, map(n -> (; x, c = C, s = S)[n], inputs)...)
    items = batch in chain ? collect(eachcol(x)) : [x]
    values, slopes = gradient in chain ? result : (result, nothing)
    right = collect(values) ≈ energy.(items) && (slopes === nothing || collect(eachcol(slopes)) ≈ slope.(items))
    called = try
        Base.invokelatest(prepare(calling(k, inputs, x)), x, C, S) == result ? "same" : "differs"
    catch e
        e isa Refusal || rethrow()
        refusal(e)
    end
    [name, k isa KernelSpec ? "kernel" : "function", right ? "same" : "differs", called, printed(jax_source, k), printed(portable, k)]
end

table_text(rows) = (widths = [maximum(length(r[k]) for r in rows) for k in eachindex(rows[1])];
    join((rstrip(join((rpad(cell, w) for (cell, w) in zip(r, widths)), "  ")) for r in rows), "\n") * "\n")

@testset "what each transform of a kernel gives" begin
    table = table_text([["transforms", "gives", "in Julia", "called by a kernel", "JAX", "C++"], map(row, CHAINS)...])
    path = joinpath(@__DIR__, "kernel_transform_table.txt")
    table == (isfile(path) ? read(path, String) : "") || print("The table is now:\n", table)
    @test isfile(path) && table == read(path, String)
end

@testset "a refusal names what was given" begin
    refused = try prepare_nonallocating(batch(spring, ()), MANY, C, S) catch e; e end
    @test refused isa ArgumentError
    @test occursin("not a GraphReplicatedKernel", refused.msg) && occursin("reuse = true", refused.msg)
end

end
