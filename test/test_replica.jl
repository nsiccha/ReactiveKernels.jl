using ReactiveKernels
using DifferentiationInterface
using Enzyme
using LinearAlgebra
using StaticArrays: SVector

@kernel replica_transition(
        q::Vector{Float64}, p0::Vector{Float64}, u::Float64,
        stepsize::Float64) = begin
    proposal::Vector{Float64} = q .+ stepsize .* p0
    kinetic::Float64 = 0.5 * dot(p0, p0)
    accept::Bool = log(u) < -0.05 * kinetic
    q_next::Vector{Float64} = accept ? proposal : q
    return (q_next, accept, kinetic)
end

@kernel replica_normal_logpdf(
        x::Vector{Float64}, location::Float64, logscale::Float64) = begin
    standardized = (x .- location) ./ exp(logscale)
    total::Float64 = -0.5 * sum(abs2, standardized) - length(x) * logscale -
                     0.5 * length(x) * log(2π)
    return total
end

@testset "replicated scalar AD" begin
    prepared = prepare_ad(
        replica_normal_logpdf, AutoEnzyme(mode = Enzyme.Reverse),
        collect(0.2:0.1:0.7), 0.3, log(1.2); active = :x, want = :total)
    replicated = replica(prepared; batched = :x)
    positions = reshape(collect(0.0:0.05:1.15), 6, 4)
    values, gradients = replicated(positions, 0.3, log(1.2))

    @test inputs(replicated) == inputs(prepared.kernel)
    @test code_expr(replicated) == code_expr(prepared.kernel)
    @test size(values) == (4,)
    @test size(gradients) == (6, 4)
    for replica_index in axes(positions, 2)
        scalar_value, scalar_gradient = ad_value_and_gradient(
            prepared, positions[:, replica_index], 0.3, log(1.2))
        @test values[replica_index] ≈ scalar_value
        @test gradients[:, replica_index] ≈ scalar_gradient
        @test scalar_gradient ≈
              -(positions[:, replica_index] .- 0.3) ./ 1.2^2
    end

    @test_throws DimensionMismatch replicated(
        positions[:, 1], 0.3, log(1.2))
end

@kernel replica_static_logpdf(
        x::SVector{2,Float64}, location::Float64, logscale::Float64) = begin
    standardized = (x .- location) ./ exp(logscale)
    total::Float64 = -0.5 * sum(abs2, standardized) - 2 * logscale - log(2π)
    return total
end

@testset "replicated scalar AD converts each column to a static position" begin
    positions = [0.0 0.5 1.0; 0.25 0.75 1.15]
    for active in (:x, :location)
        prepared = prepare_ad(
            replica_static_logpdf, AutoEnzyme(mode = Enzyme.Reverse),
            SVector(0.2, 0.7), 0.3, log(1.2); active, want = :total)
        replicated = replica(prepared; batched = :x)
        values, gradients = replicated(positions, 0.3, log(1.2))
        for replica_index in axes(positions, 2)
            column = SVector{2}(positions[:, replica_index])
            scalar_value, scalar_gradient = ad_value_and_gradient(
                prepared, column, 0.3, log(1.2))
            @test values[replica_index] ≈ scalar_value
            @test (active === :x ? gradients[:, replica_index] :
                   gradients[replica_index]) ≈ scalar_gradient
            reference = (column .- 0.3) ./ 1.2^2
            @test scalar_gradient ≈ (active === :x ? -reference : sum(reference))
        end
        # The element type is never converted: an `Int` stack is refused as
        # the prepared derivative refuses an `Int` vector.
        @test_throws DifferentiationInterface.PreparationMismatchError ad_value_and_gradient(
            prepared, [0, 1], 0.3, log(1.2))
        @test_throws DifferentiationInterface.PreparationMismatchError replicated(
            [0 1; 1 0], 0.3, log(1.2))
    end
end

@testset "public position-batching surface" begin
    @kernel position_source(
            x::Vector{Float64}, shared::Float64) = begin
        total::Float64 = shared * sum(abs2, x)
        pointwise::Vector{Float64} = shared .* x
        return (total, pointwise)
    end

    lifted = prepare_batched(position_source; batched = :x, want = (:total, :pointwise))
    concise = vectorize(position_source;
                        batched = :x, want = (:total, :pointwise))
    prepared = prepare(position_source;
                       want = (:total, :pointwise))
    low_level = vectorize(prepared; batched = :x)
    positions = reshape(collect(1.0:6.0), 3, 2)

    @test batched_ports(lifted) == (:x,)
    @test scalar_kernel(lifted) === lifted.target
    for kernel in (lifted, low_level)
        totals, pointwise = kernel(positions, 2.0)
        @test totals == [28.0, 154.0]
        @test pointwise == cat((2 .* positions[:, i] for i in 1:2)...; dims = 2)
        @test inputs(kernel) == inputs(prepared)
        @test outputs(kernel) == outputs(prepared)
    end

    @test_throws ArgumentError prepare_batched(
        position_source; batched = (), want = :total)
    @test_throws ArgumentError prepare_batched(
        position_source; batched = :missing, want = :total)
    both = prepare_batched(
        position_source; batched = (:x, :shared), want = :total)
    @test batched_ports(both) == (:x, :shared) # metadata follows selected HAVE order
    @test_throws DimensionMismatch both(positions, [2.0, 3.0, 4.0])
end

@testset "graph-native position invariant hoisting" begin
    @kernel invariant_source(theta::Float64, data::Vector{Float64}) = begin
        transformed::Vector{Float64} = log.(data)
        total::Float64 = theta * sum(transformed)
        pointwise::Vector{Float64} = theta .* transformed
        return (total, pointwise)
    end

    kernel = prepare_batched(invariant_source;
                             batched = :theta, want = (:total, :pointwise))
    @test kernel isa ReactiveKernels.GraphReplicatedKernel
    data = collect(1.0:4.0)
    totals, pointwise = kernel([2.0, 3.0], data)
    transformed = log.(data)
    @test totals ≈ [2sum(transformed), 3sum(transformed)]
    @test pointwise ≈ [2 .* transformed 3 .* transformed]
    # The shared recipe runs once on the shared data above the position loop,
    # never on a projected position inside it. Its statement is the recipe's
    # source inlined over its arguments (`inline_sources.jl`), so the slot it
    # names and the arguments it binds are read back structurally.
    expression = code_expr(kernel)
    loop_index = findlast(node -> node isa Expr && node.head === :for,
                          expression.args[2].args)
    recipe_applications(statements) = [
        ReactiveKernels._inline_statement_call(statement.args[2])
        for statement in statements
        if statement isa Expr && statement.head === :(=) &&
           ReactiveKernels._inline_statement_call(statement.args[2]) !== nothing]
    before_loop = recipe_applications(expression.args[2].args[1:loop_index-1])
    loop_body = expression.args[2].args[loop_index].args[2].args
    @test any(((slot, callargs),) -> slot == 1 && callargs == Any[:data], before_loop)
    @test !any(((slot, _),) -> slot == 1, recipe_applications(loop_body))
    loop_text = string(expression.args[2].args[loop_index])
    @test !occursin("#op1\"", loop_text) && !occursin("__callables__[1]", loop_text)
end

@kernel replica_defaulted(x::Float64, offset::Float64 = 1.0) = begin
    y::Float64 = x + offset
end

@testset "whole-kernel replica transform" begin
    kernel = replica(replica_transition; batched = (:q, :p0, :u))
    q = reshape(collect(1.0:12.0), 3, 4)
    p0 = [0.1 0.5 0.2 0.8;
          0.2 0.4 0.3 0.7;
          0.3 0.3 0.4 0.6]
    u = [0.1, 0.99, 0.2, 0.95]
    stepsize = 0.25

    q_next, accept, kinetic = kernel(q, p0, u, stepsize)
    reference_kinetic = [0.5 * dot(p0[:, i], p0[:, i]) for i in axes(p0, 2)]
    reference_accept = log.(u) .< -0.05 .* reference_kinetic
    reference_q = ifelse.(reshape(reference_accept, 1, :),
                          q .+ stepsize .* p0, q)

    @test q_next == reference_q
    @test accept == reference_accept
    @test kinetic ≈ reference_kinetic
    @test Tuple(value.name for value in inputs(kernel)) ==
          (:q, :p0, :u, :stepsize)
    @test Tuple(value.name for value in outputs(kernel)) ==
          (:q_next, :accept, :kinetic)
    @test code_expr(kernel) == code_expr(prepare(replica_transition))

    @test_throws DimensionMismatch kernel(q[:, 1:3], p0, u, stepsize)
    @test_throws DimensionMismatch kernel(q, p0[:, 1:3], u, stepsize)
    @test_throws ArgumentError replica(replica_transition; batched = ())
    @test_throws ArgumentError replica(replica_transition; batched = (:missing,))

    # Keep the authored named/default signature outside the replica wrapper so
    # the scalar API remains intact as well as its mathematics.
    defaulted = replica(replica_defaulted; batched = :x)
    @test defaulted([2.0, 3.0]) == [3.0, 4.0]
    @test defaulted([2.0, 3.0], 0.5) == [2.5, 3.5]
end
