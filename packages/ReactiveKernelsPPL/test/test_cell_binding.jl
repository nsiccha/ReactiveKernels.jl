module CellBindingTests

using DifferentiationInterface, Distributions, Enzyme, ReactiveKernels,
    ReactiveKernelsPPL, Serialization, Statistics, Test

const PPL = ReactiveKernelsPPL
call(f, args...) = Base.invokelatest(f, args...)
nodes(ex) = ex isa Expr ? 1 + sum(nodes, ex.args; init = 0) : 1
nodes(ex::ReactiveKernels._PlateProgram) = nodes(ex.ast)
loops(ex) = ex isa Expr ? (ex.head in (:for, :while)) + sum(loops, ex.args; init = 0) : 0
loops(ex::ReactiveKernels._PlateProgram) = loops(ex.ast)
logs(xs::AbstractArray{<:Number}) = log.(xs)
logs(xs::AbstractArray) = map(logs, xs)
leafsum(xs::AbstractArray{<:Number}) = sum(xs)
leafsum(xs::AbstractArray) = sum(leafsum, xs)
leafcount(xs::AbstractArray{<:Number}) = length(xs)
leafcount(xs::AbstractArray) = sum(leafcount, xs)
means(xs) = map(x -> leafsum(x) / leafcount(x), xs)

@kernel flatten(cells) = begin
    values = isempty(cells) ? Float64[] : reduce(vcat, cells)
    return values
end

@rkppl population(X, n) = begin
    beta[1:n] .~ Normal.(0, 1)
    return X * beta
end

@rkppl member(x, center) = begin
    centered = x .- center
    X = hcat(ones(length(x)), centered)
    pop ~ population(X, 2)
    return pop
end

const MODEL = @rkppl begin
    log_fit = logs(training)
    center = means(log_fit)
    @plate for i in eachindex(axis)
        cells[i] ~ member(x[i], center[i])
        local_cell = cells[i]
        results[i] = local_cell
    end
    mu = flatten(results)
    y .~ Normal.(mu, 1)
end

function fit_data(x, training)
    data = (; axis = collect(eachindex(x)), x, training, y = zeros(sum(length, x)))
    plan = lower_rkppl(MODEL, data; conditioned = (:y,))
    return bind_data(plan, data), data
end

@testset "explicit cell axes and frozen nested training inputs" begin
    fit, data = fit_data([[0.2, 0.6, 1.1], [0.4, 0.8]], [[1.0, 2.0], [3.0, 4.0, 5.0]])
    saved = deepcopy(data)
    built = build_kernel(fit)
    state = frozen_values(fit, :center)
    @test state.values.center ≈ means(logs(data.training))
    @test state.inputs.training.elements == [
        (type = Vector{Float64}, size = (2,)),
        (type = Vector{Float64}, size = (3,))]
    io = IOBuffer()
    serialize(io, state)
    seekstart(io)
    @test deserialize(io) == state

    expression_sizes = Int[]
    for x in (data.x, [[0.7], Float64[]], [collect(0.1:0.1:6.4), [0.3, 0.9]])
        later = (; axis = data.axis, x, y = zeros(sum(length, x)))
        replay = bind_data(fit, later; frozen = state)
        reference = bind_data(fit, (; later..., training = data.training))
        @test keys(replay.columns) == keys(reference.columns)
        @test build_kernel(replay).program == build_kernel(reference).program
        @test !PPL._supplied(replay.columns[:training])
        @test !PPL._supplied(replay.columns[:log_fit])
        @test size(replay.columns[:log_fit][2]) == (3,)
        @test_throws PPL.AbsentObservationError replay.columns[:log_fit][2][1]
        @test frozen_values(replay, :center) == state

        u = [0.2, -0.3, 0.4, 0.5]
        # These are ordinary Normal coordinates, packed cell by cell.
        @test coordinate_names(built.layout) ==
            [Symbol("cells.pop.beta.$i.$j") for i in 1:2 for j in 1:2]
        center = state.values.center
        native_mu(v) = vcat((v[2i-1] .+ v[2i] .* (x[i] .- center[i]) for i in 1:2)...)
        native(v) = sum(logpdf.(Normal(), v)) +
            sum(logpdf.(Normal.(native_mu(v), 1), later.y))
        query = prepare_query(built, replay, :sampler)
        reference_query = prepare_query(built, reference, :sampler)
        @test call(query, u) ≈ native(u)
        @test call(query, u) ≈ call(reference_query, u)
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        @test Base.invokelatest(DifferentiationInterface.gradient, query, backend, u) ≈
            DifferentiationInterface.gradient(native, backend, u)
        push!(expression_sizes, nodes(code_expr(query)))
    end
    # Empty work may simplify; increasing a nonempty cell must not expand it.
    @test expression_sizes[1] == expression_sizes[3]
    @test expression_sizes[2] <= expression_sizes[1]
    @test isequal(data, saved)

    # Increasing the cell count retains the same graph and runtime loops.
    programs = Expr[]
    cell_expression_sizes = Int[]
    for n in (2, 8, 64)
        many, _ = fit_data([[0.2, 0.6] for _ in 1:n], [[1.0, 2.0] for _ in 1:n])
        many_built = build_kernel(many)
        query = prepare_query(many_built, many, :sampler)
        @test call(query, zeros(2n)) ≈ -2n * log(2pi)
        push!(programs, many_built.program)
        push!(cell_expression_sizes, nodes(code_expr(query)))
        @test loops(code_expr(query)) > 0
    end
    @test all(p -> PPL._same_program(first(programs), p), programs)
    @test allequal(cell_expression_sizes)

    # A nested input's outer rank and depth need not be a vector of vectors.
    for training in (reshape([[1.0, 2.0], [3.0]], 1, 2),
            [[[1.0, 2.0], [3.0]], [[4.0], [5.0, 6.0]]])
        nested_fit, nested_data = fit_data(data.x, training)
        nested_state = frozen_values(nested_fit, :center)
        replay = bind_data(nested_fit,
            (; axis = nested_data.axis, x = nested_data.x, y = nested_data.y);
            frozen = nested_state)
        @test frozen_values(replay, :center) == nested_state
        @test build_kernel(replay).program == build_kernel(nested_fit).program
        @test size(replay.columns[:log_fit]) == size(training)
    end
end

end # module
