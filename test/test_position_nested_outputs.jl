module PositionNestedOutputsTests

using Test
using ReactiveKernels

@kernel member_noise_probe(position) = begin
    effects = [fill(Float64(position), 2, 1), fill(Float64(position), 3, 1)]
end

@kernel member_outputs(position, lengths) = begin
    effects = plate(lengths, Ref(position)) do n, p
        fill(p, n, 1)
    end
    vectors = plate(effects) do member
        vec(member)
    end
    total = sum(sum, effects)
    return effects
end

@kernel shared_members(position, members) = begin
    result = members
    return result
end

@kernel typed_members(position::Float64, lengths::Vector{Int}) = begin
    effects::Vector{Matrix{Float64}} = plate(lengths, Ref(position)) do n, p
        fill(p, n, 1)
    end
    return effects
end

@kernel nested_members(position, lengths) = begin
    result = plate(lengths, Ref(position)) do n, p
        [fill(p, n), fill(p + 1, n + 1)]
    end
    return result
end

@kernel changing_member_shapes(position, lengths) = begin
    result = plate(lengths, Ref(position)) do n, p
        fill(p, n + Int(p))
    end
    return result
end

@kernel guarded_members(position, lengths) = begin
    result = plate(lengths, Ref(position)) do n, p
        n == 0 ? zeros(0, 1) : fill(sqrt(p), n, 1)
    end
    return result
end

function loops(ex)
    ex isa Expr || return 0
    (ex.head in (:for, :while) ? 1 : 0) + sum(loops, ex.args; init=0)
end

@testset "array-valued member columns keep their trailing position axis" begin
    probe = vectorize(member_noise_probe; batched=:position, want=:effects)([1., 2.])
    @test size(probe) == (2, 2)
    @test probe[:, 1] == [ones(2, 1), ones(3, 1)]
    @test probe[:, 2] == [fill(2., 2, 1), fill(2., 3, 1)]
    scalar = prepare(member_outputs)
    positions = [1., 2., 3., 4., 5.]
    lengths = [2, 0, 3]
    for options in ((; reuse=false), (; reuse=true),
                    (; reuse=true, schedule=NativeScheduling(workers=2, chunk_size=2)))
        build = vectorize(member_outputs; batched=:position, want=:effects, options...)
        read = vectorize(prepare(member_outputs; have=:effects, want=(:vectors, :total));
                         batched=:effects, options...)
        actual = build(positions, lengths)
        @test size(actual) == (length(lengths), length(positions))
        @test eltype(actual) === Matrix{Float64}
        @test all(actual[:, j] == scalar(positions[j], lengths) for j in eachindex(positions))
        @test size.(actual[:, 1]) == [(2, 1), (0, 1), (3, 1)]
        bound = vectorize(prepare(member_outputs; want=:effects, bound=(; lengths));
                          batched=:position, options...)
        @test bound(positions) == actual
        saved = deepcopy(actual)
        vectors, totals = read(actual)
        @test size(vectors) == size(actual)
        @test vectors == map(vec, actual)
        @test totals == positions .* sum(lengths)
        @test actual == saved
        vectors[1, 1][1] = -999
        @test actual == saved
        actual[1, 1][1] = -111
        @test actual[1, 2] == fill(positions[2], lengths[1], 1)
        previous = deepcopy(actual)
        later = build(positions .+ 10, reverse(lengths))
        @test all(later[:, j] == scalar(positions[j] + 10, reverse(lengths)) for j in eachindex(positions))
        options.reuse || @test actual == previous
        @test size(build(positions, Int[])) == (0, length(positions))
    end
end

@testset "shared arrays, nested arrays and views are independently owned" begin
    positions = [1., 2., 3.]
    inputs = [ones(2, 1), fill(2., 3, 1)]
    for options in ((; reuse=false), (; reuse=true),
                    (; reuse=true, schedule=NativeScheduling(workers=2, chunk_size=1)))
        reader = vectorize(prepare(shared_members; have=(:position, :members));
                           batched=:position, options...)
        actual = reader(positions, inputs)
        @test actual[:, 1] == inputs
        @test actual[1, 1] !== actual[1, 2]
        @test actual[1, 1] !== inputs[1]
        actual[1, 1][1] = 17
        @test inputs[1][1] == 1
        @test actual[1, 2][1] == 1
        # A previous result's inner array can itself be the next shared input.
        feedback = [actual[1, 2], actual[2, 2]]
        saved = deepcopy(feedback)
        reader(positions, feedback)
        @test feedback == saved
        views = [view(inputs[1], :, :), view(inputs[2], :, :)]
        viewed = reader(positions, views)
        @test typeof(viewed[1, 1]) === typeof(views[1])
        viewed[1, 1][1] = 19
        @test views[1][1] == 1
        grid = reshape([copy(inputs[1]), copy(inputs[2]), ones(0, 1), ones(4, 1)], 2, 2)
        stacked_grid = reader(positions, grid)
        @test size(stacked_grid) == (2, 2, 3)
        @test stacked_grid[:, :, 3] == grid
        write! = prepare_into(reader)
        destination = Matrix{Matrix{Float64}}(undef, 2, 3)
        @test write!(destination, positions, inputs) === destination
        @test destination[:, 2] == inputs
        destination[1, 1][1] = 23
        @test inputs[1][1] == 1
        nested = vectorize(nested_members; batched=:position, options...)(positions, [0, 2])
        @test nested[2, 3] == [fill(3., 2), fill(4., 3)]
        nested[2, 1][1][1] = 99
        @test nested[2, 2][1] == fill(2., 2)
    end
end

@testset "nested output shapes stay runtime data" begin
    reader = vectorize(changing_member_shapes; batched=:position)
    expression = deepcopy(code_expr(reader))
    for lengths in ([0, 2], [1, 3, 0, 7, 2])
        result = reader([1., 3.], lengths)
        @test length.(result[:, 1]) == lengths .+ 1
        @test length.(result[:, 2]) == lengths .+ 3
        @test code_expr(reader) == expression
    end
    @test loops(expression) > 0
    typed = vectorize(typed_members; batched=:position)
    @test size(typed(Float64[], [2, 3])) == (0, 0)
    @test eltype(typed(Float64[], [2, 3])) === Matrix{Float64}
    @test (@inferred typed([1.], [2, 3]))[:, 1] == [ones(2, 1), ones(3, 1)]
    borrowed = vectorize(typed_members; batched=:position, reuse=true)
    @test (@inferred borrowed([1.], [2, 3]))[:, 1] == [ones(2, 1), ones(3, 1)]
    guarded = vectorize(guarded_members; batched=:position)
    @test all(isempty, guarded([-1., -4.], [0, 0]))
    @test guarded([1., 4.], [0, 2])[2, 2] == fill(2., 2, 1)
    @test_throws DomainError guarded([-1.], [1])
end

end
