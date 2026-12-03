using ReactiveKernels, MutatingFunctions, Test

# Keep the compiler's buffer selection and ownership contract here. Standalone
# arithmetic shape, promotion and error coverage belongs to MutatingFunctions.
@testset "dense arithmetic keeps owned kernel and reactive buffers" begin
    for (op, arity) in ((+, 2), (+, 3), (+, 4), (+, 9), (-, 2)),
        shape in ((3,), (2, 3))
        T = Array{Float64,length(shape)}
        g = Graph()
        xs = ntuple(i -> value!(g, Symbol(:x, i), T), arity)
        y = value!(g, :y, T)
        add!(g; inputs = xs, outputs = y, op)
        ordinary = prepare(g; have = xs, want = (y,))
        buffered = prepare_nonallocating(g; have = xs, want = (y,))
        reactive = prepare_reactive_nonallocating(g; have = xs, want = (y,))
        args = ntuple(i -> reshape(Float64.(1:prod(shape)) .+ i, shape), arity)
        saved = map(copy, args)

        first_result = buffered(args...)
        @test first_result == ordinary(args...) == op(args...)
        @test length(buffered.caches) == 1
        @test only(buffered.caches)[] === first_result
        @test all(a -> !Base.mightalias(first_result, a), args)
        changed = map(a -> a .* 2, args)
        @test buffered(changed...) === first_result
        @test first_result == ordinary(changed...)
        @test args == saved

        # Results are borrowed until the next call (docs/src/nonallocating.md).
        # A retained copy remains caller-owned when used as a later input.
        retained = copy(first_result)
        saved_retained = copy(retained)
        next_args = (retained, Base.tail(args)...)
        expected = ordinary(next_args...)
        next_result = buffered(next_args...)
        @test next_result == expected
        @test !Base.mightalias(next_result, retained)
        @test retained == saved_retained

        state = reactive(args...)
        yh = statevalue(state, y)
        slot = get!(state, yh)
        @test slot == ordinary(args...)
        for (x, a) in zip(xs, changed)
            set!(state, statevalue(state, x), a)
        end
        @test get!(state, yh) === slot
        @test slot == ordinary(changed...)
        @test all(a -> !Base.mightalias(slot, a), changed)
        @test args == saved
    end
end
