using ReactiveKernels, MutatingFunctions, Test
import LinearAlgebra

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

# `copy` of an array of any rank fills the array of the last call, as that of a vector
# does. Structured matrices and views give what Julia's `copy` gives.
@kernel dc_matrix(x::Matrix{Float64}) = begin
    y = copy(x)
    total::Float64 = y[1] * y[end]
end
@kernel dc_block(x::Array{Float64,3}) = begin
    y = copy(x)
    total::Float64 = y[1] * y[end]
end
@kernel dc_returned(x::Matrix{Float64}) = begin
    y = copy(x)
end
@kernel dc_adjoint(x::LinearAlgebra.Adjoint{Float64,Matrix{Float64}}) = begin
    y = copy(x)
end
@kernel dc_diagonal(x::LinearAlgebra.Diagonal{Float64,Vector{Float64}}) = begin
    y = copy(x)
end
@kernel dc_view(x::SubArray{Float64,2,Matrix{Float64},Tuple{Base.Slice{Base.OneTo{Int}},UnitRange{Int}},true}) = begin
    y = copy(x)
end
dc_bytes(f::F, x) where {F} = (f(x); f(x); @allocated f(x))
dc_input(dims...) = reshape([sin(3i) + 1.5 for i in 1:prod(dims)], dims...)
@testset "copy of an array of any rank reuses its buffer" begin
    for (kernel, shapes) in ((dc_matrix, ((10, 10), (3, 4), (10, 10), (4, 3), (1, 1))),
                             (dc_block, ((2, 3, 4), (4, 3, 2), (1, 1, 1))),
                             (dc_returned, ((10, 10), (3, 4), (0, 4), (10, 10))))
        ordinary, buffered = prepare(kernel), prepare_nonallocating(kernel)
        for shape in shapes
            x = dc_input(shape...)
            given = copy(x)
            @test isequal(buffered(x), ordinary(x))
            @test x == given
            @test dc_bytes(buffered, x) == 0
        end
    end
    # A returned copy is an array of its own kind, never the input, and a retained one that
    # comes back as the input is still read and not written over.
    buffered = prepare_nonallocating(dc_returned)
    x = dc_input(4, 3)
    y = buffered(x)
    @test y isa Matrix{Float64} && !Base.mightalias(y, x)
    z = buffered(y)
    @test z == x && y == x
    @test !Base.mightalias(z, y)
    changed = buffered(2 .* x)
    @test changed == 2 .* x
    for (kernel, input) in ((dc_adjoint, dc_input(4, 3)'), (dc_diagonal, LinearAlgebra.Diagonal(dc_input(4))),
                            (dc_view, view(dc_input(4, 5), :, 2:4)))
        buffered = prepare_nonallocating(kernel)
        for _ in 1:2
            y = buffered(input)
            @test typeof(y) === typeof(copy(input)) && y == input
            @test !Base.mightalias(y, input)
        end
        kernel === dc_view && @test dc_bytes(buffered, input) == 0
    end
end
