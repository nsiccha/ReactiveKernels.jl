module LiteralBroadcastTests
using ReactiveKernels, Test

const pow_alias = ^
(..)(a, b) = a + 2b

@kernel inverse_literal(x) = begin
    y = x .^ -1
end
@kernel inverse_function(x) = begin
    y = (^).(x, -1)
end
@kernel inverse_alias(x) = begin
    y = pow_alias.(x, -1)
end
@kernel inverse_qualified(x) = begin
    y = Base.:^.(x, -1)
end
@kernel runtime_power(x, n) = begin
    y = x .^ n
end
@kernel unsigned_power(x) = begin
    y = x .^ 0x01
end
@kernel bool_power(x) = begin
    y = x .^ true
end
@kernel literal_one(x) = begin
    y = x .^ 1
end
@kernel nested_inverse(x) = begin
    y = 2 .* ((x .+ 1) .^ -1)
end
@kernel inverse_barrier(x) = begin
    y = identity(x .^ -1) .+ 1
end
@kernel inverse_comprehension(xs) = begin
    y = [x .^ -1 for x in xs]
end
@kernel inverse_closure(xs) = begin
    y = map(x -> x .^ -1, xs)
end
@kernel inverse_plate(xs) = begin
    y = plate(xs) do x
        x .^ -1
    end
end
@traceable trace_inverse(x) = x .^ -1
@kernel traced_inverse(x) = begin
    y = trace_inverse(x)
end
@kernel own_destination(x) = begin
    y = let dest = zeros(Float64, size(x))
        dest .= x .^ -1
        dest
    end
end
@kernel ordinary_dots(a, b) = begin
    y = a .. b
end
@kernel actual_broadcast(a, b) = begin
    y = a .+ b
end
@kernel stable_power(x) = begin
    y = exp.(x) .^ -2
end
@kernel scalar_inverse(x::Int) = begin
    y = x .^ -1
end

# The literal-power operation belongs to Julia dispatch, including methods
# owned by the caller. It is not interchangeable with a runtime `^`.
struct LiteralAtom
    value::Int
end
Base.:^(x::LiteralAtom, n::Integer) = x.value + n
Base.literal_pow(::typeof(^), x::LiteralAtom, ::Val{-1}) = x.value + 100

@testset "literal broadcasts retain Julia's lowering and dispatch" begin
    for spec in (inverse_literal, inverse_function, traced_inverse),
        x in (2, [2, 4], reshape([2, 4, 8, 16], 2, 2), Int[],
              [0.0, -0.0, 2.0], (2, 4))
        saved = deepcopy(x)
        expected = x .^ -1
        for k in (prepare(spec), prepare(spec; simplify=false))
            @test isequal(k(x), expected)
            @test typeof(k(x)) === typeof(expected)
        end
        @test isequal(spec(x), expected)
        @test isequal(prepare(spec; bound=(; x))(), expected)
        @test isequal(x, saved)
    end
    x = [LiteralAtom(2), LiteralAtom(4)]
    @test prepare(inverse_literal)(x) == x .^ -1 == [102, 104]
    @test prepare(inverse_function)(x) == (^).(x, -1)
    for spec in (inverse_alias, inverse_qualified)
        @test_throws DomainError prepare(spec)([2, 4])
        @test prepare(spec)(x) == pow_alias.(x, -1) == [1, 3]
    end
    @test_throws DomainError prepare(runtime_power)([2, 4], -1)
    @test prepare(runtime_power)(x, -1) == x .^ (-one(Int))
    z = [-0.0, 0.0]
    @test isequal(prepare(literal_one)(z), z .^ 1)
    @test isequal(prepare(unsigned_power)(z), z .^ 0x01)
    @test isequal(prepare(bool_power)(z), z .^ true)
    for x in ([1, 3], Int[])
        @test prepare(nested_inverse)(x) == 2 .* ((x .+ 1) .^ -1)
    end
    @test prepare(inverse_barrier)([2, 4]) == identity([2, 4] .^ -1) .+ 1
    for spec in (inverse_comprehension, inverse_closure, inverse_plate)
        xs = [[2, 4], [4, 8]]
        @test prepare(spec)(xs) == [x .^ -1 for x in xs]
    end
    @test trace_inverse([2, 4]) == [0.5, 0.25]
    @test prepare(own_destination)([2, 4]) == [0.5, 0.25]

    writer = prepare_into(inverse_literal)
    @test writer(zeros(2), [2, 4]) == [0.5, 0.25]
    state = ReactiveState(inverse_literal)
    set!(state, inverse_literal.x, [2, 4])
    @test get!(state, inverse_literal.y) == [0.5, 0.25]
    set!(state, inverse_literal.x, [4, 8])
    @test get!(state, inverse_literal.y) == [0.25, 0.125]
    reactive = prepare_reactive(inverse_literal)
    compiled = reactive([2, 4])
    xport, yport = statevalue(compiled, inverse_literal.x), statevalue(compiled, inverse_literal.y)
    @test get!(compiled, yport) == [0.5, 0.25]
    set!(compiled, xport, [4, 8])
    @test get!(compiled, yport) == [0.25, 0.125]
    @test vectorize(scalar_inverse; batched=:x)([2, 4]) == [0.5, 0.25]

    k = prepare(inverse_literal)
    source = code_expr(k)
    for n in (0, 1, 9, 129)
        x = fill(2, n)
        @test k(x) == x .^ -1
        @test code_expr(k) == source
    end
end

@testset "ordinary dot operator and dotted arithmetic stay distinct" begin
    @test prepare(ordinary_dots)(1, 2) == (1 .. 2) == 5
    @test prepare(ordinary_dots)([1, 2], [3, 4]) == ([1, 2] .. [3, 4])
    @test_throws DimensionMismatch prepare(ordinary_dots)([1, 2], [3])
    @test prepare(actual_broadcast)([1, 2], [3]) == [4, 5]
end

@testset "stable algebra still recognizes literal broadcast powers" begin
    k = prepare(stable_power)
    x = [-2.0, 0.0, 2.0]
    @test k(x) ≈ exp.(x) .^ -2
    @test occursin("_rk_pow_of", string(code_expr(k)))
end
end
