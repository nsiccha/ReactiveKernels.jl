module DeclaredPlateCloneSemanticsTests
using ReactiveKernels, Test
const RK = ReactiveKernels

@kernel converted_chain(xs) = begin
    first = plate(xs) do x
        y::Float64 = x
        y
    end
    second = plate(first) do y
        y + 1
    end
    return second
end

@kernel typed_child(x::Float64) = x + 1
@kernel abstract_converted_chain(xs) = begin
    first = plate(xs) do x
        y::Integer = x
        y
    end
    second = plate(first) do y
        y + 1
    end
    return second
end
@kernel checked_chain(xs) = begin
    first = plate(xs) do x
        x * 1
    end
    second = plate(first) do x
        typed_child(x)
    end
    return second
end

@kernel guarded_chain(xs, active) = begin
    first = plate(xs) do x
        x * 1
    end
    second = plate(first) do x
        active ? typed_child(x) : 0.0
    end
    return second
end

native_child(x::Float64) = x + 1
nodes(ex::Expr) = 1 + sum(nodes, ex.args; init = 0)
nodes(ex) = 1

@testset "plate composition retains authored assignments and calls" begin
    fused = RK._fuse_authored_plate_chains(plan(converted_chain))
    plates = [r for r in fused.recipes if r.op isa RK._AuthoredPlateOp]
    @test length(plates) == 1
    @test any(v -> v.declaration !== nothing && v.declaration.role === :local &&
                   v.declaration.type === Float64,
              values(only(plates).op.kernel.plan.graph.values))
    k = prepare(converted_chain)
    source = code_expr(k)
    # The largest Int also distinguishes conversion at the assignment from a
    # late conversion while storing the already-overflowed integer result.
    for xs in (Int[], [1, 2], [typemax(Int)], collect(1:129))
        actual = k(xs)
        @test actual == Float64.(xs) .+ 1
        @test actual isa Vector{Float64}
        @test nodes(code_expr(k)) == nodes(source)
    end
    abstract_kernel = prepare(abstract_converted_chain)
    for xs in (Float64[], [1.0, 2.0])
        expected = [let y::Integer = x; y + 1 end for x in xs]
        @test abstract_kernel(xs) == expected
        @test eltype(abstract_kernel(xs)) === eltype(expected)
    end
    @test_throws InexactError abstract_kernel([1.5])

    checked = prepare(checked_chain)
    @test checked([1.0, 2.0]) == native_child.([1.0, 2.0])
    @test_throws MethodError native_child.([1, 2])
    @test_throws MethodError checked([1, 2])
    @test isempty(checked(Int[]))
    fused_checked = RK._fuse_authored_plate_chains(plan(checked_chain))
    @test any(r -> r.op isa RK._AuthoredPlateOp &&
                   any(c -> c.f isa RK._AuthoredCallCheck, r.op.kernel.plan.checks),
              fused_checked.recipes)

    guarded = prepare(guarded_chain)
    @test guarded([1, 2], false) == zeros(2)
    @test_throws MethodError guarded([1, 2], true)
    @test isempty(guarded(Int[], true))
    bound = prepare(guarded_chain; bound = (xs = [1, 2],))
    @test bound(false) == zeros(2)
    @test_throws MethodError bound(true)
end
end
