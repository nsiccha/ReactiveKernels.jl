module PlateGuardProgramScopeTests
using ReactiveKernels, Test
import Enzyme
const RK = ReactiveKernels

struct WrappedVector <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(x::WrappedVector) = size(x.data)
Base.axes(x::WrappedVector) = axes(x.data)
Base.getindex(x::WrappedVector, i::Int) = x.data[i]
Base.IndexStyle(::Type{WrappedVector}) = IndexLinear()
Base.broadcastable(x::WrappedVector) = x

@kernel checked_square(x::Float64) = x * x
@kernel checked_affine(x::Float64, y::Float64) = x * x + y
@kernel two_sums(xs, ys) = begin
    first_cells = plate(xs) do x
        checked_square(x)
    end
    first_total = sum(first_cells)
    second_cells = plate(ys, xs) do y, x
        checked_affine(y, x)
    end
    second_total = sum(second_cells)
    total = first_total + second_total
    return total
end
native_sum(xs, ys) = sum(abs2, xs) +
    sum(i -> ys[i] * ys[i] + xs[i], eachindex(ys); init=0.0)
function programs!(out, x)
    x isa RK._PlateProgram && (push!(out, x); programs!(out, x.ast))
    x isa Expr && foreach(a -> programs!(out, a), x.args)
    out
end
function preparation_targets!(out, x)
    x isa Expr || return out
    if Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol
        rhs = x.args[2]
        Meta.isexpr(rhs, :call) && first(rhs.args) == GlobalRef(Base.Broadcast, :preprocess) &&
            push!(out, x.args[1])
    end
    foreach(a -> preparation_targets!(out, a), x.args)
    out
end
nodes(x::Expr) = 1 + sum(nodes, x.args; init=0)
nodes(x::RK._PlateProgram) = nodes(x.ast)
nodes(x) = 1

@testset "mutually exclusive plate programs own their preparation" begin
    k = prepare(two_sums)
    parts = programs!(RK._PlateProgram[], code_expr(k))
    @test length(parts) >= 2
    for p in parts
        parameters = Set(RK._program_parameter(a) for a in p.ast.args[1].args)
        prepared = preparation_targets!(Set{Symbol}(), p.ast.args[2])
        @test isdisjoint(parameters, prepared)
    end
    for n in (0, 3, 65)
        xs = collect(range(0.5; step=0.25, length=n))
        ys = collect(range(1.0; step=0.125, length=n))
        for (x, y) in ((xs, ys), (WrappedVector(xs), ys),
                       (xs, WrappedVector(ys)), (WrappedVector(xs), WrappedVector(ys)))
            @test k(x, y) == native_sum(x, y)
        end
        actual, expected = zeros(n), zeros(n)
        y = WrappedVector(ys)
        result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(k), Enzyme.Active,
            Enzyme.Duplicated(xs, actual), Enzyme.Const(y))
        Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(native_sum), Enzyme.Active,
            Enzyme.Duplicated(xs, expected), Enzyme.Const(y))
        @test result[2] == native_sum(xs, y)
        @test actual == expected
    end
    @test nodes(code_expr(prepare(two_sums; exemplars=(ones(3), WrappedVector(ones(3)))))) ==
        nodes(code_expr(prepare(two_sums; exemplars=(ones(65), WrappedVector(ones(65))))))
    @test_throws MethodError k([1, 2], WrappedVector([1.0, 2.0]))
end
end
