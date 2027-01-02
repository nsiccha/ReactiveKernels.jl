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

@kernel view_sum(xs, ys, zs, offset) = begin
    cells = plate(xs, ys, zs) do x, y, z
        checked_square(offset + x + y + z)
    end
    return sum(cells)
end

@testset "a checked sum of matrix views has a concrete type" begin
    k = prepare(view_sum)
    column = typeof(view(zeros(0, 1), :, 1))
    @test (@inferred RK._plate_guard_argument_type(column)) === Float64
    @test isempty(RK._code_findings(k, (column, column, column, Float64)))

    offset = 0.5
    for n in (0, 3, 65)
        m = reshape(collect(1.0:3n), n, 3)
        x, y, z = eachcol(m)
        expected = offset .+ x .+ y .+ z
        @test k(x, y, z, offset) == sum(abs2, expected)
        gradient, value = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(k),
            Enzyme.Active, Enzyme.Const(x), Enzyme.Const(y), Enzyme.Const(z),
            Enzyme.Active(offset))
        @test value == sum(abs2, expected)
        @test gradient[4] == 2 * sum(expected)
    end
end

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

@kernel guarded_plate_arms(xs::Vector{Float64}, ys::Vector{Float64}, s::Float64) = begin
    first_cells = plate(xs) do x
        -0.5 * x * x
    end
    first_total::Float64 = sum(first_cells)
    second_cells = plate(ys, xs) do y, x
        if s > 0.0
            -0.5 * ((y - x) / s)^2 - log(s)
        else
            -Inf
        end
    end
    second_total::Float64 = sum(second_cells)
    total::Float64 = first_total + second_total
    return total
end

@kernel guarded_flag_plate_arms(xs::Vector{Float64}, ys::Vector{Float64}, s::Float64) = begin
    first_cells = plate(xs) do x
        -0.5 * x * x
    end
    first_total::Float64 = sum(first_cells)
    second_cells = plate(ys, xs, s) do y, x, si
        positive::Bool = si > 0.0
        if positive
            -0.5 * ((y - x) / si)^2
        else
            -x
        end
    end
    second_total::Float64 = sum(second_cells)
    total::Float64 = first_total + second_total
    return total
end

function preprocess_bindings!(out, x)
    x isa Expr || return out
    if Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol &&
            Meta.isexpr(x.args[2], :call) &&
            first(x.args[2].args) == GlobalRef(Base.Broadcast, :preprocess)
        push!(out, x)
    end
    foreach(a -> preprocess_bindings!(out, a), x.args)
    out
end

function count_symbol(x, target::Symbol)
    x === target && return 1
    x isa Expr && x.head !== :quote && return sum(a -> count_symbol(a, target), x.args; init=0)
    0
end

function broadcast_roots(ast)
    roots = Dict{Symbol,Symbol}()
    function visit(x)
        x isa Expr || return
        if Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol &&
                Meta.isexpr(x.args[2], :call, 2) &&
                x.args[2].args[1] == GlobalRef(Base, :broadcastable) &&
                x.args[2].args[2] isa Symbol
            roots[x.args[1]] = x.args[2].args[2]
        end
        foreach(visit, x.args)
    end
    visit(ast)
    roots
end

function has_inf_literal(x)
    (x === -Inf || x === Inf) && return true
    x isa GlobalRef && x.name === :Inf && return true
    x isa Expr && x.head !== :quote && any(has_inf_literal, x.args)
end

function plate_program_calls!(out, x)
    x isa Expr || return out
    if x.head === :call && !isempty(x.args) && first(x.args) isa RK._PlateProgram
        push!(out, x)
    end
    foreach(a -> plate_program_calls!(out, a), x.args)
    out
end

@testset "plate programs omit unread deferred broadcast preparation" begin
    # 1. Shared condition (`s > 0.0`): constant `-Inf` arm receives neither `xs` nor `ys`
    #    and emits no `preprocess` statements; every emitted `preprocess` in any arm is read.
    k = prepare(guarded_plate_arms)
    ast = code_expr(k)
    parts = programs!(RK._PlateProgram[], ast)
    @test length(parts) >= 3
    for p in parts
        for stmt in preprocess_bindings!(Expr[], p.ast.args[2])
            @test count_symbol(p.ast.args[2], stmt.args[1]) >= 2
        end
    end
    roots = broadcast_roots(ast)
    calls = plate_program_calls!(Expr[], ast)
    const_arm_calls = [c for c in calls if has_inf_literal(first(c.args).ast) &&
                       !occursin("_plate_read", string(first(c.args).ast)) &&
                       !occursin("_plate_row_read", string(first(c.args).ast)) &&
                       !occursin("_broadcast_getindex", string(first(c.args).ast))]
    @test !isempty(const_arm_calls)
    for call in const_arm_calls
        passed = Set(get(roots, a, a) for a in call.args[2:end] if a isa Symbol)
        @test !(:xs in passed)
        @test !(:ys in passed)
        @test isempty(preprocess_bindings!(Expr[], first(call.args).ast.args[2]))
    end
    for n in (0, 3, 65)
        xs = collect(range(0.2; step=0.03, length=n))
        ys = 0.5 .* xs .- 0.1
        ref(xv, yv, sv) = sum(x -> -0.5 * x * x, xv; init=0.0) +
            (isempty(xv) ? 0.0 :
             sv > 0.0 ? sum(i -> -0.5 * ((yv[i] - xv[i]) / sv)^2 - log(sv), eachindex(yv)) :
             -Inf)
        @test k(xs, ys, 0.7) ≈ ref(xs, ys, 0.7)
        @test k(xs, ys, -0.2) == ref(xs, ys, -0.2)
        actual = zeros(n)
        res = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(k), Enzyme.Active,
            Enzyme.Duplicated(xs, actual), Enzyme.Const(ys), Enzyme.Active(0.7))
        expected = [-xs[i] + (ys[i] - xs[i]) / 0.7^2 for i in eachindex(xs)]
        expected_ds = isempty(xs) ? 0.0 : sum(i -> (ys[i] - xs[i])^2 / 0.7^3 - 1 / 0.7, eachindex(xs))
        @test res[2] ≈ ref(xs, ys, 0.7)
        @test actual ≈ expected
        @test res[1][3] ≈ expected_ds
    end

    # 2. Shared boolean value (`positive::Bool = si > 0.0`): the outer body emits no
    #    unread `preprocess` statements, the single-argument first plate omits its
    #    unread `preprocess`, and every emitted `preprocess` in any arm is read.
    kf = prepare(guarded_flag_plate_arms)
    astf = code_expr(kf)
    @test isempty(preprocess_bindings!(Expr[], astf.args[2]))
    partsf = programs!(RK._PlateProgram[], astf)
    @test length(partsf) >= 3
    for p in partsf
        for stmt in preprocess_bindings!(Expr[], p.ast.args[2])
            @test count_symbol(p.ast.args[2], stmt.args[1]) >= 2
        end
    end
    rootsf = broadcast_roots(astf)
    callsf = plate_program_calls!(Expr[], astf)
    first_plate_calls = [c for c in callsf if Set(get(rootsf, a, a) for a in c.args[2:end] if a isa Symbol && get(rootsf, a, a) in (:xs, :ys)) == Set([:xs])]
    @test !isempty(first_plate_calls)
    for call in first_plate_calls
        @test isempty(preprocess_bindings!(Expr[], first(call.args).ast.args[2]))
    end
    for n in (0, 3, 65)
        xs = collect(range(0.2; step=0.03, length=n))
        ys = 0.5 .* xs .- 0.1
        reff(xv, yv, sv) = sum(x -> -0.5 * x * x, xv; init=0.0) +
            (isempty(xv) ? 0.0 :
             sv > 0.0 ? sum(i -> -0.5 * ((yv[i] - xv[i]) / sv)^2, eachindex(yv)) :
             sum(x -> -x, xv))
        @test kf(xs, ys, 0.7) ≈ reff(xs, ys, 0.7)
        @test kf(xs, ys, -0.2) ≈ reff(xs, ys, -0.2)
        for sv in (0.7, -0.2)
            actual = zeros(n)
            res = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(kf), Enzyme.Active,
                Enzyme.Duplicated(xs, actual), Enzyme.Const(ys), Enzyme.Active(sv))
            expected = sv > 0.0 ?
                [-xs[i] + (ys[i] - xs[i]) / sv^2 for i in eachindex(xs)] :
                [-xs[i] - 1.0 for i in eachindex(xs)]
            expected_ds = (isempty(xs) || sv <= 0.0) ? 0.0 :
                sum(i -> (ys[i] - xs[i])^2 / sv^3, eachindex(xs))
            @test res[2] ≈ reff(xs, ys, sv)
            @test actual ≈ expected
            @test res[1][3] ≈ expected_ds
        end
    end
end
end
