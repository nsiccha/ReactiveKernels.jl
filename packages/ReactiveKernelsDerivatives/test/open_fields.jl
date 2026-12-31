# A helper reads a field declared with an abstract type, and what stands there is of another package.
# The gradient asks at the call whether the helper then may write into an array that it is given.
using ReactiveKernels, ReactiveKernelsDerivatives, Test

module OpenFields
using ReactiveKernels
# Two packages, the author's and another: `gradient_kernel` asks the author's own types whether one could stand in the field.
const MODELS = Core.eval(Base.__toplevel__, :(module OpenFieldModels
    using LinearAlgebra
    struct Weights; w::AbstractVector{Float64}; data::Vector{Float64}; end
    by_index(m, v) = (m.w[1] * m.data[1] * v)::Float64
    by_data(m, v) = (m.data[1] * v)::Float64
    # Reads only the other field too, with a loop and a function that another helper is handed.
    applied(f, xs) = (s = 0.0; for x in xs; s += f(x); end; s)
    by_all_data(m, v) = (applied(k -> m.data[k] * v, eachindex(m.data)) + sum(m.data))::Float64
    # Reads the open field where the other one says so.
    by_either(m, v) = (m.data[1] > 0.0 ? m.data[2] * v : m.w[1])::Float64
    # Never reads `w`, but a list of matrices whose type is open too, and which `w` cannot hold.
    struct Listed; w::AbstractVector{Float64}; data::Vector{Float64}; list::Vector{AbstractMatrix{Float64}}; end
    by_list(m, v) = (sum(m.list[1]) * v)::Float64
    by_sum(m, v) = (sum(m.w) * v)::Float64
    by_products(m, v) = (sum(k -> m.w[k] * m.data[k], eachindex(m.data)) * v)::Float64
    by_dot(m, v) = (dot(m.w, m.data) * v)::Float64
    by_tuple(m, v) = (t = (m.w, 1.0); (dot(t[1], m.data) * v)::Float64)
    by_first(m, v) = (dot(first((m.w,)), m.data) * v)::Float64
    function in_passes(q, m)
        s = 0.0
        for k in eachindex(q)
            s += q[k]^2 * by_index(m, 1.0)
        end
        s
    end
    function data_in_passes(q, m)
        s = 0.0
        for k in eachindex(q)
            s += q[k]^2 * by_data(m, 1.0)
        end
        s
    end
end))
const ARRAYS = Core.eval(Base.__toplevel__, :(module OpenFieldArrays
    import LinearAlgebra
    # Reading an entry writes.
    struct Changes <: AbstractVector{Float64}; a::Vector{Float64}; end
    Base.size(c::Changes) = size(c.a)
    Base.getindex(c::Changes, k::Int) = (c.a[1] = 7.0; c.a[k])
    # Its entries are harmless, its `dot` writes into the other array.
    struct Constant <: AbstractVector{Float64}; x::Float64; end
    Base.size(::Constant) = (2,)
    Base.getindex(c::Constant, ::Int) = c.x
    LinearAlgebra.dot(c::Constant, x::Vector{Float64}) = (x[1] = 7.0; c.x)
end))
const Weights = MODELS.Weights
const HELPERS = (:by_index, :by_sum, :by_products, :by_dot, :by_tuple, :by_first, :by_data, :by_all_data, :by_either)
for name in HELPERS
    helper = getglobal(MODELS, name)
    @eval const $name = $helper
    @eval @kernel $(Symbol(:with_, name))(q::Vector{Float64}, m::Weights, c::Float64, y::Vector{Float64}) = begin
        first_part::Float64 = sum(abs2, y .* q)
        second_part::Float64 = $name(m, c)
        out::Float64 = first_part + second_part
    end
end
# The call of the helper stands in the body of a function written in place, also in one arm of a branch.
@kernel in_place(q::Vector{Float64}, m::Weights, c::Float64, y::Vector{Float64}) = begin
    first_part::Float64 = sum(abs2, y .* q)
    second_part::Float64 = sum(x -> x * by_index(m, c), q)
    out::Float64 = first_part + second_part
end
@kernel in_an_arm(q::Vector{Float64}, m::Weights, c::Float64, y::Vector{Float64}) = begin
    first_part::Float64 = sum(abs2, y .* q)
    second_part::Float64 = sum(x -> x > 1.5 ? x * by_index(m, c) : 3.0 * x, q)
    out::Float64 = first_part + second_part
end
const in_passes = MODELS.in_passes
@kernel in_a_loop(q::Vector{Float64}, m::Weights, c::Float64, y::Vector{Float64}) = begin
    first_part::Float64 = sum(abs2, y .* q)
    second_part::Float64 = c * in_passes(q, m)
    out::Float64 = first_part + second_part
end
const Listed, by_list = MODELS.Listed, MODELS.by_list
@kernel with_by_list(q::Vector{Float64}, m::Listed, c::Float64, y::Vector{Float64}) = begin
    first_part::Float64 = sum(abs2, y .* q)
    second_part::Float64 = by_list(m, c)
    out::Float64 = first_part + second_part
end
const data_in_passes = MODELS.data_in_passes
@kernel data_in_a_loop(q::Vector{Float64}, m::Weights, c::Float64, y::Vector{Float64}) = begin
    first_part::Float64 = sum(abs2, y .* q)
    second_part::Float64 = c * data_in_passes(q, m)
    out::Float64 = first_part + second_part
end
@kernel in_cells(q::Vector{Float64}, m::Weights, cs::Vector{Float64}, y::Vector{Float64}) = begin
    out::Float64 = sum(plate(cs, y) do c, z
        e::Float64 = by_index(m, c)
        e * z * q[1]
    end)
end
end

const O = OpenFields
kernel(name) = getglobal(O, Symbol(:with_, name))
# `made(y)` stands in the field and the kernel gets `y` as well.
operands(made) = (y = [0.5, 0.25]; ([1.0, 2.0], O.Weights(made(y), y), 3.0, y))
gradient(k) = last(Test.collect_test_logs(() -> prepare(gradient_kernel(k; active = :q, want = :out))))
same(y) = [1.0, 2.0]

function refused(g, args, words...)
    before = deepcopy(args)
    error = try g(args...); nothing catch e; e end
    @test error isa ReactiveKernelsDerivatives.GradientError
    text = sprint(showerror, error)
    foreach(word -> (@test occursin(word, text)), words)
    @test args[1] == before[1] && args[2].data == before[2].data && args[4] == before[4]
end

@testset "an array of another package that writes when it is read" begin
    # As plain Julia the helper changes `y`. The gradient would read it afterwards.
    args = operands(O.ARRAYS.Changes)
    @test O.by_sum(args[2], 3.0) == 21.75 && args[4] == [7.0, 0.25]
    for name in (:by_index, :by_sum, :by_products)
        g = gradient(kernel(name))
        plain(args) = sum(abs2, args[4] .* args[1]) + getglobal(O, name)(args[2], args[3])
        for _ in 1:2
            @test all(g(operands(same)...) .≈ (plain(operands(same)), [0.5, 0.25]))
            refused(g, operands(O.ARRAYS.Changes), "`$name`", "Changes", "a field without a full type")
        end
    end
end

@testset "an array of another package that only reads there" begin
    for name in (:by_index, :by_sum, :by_products)
        value, slopes = gradient(kernel(name))(operands(y -> O.ARRAYS.Constant(2.0))...)
        @test value ≈ 0.5 + Dict(:by_index => 3.0, :by_sum => 12.0, :by_products => 4.5)[name]
        @test slopes ≈ [0.5, 0.25]
    end
end

@testset "a method of its package that writes, also behind a tuple" begin
    for name in (:by_dot, :by_tuple, :by_first)
        g = gradient(kernel(name))
        @test all(g(operands(same)...) .≈ (3.5, [0.5, 0.25]))
        refused(g, operands(y -> O.ARRAYS.Constant(2.0)), "`$name`", "Constant")
    end
end

@testset "a helper in the cells of a plate" begin
    g = gradient(O.in_cells)
    cells(made) = (y = [0.5, 0.25]; ([1.0, 2.0], O.Weights(made(y), y), [3.0, 4.0], y))
    @test all(g(cells(same)...) .≈ (1.25, [1.25, 0.0]))
    refused(g, cells(O.ARRAYS.Changes), "`e`", "Changes")
end

@testset "a helper in $where" for (where, k, right) in (
        ("a function written in the call", O.in_place, w -> (0.5 + 4.5w, [0.5 + 1.5w, 0.25 + 1.5w])),
        ("one arm of a function written in the call", O.in_an_arm, w -> (3.5 + 3.0w, [3.5, 0.25 + 1.5w])),
        ("the loop of another helper", O.in_a_loop, w -> (0.5 + 7.5w, [0.5 + 3.0w, 0.25 + 6.0w])))
    g = gradient(k)
    for _ in 1:2
        @test all(g(operands(same)...) .≈ right(1.0))
        @test all(g(operands(y -> O.ARRAYS.Constant(2.0))...) .≈ right(2.0))
        refused(g, operands(O.ARRAYS.Changes), "`by_index`", "Changes")
    end
end

@testset "a helper that never reads the open field gets no check" begin
    checks(g) = count(r"types_that_stand_there(_\d+)?(#op\d+)?\"?\(|\bcheck(_\d+)? = \(__callables__", string(code_expr(g)))
    for (k, right) in ((kernel(:by_data), (2.0, [0.5, 0.25])), (kernel(:by_all_data), (3.5, [0.5, 0.25])), (O.data_in_a_loop, (8.0, [3.5, 6.25])))
        g = gradient(k)
        @test checks(g) == 0
        # What stands in the other field is not touched, so there is nothing to refuse.
        for made in (same, O.ARRAYS.Changes, y -> O.ARRAYS.Constant(2.0))
            args = operands(made)
            @test all(g(args...) .≈ right) && args[4] == [0.5, 0.25]
        end
    end
    # One that reads it in one arm only has a check, as has a loop that reads it.
    @test checks(gradient(kernel(:by_index))) == checks(gradient(kernel(:by_either))) == checks(gradient(O.in_a_loop)) == 1
    refused(gradient(kernel(:by_either)), operands(O.ARRAYS.Changes), "`by_either`", "Changes")
    # So has one that reads a matrix of an open type out of a list: what stands in `w` says which package's types to ask for.
    listed(made) = (y = [0.5, 0.25]; ([1.0, 2.0], O.Listed(made(y), y, [[1.0 2.0]]), 3.0, y))
    g = gradient(O.with_by_list)
    @test checks(g) == 1 && all(g(listed(same)...) .≈ (9.5, [0.5, 0.25]))
    refused(g, listed(O.ARRAYS.Changes), "`by_list`", "Changes")
end

@testset "the check adds no warning of its own" begin
    logs, _ = Test.collect_test_logs(() -> prepare(gradient_kernel(O.with_by_index; active = :q, want = :out)))
    unstable = filter(l -> occursin("is not type stable", string(l.message)), logs)
    @test length(unstable) == 1 && occursin("by_index", string(only(unstable).message))
end
