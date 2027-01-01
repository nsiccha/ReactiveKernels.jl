# A map over a vector, and the folds and lazy sums that run over it.
using ReactiveKernels, ReactiveKernelsDerivatives, MutatingFunctions, Test
import Enzyme
using DifferentiationInterface: AutoEnzyme
isdefined(@__MODULE__, :difference) || include("differences.jl")
isdefined(@__MODULE__, :kept_bytes) || include("kept_bytes.jl")

const ITERATED = (
    :squares => :(sum(map(abs2, q))),
    :twice => :(sum(map(*, q, q))),
    :left_sum => :(foldl(+, q)),
    :left_product => :(foldl(*, q)),
    :left_difference => :(foldl(-, q)),
    :right_difference => :(foldr(-, q)),
    :mapped_difference => :(mapfoldl(abs2, -, q)),
    :lazy_squares => :(sum(Iterators.map(abs2, q))),
    :present => :(sum(skipmissing(q))),
    :first_two => :(sum(Iterators.take(q, 2))),
)
for (name, body) in ITERATED
    @eval @kernel $name(q::Vector{Float64}) = begin
        lp::Float64 = $body
    end
end
@kernel first_n(q::Vector{Float64}, n::Int) = begin
    lp = sum(Iterators.take(q, n))
end
@kernel same_map(q::Vector{Float64}) = begin
    lp = begin
        v = map(abs2, q)
        sum(v) + sum(v .* q)
    end
end
@kernel zipped(q::Vector{Float64}, y::Vector{Float64}) = begin
    lp = sum(map(*, q, y))
end
@kernel mapped_prefix(q::Vector{Float64}) = begin
    lp = sum(Iterators.take(Iterators.map(sqrt, q), 2))
end
@kernel checked_map(q::Vector{Float64}, ok::Bool) = begin
    lp = sum(map(ok ? abs2 : error("map"), q))
end
@kernel checked_fold(q::Vector{Float64}, ok::Bool) = begin
    lp = foldl(ok ? (+) : error("op"), q)
end
@kernel checked_lazy_map(q::Vector{Float64}, ok::Bool) = begin
    lp = begin
        g = ok ? abs2 : error("map")
        sum(Iterators.map(g, q))
    end
end
@kernel repeated16(q::Vector{Float16}) = begin
    lp::Float16 = sum(map(*, q, q))
end
@kernel from_right16(q::Vector{Float16}) = begin
    lp::Float16 = mapfoldr(abs2, -, q)
end
@kernel prefix16(q::Vector{Float16}) = begin
    lp::Float16 = sum(Iterators.take(q, 2))
end
iter_bytes(f, q) = kept_bytes(f, q)
failure_of(f) = try
    f()
    nothing
catch e
    e isa InterruptException && rethrow()
    typeof(e)
end

@testset "vector iteration and its reverse" begin
    q0 = [0.5, -0.8, 1.5]
    for (name, _) in ITERATED
        @testset "$name" begin
            kernel = getglobal(@__MODULE__, name)
            g = gradient_kernel(kernel; active = :q)
            regular, reuse = prepare(g), prepare_nonallocating(g, q0)
            @test iter_bytes(reuse, q0) == 0
            for q in (copy(q0), [2.0], [-0.0], [3.0, 0.0, 7.0, -2.0], [1.0, 0.0, 0.0], copy(q0))
                before = copy(q)
                wanted = kernel(q)
                slope = difference(kernel, (q,), 1)
                for run in (regular, reuse)
                    value, grad = run(q)
                    @test isequal(value, wanted)
                    @test grad ≈ slope atol = 1e-8 rtol = 1e-8
                    @test isequal(q, before)
                end
            end
            q = Float64[]
            error = failure_of(() -> kernel(q))
            for run in (regular, reuse)
                if error === nothing
                    value, grad = run(q)
                    @test isequal(value, kernel(q))
                    @test grad isa Vector{Float64} && isempty(grad)
                else
                    @test failure_of(() -> run(q)) === error
                end
            end
        end
    end
    q = [2.0, 3.0, 5.0]
    @test prepare(gradient_kernel(left_difference; active = :q))(q) == (-6.0, [1.0, -1.0, -1.0])
    @test prepare(gradient_kernel(right_difference; active = :q))(q) == (4.0, [1.0, -1.0, 1.0])
    @test prepare(gradient_kernel(twice; active = :q))(q) == (38.0, 2 .* q)
    @test prepare(gradient_kernel(same_map; active = :q))(q) == (same_map(q), 2 .* q .+ 3 .* q.^2)
    for kernel in (left_sum, left_product, left_difference, right_difference)
        value, slope = prepare(gradient_kernel(kernel; active = :q))([-0.0])
        @test isequal(value, -0.0)
        @test slope == [1.0]
    end
    limited = gradient_kernel(first_n; active = :q)
    prefix = prepare(limited)
    for n in (0, 1, 3, 5)
        @test prefix(q, n) == (first_n(q, n), Float64.(eachindex(q) .<= n))
    end
    @test_throws ArgumentError prefix(q, -1)
    @test prefix(q, 1) == (2.0, [1.0, 0.0, 0.0])
    for slope in (prepare(limited; want = :q_bar), prepare_nonallocating(limited, q, 1; want = :q_bar))
        @test_throws ArgumentError slope(q, -1)
        @test slope(q, 2) == [1.0, 1.0, 0.0]
    end
    # A shorter zip stops. A singleton must never be broadcast here.
    @test zipped(q, [3.0]) == 6.0
    @test_throws GradientError gradient_kernel(zipped; active = :q)
    # Refuse the combination unless the unread third entry stays unread.
    @test mapped_prefix([1.0, 4.0, -1.0]) == 3.0
    @test_throws GradientError gradient_kernel(mapped_prefix; active = :q)
    # Knowing which function a branch can return does not make the branch dead.
    for (kernel, expected) in ((checked_map, 2 .* q), (checked_fold, ones(3)), (checked_lazy_map, 2 .* q))
        @test_throws ErrorException kernel(q, false)
        g = try
            gradient_kernel(kernel; active = :q, want = :lp)
        catch e
            e isa InterruptException && rethrow()
            @test e isa GradientError
            continue
        end
        for run in (prepare(g), prepare_nonallocating(g, q, true))
            @test run(q, true) == (kernel(q, true), expected)
            @test_throws ErrorException run(q, false)
            @test run(q, true) == (kernel(q, true), expected)
        end
        for slope in (prepare(g; want = :q_bar), prepare_nonallocating(g, q, true; want = :q_bar))
            @test_throws ErrorException slope(q, false)
            @test slope(q, true) == expected
        end
    end
end

@testset "vector iteration with Float16 entries" begin
    q = Float16[2, 3, 5]
    for (kernel, expected) in ((repeated16, Float16[4, 6, 10]), (from_right16, Float16[4, -6, 10]),
                               (prefix16, Float16[1, 1, 0]))
        g = gradient_kernel(kernel; active = :q)
        for run in (prepare(g), prepare_nonallocating(g, q))
            value, grad = run(q)
            @test value === kernel(q)
            @test grad isa Vector{Float16} && grad == expected
        end
    end
end

@testset "vector iteration beside Enzyme" begin
    q = [0.5, -0.8, 1.5]
    for (name, _) in ITERATED
        @testset "$name" begin
            kernel = getglobal(@__MODULE__, name)
            g = gradient_kernel(kernel; active = :q)
            enzyme = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active = :q, want = :lp)
            value, grad = enzyme(q)
            slope = difference(kernel, (q,), 1)
            @test value ≈ kernel(q)
            @test grad ≈ slope atol = 1e-8 rtol = 1e-8
            for run in (prepare(g), prepare_nonallocating(g, q))
                v, d = run(q)
                @test v ≈ value
                @test d ≈ grad atol = 1e-12 rtol = 1e-12
            end
        end
    end
end
