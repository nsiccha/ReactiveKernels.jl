module PartitionScalarCheckTests
using ReactiveKernels, DifferentiationInterface, Enzyme, Test

struct ReadVector <: AbstractVector{Float64}
    values::Vector{Float64}
    reads::Vector{Int}
end
Base.size(v::ReadVector) = size(v.values)
Base.IndexStyle(::Type{ReadVector}) = IndexLinear()
Base.getindex(v::ReadVector, i::Int) = (push!(v.reads, i); v.values[i])

@kernel checked_log(x::Float64) = log(x)
@kernel checked_scalars(u::AbstractVector{Float64}, x::Vector{Float64},
                        y::Vector{Float64}, xkey::Vector{Int}, ykey::Vector{Int}) = begin
    left = checked_log(u[1])
    right = checked_log(u[2])
    a = plate(x, left) do xi, m
        xi * m
    end
    b = plate(y, right) do yi, m
        yi * m
    end
end

nodes(x::Expr) = 1 + sum(nodes, x.args; init = 0)
nodes(x) = 0

@testset "a partition guards scalar reads and their authored checks" begin
    # No separability declaration: ordinary partition demand is sufficient.
    spec = plate_partition(checked_scalars, (:a, :b);
        by = (a = :xkey, b = :ykey), locality = :error)
    sizes = Int[]
    for n in (0, 1, 103)
        bound = (; x = fill(0.3, n), y = fill(0.2, 2n + 1),
            xkey = fill(1, n), ykey = fill(2, 2n + 1))
        q = prepare(spec; want = :partition_total, bound)
        push!(sizes, nodes(code_expr(q)))
        u = [1.2, 1.4]
        for label in (n == 0 ? (2,) : (1, 2))
            weight = label == 1 ? sum(bound.x) : sum(bound.y)
            recording = ReadVector(u, Int[])
            @test q(recording, label) ≈ weight * log(u[label])
            @test sort(unique(recording.reads)) == [label]
            ad = prepare_ad(q, AutoEnzyme(; mode = Enzyme.Reverse), u, label;
                active = :u)
            value, gradient = ad_value_and_gradient(ad, u, label)
            @test value ≈ weight * log(u[label])
            expected = zeros(2)
            expected[label] = weight / u[label]
            @test gradient ≈ expected
            @test u == [1.2, 1.4]
        end
        # An absent member skips invalid arithmetic; a populated one keeps it.
        @test q([-1.0, 1.4], 2) ≈ sum(bound.y) * log(1.4)
        n == 0 || @test_throws DomainError q([-1.0, 1.4], 1)
        # The unselected coordinate need not even be present in the input.
        n == 0 || @test q([1.2], 1) ≈ sum(bound.x) * log(1.2)
        @test_throws BoundsError q([1.2], 2)
    end
    @test all(==(first(sizes)), sizes)
end
end
