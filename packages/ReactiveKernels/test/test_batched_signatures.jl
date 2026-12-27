using Test, ReactiveKernels
using StaticArrays: SVector

@kernel signature_scalar(x::Float64, offset::Float64 = 1.0; scale::Float64 = 2.0) = begin
    total::Float64 = (x + offset) * scale
end
@kernel signature_vector(x::AbstractVector{Float64}, offset::Float64 = 1.0; scale::Float64 = 2.0) = begin
    total::Float64 = (sum(x) + offset) * scale
end
@kernel signature_matrix(x::AbstractMatrix{Float64}, offset::Float64 = 1.0; scale::Float64 = 2.0) = begin
    total::Float64 = (sum(x) + offset) * scale
end
@kernel signature_static(x::SVector{2,Float64}, offset::Float64 = 1.0; scale::Float64 = 2.0) = begin
    total::Float64 = (sum(x) + offset) * scale
end

@testset "position batching preserves default and keyword signatures" begin
    builders = (
        spec -> replica(spec; batched = :x),
        spec -> replica(prepare(spec); batched = :x),
        spec -> prepare_batched(spec; batched = :x),
        spec -> vectorize(spec; batched = :x),
        spec -> vectorize(prepare(spec); batched = :x),
        spec -> vectorize(spec; batched = :x, reuse = true),
        spec -> vectorize(prepare(spec); batched = :x, reuse = true),
        spec -> vectorize(spec; batched = :x,
                          schedule = NativeScheduling(chunk_size = 2, workers = 2)),
        spec -> vectorize(prepare(spec); batched = :x, reuse = true,
                          schedule = NativeScheduling(chunk_size = 2, workers = 2)),
    )
    fixtures = (
        (signature_scalar, [2.0, 3.0, 4.0], [2.0, 3.0, 4.0]),
        (signature_vector, [1.0 3.0 5.0; 2.0 4.0 6.0], [3.0, 7.0, 11.0]),
        (signature_matrix, reshape(collect(1.0:12.0), 2, 2, 3), [10.0, 26.0, 42.0]),
        (signature_static, [1.0 3.0 5.0; 2.0 4.0 6.0], [3.0, 7.0, 11.0]),
    )
    for (spec, positions, totals) in fixtures, build in builders
        reader = build(spec)
        @test batched_ports(reader) == (:x,)
        @test reader(positions) == (totals .+ 1.0) .* 2.0
        @test reader(positions, 0.5) == (totals .+ 0.5) .* 2.0
        @test reader(positions; scale = 3.0) == (totals .+ 1.0) .* 3.0
        @test reader(positions, 0.5; scale = 3.0) == (totals .+ 0.5) .* 3.0
        # A lifted declaration still applies to every position; shared
        # arguments keep their ordinary positional/keyword validation.
        @test_throws MethodError reader(Int.(positions))
        @test_throws MethodError reader(positions, 1)
        @test_throws TypeError reader(positions; scale = 2)
        @test_throws ArgumentError reader(positions; unknown = 2.0)
        @test_throws MethodError reader()
        empty_positions = selectdim(positions, ndims(positions), 1:0)
        @test reader(empty_positions) == Float64[]
    end
end

@testset "batched optional and keyword ports" begin
    for lift in (replica, vectorize)
        # The batched port need not be the required positional argument.
        optional = lift(signature_scalar; batched = :offset)
        @test optional(1.0, [2.0, 3.0]) == [6.0, 8.0]
        @test_throws MethodError optional(1, [2.0, 3.0])
        @test_throws MethodError optional(1.0, [2, 3])
        keyword = lift(signature_scalar; batched = :scale)
        @test keyword(1.0; scale = [2.0, 3.0]) == [4.0, 6.0]
        @test keyword(1.0, 0.5; scale = [2.0, 3.0]) == [3.0, 4.5]
        @test_throws MethodError keyword(1.0; scale = [2, 3])
        together = lift(signature_scalar; batched = (:x, :scale))
        @test together([1.0, 2.0]; scale = [2.0, 3.0]) == [4.0, 9.0]
        @test_throws DimensionMismatch together([1.0, 2.0]; scale = [2.0])
    end
end

@kernel signature_shift(x::AbstractVector{Float64}; offset::Float64 = 1.0) = begin
    y = x .+ offset
end

@testset "signature readers retain buffer and destination controls" begin
    positions = [1.0 3.0 5.0; 2.0 4.0 6.0]
    for schedule in (nothing, NativeScheduling(chunk_size = 2, workers = 2))
        reader = vectorize(signature_shift; batched = :x, reuse = true, schedule)
        first = reader(positions)
        saved = copy(first)
        other = copy(reader)
        @test other(positions; offset = 2.0) == positions .+ 2.0
        @test first == saved
        @test other(positions) !== first
        # An output fed back as the next input must detach its storage.
        @test reader(first; offset = 2.0) == saved .+ 2.0
        @test first == saved
        writer = prepare_into(reader)
        dst = similar(positions)
        @test writer(dst, positions; offset = 3.0) === dst
        @test dst == positions .+ 3.0
        @test_throws MethodError writer(dst, Int.(positions))
        @test_throws TypeError writer(dst, positions; offset = 3)
        @test positions == [1.0 3.0 5.0; 2.0 4.0 6.0]
    end
end
