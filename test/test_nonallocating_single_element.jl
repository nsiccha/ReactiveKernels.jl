using ReactiveKernels, MutatingFunctions, Test

# `sum`, `prod`, `minimum` and `maximum` over a view of one element. The
# non-allocating kernel reads the element and forms no view. Under `sum` and
# `prod` Julia returns `Base.reduce_first` of the element: a small integer comes
# back as an `Int` or `UInt`, and a `Bool` under `sum` as an `Int`. The read
# returned the element as it was, so `sum(view(b, 1:1))` of a `Vector{Int32}`
# gave an `Int32` where Julia and `prepare` give an `Int64`.
module SingleElementFixture
using ReactiveKernels
for (name, T) in ((:i32, :Int32), (:u8, :UInt8), (:bool, :Bool), (:int, :Int), (:f32, :Float32), (:f64, :Float64))
    for (f, i) in ((:sum, 1), (:prod, 2), (:minimum, 1), (:maximum, 2))
        @eval @kernel $(Symbol(f, :_, name))(b::Vector{$T}) = begin
            s = $f(view(b, $i:$i))
        end
    end
end
# The index is a name, as the packed read of a parameter writes it.
@kernel sum_at(b::Vector{Int32}, i::Int) = begin
    s = sum(view(b, i:i))
end
# Two elements: the reduction itself runs.
@kernel sum_two(b::Vector{Int32}) = begin
    s = sum(view(b, 1:2))
end
end

@testset "a reduction over a view of one element has Julia's value and type" begin
    F = SingleElementFixture
    program(k) = string(ReactiveKernels.code_expr(k))
    data = (i32 = Int32[7, -9], u8 = UInt8[7, 200], bool = [true, false], int = [7, -9],
            f32 = Float32[7.5, -9.25], f64 = [7.5, -9.25])
    for (name, b) in pairs(data), (f, i) in ((sum, 1), (prod, 2), (minimum, 1), (maximum, 2))
        spec = getfield(F, Symbol(nameof(f), :_, name))
        want = f(view(b, i:i))
        k = prepare_nonallocating(spec; have = (:b,), want = :s)
        @test k(b) === want
        @test prepare(spec; have = (:b,), want = :s)(b) === want
        # The element is read; no view is formed.
        @test !occursin("view", program(k))
        # Only `sum` and `prod` of a type that Julia widens go through `reduce_first`.
        widened = f in (sum, prod) && typeof(want) !== eltype(b)
        @test occursin("reduce_first", program(k)) == widened
    end
    b = Int32[7, -9]
    at = prepare_nonallocating(F.sum_at; have = (:b, :i), want = :s)
    @test at(b, 2) === sum(view(b, 2:2)) === -9
    @test_throws BoundsError at(b, 3)
    two = prepare_nonallocating(F.sum_two; have = (:b,), want = :s)
    @test two(b) === sum(view(b, 1:2)) === -2
end
