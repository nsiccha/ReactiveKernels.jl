module ProcedureDeviceMadeTests

# Arrays that a kernel makes out of numbers alone. In the device form they stand
# in the arena as well: the values are native Julia's and nothing is allocated.

using ReactiveKernels
using ReactiveKernels.Procedures
using Test

@kernel literal(a::Float64, n::Int) = begin
    v = [a, n]
    w = Float64[a, n, 3] .+ [1.0, 2.0, a]
    out = sum(v) .* w
end
# The calls that `[a, n]` and `Float64[a, n, 3]` are, as generated code writes them.
@kernel literal_calls(a::Float64, n::Int) = begin
    v = Base.vect(a, n)
    w = getindex(Float64, a, n, 3) .+ Base.vect(1.0, 2.0, a)
    out = sum(v) .* w .+ sum(sum, plate(1:n) do i; Base.vect(a, i); end)
end
@kernel filled(a::Float64, n::Int) = begin
    v = zeros(n) .+ fill(a, n) .+ ones(n)
    at = fill(2, n)
    out = v .* at .+ sum(zeros(n, 2) .+ a)
end
@kernel matrices(a::Float64, n::Int) = begin
    m = [a n; -n 2a; 0 1]
    row = [a n]
    out = vcat(m * [1.0, a], vec(row), vcat(a, 1))
end
@kernel joined(a::Float64, n::Int) = begin
    v = exp.(a .* (1:n))
    out = vcat(1, v, a, v)
end
# A name that means something else at its place.
@kernel shadowed(a::Float64, n::Int) = begin
    out = let fill = (value, times) -> value * times, x = [a, 1.0]
        x .* fill(a, n)
    end
end
@kernel shadowed_calls(a::Float64, n::Int) = begin
    out = let vect = (value, times) -> value * times, Float64 = [a, 1.0, 2.0]
        [a, 1.0] .* vect(a, n) .+ getindex(Float64, 2)
    end
end
@kernel sized(a::Float64, n::Int) = begin
    out = zeros(n) .+ a
end
method(name, kernel) = Procedure(name; inputs = [:a => Float64, :n => Int], outputs = (:out,),
    body = [Call(:out, KernelCallee(kernel; want = :out), (:a, :n))])
@noinline bytes_with(f::F, inputs) where {F} = @allocated f(inputs...)

@testset "arrays made from numbers: $name" for (name, kernel) in
        ((:literal, literal), (:literal_calls, literal_calls), (:filled, filled), (:matrices, matrices), (:joined, joined),
         (:shadowed, shadowed), (:shadowed_calls, shadowed_calls))
    held, native = prepare_nonallocating(method(name, kernel)), prepare(kernel; want = :out)
    for given in ((1.5, 3), (-0.5, 1))
        @test isequal(collect(held(given...)), native(given...))
        bytes_with(held, given)
        @test bytes_with(held, given) == 0
    end
end
@testset "sizes" begin
    held = prepare_nonallocating(method(:sized, sized))
    @test held(2.0, 0) == Float64[] && held(2.0, 2) == [2.0, 2.0]
    @test_throws ArgumentError prepare(sized; want = :out)(2.0, -1)
    @test_throws Exception held(2.0, -1)
    @test held(3.0, 2) == [3.0, 3.0]
end
end
