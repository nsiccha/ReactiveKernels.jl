module DeclaredTypeNonallocatingTests
using ReactiveKernels, MutatingFunctions, Test

@kernel scalar_local(x) = begin
    y::Float64 = x
    z = (y, typeof(y))
end
@kernel array_local(x) = begin
    y::Vector{Float64} = x
end
@kernel fused_local(x) = begin
    y::Vector{Float64} = x .+ 1
    z = sum(y .^ 2)
end
@kernel typed_child(x::Float64, ignored::Float64) = begin
    y = x + 1
end
@kernel parent(x, ignored) = begin
    y = typed_child(x, ignored)
end

@testset "nonallocating products retain authored declarations" begin
    @test prepare_nonallocating(scalar_local)(2) === (2.0, Float64)
    x = [1, 2]
    y = prepare_nonallocating(array_local)(x)
    @test y == [1.0, 2.0] && y isa Vector{Float64} && y !== x
    @test prepare_nonallocating(fused_local)(x) === 13.0
    @test x == [1, 2]
    checked = prepare_nonallocating(parent)
    @test checked(1.0, 2.0) === 2.0
    @test_throws MethodError checked(1, 2.0)
    @test_throws MethodError checked(1.0, 2)
    @test_throws MethodError prepare_nonallocating(typed_child; bound=(ignored=2,))
    writer = prepare_into(array_local)
    @test writer(zeros(2), x) == [1.0, 2.0]
end

# A declared value that a plate's cells read entry by entry, as RKPPL declares
# a response's mean (`mu::AbstractVector = logistic.(eta)`), converts the
# broadcast's value. Where that broadcast materializes (`log` is not total),
# the product fills a buffer of its own for it, as for an undeclared one, so
# more rows allocate nothing more.
@kernel declared_rows(w::AbstractVector{Float64}, y::AbstractVector{Float64}, s::Float64) = begin
    mu::AbstractVector = log.(w)
    scaled = mu .* s
    terms = plate(y, scaled) do yi, si
        yi * si
    end
    total = sum(terms)
end
declared_rows_data(n) = ([1.0 + 0.1i for i in 1:n], [0.5 - 0.01i for i in 1:n])
function declared_rows_bytes(k, n)
    w, y = declared_rows_data(n)
    k(w, y, 0.7); k(w, y, 0.7)
    @allocated k(w, y, 0.7)
end

@testset "a declared broadcast that plate cells read fills a buffer of its own" begin
    k = prepare_nonallocating(declared_rows, declared_rows_data(9)..., 0.7)
    w, y = declared_rows_data(9)
    @test k(w, y, 0.7) ≈ sum(y .* log.(w) .* 0.7)
    @test declared_rows_bytes(k, 8) == declared_rows_bytes(k, 80)
end
end
