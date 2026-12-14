module NonallocatingFreshKernelTests
using MutatingFunctions, ReactiveKernels, Test
const RK = ReactiveKernels

@kernel _fresh_scaled(x::Vector{Float64}, scale::Float64) = begin
    result::Vector{Float64} = x .* scale
end
@kernel _fresh_product(M::Matrix{Float64}, v::Vector{Float64}, shift::Float64) = begin
    product::Vector{Float64} = M * v
    result::Vector{Float64} = product .- shift
end
@kernel _fresh_shifted(y::Vector{Float32}, shift::Float32) = begin
    result::Vector{Float32} = exp.(y) .+ shift
end
@kernel _fresh_quotient(A::Matrix{Float64}, w::Vector{Float64}, d::Vector{Float64}, c::Float64) = begin
    image::Vector{Float64} = A * w
    result::Vector{Float64} = sqrt.(abs.(image)) ./ d .* c
end

@testset "non-allocating preparation compiles nothing typed by its kernel" begin
    # A sampler's native driver prepares one kernel per statement, hundreds of
    # them of as many types, and each compiled this code again (snag
    # prepare-julia-re-708d9545).
    count_specializations(ms) = sum(m -> count(!isnothing, Base.specializations(m)), ms)
    # The lowering is called with keywords, so its copies belong to `Core.kwcall`.
    lowering = methods(Core.kwcall, (NamedTuple, typeof(RK._lower_with_ops_collecting), Vararg{Any}))
    counted() = (count_specializations(lowering), map(count_specializations ∘ methods,
        (RK._static_type, RK._nonalloc_recipe_type, RK._nonalloc_exemplar_types,
         RK._nonallocating_kernel, RK._check_nonallocating, RK._native_body_call_expr,
         RK._differentiated_body_call_expr))...)
    # Prepared from the plan and from the kernel.
    function check(spec, arguments, expected)
        for source in (RK.plan(spec), prepare(RK.plan(spec)))
            kernel = prepare_nonallocating(source, arguments...)
            @test kernel isa RK.NonAllocatingKernel
            @test kernel(arguments...) == expected
            @test kernel(arguments...) == expected
        end
    end
    x, M = [1.0, 2.0], [1.0 2.0; 3.0 4.0]
    # One kernel with each kind of statement compiles what all kernels share.
    check(_fresh_scaled, (x, 3.0), x .* 3.0)
    check(_fresh_product, (M, x, 1.0), M * x .- 1.0)
    before = counted()
    @test all(>(0), before)
    # Other operations, argument types and numbers of inputs add nothing.
    check(_fresh_shifted, (Float32[1, 2], 1.0f0), exp.(Float32[1, 2]) .+ 1.0f0)
    check(_fresh_quotient, (M, x, [2.0, 4.0], 3.0), sqrt.(abs.(M * x)) ./ [2.0, 4.0] .* 3.0)
    @test counted() == before
end

end
