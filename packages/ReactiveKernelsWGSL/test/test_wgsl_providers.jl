using ReactiveKernels, ReactiveKernelsWGSL, Test

isdefined(@__MODULE__, :rk_wgsl_available) || include("wgsl_chrome.jl")

# A package generates the native method with a functional update, and gives
# source emitters an equivalent loop over a fresh local array.
wgsl_set(x, v, i) = (setindex!(x, v, i); x)
wgsl_make(::Val{:vector}, x, n) = fill(x, n)
function wgsl_package_scaled(x, a)
    y = zeros(length(x))
    for i in eachindex(x)
        y = wgsl_set(y, a isa Int ? x[i] / a : a * x[i], i)
    end
    y
end
@traceable function wgsl_package_scaled(x::AbstractVector{T}, a::Bool) where {T}
    y = zeros(T, length(x))
    for i in eachindex(x)
        if a
            y[i] = x[i]
        end
    end
    y
end
@traceable function wgsl_explicit(x, a)
    y = zeros(length(x))
    for i in eachindex(x)
        y[i] = a * x[i]
    end
    y
end
@kernel wgsl_from_package(x::Vector{Float64}, a::Float64) = begin
    y::Vector{Float64} = wgsl_package_scaled(x, a)
end
@kernel wgsl_from_macro(x::Vector{Float64}, a::Float64) = begin
    y::Vector{Float64} = wgsl_explicit(x, a)
end

# Two calls of the same generic method require different source records.
@traceable wgsl_both(x, a) = wgsl_package_scaled(wgsl_package_scaled(x, a), 2)
@kernel wgsl_package_nested(x::Vector{Float64}, a::Float64) = begin
    y::Vector{Float64} = wgsl_package_scaled(wgsl_both(x, a), a > 0)
end

@testset "a provider supplies the loop of a method to WGSL" begin
    x, a = [1.0, -2.0, 0.0], 0.5
    k = wgsl_from_package
    asked = Any[]
    answer = Ref(:decline)
    floats, ints = Tuple{Vector{Float64},Float64}, Tuple{Vector{Float64},Int}
    register_source_provider!() do f, types
        f in (wgsl_explicit, wgsl_both) && error("a recorded method already has source")
        f === wgsl_package_scaled || return nothing
        push!(asked, types)
        answer[] === :decline && return nothing
        answer[] === :fail && error("failed to supply the loop")
        types in (floats, ints) || return nothing
        product = types == floats ? :(a * x[i]) : :(x[i] / a)
        allocation = types == floats ? :(zeros(length(x))) : :(wgsl_make(Val(:vector), 0.0, length(x)))
        TraceableSource((:x, :a), quote
            y = $allocation
            for i in eachindex(x)
                y[i] = $product
            end
            y
        end, @__MODULE__)
    end
    native = prepare(k)
    @test native(x, a) == [0.5, -1.0, 0.0]
    @test isempty(asked)
    @test_throws WGSLEmissionError wgsl_source(k, x, a)
    @test asked == [floats]
    answer[] = :fail
    @test_throws "failed to supply the loop" wgsl_source(k, x, a)
    answer[] = :supply
    empty!(asked)
    source = wgsl_source(k, x, a)
    @test asked == [floats]
    @test source.shader == wgsl_source(wgsl_from_macro, x, a).shader
    @test occursin("loop {", source.shader)
    @test source.shader == wgsl_source(k, Float64[], -1.0).shader
    @test source.shader == wgsl_source(k, repeat(x, 100), 0.0).shader
    @test source.shader == wgsl_source(k, x, a; storage = [Float64 => 20, Int => 0, Bool => 0]).shader
    @test isempty(wgsl_refusals(k, x, a))
    empty!(asked)
    report = wgsl_precision(k, [(x, a), (x[1:1], -a)])
    @test isempty(report.failures) && only(report.results).relative == 0
    @test asked == [floats]
    empty!(asked)
    nested = wgsl_source(wgsl_package_nested, x, a; shared = (:x,))
    @test Set(asked) == Set((floats, ints))
    @test x == [1.0, -2.0, 0.0]
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; x, a = [a]), 1)
        @test all(iszero, got["failures"])
        @test got["y"] == native(x, a)
        got = rk_wgsl_evaluate(nested, (; x, a = [a, -a]), 2)
        @test all(iszero, got["failures"])
        @test got["y"] == vcat(x / 4, zeros(length(x)))
    end
end
