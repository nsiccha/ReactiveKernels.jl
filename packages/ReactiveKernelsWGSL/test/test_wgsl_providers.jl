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

# A function that a kernel has from around it (`bindings = (; f = scaled)`), as a package gives
# one to the kernels it writes, stands in the shader as if the kernel's module named it.
@traceable function wgsl_scaled_from_around(x, a, b)
    y = zeros(length(x))
    for i in 1:length(x)
        y[i] = a * x[i] + b
    end
    y
end
wgsl_supplied(x, a) = [v > 0 ? a * v : v - a for v in x]
register_source_provider!() do f, types
    f === wgsl_supplied || return nothing
    TraceableSource((:x, :a), quote
        y = zeros(length(x))
        for i in 1:length(x)
            if x[i] > 0
                y[i] = a * x[i]
            else
                y[i] = x[i] - a
            end
        end
        y
    end, @__MODULE__)
end
wgsl_with(name, body) = KernelSpec(:(k(x::Vector{Float64}, a::Float64) = begin; $(wgsl_with_names(body, name)); end);
    mod = @__MODULE__, bindings = name === :f ? (; f = wgsl_scaled_from_around, g = wgsl_supplied) : (;))
wgsl_with_names(ex, name) = ex isa Expr ? Expr(ex.head, map(a -> wgsl_with_names(a, name), ex.args)...) :
    name === :f ? ex : ex === :f ? :wgsl_scaled_from_around : ex === :g ? :wgsl_supplied : ex
@testset "wgsl_source: a function that the kernel binds, $(Base.remove_linenums!(copy(body)))" for body in (
        :(y = f(x, a, 8.0)), :(y = f(x, 2a, a)), :(y = f(x, a, a)), :(y = sum(f(x, a, 8.0))),
        :(y = a > 0 ? f(x, a, 8.0) : f(x, a, 2.0)), :(y = [f(x, a, 8.0)[i] for i in 1:3]),
        :(y = sum(v -> sum(f(x, v, 8.0)), x)), :(y = plate(x) do v; sum(f(x, v, 8.0)); end),
        :(y = scan(x; init = 0.0) do c, v; n = c + sum(f(x, v, 8.0)); (n, n); end),
        :(y = g(x, 2a)), :(y = plate(x) do v; sum(g(x, 2v)); end))
    x, a = [1.0, -2.0, 0.0], 0.5
    kernel = wgsl_with(:f, body)
    source = wgsl_source(kernel, x, a)
    @test source.shader == wgsl_source(wgsl_with(:named, body), x, a).shader
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; x, a = [a]), 1)
        @test all(iszero, got["failures"])
        @test isapprox(got["y"], vcat(prepare(kernel)(x, a)); rtol = 2e-6)
    end
end
