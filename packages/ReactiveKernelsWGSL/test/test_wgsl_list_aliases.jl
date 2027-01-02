using ReactiveKernels, ReactiveKernelsWGSL, Test

include("wgsl_chrome.jl")

# One shader can make a new vector for each entry, or copy one made before the loop into the list.
@kernel wgsl_list_choice(x::Vector{Float64}, n::Int, borrow::Bool, at::Int) = begin
    v::Vector{Float64} = x .* x[at]
    gathered::Vector{Vector{Float64}} = [borrow ? v : copy(v) for i in 1:n]
    plated::Vector{Vector{Float64}} = plate(1:n) do i
        borrow ? v : copy(v)
    end
    by_loop::Float64 = sum(sum, gathered; init = 0.0)
    by_plate::Float64 = sum(sum, plated; init = 0.0)
end

@testset "WebGPU lists of new and existing vectors" for want in (:by_loop, :by_plate), pairs in (false, true)
    x = [2.0, 3.0]
    source = wgsl_source(wgsl_list_choice, x, 3, false, 1; want, pairs)
    @test source.shader == wgsl_source(wgsl_list_choice, [1.0], 1, false, 1; want, pairs).shader
    items = [(x, 3, false, 1), (x, 2, true, 1), (x, 0, true, 1), (x, 1, false, 2)]
    @test isempty(wgsl_precision(wgsl_list_choice, items; want, pairs).failures)
    if rk_wgsl_available(source)
        given = (; x = repeat(x, 4), n = [3, 2, 0, 1], borrow = [false, true, true, false], at = [1, 1, 1, 2])
        got = rk_wgsl_evaluate(source, given, 4)
        @test got["failures"] == [0, 0, 0, 0]
        @test got[string(want)] == [prepare(wgsl_list_choice; want)(item...) for item in items]
        # A bad index fails the kernel call (site 1) before either branch.
        # The list needs n or 2n integers before it can store a vector.
        bad = (; x = repeat(x, 4), n = [2, 2, 2, 100], borrow = [true, false, true, true], at = [1, 3, 3, 1])
        got = rk_wgsl_evaluate(source, bad, 4; sizes = "{}, storage: { Int64: 8 }")
        @test got["failures"] == [0, 1, 1, -1]
    end
end

@kernel wgsl_list_rows(x::Vector{Float64}, mode::Int) = begin
    a::Vector{Vector{Float64}} = [i .* x for i in 1:2]
    b::Vector{Vector{Float64}} = [(i + 2) .* x for i in 1:2]
    parts::Vector{Vector{Float64}} = [mode == 1 && i == 2 ? b[i] : a[i] for i in 1:2]
    cells::Vector{Vector{Float64}} = plate(1:2) do i
        mode == 1 && i == 2 ? b[i] : a[mode == 2 ? 1 : i]
    end
    by_loop::Float64 = sum(sum, parts)
    by_plate::Float64 = sum(sum, cells)
end

@testset "WebGPU rows of one list, rows of two lists and a repeated row" for want in (:by_loop, :by_plate)
    x = [2.0, 3.0]
    source = wgsl_source(wgsl_list_rows, x, 0; want)
    modes = [0, 1, 2]
    @test isempty(wgsl_precision(wgsl_list_rows, [(x, mode) for mode in modes]; want).failures)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; x = repeat(x, length(modes)), mode = modes), length(modes))
        @test got["failures"] == [0, 0, 0]
        @test got[string(want)] == [prepare(wgsl_list_rows; want)(x, mode) for mode in modes]
    end
end

@kernel wgsl_shared_list(x::Vector{Float64}, n::Int) = begin
    rows::Vector{Vector{Float64}} = [x for i in 1:n]
    total::Float64 = sum(sum, rows)
end
@testset "WebGPU lists of a vector that all items read" begin
    source = wgsl_source(wgsl_shared_list, [1.0, 2.0], 2; want = :total, shared = (:x,))
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; x = [1.0, 2.0], n = [2, 0, 3]), 3)
        @test got["failures"] == [0, 0, 0]
        @test got["total"] == [6.0, 0.0, 9.0]
    end
end
# A write into a view has to reach the array that it is a view of, and the list has copies.
@kernel wgsl_through_views(x::Vector{Float64}) = begin
    total::Float64 = begin
        out = 2 .* x
        blocks = [view(out, k:k) for k in 1:2]
        blocks[1] .= 7.0
        sum(out)
    end
end
@testset "WebGPU refuses a write through a list of views" begin
    @test_throws "blocks[1] .= 7.0" wgsl_source(wgsl_through_views, [1.0, 2.0]; want = :total)
end

# Helpers that fill a new array and name a type. They keep nothing, so the list beside them has a shader.
@traceable function wgsl_pair_sums(x)
    out = zeros(2)
    for i in eachindex(x)
        out[floor(Int, (i - 1) / 2) + 1] += x[i]
    end
    out
end
@traceable function wgsl_doubled(x)
    out = Vector{Float64}(undef, length(x))
    for i in eachindex(x)
        out[i] = 2 * x[i] + floor(Int, x[i])
    end
    out
end
@traceable function wgsl_first_whole(x)
    out = 2 .* x
    out[1] = floor(Int, x[1])
    out
end
@traceable wgsl_shifted(x, k) = x .+ k
@kernel wgsl_lists_of_new(x::Vector{Float64}) = begin
    sums = wgsl_pair_sums(x)
    by_zeros::Float64 = sum(sum, [wgsl_shifted(sums, k) for k in 1:3])
    doubled = wgsl_doubled(x)
    by_undef::Float64 = sum(sum, [wgsl_shifted(doubled, k) for k in 1:3])
    whole = wgsl_first_whole(x)
    by_dots::Float64 = sum(sum, [wgsl_shifted(whole, k) for k in 1:3])
end
@testset "WebGPU lists beside a helper that fills a new array" for want in (:by_zeros, :by_undef, :by_dots)
    items = [[0.5, 1.25, 2.0], [3.0, -1.5, 0.25]]
    source = wgsl_source(wgsl_lists_of_new, items[1]; want)
    @test isempty(wgsl_precision(wgsl_lists_of_new, [(x,) for x in items]; want).failures)
    if rk_wgsl_available(source)
        got = rk_wgsl_evaluate(source, (; x = reduce(vcat, items)), 2)
        @test got["failures"] == [0, 0]
        @test got[string(want)] == [prepare(wgsl_lists_of_new; want)(x) for x in items]
    end
end
