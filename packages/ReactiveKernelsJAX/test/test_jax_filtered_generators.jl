module JAXFilteredGeneratorTests
# Julia evaluates the element of `f(j) for j in J if c(j)` only where `c(j)`
# holds. The module maps every `j` and drops the others, so a skipped element
# must raise no runtime check and reach no derivative.
using ReactiveKernels, Test
include("jax_python.jl")

# The superposition of a plate's earlier doses: `x[t - q[j]]` exists only for
# the terms the filter keeps.
@kernel filtered_sum(u::Vector{Float64}, w::Vector{Float64}, s::Vector{Int}) = begin
    cells = plate(1:length(u), Ref(u), Ref(w), Ref(s)) do t, x, a, q
        sum(a[j] * x[t - q[j]] for j in eachindex(q) if t > q[j]; init = 0.0)
    end
    total = sum(cells)
end
# The filter keeps one term too many, whose index is 0.
@kernel filtered_kept_out_of_range(u::Vector{Float64}, w::Vector{Float64}, s::Vector{Int}) = begin
    cells = plate(1:length(u), Ref(u), Ref(w), Ref(s)) do t, x, a, q
        sum(a[j] * x[t - q[j]] for j in eachindex(q) if t >= q[j]; init = 0.0)
    end
    total = sum(cells)
end
# The filter itself reads `x[i + 1]`, past the end at the last index.
@kernel filter_out_of_range(u::Vector{Float64}, k::Vector{Int}) = begin
    total = sum(u[i] for i in eachindex(k) if u[k[i]] > 0.0; init = 0.0)
end
# One element per position whose index is in range, in other spellings.
@kernel filtered_collection(u::Vector{Float64}, k::Vector{Int}) = begin
    total = sum(u[i]^2 for i in k if 1 <= i <= length(u); init = 0.0)
end
@kernel filtered_enumerate(u::Vector{Float64}, k::Vector{Int}) = begin
    total = sum(n * u[i] for (n, i) in enumerate(k) if 1 <= i <= length(u); init = 0.0)
end
@kernel filtered_product(u::Vector{Float64}, k::Vector{Int}) = begin
    total = sum(u[i] * u[k[j]] for i in eachindex(u), j in eachindex(k) if 1 <= k[j] <= length(u); init = 0.0)
end
@kernel filtered_maximum(u::Vector{Float64}, k::Vector{Int}) = begin
    total = maximum(u[k[j]] for j in eachindex(k) if 1 <= k[j] <= length(u))
end
@kernel filtered_minimum(u::Vector{Float64}, k::Vector{Int}) = begin
    total = minimum(u[k[j]] for j in eachindex(k) if 1 <= k[j] <= length(u))
end
@kernel filtered_any(u::Vector{Float64}, k::Vector{Int}) = begin
    total = any(u[k[j]] > 1.0 for j in eachindex(k) if 1 <= k[j] <= length(u)) ? 2u[1] : 3u[1]
end
@kernel filtered_all(u::Vector{Float64}, k::Vector{Int}) = begin
    total = all(u[k[j]] > 0.0 for j in eachindex(k) if 1 <= k[j] <= length(u)) ? 2u[1] : 3u[1]
end
# The module refuses a filtered comprehension of its arguments, whose length is
# data. `prepare_data` evaluates this one.
@kernel filtered_comprehension(u::Vector{Float64}, d::Vector{Float64}, k::Vector{Int}) = begin
    kept = [d[k[j]] for j in eachindex(k) if 1 <= k[j] <= length(d)]
    total = u[1] * sum(abs2, kept)
end
# A check nested in the element's own branch.
@kernel filtered_branch(u::Vector{Float64}, k::Vector{Int}) = begin
    total = sum(k[j] <= length(u) ? u[k[j]] : 0.5 * u[1] for j in eachindex(k) if k[j] >= 1; init = 0.0)
end
# A range with data ends has a guard of its own.
@kernel filtered_stepped(u::Vector{Float64}, k::Vector{Int}, stops::Vector{Int}) = begin
    cells = plate(stops, Ref(u), Ref(k)) do b, x, q
        sum(x[q[j]] for j in 1:b if 1 <= q[j] <= length(x); init = 0.0)
    end
    total = sum(cells)
end
# `sqrt` throws a DomainError below zero; a skipped term's derivative there
# reaches nothing.
@kernel filtered_domain(u::Vector{Float64}, s::Vector{Float64}) = begin
    total = sum(sqrt(u[1] - s[j]) for j in eachindex(s) if u[1] > s[j]; init = 0.0)
end
# `1 / x` has no check, and an infinite derivative at a skipped zero.
@kernel filtered_reciprocal(u::Vector{Float64}) = begin
    total = sum(1 / x for x in u if x > 0.0; init = 0.0) + sum(1 / u[i] for i in eachindex(u) if u[i] > 0.0; init = 0.0)
end
# An element that only throws is its check.
@kernel filtered_throw(u::Vector{Float64}) = begin
    total = u[1] + sum(throw(ArgumentError("negative")) for x in u if x < 0.0; init = 0.0)
end
@kernel filtered_domain_kept(u::Vector{Float64}, s::Vector{Float64}) = begin
    total = sum(sqrt(u[1] - s[j]) for j in eachindex(s) if u[1] > s[j] - 1.0; init = 0.0)
end

const INDEXED = (; filtered_collection, filtered_enumerate, filtered_product, filtered_maximum,
                 filtered_minimum, filtered_any, filtered_all, filtered_branch)

# The gradient of `f` at `u` by central differences.
function differences(f, u; h = 1e-6)
    map(eachindex(u)) do i
        step = [j == i ? h : 0.0 for j in eachindex(u)]
        (f(u .+ step) - f(u .- step)) / 2h
    end
end

# The module's value and gradient at `u`, with the data as arguments, through
# `prepare_data` and bound, against native Julia.
function agrees(spec, have, u, data; forms = (false, true, :arguments), gradient = nothing)
    native = prepare(spec; have, want = :total)
    f(u) = native(u, data...)
    value = f(u)
    gradient = something(gradient, differences(f, u))
    for how in forms
        src = how === false ? jax_source(spec; have, want = :total) :
            jax_source(spec; have, want = :total, data = NamedTuple{have[2:end]}(data))
        r = rk_jax_evaluate(src, "kernel", (u, data...); grad = true, prepare = how)
        @test r.value ≈ value rtol = 1e-14
        @test r.grad ≈ gradient rtol = 1e-7 atol = 1e-8
    end
end

@testset "jax_source: a filter masks the checks of the terms it skips" begin
    sum_have = (:u, :w, :s)
    text = string(jax_source(filtered_sum; have = sum_have, want = :total))
    @test occursin(r"holds\w* = \(?jnp\.logical_or\(.*jnp\.logical_not\(t > ", text)
    err = try
        jax_source(filtered_comprehension; have = (:u, :d, :k), want = :total)
    catch e
        e
    end
    @test err isa JAXEmissionError
    @test occursin("a filtered comprehension has a data-dependent length", sprint(showerror, err))

    if !rk_jax_available()
        @test_skip false
    else
        u = [0.5, 0.3, 0.1]
        @test prepare(filtered_sum; have = sum_have, want = :total)(u, [2.0, 1.0], [0, 1]) ≈ 2.6
        @testset "superposition" agrees(filtered_sum, sum_have, u, ([2.0, 1.0], [0, 1]))
        @testset "no term kept" agrees(filtered_sum, sum_have, u, ([2.0, 1.0], [5, 7]))
        @testset "$name" for (name, spec) in pairs(INDEXED)
            agrees(spec, (:u, :k), [0.5, 1.3, 0.1], ([0, 2, 7, 3],))
            agrees(spec, (:u, :k), [0.5, 1.3, 0.1], ([1, 2, 3],))
        end
        # A range needs a static bound, which the bound data gives.
        @testset "data ends" agrees(filtered_stepped, (:u, :k, :stops), [0.5, 1.3, 0.1], ([0, 2, 7, 3], [0, 2, 4]);
                                    forms = (true, :arguments))
        @testset "comprehension" agrees(filtered_comprehension, (:u, :d, :k), [0.5], ([1.0, 2.0, 3.0], [0, 2, 7, 3]);
                                        forms = (true, :arguments))
        @testset "reciprocal" agrees(filtered_reciprocal, (:u,), [0.5, 0.0, -2.0], ();
                                     forms = (false,), gradient = [-8.0, 0.0, 0.0])
        @testset "throw" agrees(filtered_throw, (:u,), [0.5, 2.0], (); forms = (false,))
        @testset "domain" agrees(filtered_domain, (:u, :s), [1.5], ([0.5, 2.0, 1.0],))

        # Checks that Julia does reach still raise.
        raises(spec, have, args, error) = begin
            @test_throws Exception prepare(spec; have, want = :total)(args...)
            src = jax_source(spec; have, want = :total)
            @test_throws error rk_jax_evaluate(src, "kernel", args)
        end
        @testset "reached checks" begin
            raises(filtered_kept_out_of_range, sum_have, (u, [2.0, 1.0], [0, 1]), "BoundsError")
            raises(filter_out_of_range, (:u, :k), (u, [1, 4]), "BoundsError")
            raises(filtered_domain_kept, (:u, :s), ([1.5], [0.5, 2.0]), "DomainError")
            raises(filtered_throw, (:u,), ([0.5, -2.0],), "negative")
        end
        @testset "runtime_checks = :nan" begin
            for (spec, finite) in ((filtered_sum, true), (filtered_kept_out_of_range, false))
                src = jax_source(spec; have = sum_have, functions = (density = :total,),
                                 rejecting = (:density,), runtime_checks = :nan)
                r = rk_jax_evaluate(src, "density", (u, [2.0, 1.0], [0, 1]))
                @test finite ? r.value ≈ 2.6 : isnan(r.value)
            end
        end
    end
end

end
