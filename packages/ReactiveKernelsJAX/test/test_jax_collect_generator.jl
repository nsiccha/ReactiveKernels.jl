module JAXCollectGeneratorTests
# `collect(f(x) for x in xs)` is Julia's comprehension `[f(x) for x in xs]`,
# and `jax_source` translates it as one in device code (RK 0.2.3). Before,
# the generator went through the host's Python generator, which refuses an
# element that is not known while JAX traces: "a Python iterable or string
# operation needs values known while JAX traces" (snag
# jax-source-itera-5cb2ab69: a helper kernel gathering one value per member
# of a keyed collection of mixed shape, called in a plate cell).
using ReactiveKernels, Test
include("jax_python.jl")

# A helper sees the iterator itself. Sending it to np.sum fails when
# prepare_data runs, even though a direct sum over a generator works.
@traceable total_of(g) = sum(g)
@traceable indirect_sum(x) = total_of(q * 2 for q in x)
@kernel generator_argument(t::Float64, x::Vector{Float64}) = begin
    s = indirect_sum(x)
    total = t * s
    return total
end
@testset "a generator passed to a reduction helper" begin
    for data in ((), (:x,))
        @test_throws JAXEmissionError jax_source(generator_argument; have = (:t, :x), want = :total, data)
    end
end

@kernel jcg_collect(x::Vector{Float64}) = begin
    s = collect((x[j]^2 for j in eachindex(x)))
    total = sum(s)
    return total
end
@kernel jcg_comprehension(x::Vector{Float64}) = begin
    s = [x[j]^2 for j in eachindex(x)]
    total = sum(s)
    return total
end
# A range that ends at data: the comprehension's own refusal.
@kernel jcg_data_end(x::Vector{Float64}, n::Int) = begin
    s = collect((x[j]^2 for j in 1:n))
    total = sum(s)
    return total
end

# One value per member at subject `i`: a member row of one entry is read
# whole, a longer row at `i`.
@inline function jcg_member_value(x, i::Integer)::Float64
    x isa AbstractVector && return Float64(x[length(x) == 1 ? 1 : i])
    return Float64(x)
end
@kernel jcg_gather(n::Int, values::Vector{Vector{Float64}}, i::Int) = begin
    out = collect((jcg_member_value(values[j], i) for j = 1:n))
    return out
end
@kernel function jcg_members(bias::Float64, rows::Vector{Vector{Float64}},
                             weights::Vector{Float64}, y::Vector{Float64})
    values = plate(rows, Ref(bias)) do r, b
        b .+ r
    end
    n = length(rows)
    cells = plate(eachindex(y), Ref(values), Ref(weights), Ref(n)) do i, v, w, m
        selected = jcg_gather(m, v, i)
        sum(w .* selected)
    end
    total = sum(abs2, y .- cells)
    return total
end
# The member count as bound data, as BRM's `n_members` is.
@kernel function jcg_bound_members(bias::Float64, rows::Vector{Vector{Float64}},
                                   n_members::Int, weights::Vector{Float64},
                                   y::Vector{Float64})
    values = plate(rows, Ref(bias)) do r, b
        b .+ r
    end
    cells = plate(eachindex(y), Ref(values), Ref(weights), Ref(n_members)) do i, v, w, m
        selected = jcg_gather(m, v, i)
        sum(w .* selected)
    end
    total = sum(abs2, y .- cells)
    return total
end

# Host preparation keeps its own translation of `collect` over a generator.
@kernel jcg_host(x::Vector{Float64}, levels::Vector{Int}) = begin
    codes = collect((4 - k for k in levels))
    total = sum(x[c] for c in codes)
    return total
end

@testset "jax_source: collect of a generator is its comprehension" begin
    collected = plain_reads(string(jax_source(jcg_collect; have = (:x,), want = :total)))
    authored = plain_reads(string(jax_source(jcg_comprehension; have = (:x,), want = :total)))
    vmapped = "    s = jax.vmap(lambda x_j: x_j * x_j)(x)"
    @test occursin(vmapped, collected)
    @test occursin(vmapped, authored)
    err = try
        jax_source(jcg_data_end; have = (:x, :n), want = :total)
        nothing
    catch e
        e
    end
    @test err isa JAXEmissionError
    @test occursin("a loop whose trip count depends on data", sprint(showerror, err))
    @test !occursin("needs values known while JAX traces", sprint(showerror, err))
    if !rk_jax_available()
        @test_skip false
    else
        src = jax_source(jcg_collect; have = (:x,), want = :total)
        for x in (Float64[], [0.3], [0.5, -1.2, 2.0])
            r = rk_jax_evaluate(src, "kernel", (x,); grad = true)
            @test r.value ≈ sum(abs2, x) atol = 1e-15
            @test r.grad ≈ 2 .* x atol = 1e-15
        end
    end
end

# `map` over an empty vector calls its function for no element, whose inner reduction
# would raise for an empty `u`. With an element in `x` that reduction does raise.
module EmptyMaps
using ReactiveKernels
@kernel numbers(x::Vector{Float64}, u::Vector{Float64}) = begin
    total = sum(map(v -> sum(w * v for w in u), x))
    return total
end
@kernel several(x::Vector{Float64}, u::Vector{Float64}) = begin
    total = sum(map((v, k) -> maximum(w * v for w in u) + k, 2 .* x, eachindex(x)))
    return total
end
@kernel block(x::Vector{Float64}, u::Vector{Float64}) = begin
    y = map(x) do v
        s = sum(w * v for w in u)
        s^2
    end
    total = sum(y)
    return total
end
@kernel arrays(x::Vector{Float64}, u::Vector{Float64}) = begin
    y = map(v -> u .* sum(w * v for w in u), x)
    total = 0.5 * length(y)
    return total
end
@kernel comprehension(x::Vector{Float64}, u::Vector{Float64}) = begin
    total = sum([sum(w * v for w in u) for v in x])
    return total
end
@kernel self(x::Vector{Float64}) = begin
    values = (v -> sum(w * v for w in x)).(x)
    total = sum(values)
    return total
end
@kernel plain(x::Vector{Float64}) = begin
    values = (v -> v + 1.0).(x)
    return values
end
@kernel dotted(x::Vector{Float64}, u::Vector{Float64}) = begin
    total = sum((v -> sum(w * v for w in u)).(x))
    return total
end
@kernel pair(x::Vector{Float64}, y::Vector{Float64}, u::Vector{Float64}) = begin
    total = sum(((v, t) -> sum(w * v for w in u) + t).(2 .* x, y))
    return total
end
@traceable inner(v, u) = sum(w * v for w in u)
@kernel reused(x::Vector{Float64}, u::Vector{Float64}) = begin
    total = sum(inner.(x, Ref(u))) + sum(inner.(2 .* x, Ref(u)))
    return total
end
# With no captured argument the two calls share a module-level scalar function.
@traceable emptysum(v) = sum(w * v for w in Float64[])
@kernel twice(x::Vector{Float64}) = begin
    total = sum(emptysum.(x)) + sum(emptysum.(2 .* x))
    return total
end
@kernel reduced(x::Vector{Float64}, u::Vector{Float64}) = begin
    total = sum(v -> sum(w * v for w in u), x)
    return total
end
@kernel initialized(x::Vector{Float64}, u::Vector{Float64}) = begin
    total = sum(v -> (sum(w * v for w in u)::Float64), x; init = 3.0)
    return total
end
end

@testset "jax_source: map over an empty vector: $name" for name in (:numbers, :several, :block, :arrays, :comprehension)
    kernel = getfield(EmptyMaps, name)
    native, src = prepare(kernel; have = (:x, :u), want = :total), jax_source(kernel; have = (:x, :u), want = :total)
    if !rk_jax_available()
        @test_skip false
    else
        for args in ((Float64[], Float64[]), (Float64[], [1.0, 2.0]), ([0.5, -2.0], [1.0, 2.0, 3.0]))
            @test rk_jax_evaluate(src, "kernel", args).value ≈ native(args...) atol = 1e-14
        end
        @test_throws Exception native([1.0], Float64[])
        @test_throws "reducing over an empty collection" rk_jax_evaluate(src, "kernel", ([1.0], Float64[]))
    end
end

@testset "only a nonempty broadcast calls its function" begin
    none = Float64[]
    cases = NamedTuple[]
    # With no entries there are no differences to take. Check the empty gradient directly.
    gradient(x) = isempty(x) ? Float64[] : true
    plain = jax_source(EmptyMaps.plain; have = (:x,), want = :values)
    @test !occursin("0 not in ", plain.text)
    for x in (none, [1.0, 2.0]), want in (:values, :total)
        push!(cases, (; name = "$want over $x", kernel = EmptyMaps.self, args = (x,),
                      have = (:x,), data = (), want, grad = want === :total ? gradient(x) : false))
    end
    for x in (none, [1.0])
        push!(cases, (; name = "twice over $x", kernel = EmptyMaps.twice, args = (x,),
                      have = (:x,), data = (), want = :total, grad = gradient(x)))
    end
    for name in (:dotted, :reused, :reduced, :initialized)
        kernel = getfield(EmptyMaps, name)
        for (x, u) in ((none, none), (none, [2.0]), ([1.0], none), ([0.5, -2.0], [1.0, 3.0]))
            push!(cases, (; name = "$name over $x with $u", kernel, args = (x, u),
                          have = (:x, :u), data = (), want = :total, grad = gradient(x)))
        end
    end
    # Either singleton can repeat zero times, but incompatible lengths must still fail.
    for (x, y, u) in ((none, none, none), ([1.0], none, none), (none, [1.0], none),
                      (none, [1.0, 2.0], [2.0]), ([1.0], [2.0], none), ([1.0], [2.0, 3.0], [4.0]))
        push!(cases, (; name = "pair over $x and $y with $u", kernel = EmptyMaps.pair,
                      args = (x, y, u), have = (:x, :y, :u), data = (), want = :total, grad = gradient(x)))
    end
    rk_jax_test_cases(cases)
end

@testset "jax_source: a helper gathers members of mixed length in a plate cell" begin
    have = (:bias, :rows, :weights, :y)
    native = prepare(jcg_members; have, want = :total)
    src = jax_source(jcg_members; have, want = :total)
    @test occursin(r"out = _rk_vmap\(out_element\)\(jnp\.arange\(1, n\w* \+ 1\), ", string(src))
    if !rk_jax_available()
        @test_skip false
    else
        y = [0.2, -0.1, 0.3]
        for rows in ([[0.5, 1.2, -0.3], [-0.3]],     # a vector beside a number
                     [[-0.3], [0.5, 1.2, -0.3]],     # the reversed member order
                     [[0.5, 1.2, -0.3], [0.1, 0.0, 0.4]],
                     [[0.5], [-0.3]])
            for bias in (0.4, -1.1)
                args = (bias, rows, [0.3, 0.8], y)
                r = rk_jax_evaluate(src, "kernel", args; grad = true)
                @test r.value ≈ native(args...) rtol = 1e-14
                # d cell / d bias = sum(weights) for every subject.
                cells = [sum([0.3, 0.8] .* [jcg_member_value(bias .+ row, i) for row in rows])
                         for i in eachindex(y)]
                @test r.value ≈ sum(abs2, y .- cells) rtol = 1e-14
                @test r.grad ≈ -2 * sum([0.3, 0.8]) * sum(y .- cells) rtol = 1e-13
            end
        end
    end
    have = (:bias, :rows, :n_members, :weights, :y)
    native = prepare(jcg_bound_members; have, want = :total)
    data = (; rows = [[0.5, 1.2, -0.3], [-0.3]], n_members = 2, weights = [0.3, 0.8],
            y = [0.2, -0.1, 0.3])
    src = jax_source(jcg_bound_members; have, want = :total, data)
    if !rk_jax_available()
        @test_skip false
    else
        for bias in (0.4, -1.1)
            args = (bias, data.rows, data.n_members, data.weights, data.y)
            r = rk_jax_evaluate(src, :kernel, args; prepare = :arguments, grad = true)
            @test r.value ≈ native(args...) rtol = 1e-14
            cells = [sum(data.weights .* [jcg_member_value(bias .+ row, i) for row in data.rows])
                     for i in eachindex(data.y)]
            @test r.grad ≈ -2 * sum(data.weights) * sum(data.y .- cells) rtol = 1e-13
        end
    end
end

@testset "jax_source: host preparation still collects a generator" begin
    have = (:x, :levels)
    native = prepare(jcg_host; have, want = :total)
    data = (; levels = [3, 1, 3, 2])
    src = jax_source(jcg_host; have, want = :total, data)
    @test occursin("codes = np.asarray([4 - k for k in ", string(src))
    if !rk_jax_available()
        @test_skip false
    else
        x = [0.5, -1.0, 2.0]
        r = rk_jax_evaluate(src, :kernel, (x, data.levels); prepare = :arguments, grad = true)
        @test r.value ≈ native(x, data.levels)
        @test r.grad ≈ [2.0, 1.0, 1.0]   # codes = [1, 3, 1, 2]
    end
end

end
