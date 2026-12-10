module JAXRecordScalarTests
# An integer field of a prepared record is a prepared integer like a
# top-level one (`test_jax_prepared_scalars.jl`): traced when the functions
# read it only in arithmetic, and a `StaticInt` of the record `prepare_data`
# returns once a use needs it while JAX traces (a size, a range, a helper's
# argument), at any depth and however the record reaches that use: through a
# `@traceable` helper's argument, a nested kernel call, or a record built
# from it. Before, every field of a record was traced, so a size read from
# one inside a helper raised `JAXEmissionError: an array whose length depends
# on data has no JAX translation` (ReactiveKernels todo `0huewln`, found by
# PreWarmupHMC's `carried` entry, whose prior kernel reads the model's size
# from its data record inside a `@traceable` helper).
using ReactiveKernels, Test
isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

const Data = NamedTuple{(:n, :y),Tuple{Int,Vector{Int}}}

# A nested kernel whose outputs mix a value of `q` and a size from the data
# alone (RKPPL's entry kernel).
@kernel record_cut(q, d) = begin
    a = q[1] * 2.0
    n = d.n
end
@traceable function record_pack(a, n)
    mu = zeros(n)
    for k in 1:n
        mu[k] = a + k
    end
    mu
end
@kernel record_prior(q, d) = begin
    (a, n) = record_cut(q, d)
    mu = record_pack(a, n)
end
# The prior kernel called from a helper for each row of `X`: its size output
# sizes the result (PreWarmupHMC's `prior_rows_fn`).
@traceable function record_rows_fn(X, d)
    N = size(X, 1)
    J = d.n
    MU = zeros(N, J)
    for b in 1:N
        q = X[b, :]
        mu = record_prior(q, d)
        for j in 1:J
            MU[b, j] = mu[j]
        end
    end
    MU
end
@kernel record_rows(X, d) = begin
    MU = record_rows_fn(X, d)
    total = sum(MU) + sum(X)
end
# The record reaches the helper as a field of a record built from it.
@kernel record_wrapped(X, d) = begin
    c = (data = d, k = 1)
    MU = record_rows_fn(X, c.data)
    total = sum(MU) + sum(X)
end
# A record field read only in arithmetic.
@traceable record_scale_fn(X, d) = X .* d.n
@kernel record_scale(X, d) = begin
    MU = record_scale_fn(X, d)
    total = sum(MU)
end
# A nested record: one leaf sizes, the other scales.
const Nested = NamedTuple{(:inner, :w),Tuple{NamedTuple{(:m, :k),Tuple{Int,Int}},Float64}}
@traceable nested_fn(x, c) = sum(x[1:c.inner.m]) * c.inner.k * c.w
@kernel record_nested(x, c) = begin
    total = nested_fn(x, c)
end

@testset "jax_source: a prepared record's integer field is static where a use needs it" begin
    types = (; X = Matrix{Float64}, d = Data)
    rows = jax_source(record_rows; have = (:X, :d), want = (:MU, :total), types, data = (:d,))
    text = string(rows)
    # `d.n` sizes an allocation inside the helper and the nested kernel: the
    # record crosses with that leaf a `StaticInt`, its array as it was.
    @test occursin(r"\"d\": \(StaticInt\((d_record\w*)\[0\]\), \1\[1\]\)", text)
    # `c = (data = d, k = 1)` is computed by `prepare_data`: the leaf is the
    # first field of `c`'s first field, and `k` stays traced.
    wrapped = jax_source(record_wrapped; have = (:X, :d), want = (:MU, :total), types, data = (:d,))
    @test occursin(r"\"c\": \(\(StaticInt\((c_record\w*)\[0\]\[0\]\), \1\[0\]\[1\]\), \1\[1\]\)",
                   string(wrapped))
    # Used only in arithmetic, the field stays traced: one jitted function
    # serves every value.
    scale = jax_source(record_scale; have = (:X, :d), want = (:MU, :total), types, data = (:d,))
    @test !occursin("StaticInt", string(scale))
    # Without x64 (`float_type = Float32`) JAX narrows a traced 64-bit integer
    # silently: an `Int` leaf stays a `StaticInt`, as a top-level `Int` does.
    scale32 = jax_source(record_scale; have = (:X, :d), want = (:MU, :total), types, data = (:d,),
                         float_type = Float32)
    @test occursin(r"\"d\": \(StaticInt\((d_record\w*)\[0\]\), \1\[1\]\)", string(scale32))
    # Each leaf is classified by its own uses.
    nested = jax_source(record_nested; have = (:x, :c), want = :total,
                        types = (; x = Vector{Float64}, c = Nested), data = (:c,))
    ntext = string(nested)
    @test occursin(r"\"c\": \(\(StaticInt\((c_record\w*)\[0\]\[0\]\), \1\[0\]\[1\]\), \1\[1\]\)", ntext)

    if rk_jax_available()
        X = [0.5 -1.0 2.0; 1.5 0.25 -0.75]
        native_rows = prepare(record_rows; have = (:X, :d), want = (:MU, :total))
        native_wrapped = prepare(record_wrapped; have = (:X, :d), want = (:MU, :total))
        native_scale = prepare(record_scale; have = (:X, :d), want = (:MU, :total))
        for d in ((n = 3, y = [1, 2, 3]), (n = 0, y = Int[]))
            for (src, native) in ((rows, native_rows), (wrapped, native_wrapped), (scale, native_scale))
                MU, total = native(X, d)
                # Prepared data closed over, traced as `jax.jit` arguments,
                # and not jitted.
                for (prepare, jit) in ((true, true), (:arguments, true), (true, false))
                    r = rk_jax_evaluate(src, "kernel", (X, d); prepare, jit)
                    @test r.value[2] ≈ total rtol = 1e-12
                    @test length(r.value[1]) == size(MU, 1)
                    @test all(length(row) == size(MU, 2) for row in r.value[1])
                    @test reduce(vcat, (permutedims(Float64.(row)) for row in r.value[1]);
                                 init = zeros(0, size(MU, 2))) ≈ MU rtol = 1e-12
                end
            end
        end
        native_nested = prepare(record_nested; have = (:x, :c), want = :total)
        x = [0.5, -1.0, 2.0, 0.25]
        for c in (((m = 3, k = 2), 0.5), ((m = 0, k = 5), 1.5))
            c = (inner = c[1], w = c[2])
            for (prepare, jit) in ((true, true), (:arguments, true))
                @test rk_jax_evaluate(nested, "kernel", (x, c); prepare, jit).value ≈
                      native_nested(x, c) rtol = 1e-12
            end
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end
end
