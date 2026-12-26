module JaxRecordInputTests
# A tuple HAVE crosses to a `jax_source` module as a Python tuple, a named tuple
# as a dict by field name or as the tuple of its values in field order, at any
# depth (snag `jax-record-by-na-768e3a80`); a field read indexes the tuple. A
# caller passes NumPy arrays in it, as it does for a top-level array input, and
# JAX indexes only its own arrays by a traced index: the module converts each
# numeric array leaf of the record on entry, nested records' leaves included, as
# it converts a top-level array input, and a float32 module casts its float
# leaves as it casts a float input (ReactiveKernels todo `06u353d`, found by
# snag `rkppl-public-cpp-a03c1520`). Without that conversion, the read
# `control[1][i - 1]` under `jax.lax.fori_loop` raised
# `TracerArrayConversionError`. The parity checks need `RK_JAX_PYTHON`
# (`jax_python.jl`).
using ReactiveKernels, Test
isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

const Control = NamedTuple{(:scale, :w, :n),Tuple{Float64,Vector{Float64},Int64}}
@kernel record_lp(q::Vector{Float64}, control::Control) = begin
    lp = begin
        s = 0.0
        for i in 1:length(q)
            s += control.w[i] * q[i] - control.scale * control.n * q[i] * q[i]
        end
        s
    end
end
record_value(q, c) = sum((c.w[i] * q[i] - c.scale * c.n * q[i]^2 for i in eachindex(q)); init = 0.0)
record_gradient(q, c) = [c.w[i] - 2c.scale * c.n * q[i] for i in eachindex(q)]

# A record nested in a record, and an integer index array beside its values.
const Inner = NamedTuple{(:w, :at),Tuple{Vector{Float64},Vector{Int64}}}
const Outer = NamedTuple{(:scale, :inner),Tuple{Float64,Inner}}
@kernel nested_lp(q::Vector{Float64}, control::Outer) = begin
    lp = begin
        s = 0.0
        for i in 1:length(control.inner.at)
            s += control.inner.w[i] * q[control.inner.at[i]] - control.scale * q[i] * q[i]
        end
        s
    end
end
nested_value(q, c) = sum((c.inner.w[i] * q[c.inner.at[i]] - c.scale * q[i]^2
                          for i in eachindex(c.inner.at)); init = 0.0)

# A plain tuple input, whose second field is an array.
@kernel pair_lp(q::Vector{Float64}, pair::Tuple{Float64,Vector{Float64}}) = begin
    lp = begin
        s = 0.0
        for i in 1:length(q)
            s += pair[2][i] * q[i] - pair[1] * q[i] * q[i]
        end
        s
    end
end
# A record with no array field.
@kernel scalar_record_lp(q::Vector{Float64}, config::NamedTuple{(:scale, :n),Tuple{Float64,Int64}}) = begin
    lp = config.scale * config.n * sum(q)
end

pair_value(q, p) = sum((p[2][i] * q[i] - p[1] * q[i]^2 for i in eachindex(q)); init = 0.0)

@testset "jax_source: a record input's array fields are converted on entry" begin
    src = jax_source(record_lp; have = (:q, :control), want = :lp, name = :record_lp)
    text = string(src)
    # The fields are read by name or in field order, then the array field is
    # converted; the scalar fields keep the caller's value.
    @test occursin("control = _rk_fields(control, (\"scale\", \"w\", \"n\"))\n    " *
                   "control = (control[0], jnp.asarray(control[1]), control[2])", text)
    nested = string(jax_source(nested_lp; have = (:q, :control), want = :lp, name = :nested_lp))
    @test occursin("control = _rk_fields(control, (\"scale\", \"inner\"))\n    " *
                   "control = (control[0], _rk_fields(control[1], (\"w\", \"at\")))", nested)
    @test occursin("control = (control[0], (jnp.asarray(control[1][0]), " *
                   "jnp.asarray(control[1][1])))", nested)
    pair = string(jax_source(pair_lp; have = (:q, :pair), want = :lp, name = :pair_lp))
    @test occursin("pair = (pair[0], jnp.asarray(pair[1]))", pair) && !occursin("_rk_fields", pair)
    # A record without array fields has its names read and nothing converted.
    scalars = string(jax_source(scalar_record_lp; have = (:q, :config), want = :lp))
    @test occursin("config[0]", scalars) && count("config = ", scalars) == 1 &&
          occursin("config = _rk_fields(config, (\"scale\", \"n\"))", scalars)
    # Prepared data are the tuples `prepare_data` returned: no names are read.
    prepared = string(jax_source(record_lp; have = (:q, :control), want = :lp, name = :record_lp,
                                 data = (:control,)))
    @test !occursin("control = _rk_fields(control,", prepared)
    # A float32 module casts the record's floats, its float array among them,
    # as it casts a float input.
    src32 = string(jax_source(record_lp; have = (:q, :control), want = :lp, name = :record_lp,
                              float_type = Float32))
    @test occursin("control = (jnp.asarray(control[0], dtype=jnp.float32), " *
                   "jnp.asarray(control[1], dtype=jnp.float32), control[2])", src32)
end

@testset "jax_source: a float32 module casts a record's float fields" begin
    q, c = [0.3, -0.2, 0.5], (; scale = 0.7, w = [1.0, 2.0, -0.5], n = 3)
    src32 = jax_source(record_lp; have = (:q, :control), want = :lp, name = :record_lp,
                       float_type = Float32)
    if rk_jax_available()
        mktempdir() do dir
            path = joinpath(dir, "record_float32.py")
            write(path, src32)
            driver = joinpath(@__DIR__, "jax_record_float32.py")
            # float64 NumPy fields, with x64 off and on (beside a Float64
            # consumer): the result and the loop's carry stay float32.
            @test success(pipeline(`$RK_JAX_PYTHON $driver $path $(record_value(q, c))`;
                                   stdout, stderr))
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end

@testset "jax_source: a record input's array fields read by a traced index" begin
    q, c = [0.3, -0.2, 0.5], (; scale = 0.7, w = [1.0, 2.0, -0.5], n = 3)
    @test prepare(record_lp; have = (:q, :control), want = :lp)(q, c) ≈ record_value(q, c) rtol = 1e-14
    src = jax_source(record_lp; have = (:q, :control), want = :lp, name = :record_lp)
    inner = (; w = [1.0, -2.0, 0.5, 4.0], at = [3, 1, 2, 2])
    outer = (; scale = 0.7, inner)
    qn = [0.3, -0.2, 0.5, 1.1]
    @test prepare(nested_lp; have = (:q, :control), want = :lp)(qn, outer) ≈ nested_value(qn, outer) rtol = 1e-14
    nested = jax_source(nested_lp; have = (:q, :control), want = :lp, name = :nested_lp)
    pair = jax_source(pair_lp; have = (:q, :pair), want = :lp, name = :pair_lp)
    p = (0.7, [1.0, 2.0, -0.5])
    if rk_jax_available()
        for jit in (false, true)
            # NumPy record fields, as the caller passes them: called as they
            # are and under `jax.jit` (the record closed over).
            r = rk_jax_evaluate(src, :record_lp, (q, Tuple(c)); grad = true, jit)
            @test r.value ≈ record_value(q, c) rtol = 1e-12
            @test r.grad ≈ record_gradient(q, c) rtol = 1e-12
            # Empty arrays: no step reads a field.
            e = (; scale = 0.7, w = Float64[], n = 3)
            @test rk_jax_evaluate(src, :record_lp, (Float64[], Tuple(e)); jit).value == 0.0
            @test rk_jax_evaluate(nested, :nested_lp, (qn, (outer.scale, Tuple(inner))); jit).value ≈
                  nested_value(qn, outer) rtol = 1e-12
            @test rk_jax_evaluate(pair, :pair_lp, (q, p); jit).value ≈ pair_value(q, p) rtol = 1e-12
        end
        # The record as prepared data: `prepare_data` returns its fields as
        # NumPy arrays, which the function converts on entry, whether the
        # prepared data are closed over, traced arguments or not jitted.
        prepared = jax_source(record_lp; have = (:q, :control), want = :lp, name = :record_lp,
                              data = (; control = c))
        for (mode, jit) in ((true, true), (:arguments, true), (true, false))
            r = rk_jax_evaluate(prepared, :record_lp, (q, c); prepare = mode, grad = true, jit)
            @test r.value ≈ record_value(q, c) rtol = 1e-12
            @test r.grad ≈ record_gradient(q, c) rtol = 1e-12
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end

# Named tuples in a tuple and in a struct, a field Python reserves and one that
# is no Python name; and a kernel whose result is a record of its input's type.
const Named = NamedTuple{(:class, Symbol("a\$b")),Tuple{Float64,Vector{Float64}}}
struct RecordHolder
    scale::Float64
    named::Named
end
@kernel held_lp(q::Vector{Float64}, pair::Tuple{Named,Float64}, holder::RecordHolder) = begin
    lp = pair[2] * sum(getfield(pair[1], 2) .* q) + pair[1].class +
         holder.scale * sum(getfield(holder.named, 2)) * holder.named.class
end
const Step = @NamedTuple{at::Vector{Float64}, size::Float64}
@kernel function record_step(state::Step)
    next = (; at = state.at .* state.size, size = state.size / 2)
    return next
end

@testset "jax_source: a named-tuple input by field name" begin
    named = NamedTuple{(:class, Symbol("a\$b"))}((0.5, [1.0, -2.0]))
    holder = RecordHolder(3.0, named)
    q2 = [0.3, 0.7]
    held_value = 2.0 * (0.3 - 1.4) + 0.5 + 3.0 * -1.0 * 0.5
    @test prepare(held_lp; have = (:q, :pair, :holder), want = :lp)(q2, (named, 2.0), holder) ≈
          held_value rtol = 1e-14
    entry(kernel, have) = jax_source(kernel; have, want = :lp, name = :lp)
    sources = (record = entry(record_lp, (:q, :control)), nested = entry(nested_lp, (:q, :control)),
               scalars = entry(scalar_record_lp, (:q, :config)),
               held = entry(held_lp, (:q, :pair, :holder)),
               step = jax_source(record_step; have = (:state,), want = :next, name = :step))
    if rk_jax_available()
        mktempdir() do dir
            for (name, src) in pairs(sources)
                write(joinpath(dir, "$name.py"), src)
            end
            driver = joinpath(@__DIR__, "jax_record_by_name.py")
            @test success(pipeline(`$RK_JAX_PYTHON $driver $dir $held_value`; stdout, stderr))
        end
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end
end
