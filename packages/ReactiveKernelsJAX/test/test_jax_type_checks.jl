import ReactiveKernelsJAX
using ReactiveKernels, Test, SpecialFunctions

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

jax_type_true(x) = x isa AbstractFloat ? x^2 : error("untaken type arm")
jax_type_false(x) = x isa Integer ? error("untaken type arm") : 2x
jax_type_digamma(x) = x <= 0 ? oftype(float(x), NaN) : digamma(x)
jax_type_trigamma(x) = x <= 0 ? oftype(float(x), Inf) : trigamma(x)

@kernel jax_type_branches(x::Float64) = begin
    value = jax_type_true(x) + jax_type_false(x)
    return value
end
@kernel jax_type_twins(x::Float64) = begin
    d = jax_type_digamma(x)
    t = jax_type_trigamma(x)
    return d, t
end
@kernel jax_type_convert(x, y) = begin
    value = oftype(x, y)
    return value
end
@kernel jax_type_source(x::Float64) = begin
    value = x isa Real ? x^2 : error("untaken type arm")
    return value
end
@kernel jax_type_prepared(a::Float64, x::Vector{Float64}) = begin
    values = oftype.(x, x)
    total = a * sum(values)
    return total
end
@traceable function jax_type_loop(a, row)
    acc = zero(a)
    for i in eachindex(row)
        acc += oftype(a, row[i])
    end
    a * acc
end
@kernel jax_type_rows(a::Float64, rows::Vector{Vector{Float64}}) = begin
    values = plate(rows) do row
        jax_type_loop(a, row)
    end
    total = sum(values)
    return total
end

@testset "jax_source: type checks and oftype" begin
    # Abstract annotations are upper bounds, not exact runtime types. Folding
    # a partially overlapping bound to false would silently select the wrong arm.
    ctx = ReactiveKernelsJAX.Context(ReactiveKernelsJAX._JaxModule(),
        ReactiveKernelsJAX._JaxScope(), nothing, @__MODULE__,
        Dict{Symbol,ReactiveKernelsJAX.Operand}(), nothing)
    for (S, T, expected) in ((Float64, Real, true), (Float64, Integer, false),
                             (Real, Number, true), (Real, AbstractString, false),
                             (Union{Float64,Int}, Real, true),
                             (Vector{Float64}, AbstractVector, true),
                             (Type{Float64}, DataType, true),
                             (Type{Vector}, UnionAll, true))
        x = ReactiveKernelsJAX.Operand("x", S)
        for t in (ReactiveKernelsJAX.type_value(T),
                  ReactiveKernelsJAX._jax_value(ctx, T, :T))
            value = ReactiveKernelsJAX.call(ctx, isa, [x, t])
            @test value.code == (expected ? "True" : "False")
            @test value.static
        end
    end
    for S in (Real, Any, Union{Float64,Int})
        @test_throws JAXEmissionError ReactiveKernelsJAX.call(ctx, isa,
            [ReactiveKernelsJAX.Operand("x", S), ReactiveKernelsJAX.type_value(Float64)])
    end
    for T in (Type, DataType, Union{Type{Float32},Type{Float64}})
        @test_throws JAXEmissionError ReactiveKernelsJAX.call(ctx, isa,
            [ReactiveKernelsJAX.Operand("x", Float64), ReactiveKernelsJAX.Operand("target", T)])
    end

    branches = jax_source(jax_type_branches; have = (:x,), want = :value)
    source = jax_source(jax_type_source; have = (:x,), want = :value)
    twins = jax_source(jax_type_twins; have = (:x,), want = (:d, :t))
    same = jax_source(jax_type_convert; have = (:y, :x), want = :value,
                      types = (x = Float64, y = Float64))
    converted = jax_source(jax_type_convert; have = (:y, :x), want = :value,
                           types = (x = Float32, y = Float64))
    for src in (branches, source, twins, same, converted)
        @test !occursin("<type", string(src))
        @test !occursin("untaken type arm", string(src))
    end
    @test !occursin("lax.cond", string(branches))
    @test occursin("lax.cond", string(twins)) # The numerical guard remains dynamic.

    prepared = jax_source(jax_type_prepared; have = (:a, :x), want = :total,
                          data = (x = [0.2],))
    rows = jax_source(jax_type_rows; have = (:a, :rows), want = :total)
    @test occursin("fori_loop", string(rows))
    @test occursin("vmap", string(rows))
    if !rk_jax_available()
        @test_skip false
    else
        for (src, f, x) in ((branches, prepare(jax_type_branches; have = (:x,), want = :value), 0.7),
                             (source, prepare(jax_type_source; have = (:x,), want = :value), -0.4))
            r = rk_jax_evaluate(src, :kernel, (x,); grad = true)
            @test r.value ≈ f(x)
            @test r.grad ≈ (f(x + 1e-6) - f(x - 1e-6)) / 2e-6 rtol = 1e-6
        end
        for (src, x) in ((same, 0.0), (converted, 0.0f0))
            r = rk_jax_evaluate(src, :kernel, (1.1, x); grad = true)
            @test r.value == oftype(x, 1.1)
            @test r.grad == 1
        end
        for x in (-1.0, 0.0, 2.5)
            r = rk_jax_evaluate(twins, :kernel, (x,))
            @test isequal(r.value[1], jax_type_digamma(x)) ||
                isapprox(r.value[1], jax_type_digamma(x); rtol = 1e-12)
            @test isequal(r.value[2], jax_type_trigamma(x)) ||
                isapprox(r.value[2], jax_type_trigamma(x); rtol = 1e-12)
        end
        for (want, f) in ((:d, jax_type_digamma), (:t, jax_type_trigamma))
            scalar = jax_source(jax_type_twins; have = (:x,), want)
            for x in (-1.0, 2.5)
                r = rk_jax_evaluate(scalar, :kernel, (x,); grad = true)
                expected = x < 0 ? 0.0 : (f(x + 1e-5) - f(x - 1e-5)) / 2e-5
                @test r.grad ≈ expected rtol = 1e-8
            end
        end
        for n in (0, 1, 9)
            x = [0.2 + 0.01i for i in 1:n]
            r = rk_jax_evaluate(prepared, :kernel, (0.7, x); grad = true, prepare = :arguments)
            @test r.value ≈ 0.7 * sum(x)
            @test r.grad ≈ sum(x)
            @test string(prepared) == string(jax_source(jax_type_prepared;
                have = (:a, :x), want = :total, data = (; x)))
            data = [x, Float64[], [0.4, 0.6]]
            r = rk_jax_evaluate(rows, :kernel, (0.7, data); grad = true)
            @test r.value ≈ prepare(jax_type_rows; have = (:a, :rows), want = :total)(0.7, data)
            @test r.grad ≈ sum(sum, data)
        end
        # Count reachable trace bodies, not merely the source's loop spelling.
        mktempdir() do dir
            path = joinpath(dir, "type_rows.py")
            write(path, rows)
            driver = joinpath(dir, "check.py")
            write(driver, raw"""
import importlib.util, sys
import jax, jax.numpy as jnp
s = importlib.util.spec_from_file_location('type_rows', sys.argv[1])
m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
def regions(j):
    j = getattr(j, 'jaxpr', j)
    count = len(j.eqns)
    for e in j.eqns:
        for value in e.params.values():
            for child in value if isinstance(value, (tuple, list)) else (value,):
                if hasattr(child, 'jaxpr') or hasattr(child, 'eqns'):
                    count += regions(child)
    return count
for f in (m.kernel, jax.grad(m.kernel)):
    counts = [regions(jax.make_jaxpr(f)(0.7, jnp.ones((3, n)),
              jnp.array([n, 0, n]))) for n in (2, 9, 37)]
    assert min(counts) > 0 and max(counts) <= 2 * min(counts), counts
    print('type-check trace equation counts:', counts)
""")
            @test rk_jax_passes(`$driver $path`)
        end
    end
end

module JAXBranchTypes
using ReactiveKernels

@kernel branchy_isa(c::Float64, d::Float64) = begin
    x = c > 0 ? 1 : 2.0
    r = x isa Float64 ? c + d : c - d
end

# Promotion makes these values indistinguishable, even by value.
@traceable equal_arms(c) = c > 0 ? 1 : 1.0
@traceable pair(c) = c > 0 ? (1, 1.0) : (1.0, 1)
const FirstInteger = Tuple{Int,Float64}
@traceable assigned(c) = begin
    if c > 0
        x = 1
    else
        x = 1.0
    end
    x isa Integer ? c : -c
end
@traceable converted(c) = begin
    x::Float64 = c > 0 ? 1 : 1.0
    x isa Float64 ? c : error("untaken type arm")
end
@kernel checks(c::Float64) = begin
    x = equal_arms(c)
    p = pair(c)
    a = x isa Integer ? c : -c
    b = p[1] isa AbstractFloat ? 2c : -2c
    e = p[2] isa AbstractFloat ? 4c : -4c
    f = 8 * assigned(c)
    g = x isa Real ? converted(c) : error("untaken type arm")
    h = p isa FirstInteger ? 16c : -16c
    r = x isa Bool ? error("untaken type arm") : a + b + e + f + g + h
end
@traceable host(c) = begin
    x = c > 0 ? 1 : 2.0
    x isa Float64 ? -c : c
end
@kernel prepared(d::Float64, c::Float64) = begin
    q = host(c)
    r = d * q
end
@kernel prepared_choice(d::Float64, c::Float64) = begin
    x = equal_arms(c)
    r = x isa Float64 ? c + d : c - d
end
@kernel nested(c::Float64) = begin
    x = c > 0 ? (c > 1 ? 1 : 2.0) : 3.0
    r = x isa Integer ? c : -c
end
@traceable assigned_nested(c) = begin
    if c > 0
        x = c > 1 ? 1 : 2.0
    else
        x = 3.0
    end
    x isa Integer ? c : -c
end
@kernel nested_local(c::Float64) = begin
    r = assigned_nested(c)
end
@kernel indexed(c::Float64, i::Int) = begin
    p = pair(c)
    r = p[i] isa Integer ? c : -c
end
end

@testset "jax_source: isa after branch promotion" begin
    kernel = JAXBranchTypes.branchy_isa
    have = (:c, :d)
    types = (c = Float64, d = Float64)
    src = jax_source(kernel; have, want = :r, types)
    native = prepare(kernel; have, want = :r)
    inputs = ((7., 2.), (-7., 2.), (7.5, -2.), (6., 3.))
    @test map(args -> native(args...), inputs) == (5., -5., 9.5, 3.)
    checks = jax_source(JAXBranchTypes.checks; have = (:c,), want = :r)
    @test !occursin("untaken type arm", string(checks))
    # The inner choice is local to one arm. The outer choice alone cannot
    # answer this question, and the promoted value cannot answer it either.
    for k in (JAXBranchTypes.nested, JAXBranchTypes.nested_local)
        @test_throws "`isa` cannot be decided" jax_source(k; have = (:c,), want = :r)
    end
    @test_throws "`isa` cannot be decided" jax_source(JAXBranchTypes.indexed; have = (:c, :i), want = :r)
    if rk_jax_available()
        # Reverse the inputs too. Only the derivative in d changes sign.
        reversed = jax_source(kernel; have = (:d, :c), want = :r, types)
        cases = [(; src, args, grad = true, prepare = false) for args in inputs]
        append!(cases, [(; src = reversed, args = (d, c), grad = true, prepare = false) for (c, d) in inputs])
        values = rk_jax_evaluate_cases(cases)
        for (i, (c, d)) in enumerate(inputs)
            @test values[i] == (value = native(c, d), grad = 1.0)
            @test values[i + length(inputs)] == (value = native(c, d), grad = c > 0 ? -1.0 : 1.0)
        end
        host_cases = [(; name = "$name at $c", kernel = getfield(JAXBranchTypes, name),
            args = (1.5, c), have = (:d, :c), want = :r, data = (:c,), grad = true)
            for name in (:prepared, :prepared_choice) for c in (-2., 2.)]
        rk_jax_test_cases([[(; name = "checks at $c", kernel = JAXBranchTypes.checks,
            args = (c,), have = (:c,), want = :r, data = (), grad = true) for c in (-2., 2.)]; host_cases])
    else
        @test_skip false
    end
end

# Julia decides these conditions from types, so the other arm does not have to fit the
# value: here it indexes a matrix as an array of three dimensions. What `f(M)` gives has
# to stay known where `f` is an argument or a local function.
module JAXTypeConditions
using ReactiveKernels
@traceable halved(M) = 0.5 * M
@traceable multiples(x) = [1.0 * x, 2.0 * x]
@traceable doubles!(M) = begin M[1, 1] *= 2.0; 3.0 * M end
@traceable of_result(f, M, x) = begin B = f(M); r = if B isa AbstractMatrix; B[1, :]; else B[1, :, :]; end; sum(r) * x[1] end
@traceable negated(f, M, x) = begin B = f(M); r = if !(B isa AbstractMatrix); B[1, :, :]; else B[1, :]; end; sum(r) * x[1] end
@traceable identical(f, M, x) = begin B = f(M); r = if B === nothing; B[1, :, :]; else B[1, :]; end; sum(r) * x[1] end
@traceable several(f, M, x) = begin B = f(M); r = if B isa AbstractArray && B isa AbstractMatrix; B[1, :]; else B[1, :, :]; end; sum(r) * x[1] end
@traceable chained(f, M, x) = begin B = f(M); r = if B isa AbstractVector; B[1, 1, 1, :]; elseif B isa AbstractMatrix; B[1, :]; else B[1, :, :]; end; sum(r) * x[1] end
@traceable called_in_condition(f, M, x) = begin r = if f(M) isa AbstractMatrix; M[1, :]; else M[1, :, :]; end; sum(r) * x[1] end
@traceable named_condition(f, M, x) = begin B = f(M); matrix = B isa AbstractMatrix; r = if matrix; B[1, :]; else B[1, :, :]; end; sum(r) * x[1] end
@traceable of_local_function(f, M, x) = begin g = y -> f(y); B = g(M); r = if B isa AbstractMatrix; B[1, :]; else B[1, :, :]; end; sum(r) * x[1] end
@traceable of_vectors(f, M, x) = begin g = y -> multiples(y); v = g(x); r = if v isa AbstractVector; v[2]; else v[2, :, :]; end; sum(r) * x[1] end
@traceable of_vectors_called(f, M, x) = begin h = () -> multiples(x); r = if h() isa AbstractVector; h()[2]; else h()[2, :, :]; end; sum(r) * x[1] end
# The condition's call writes into `A`, which the arm reads.
@traceable written_in_condition(f, M, x) = begin A = 1.0 * M; r = if doubles!(A) isa AbstractMatrix; A[1, :]; else A[1, :, :]; end; sum(r) * x[1] end
# A truth value that a loop or a branch changes is not known any more.
@traceable changed_in_loop(f, M, x) = begin found = false; for i in eachindex(x); if x[i] > 1.5; found = true; end; end; found ? 2.0 * x[1] : 3.0 * x[1] end
@traceable changed_in_branch(f, M, x) = begin large = true; if x[1] < 1.5; large = false; end; large ? 2.0 * x[1] : 3.0 * x[1] end
const PROGRAMS = (:of_result, :negated, :identical, :several, :chained, :called_in_condition, :named_condition,
                  :of_local_function, :of_vectors, :of_vectors_called, :written_in_condition, :changed_in_loop,
                  :changed_in_branch)
for f in PROGRAMS
    given = Symbol(f, :_given)
    @eval @traceable $given(M, x) = $f(halved, M, x)
    @eval @kernel $(Symbol(:device_, f))(x::Vector{Float64}, M::Matrix{Float64}) = begin
        total = $given(M, x)
        return total
    end
    @eval @kernel $(Symbol(:host_, f))(s::Float64, x::Vector{Float64}, M::Matrix{Float64}) = begin
        q = $given(M, x)
        total = s * q
        return total
    end
end
end
@testset "jax_source: conditions on the type of what a given function returns" begin
    x, M = [1.0, 2.0], [1.0 2.0; 3.0 4.0]
    kernel(f) = getglobal(JAXTypeConditions, f)
    rk_jax_test_cases([[(; name = "$f", kernel = kernel(Symbol(:device_, f)), args = (x, M), have = (:x, :M),
                           data = (), want = :total, grad = true) for f in JAXTypeConditions.PROGRAMS];
                       [(; name = "$f in prepare_data", kernel = kernel(Symbol(:host_, f)), args = (2.0, x, M),
                           have = (:s, :x, :M), data = (:x, :M), want = :total, grad = true)
                        for f in JAXTypeConditions.PROGRAMS]])
    # Only the arm that Julia runs is translated.
    source = string(jax_source(kernel(:device_of_result); have = (:x, :M), want = :total))
    @test occursin("r = B[0, :]", source) && !occursin("[0, :, :]", source)
end
