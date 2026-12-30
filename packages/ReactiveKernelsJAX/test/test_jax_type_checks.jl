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
    function check_isa(x, T, expected)
        for t in (ReactiveKernelsJAX.type_value(T),
                  ReactiveKernelsJAX._jax_value(ctx, T, :T))
            if expected === nothing
                @test_throws JAXEmissionError ReactiveKernelsJAX.call(ctx, isa, [x, t])
                continue
            end
            value = ReactiveKernelsJAX.call(ctx, isa, [x, t])
            @test value.code == (expected ? "True" : "False")
            @test value.static
        end
    end
    # On Julia 1.14 the bound Type{Float64} alone no longer proves DataType.
    datatype = Type{Float64} <: DataType ? true : nothing
    for (S, T, expected) in ((Float64, Real, true), (Float64, Integer, false),
                             (Real, Number, true), (Real, AbstractString, false),
                             (Union{Float64,Int}, Real, true),
                             (Vector{Float64}, AbstractVector, true),
                             (Type{Float64}, DataType, datatype),
                             (Type{Vector}, UnionAll, true))
        check_isa(ReactiveKernelsJAX.Operand("x", S), T, expected)
    end
    # Type{X} need not pin down the representation of X. A literal does.
    for (X, T) in ((Float64, DataType), (Vector, UnionAll), (Union{Int,Float64}, Union),
                   (Type{Float64}, DataType), (Tuple{Float64}, DataType),
                   (Tuple{A} where A<:Float64, DataType), (Union{}, DataType), (Float64, Union{}))
        check_isa(ReactiveKernelsJAX.Operand("x", Core.Typeof(X)), T, X isa T)
        for x in (ReactiveKernelsJAX._jax_value(ctx, X, :X), ReactiveKernelsJAX.type_value(X))
            @test ReactiveKernelsJAX._jax_type_of_value(x) === X
            check_isa(x, T, X isa T)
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
    source = plain_reads(string(jax_source(kernel(:device_of_result); have = (:x, :M), want = :total)))
    @test occursin("r = B[0, :]", source) && !occursin("[0, :, :]", source)
end

# A type has no Python value, so a comparison of two is decided while the program is
# translated. Base compares the types of a mixed division's operands before it promotes
# them, and the module held `if (<type> is <type>):`, which Python cannot read.
module JAXTypeIdentity
using ReactiveKernels
# An array of arrays of vectors has no entries that are arrays of numbers.
@traceable nested_kind(v::AbstractArray{<:AbstractArray{<:Number}}, s) = -s
@traceable nested_kind(v::AbstractArray{<:AbstractArray}, s) = s^3
@traceable nested_test(v, s) = v isa AbstractArray{<:AbstractArray{<:Number}} ? -s : s^3
# A view and a `Vector` are one array in JAX, and Julia's method depends on which it is.
@traceable nested_storage(v::AbstractArray{<:AbstractArray}, s) = -s
@traceable nested_storage(v::AbstractArray{<:AbstractArray{<:Vector}}, s) = s^3
for f in (:nested_kind, :nested_test, :nested_storage)
    @eval @kernel $(Symbol(:of_, f))(x::Float64, indices::Vector{Int}, y::Vector{Float64}) = begin
        records = plate(indices, x, Ref(y)) do i, s, ys
            [ys .* (s + i), ys .* (s - i)]
        end
        r = $f(records, x)
    end
end
@traceable entries_kind(v::AbstractVector{<:AbstractVector{Int}}, s) = 2s
@traceable entries_kind(v::AbstractVector, s) = 3s
@traceable entries_test(v, s) = v isa AbstractVector{<:AbstractVector{Int}} ? 2s : 3s
@traceable entries_same(v, s) = typeof(v) === Vector{Union{}} ? 2s : 3s
for f in (:entries_kind, :entries_test, :entries_same), (from, v) in ((:rows, :rows), (:copied, :(copy(rows))))
    @eval @kernel $(Symbol(f, :_of_, from))(x::Float64, rows::Vector{Vector{Float64}}) = begin r = $f($v, x) end
end
@kernel entries_same_of_declared(x::Float64, rows::AbstractVector{<:Real}) = begin r = entries_same(rows, x) end
@traceable entries_storage(v::Vector, s) = 2s
@traceable entries_storage(v::AbstractVector, s) = 3s
@kernel entries_storage_of_declared(x::Float64, rows::AbstractVector{<:Real}) = begin r = entries_storage(rows, x) end
@kernel entries_storage_of_nested(x::Float64, rows::AbstractVector{<:AbstractVector{Float64}}) = begin r = entries_storage(rows, x) end
@kernel entries_kind_of_nested(x::Float64, rows::AbstractVector{<:AbstractVector{Float64}}) = begin r = entries_kind(rows, x) end
@traceable entries_pair(p::Tuple{AbstractVector{<:AbstractVector{Int}},Any}, s) = 2s
@traceable entries_pair(p::Tuple, s) = s^2
@kernel entries_beside_open(x::Float64, rows::Vector{Vector{Float64}}, w::AbstractVector{<:Real}, v::AbstractVector{Float64}) = begin
    a = entries_kind(rows, x) * sum(w)
    b = entries_test(rows, x) + sum(v)
    c = entries_pair((rows, w), x)
    r = a + b + c
end
@kernel rows_by_bound(x::Float64, rows::AbstractVector{<:AbstractVector{Float64}}) = begin r = sum(map(v -> sum(exp.(x .* v)), rows)) end
@kernel rows_of_reals(x::Float64, rows::Vector{<:AbstractVector{<:Real}}) = begin r = sum(map(v -> sum(exp.(x .* v)), rows)) end
@kernel groups_by_bound(x::Float64, rows::AbstractVector{<:AbstractVector{<:AbstractVector{Float64}}}) = begin
    r = sum(map(g -> sum(map(v -> sum(exp.(x .* v)), g)), rows))
end
@kernel rows_of_any_rank(x::Float64, rows::AbstractVector{<:AbstractArray{Float64}}) = begin r = x * sum(map(sum, rows)) end
@kernel divided(c::Float64, d::Int64) = begin r = div(c, d) end
@kernel divided_by_float(c::Int64, d::Float64) = begin r = div(c, d) end
@kernel divided_single(c::Float32, d::Int64) = begin r = div(c, d) end
@kernel floored(c::Float64, d::Int64) = begin r = fld(c, d) end
@kernel raised(c::Float64, d::Int64) = begin r = cld(c, d) end
@kernel rounded_down(c::Float64, d::Int64) = begin r = div(c, d, RoundDown) end
# From Julia 1.13 on, Base divides two `Float32`s as `Float64`s and rounds with `round(x, mode)`.
for (name, C, D, x, y) in ((:i64, Float32, Int64, :c, :d), (:i32, Float32, Int64, :c, :(Int32(d))),
                           (:f32, Float32, Float32, :c, :d), (:of_i32, Int64, Float32, :(Int32(c)), :d)),
    mode in (:RoundToZero, :RoundDown, :RoundUp, :RoundNearest)
    @eval @kernel $(Symbol(:single_, name, :_, mode))(c::$C, d::$D) = begin r = div($x, $y, $mode) end
end
for T in (Float64, Float32), mode in (:RoundToZero, :RoundDown, :RoundUp, :RoundNearest)
    @eval @kernel $(Symbol(:rounded_, T, :_, mode))(c::$T) = begin r = c * round(c, $mode) end
end
# The divisor comes first in `quotient_` and `remainder_by_`, so that a gradient is over it.
for T in (Float64, Float32), mode in (:RoundToZero, :RoundDown, :RoundUp, :RoundNearest)
    @eval @kernel $(Symbol(:quotient_, T, :_, mode))(d::$T, c::$T) = begin r = div(c, d, $mode) end
    @eval @kernel $(Symbol(:remainder_, T, :_, mode))(c::$T, d::$T) = begin r = rem(c, d, $mode) end
    @eval @kernel $(Symbol(:remainder_by_, T, :_, mode))(d::$T, c::$T) = begin r = rem(c, d, $mode) end
end
@kernel raised_by_float(c::Int64, d::Float64) = begin r = cld(c, d) end
@kernel modulo(c::Float64, d::Float64) = begin r = mod(c, d) end
@kernel quotients(c::Vector{Float64}, d::Vector{Float64}) = begin r = sum(cld.(c, d) .+ mod.(c, d)) end
@kernel whole_remainder(c::Int64, d::Int64) = begin r = 100 * rem(c, d, RoundUp) + rem(c, d, RoundNearest) end
# Both numbers are known while tracing, so the remainder is too: it can decide a branch.
@kernel known_remainder(c::Float64) = begin
    a, b = 7.5, 2.0
    r = rem(a, b, RoundNearest) > 0 ? c : c^2
end
@kernel known_modulo(c::Float64) = begin
    a, b = -1.5, Inf
    r = mod(a, b) < 0 ? c : c^2
end
@kernel known_single(c::Float32) = begin
    a, b = 7.5f0, 2.0f0
    r = c * rem(a, b, RoundNearest)
end
@kernel prepared_remainder(a::Float64, c::Float64, d::Float64) = begin
    b = rem(c, d, RoundNearest) + cld(c, d) + mod(c, d)
    r = a * b
end
@kernel prepared_division(a::Float64, c::Float32, d::Int64) = begin
    b = div(c, d)
    r = a * b
end
@kernel same_types(c::Float64, d::Float64) = begin r = typeof(c) === typeof(d) ? c + d : c - d end
@kernel other_types(c::Float64, d::Int64) = begin r = typeof(c) === typeof(d) ? c + d : c - d end
@kernel not_same_types(c::Float64, d::Int64) = begin r = typeof(c) !== typeof(d) ? c + d : c - d end
@kernel named_type(c::Float64, d::Int64) = begin r = typeof(d) === Int64 ? c + d : c - d end
@kernel declared(c::Real, d::Float64) = begin r = typeof(c) === typeof(d) ? c + d : c - d end
# Which type `x` has depends on `c`.
@traceable branch_type(c, d) = begin x = c > 0 ? 1 : 2.0; typeof(x) === Float64 ? c + d : c - d end
@kernel of_branches(c::Float64, d::Float64) = begin r = branch_type(c, d) end
# The same where the arms assign a new local, where one arm changes a local, and in a tuple.
@traceable assigned_type(c, d) = begin
    if c > 0
        x = 1
    else
        x = 2.0
    end
    typeof(x) === Float64 ? c + d : c - d
end
@kernel of_assigned(c::Float64, d::Float64) = begin r = assigned_type(c, d) end
@traceable changed_type(c, d) = begin
    x = 1
    if c > 0
        x = 2.0
    end
    typeof(x) === Float64 ? c + d : c - d
end
@kernel of_changed(c::Float64, d::Float64) = begin r = changed_type(c, d) end
@traceable field_type(c, d) = begin t = c > 0 ? (1, d) : (2.0, d); typeof(t[1]) === Float64 ? c + d : c - d end
@kernel of_field(c::Float64, d::Float64) = begin r = field_type(c, d) end
@traceable tuple_type(c, d) = begin t = c > 0 ? (1, d) : (2.0, d); typeof(t) === Tuple{Float64,Float64} ? c + d : c - d end
@kernel of_tuple(c::Float64, d::Float64) = begin r = tuple_type(c, d) end
# The loop may take no step, and `x` is an integer then.
@traceable stepped_type(c, d) = begin
    x = 1
    for i in 1:Int(floor(abs(d)))
        x = x + 0.5
    end
    typeof(x) === Float64 ? c + d : c - d
end
@kernel of_steps(c::Float64, d::Float64) = begin r = stepped_type(c, d) end
# Both arms give a `Float64`, and `pi` in a tuple is none.
@traceable same_arms(c, d) = begin
    if c > 0
        x = 1.0
    else
        x = 2.0
    end
    typeof(x) === Float64 ? c + d : c - d
end
@kernel of_same_arms(c::Float64, d::Float64) = begin r = same_arms(c, d) end
@traceable constant_field(c, d) = begin t = (pi, c); typeof(t) === Tuple{Float64,Float64} ? c + d : c - d end
@kernel of_constant(c::Float64, d::Float64) = begin r = constant_field(c, d) end
end

# Preserve the selected arm (CONTRIBUTING.md, Lazy branches). A promoted value
# can lose Julia's type. If export can retain the distinction, check both arms
# against Julia. Otherwise the diagnostic must identify what could not be decided.
function jax_check_type_selection(k, message, inputs; have = (:c, :d), data = ())
    try
        isempty(data) ? jax_source(k; have, want = :r) : jax_source(k; have, data, want = :r)
    catch e
        e isa JAXEmissionError || rethrow()
        @test occursin(message, sprint(showerror, e))
        return
    end
    rk_jax_test_cases([(; name = "type selection at $args", kernel = k, args, have, data,
                         want = :r, grad = false) for args in inputs])
end

@testset "jax_source: whether two types are the same" begin
    ctx = ReactiveKernelsJAX.Context(ReactiveKernelsJAX._JaxModule(),
        ReactiveKernelsJAX._JaxScope(), nothing, @__MODULE__,
        Dict{Symbol,ReactiveKernelsJAX.Operand}(), nothing)
    operand(T) = ReactiveKernelsJAX.Operand("x", T)
    type(T) = ReactiveKernelsJAX.type_value(T)
    typeof_(x) = ReactiveKernelsJAX.call(ctx, typeof, [x])
    named(f) = ReactiveKernelsJAX._jax_value(ctx, f, :f)
    lowered(f) = ReactiveKernelsJAX._jax_global_value(ctx, f, :f)
    # A comparison on another task must not count towards this translation
    # or change which answers its method probe sees.
    notes = ReactiveKernelsJAX._jax_type_notes(ctx, nothing) do probe, _
        mark = ReactiveKernelsJAX._jax_effects_mark()
        other = @async ReactiveKernelsJAX._jax_same_object(type(Float64), type(Int64))
        @test fetch(other) === false
        @test ReactiveKernelsJAX._jax_effects_mark() == mark
        ReactiveKernelsJAX._jax_same_object(type(Float64), type(Float64))
    end
    @test notes == [true]
    for (a, b, same) in ((type(Float64), type(Float64), true), (type(Float64), type(Int64), false),
                         (typeof_(operand(Float64)), named(Float64), true),
                         (typeof_(operand(Real)), type(String), false),
                         (type(Union{}), type(Union{}), true),
                         (typeof_(ReactiveKernelsJAX._jax_literal(pi)), type(Float64), false),
                         (type(Float64), operand(Float64), false), (lowered(sin), lowered(sin), true),
                         (lowered(sin), named(cos), false), (lowered(sin), type(Float64), false),
                         (lowered(sin), operand(Float64), false))
        for (x, y) in ((a, b), (b, a))
            @test ReactiveKernelsJAX.call(ctx, ===, [x, y]).code == (same ? "True" : "False")
            @test ReactiveKernelsJAX.call(ctx, !==, [x, y]).code == (same ? "False" : "True")
        end
    end
    # A comparison answers for the type that the exporter gives a value, so that has to be Julia's.
    mod = ReactiveKernelsJAX._JaxModule()
    mod.helper_names[:keeps_types] = true
    narrow = ReactiveKernelsJAX.Context(mod, ReactiveKernelsJAX._JaxScope(), nothing, @__MODULE__,
        Dict{Symbol,ReactiveKernelsJAX.Operand}(k => ReactiveKernelsJAX.Operand(string(k), T)
            for (k, T) in (:n => Int32, :m => UInt8, :f => Float32, :c => Float64)), nothing)
    for e in (:(n + 1), :(n + n), :(n * m), :(m + m), :(n / 2), :(n ^ 2), :(n << 1), :(f * 2), :(f * n), :(f + c), :(div(f, n)),
              :(mod(n, 3)), :(rem(n, m)), :(max(n, m)), :(min(m, 1)), :(clamp(n, 1, 3)), :(muladd(f, 2, 1)), :(sum([m, m])),
              :(cumsum([n, n])[1]), :([n, 1][1]), :([f, c][1]), :(promote(n, f)[1]), :(true + true), :(sqrt(m)))
        native = @eval let n = Int32(5), m = 0xc8, f = 1.5f0, c = 7.5; typeof($e) end
        @test ReactiveKernelsJAX._jax_value_types(ReactiveKernelsJAX._jax_expr(narrow, e)) == (native,)
    end

    # A value known only as a `Real`, and one whose branches gave an integer and a
    # float, can be a `Float64` or not: either answer would be wrong for some input.
    branches = ReactiveKernelsJAX.Operand("x", Float64, false, "", "", 0,
        (; authored_type_alternatives = (Int64, Float64), previous = nothing, authored_direct_branch = true))
    # Refuse an exhaustive probe that would exceed its budget. Taking the
    # length of the full product already overflows Int64 at 64 binary choices.
    @test length(ReactiveKernelsJAX._jax_type_choices(ctx, fill(branches, 6))) == 64
    @test length(ReactiveKernelsJAX._jax_type_choices(ctx, fill(operand(Float64), 65))) == 1
    for n in (7, 64)
        fields = fill(branches, n)
        record = ReactiveKernelsJAX.Operand("t", NTuple{n,Float64}, false, "", "", 0,
            ReactiveKernelsJAX._JaxRecordLayout(fields, "", 0))
        @test_throws "more than 64 combinations" ReactiveKernelsJAX._jax_check_types(narrow, +, fields, [])
        @test_throws "more than 64 combinations" ReactiveKernelsJAX._jax_concrete_types(narrow, record)
    end
    for x in (operand(Real), branches), f in (===, !==)
        @test_throws JAXEmissionError ReactiveKernelsJAX.call(ctx, f, [typeof_(x), type(Float64)])
    end
    @test ReactiveKernelsJAX.call(ctx, ===, [typeof_(branches), type(Bool)]).code == "False"

    K = JAXTypeIdentity
    for k in (K.of_branches, K.of_assigned, K.of_changed, K.of_field, K.of_tuple, K.of_steps)
        jax_check_type_selection(k, "cannot be decided while the program is translated",
                                 ((7.0, 2.0), (-7.0, 2.0), (7.0, 0.5)))
    end
    # An input has the type that the module is written for.
    for (T, sum_of) in ((Float64, true), (Int64, false))
        source = string(jax_source(K.declared; have = (:c, :d), want = :r, types = (c = T, d = Float64)))
        @test occursin("c + d", source) == sum_of && occursin("c - d", source) != sum_of
    end
    cases = [(k, args) for (k, all) in (
        (K.divided, ((7.0, 2), (-7.0, 2), (7.5, -2), (0.0, 3))), (K.divided_by_float, ((7, 2.5), (-7, 2.5))),
        (K.divided_single, ((7.5f0, 2),)), (K.floored, ((-7.0, 2),)), (K.raised, ((7.0, 2),)),
        (K.rounded_down, ((-7.0, 2),)), (K.same_types, ((1.5, 2.0),)), (K.other_types, ((1.5, 2),)),
        (K.not_same_types, ((1.5, 2),)), (K.named_type, ((1.5, 2),)),
        (K.of_same_arms, ((1.5, 2.0), (-1.5, 2.0))), (K.of_constant, ((1.5, 2.0),))) for args in all]
    for (k, args) in cases
        source = jax_source(k; have = (:c, :d), want = :r)
        @test !occursin("<", replace(string(source), r"\"\"\"(?s:.*?)\"\"\"" => ""))
        if rk_jax_available()
            @test rk_jax_evaluate(source, :kernel, args).value == prepare(k; have = (:c, :d), want = :r)(args...)
        else
            @test_skip false
        end
    end
end

# JAX holds an integer and a float that meet in a branch or a loop as one float, and the type that
# Julia's value has is asked for later. Each program is refused by name or gives Julia's value: the
# promoted type would decide the comparison, or select the method, without an error.
module JAXKeptTypes
using ReactiveKernels
same_type(x, y) = typeof(x) === typeof(y)
where_type(x::T, c, d) where {T} = T === Float64 ? c + d : c - d
kind(::Int64) = 1.0
kind(::Float64) = 2.0
kind(::NamedTuple{(:a, :b),Tuple{Int64,Float64}}) = 3.0
kind(::NamedTuple{(:a, :b),Tuple{Float64,Float64}}) = 4.0
scaled(x::T, y) where {T} = x * y
kind_of_zero(x::T, y) where {T} = kind(zero(T)) * y
@traceable subtype(x::T, c, d) where {T} = T <: Integer ? c + d : c - d
@traceable early(c) = begin
    if c > 0
        return 1
    end
    return 2.0
end
# Each diagnostic identifies the type information at risk in its program.
const DECIDED = "cannot be decided while the program is translated"
const IN_LOOP = "a loop that asks for the type of `x`"
const UNCERTAIN = [
    :in_loop => (IN_LOOP, :(begin x = 1; r = 0.0; for i in 1:3; r = r + (typeof(x) === Float64 ? c + d : c - d); x = x + 0.5; end; r end)),
    :in_loop_renamed => (DECIDED, :(begin x = 1; r = 0.0; for i in 1:3; y = x; r += same_type(y, 1.0) ? c + d : c - d; x += 0.5; end; r end)),
    :after_loop => (DECIDED, :(begin x = 1; for i in 1:Int(floor(abs(d))); x = x + 0.5; end; typeof(x) === Float64 ? c + d : c - d end)),
    :after_while => (DECIDED, :(begin x = 1; i = 0; while i < abs(d); x = x + 0.5; i += 1; end; typeof(x) === Float64 ? c + d : c - d end)),
    :narrowed => (DECIDED, :(begin x = 1.0; r = 0.0; for i in 1:3; r = r + (typeof(x) === Float64 ? c + d : c - d); x = 1; end; r end)),
    :swapped => (DECIDED, :(begin x = 1; y = 2.0; for i in 1:3; x, y = y, x; end; typeof(x) === Float64 ? c + d : c - d end)),
    :nested => (IN_LOOP, :(begin x = 1; r = 0.0; for i in 1:2; for j in 1:2; r = r + (typeof(x) === Float64 ? c : -d); end; x = x * 1.5; end; r end)),
    :returned_early => (DECIDED, :(begin x = early(c); typeof(x) === Float64 ? c + d : c - d end)),
    :captured => (DECIDED, :(begin x = 1; f = v -> typeof(x) === Float64 ? v + d : v - d; for i in 1:2; x = x + 0.5; end; f(c) end)),
    :of_sum => (DECIDED, :(begin x = c > 0 ? 1 : 2.0; y = x + 1; typeof(y) === Float64 ? c + d : c - d end)),
    :record => (DECIDED, :(begin x = c > 0 ? 1 : 2.0; t = (; a = x, b = c); typeof(t) === NamedTuple{(:a, :b),Tuple{Float64,Float64}} ? c + d : c - d end)),
    :parameter => ("`where_type`, which compares types", :(begin x = c > 0 ? 1 : 2.0; where_type(x, c, d) end)),
    :method => ("which method of `kind`", :(begin x = c > 0 ? 1 : 2.0; y = kind(x); typeof(y) === Float64 ? y * c : d end)),
    :method_of_record => ("which method of `kind`", :(begin x = c > 0 ? 1 : 2.0; y = kind((; a = x, b = c)); typeof(y) === Float64 ? y * c : d end)),
    :method_of_entries => ("which method of `kind`", :(begin x = c > 0 ? 1 : 2.0; y = kind.(x) .* [c, d]; eltype(y) === Float64 ? sum(y) : d end)),
    :subtype => ("the use of the type `Int64` or `Float64`", :(begin x = c > 0 ? 1 : 2.0; (typeof(x) <: Integer ? c + d : c - d) + div(c, 2) end)),
    :called_type => ("the use of the type `Int64` or `Float64`", :(begin x = c > 0 ? 1 : 2.0; T = typeof(x); y = T(3); typeof(y) === Float64 ? c + d : c - d end)),
    :subtype_of_parameter => ("`subtype`, which compares types", :(begin x = c > 0 ? 1 : 2.0; subtype(x, c, d) + div(c, 2) end)),
    :method_of_parameter => ("`kind_of_zero`, which compares types", :(begin x = c > 0 ? 1 : 2.0; kind_of_zero(x, c) + div(c, 2) end)),
    :declared => ("the use of the type `Int64` or `Float64`", :(begin x = c > 0 ? 1 : 2.0; T = typeof(x); y::T = 3; typeof(y) === Float64 ? c + d : c - d end)),
    :isa_of_type => ("the use of the type `Int64` or `Float64`", :(begin x = c > 0 ? 1 : 2.0; (d isa typeof(x) ? c + d : c - d) + div(c, 2) end)),
    :choice_of_step => ("`isa` cannot be decided", :(begin x = 1; for i in 1:Int(floor(abs(d))); x = d > 0 ? 1 : 2.0; end; (x isa Float64 ? c + d : c - d) + div(c, 2) end)),
    :stored => ("an array whose element type depends on the data", :(begin if c > 0; a = [1, 2]; else; a = [1.0, 2.0]; end; a[1] = 3; eltype(a) === Float64 ? c + d : c - d end)),
    :literal => ("what `vect` gives", :(begin x = c > 0 ? 1 : 2.0; y = [x, 3]; eltype(y) === Float64 ? c + d : c - d end)),
    :array => ("an array whose element type depends on the data", :(begin y = c > 0 ? [1, 2] : [1.0, 2.0]; typeof(y[1]) === Float64 ? c + d : c - d end)),
    :entries => ("an entry whose type depends on the data", :(begin x = c > 0 ? 1 : 2.0; y = [x for i in 1:3]; eltype(y) === Float64 ? c + d : c - d end)),
    :tuple_field => (DECIDED, :(begin x = c > 0 ? 1 : 2.0; sum((v -> typeof(v) === Float64 ? c : -d).((x, 2.0))) end)),
    :tuple_field_beside_array => ("a broadcast of an array and a tuple with a field whose type", :(begin x = c > 0 ? 1 : 2.0; sum(((u, v) -> typeof(v) === Float64 ? u : -d).([c, d], (x, 2.0))) end)),
    :tuple_beside_value => ("a local function, which compares types", :(begin x = c > 0 ? 1 : 2.0; sum(((u, v, w) -> typeof(w) === Float64 ? u * v : -d).([c, d], (1.0, 2.0), x)) end)),
    # Two integer types meet in one JAX type too, and the entries of a range are `Int`s there.
    :chosen_integer => (DECIDED, :(begin x = ifelse(c > 0, Int32(1), 2); typeof(x) === Int64 ? c + d : c - d end)),
    :chosen_integer_dotted => (DECIDED, :(begin x = ifelse.(c > 0, Int32(1), 2); typeof(x) === Int64 ? c + d : c - d end)),
    :chosen_integer_entries => ("an entry whose type depends on the data", :(begin y = [ifelse(v > 0, Int32(1), 2) for v in [c, d]]; eltype(y) === Int64 ? c + d : c - d end)),
    :narrow_range => ("a range of `Int32`s", :(begin r = 0.0; for i in Int32(1):Int32(3); r += typeof(i) === Int64 ? c : d; end; r end)),
    :narrow_range_value => ("a range of `Int32`s", :(begin y = Int32(1):Int32(3); eltype(y) === Int64 ? c + d : c - d end)),
    # A branch can give an array or a tuple from before it other types.
    :branch_array => ("an array whose element type depends on the data", :(begin x = [1, 2]; if d > 0; x = [1.0, 2.0]; end; eltype(x) === Float64 ? c + d : c - d end)),
    :branch_tuple => (DECIDED, :(begin t = (1.0, c); if d > 0; t = (1, c); end; typeof(t[1]) === Float64 ? c + d : c - d end)),
    # Julia has several arrays for the one of JAX.
    :view => ("only the element type and the number of dimensions", :(begin x = view([c, d, 1.0], 1:2); typeof(x) === Vector{Float64} ? c + d : c - d end)),
    :flags => ("only the element type and the number of dimensions", :(begin x = [c, d] .> 0; typeof(x) === Vector{Bool} ? c + d : c - d end)),
    :branch_range => ("only the element type and the number of dimensions", :(begin x = [1, 2, 3]; if d > 0; x = 1:3; end; typeof(x) === Vector{Int64} ? c + d : c - d end)),
    :view_in_tuple => ("only the element type and the number of dimensions", :(begin t = (view([c, d], 1:2), c); typeof(t) === Tuple{Vector{Float64},Float64} ? c + d : c - d end)),
    # A step can end early, with other types than its last statement leaves.
    :at_break => (DECIDED, :(begin x = 1.0; for i in 1:5; if i > abs(d); x = 1; break; end; x = 1.5; end; typeof(x) === Float64 ? c + d : c - d end)),
    :at_continue => (DECIDED, :(begin x = 1.0; r = 0.0; for i in 1:5; r += typeof(x) === Float64 ? c : d; x = 1; i > abs(d) && continue; x = 1.5; end; r end)),
    :at_break_of_while => (DECIDED, :(begin x = 1.0; i = 1; while i < 6; x = 1; i > abs(d) && break; x = 1.5; i += 1; end; typeof(x) === Float64 ? c + d : c - d end)),
    :at_inner_break => (DECIDED, :(begin x = 1.0; for i in 1:3; for j in 1:4; x = 1; j > abs(d) && break; x = 1.5; end; end; typeof(x) === Float64 ? c + d : c - d end)),
    :changed_array => ("a loop that changes the type of `a`", :(begin a = [1, 2]; for i in 1:2; a = a .+ 0.5; end; eltype(a) === Float64 ? c + d : c - d end)),
]
# `div(c, 2)` compares the types of its operands. The integer that a loop makes a float has no part in it.
const TRANSLATED = [
    :beside => :(begin s = 0; for i in 1:3; s = s + d; end; s + div(c, 2) end),
    :left_early => :(begin x = 1.0; for i in 1:5; if i > abs(d); break; end; x = x + 0.5; end; div(x, 2) + d end),
    :left_while => :(begin x = 1.0; i = 1; while true; i > 4 && break; x = x + div(d, 2); i += 1; end; x end),
    :skipped_steps => :(begin x = 1.0; for i in 1:3; for j in 1:4; j > abs(d) && continue; x = x + 0.5; end; i == 2 && continue; x = x * 1.5; end; div(x, 2) + d end),
    :type_at_break => :(begin x = 1.0; for i in 1:3; for j in 1:4; x = 1; j > abs(d) && break; x = 1.5; end; x = 2.5; end; typeof(x) === Float64 ? c + d : c - d end),
    :checked => :(begin c > 100 && error("too large"); x = c > 0 ? 1 : 2.0; x > 5 && throw(DomainError(x, "too large")); x + div(c, 2) end),
    :other_arrays => :(begin x = view([c, d], 1:2); r = typeof(x) === Vector{Int64} ? c : d; r + (typeof(x) === Matrix{Float64} ? c : -2d) + (eltype(x) === Float64 ? 3c : d) end),
    :branch_same_types => :(begin t = (1.0, c); x = [1.0, 2.0]; if d > 0; t = (2.0, d); x = [c, d]; end; (typeof(t[1]) === Float64 ? c + d : c - d) + (eltype(x) === Float64 ? sum(x) : c) end),
    :thrown_arm => :(begin x = c < 100 ? c : error("too large"); div(x, 2) + d end),
    :in_steps => :(begin s = 0.0; for i in 1:2; for j in 1:2; s = s + (typeof(s) === Float64 ? c * i : d * j); end; end; s end),
    :functions => :(begin s = 0; for i in 1:3; s += d; end; max(abs(s), 1) + s^2 + exp(-abs(s)) + scaled(s, c) + div(c, 2) end),
    :arrays => :(begin s = 0; for i in 1:3; s = s + d; end; sum(s .* [c, d]) + sum([s * v for v in [c, d]]) + div(c, 2) end),
    :masked => :(begin s = 0; for i in 1:3; s += d; end; r = c > 0 ? scaled(s, c) : 0.0; r + div(c, 2) end),
    :other_field => :(begin x = c > 0 ? 1 : 2.0; t = (; a = x, b = c); typeof(t.b) === Float64 ? t.a + d : t.a - d end),
    :other_record => :(begin x = c > 0 ? 1 : 2.0; t = (; a = x, b = c); typeof(t) === NamedTuple{(:a, :z),Tuple{Float64,Float64}} ? c + d : c - d end),
    :tuple_broadcast => :(sum((v -> typeof(v) === Float64 ? c : -d).((1, 2.0)))),
    :tuple_beside_array => :(sum(((u, v) -> typeof(v) === Float64 ? u : -d).([c, d], (1.0, 2.0)))),
    :tuple_of_integers => :(sum(((u, v) -> typeof(v) === Float64 ? u : -d * v).([c, d], (1, 2)))),
    :whole_tuple => :(sum(((v, t) -> typeof(v) === Float64 ? v * t[2] : t[1]).([c, d], Ref((3.0, 2.0))))),
    :known_method => :(begin y = kind(1) + kind(c); typeof(y) === Float64 ? y * c : d end),
    :chosen_integer_sum => :(begin x = ifelse(c > 0, Int32(1), 2); typeof(x + 1) === Int64 ? c + x : d end),
    :chosen_signs => :(begin x = ifelse(c > 0, UInt32(1), Int32(-1)); typeof(x) === Int64 ? c + d : c - d end),
    :widened_range => :(begin r = 0.0; for i in Int32(1):3; r += typeof(i) === Int64 ? c * i : d; end; r end),
]
for (name, body) in [[name => last(program) for (name, program) in UNCERTAIN]; TRANSLATED]
    f = Symbol(:program_, name)
    @eval @traceable $f(c, d) = $body
    @eval @kernel $(Symbol(:device_, name))(c::Float64, d::Float64) = begin r = $f(c, d) end
    @eval @kernel $(Symbol(:host_, name))(d::Float64, c::Float64) = begin
        q = $f(c, c)
        r = d * q
    end
end
# A scan reads its carry, and a loop the entries of a tuple, as one type.
@kernel scanned(v::Vector{Float64}) = begin
    s = scan(v; init = 1) do a, u
        b = typeof(a) === Float64 ? a + u : 2u
        (b, b)
    end
    r = sum(s)
end
@traceable over_tuple(c) = begin r = 0.0; for (i, x) in enumerate((1, 2.0)); r += i * (typeof(x) === Float64 ? c : -c); end; r end
@kernel tuple_entries(d::Float64, c::Float64) = begin
    q = over_tuple(c)
    r = d * q
end
end
@testset "jax_source: the types that a branch or a loop gives a value" begin
    kernel(side, name) = getglobal(JAXKeptTypes, Symbol(side, name))
    inputs = ((7.0, 2.0), (-7.0, 2.0), (0.5, -2.0))
    branches = (inputs..., (7.0, 0.5), (-7.0, -6.0))
    for (name, (message, _)) in JAXKeptTypes.UNCERTAIN
        @testset "$name" begin
            jax_check_type_selection(kernel(:device_, name), message, branches)
            jax_check_type_selection(kernel(:host_, name), message, branches; have = (:d, :c), data = (:c,))
        end
    end
    jax_check_type_selection(JAXKeptTypes.scanned, "a scan whose steps change the type of its carry",
                             (([2.0],), ([2.0, 3.0],)); have = (:v,))
    jax_check_type_selection(JAXKeptTypes.tuple_entries, "a loop over a tuple whose entries have several types",
                             inputs; have = (:d, :c), data = (:c,))
    names = first.(JAXKeptTypes.TRANSLATED)
    rk_jax_test_cases([[(; name = "$name at $args", kernel = kernel(:device_, name), args, have = (:c, :d), data = (),
                           want = :r, grad = false) for name in names for args in inputs];
                       [(; name = "$name in prepare_data at $args", kernel = kernel(:host_, name), args, have = (:d, :c),
                           data = (:c,), want = :r, grad = false) for name in names for args in inputs]])
end

# Any other call that writes a placeholder is refused as well: the module would not load.
module JAXPlaceholder
using ReactiveKernels
import ReactiveKernelsJAX
unknown(x) = x
ReactiveKernelsJAX.elementwise(::typeof(unknown)) = "_unknown" => "def _unknown(x):\n    return x is <type>"
@kernel kernel(c::Float64) = begin r = unknown(c) end
end
@testset "jax_source: no placeholder in the finished text" begin
    check = ReactiveKernelsJAX._jax_check_placeholders
    @test_throws "`if (<type> is x):`" check("def f(x):\n    if (<type> is x):\n        return x")
    @test_throws JAXEmissionError check("    return g(<function abs>)")
    for line in ("x = <type Float64>", "return <type>", "f(x,<lambda>)", "x < <type>", "x is <type>")
        @test_throws JAXEmissionError check(line)
    end
    # A helper of the module is read as well.
    @test_throws "`return x is <type>`" jax_source(JAXPlaceholder.kernel; have = (:c,), want = :r)
    for line in ("x < y", "(x<<2)", "x <= y", "x<y", "x<<bits", "x <y> z", "return xs[i]<limit",
                 "'''it's a <type>'''", "f(\"<type>\")", "f('<a>')", "# Julia's <type>",
                 "\"\"\"A <type>\nof \"x\" <b>.\"\"\"", "f(\"a \\\" <b\")", "# it's\nf('<a>')")
        @test check(line) === nothing
    end
end

module JAXObservedTypes
using ReactiveKernels, Test
include(joinpath(@__DIR__, "jax_python.jl"))
# Pass the declared width to the emitted Python function.
_rk_py_input(n::Int32) = "np.int32(" * string(n) * ")"

kind(::Int64) = 1.0
kind(::Float64) = 2.0
common(x::Real) = x + 3.0
common(x::String) = length(x)
array_kind(::AbstractVector) = 1.0
array_kind(::Vector) = 2.0
@traceable type_kind(::DataType, x) = 2x
@traceable type_kind(::UnionAll, x) = 3x

# No type identity comparison anywhere in these programs. Each one is a whole
# recipe so the preparation cases exercise the same body in prepare_data.
const PROGRAMS = [
    :type_literals => :(Float64 isa DataType && Vector isa UnionAll ? c + d : c - d),
    :type_methods => :(type_kind(Float64, c) + type_kind(Vector, d)),
    :subtype_branch => :(begin x = c > 0 ? 1 : 2.0; typeof(x) <: Integer ? c + d : c - d end),
    :method_branch => :(begin x = c > 0 ? 1 : 2.0; kind(x) * c + d end),
    :method_loop => :(begin x = 1; r = 0.0; for i in 1:3; r += kind(x) * c; x += 0.5; end; r + d end),
    :view_isa => :(begin x = view([c, d], 1:2); x isa Vector ? c + d : c - d end),
    :flags_isa => :(begin x = [c, d] .> 0; x isa Vector ? c + d : c - d end),
    :range_isa => :(begin x = (1:3) .* 2; x isa Vector ? c + d : c - d end),
    :view_subtype => :(begin x = view([c, d], 1:2); typeof(x) <: Vector ? c + d : c - d end),
    :branch_isa => :(begin x = [1, 2, 3]; if d > 0; x = 1:3; end; x isa Vector ? c + d : c - d end),
    :branch_dtypes => :(begin x = [1, 2]; if d > 0; x = [1.0, c]; end; sum(x) + d end),
    :branch_lengths => :(begin x = [1.0, 2.0]; if d > 0; x = [1.0, 2.0, c]; end; sum(x) + d end),
    :view_target => :(begin x = [c, d]; y = view(x, 1:2); x isa typeof(y) ? c : d end),
    :same_storage => :(begin x = [c, d]; if d > 0; x = view(x, 1:2); end; x isa Vector ? c : d end),
    :both_vectors => :(begin x = [c, d]; if d > 0; x = [1.0, c, d]; end; x isa Vector ? c : d end),
    :literal_method => :(array_kind([c, d]) * c + d),
    :direct_lengths => :(begin x = d > 0 ? [1.0, c] : [1.0, c, 2.0]; sum(x) + d end),
    :range_value => :(begin r = 0.0; for i in Int32(1):Int32(3); r += typeof(i) <: Int32 ? c * i : d; end; r end),
    :after_loop => :(begin x = 1; for i in 1:Int(floor(abs(d))); x += 0.5; end; kind(x) * c + d end),
    :after_while => :(begin x = 1; i = 0; while i < abs(d); x += 0.5; i += 1; end; typeof(x) <: Integer ? c : d end),
    :method_of_view => :(array_kind(view([c, d], 1:2)) * c + d),
    :method_of_entries => :(begin x = c > 0 ? 1 : 2.0; sum(kind.(x) .* [c, d]) end),
    :unrelated => :(begin x = c > 0 ? 1 : 2.0; y = [x, 1]; c isa Real ? sum(y) : d end),
    :same_method => :(begin x = c > 0 ? 1 : 2.0; common(x) * c + d end),
    :same_test => :(begin x = c > 0 ? 1 : 2.0; typeof(x) <: Real ? c + d : c - d end),
    :same_loop => :(begin x = 1; r = 0.0; for i in 1:Int(floor(abs(d))); r += x isa Real ? common(x) : -c; x += 0.5; end; c * common(x) + r end),
    :abstract_array => :(begin x = view([c, d], 1:2); x isa AbstractVector && typeof(x) <: AbstractVector{Float64} ? c : d end),
    :disjoint_array => :(begin x = [c, d] .> 0; x isa Matrix || typeof(x) <: Vector{Int} ? c : d end),
    :literal => :(begin x = [c, d]; x isa Vector && typeof(x) <: Vector{Float64} ? c : d end),
]
for (name, body) in PROGRAMS
    @eval @traceable $name(c, d) = $body
    @eval @kernel $(Symbol(:device_, name))(c::Float64, d::Float64) = begin r = $name(c, d) end
    @eval @kernel $(Symbol(:host_, name))(a::Float64, c::Float64, d::Float64) = begin
        q = $name(c, d)
        r = a * q
    end
end
@traceable isa_ifelse(c, n) = begin x = ifelse(c > 0, n, 1); x isa Int64 ? c + 1.0 : c - 1.0 end
@kernel device_isa_ifelse(c::Float64, n::Int32) = begin r = isa_ifelse(c, n) end
@kernel host_isa_ifelse(a::Float64, c::Float64, n::Int32) = begin q = isa_ifelse(c, n); r = a * q end
@traceable isa_range(c) = begin r = 0.0; for i in Int32(1):Int32(3); r += i isa Int64 ? c : 1.0; end; r end
@kernel device_isa_range(c::Float64) = begin r = isa_range(c) end
@kernel host_isa_range(a::Float64, c::Float64) = begin q = isa_range(c); r = a * q end

@kernel declared(c::Float64, v::Vector{Float64}) = begin
    r = v isa Vector && typeof(v) <: Vector{Float64} ? c : -c
end
@kernel prepared(a::Float64, v::Vector{Float64}) = begin
    q = v isa Vector && typeof(v) <: Vector{Float64} ? sum(v) : -sum(v)
    r = a * q
end

# A dense module input can come from either declaration.
@traceable by_alias(v) = begin w = v; w isa Vector ? array_kind(w) : 1.0 end
@traceable rebound(v) = begin w = v; w = view(w, 1:2); array_kind(w) end
for (name, T, body) in (
    (:ask_vector, AbstractVector{Float64}, :(v isa Vector ? 2.0 : 1.0)),
    (:ask_subtype, AbstractVector{Float64}, :(typeof(v) <: Vector ? 2.0 : 1.0)),
    (:ask_method, AbstractVector{Float64}, :(array_kind(v))),
    (:ask_alias, AbstractVector{Float64}, :(by_alias(v))),
    (:ask_rebound, Vector{Float64}, :(rebound(v))),
    (:known_alias, Vector{Float64}, :(by_alias(v))),
    (:known_rank, AbstractVector{Float64}, :(v isa AbstractVector ? 2.0 : 1.0)))
    @eval @kernel $name(c::Float64, v::$T) = begin
        q = $body
        r = c * q
    end
end

# Each refused call must name the operation that could have changed the answer.
const REFUSED = Dict(
    :view_target => "target of `isa`",
    :same_storage => "`isa` cannot be decided",
    :method_branch => "which method of `kind`",
    :method_loop => "which method of `kind`",
    :method_of_entries => "which method of `kind`",
    :method_of_view => "which method of `array_kind`",
    :after_loop => "which method of `kind`",
    :after_while => "`<:` cannot be decided",
    :view_isa => "`isa` cannot be decided",
    :flags_isa => "`isa` cannot be decided",
    :range_isa => "`isa` cannot be decided",
    :view_subtype => "`<:` cannot be decided",
)

@testset "Julia's type tests and method choices in the module and prepare_data" begin
    cases = NamedTuple[]
    # Use one export with both outcomes of each choice. The last two
    # magnitudes of d also exercise a loop with no steps.
    pairs = ((7.0, 2.0), (-7.0, 2.0), (0.5, -2.0), (7.0, 0.5), (-7.0, 0.0))
    for name in (first.(PROGRAMS)..., :isa_ifelse, :isa_range)
        inputs = name === :isa_range ? ((7.5,), (-7.5,)) :
                 name === :isa_ifelse ? ((7.5, Int32(5)), (-7.5, Int32(5))) : pairs
        names = name === :isa_range ? (:c,) : name === :isa_ifelse ? (:c, :n) : (:c, :d)
        f = getglobal(@__MODULE__, name)
        for host in (false, true)
            kernel = getglobal(@__MODULE__, Symbol(host ? :host_ : :device_, name))
            have, data = host ? ((:a, names...), names) : (names, nothing)
            message = !host && name === :branch_dtypes ? "an array whose element type depends on the data" :
                      get(REFUSED, name, nothing)
            if message !== nothing
                err = try
                    jax_source(kernel; have, data, want = :r)
                catch e
                    e
                end
                @test err isa JAXEmissionError && occursin(message, sprint(showerror, err))
                continue
            end
            src = jax_source(kernel; have, data, want = :r)
            if !host && name === :same_loop
                @test count("jax.lax.fori_loop(", string(src)) == 1
            end
            for x in inputs
                args = host ? (1.5, x...) : x
                native = host ? (a -> a * f(x...)) : (c -> f(c, Base.tail(x)...))
                value = native(first(args))
                slope = first(rk_fd_gradient(v -> native(v[1]), [first(args)]))
                push!(cases, (; name, src, args, value, slope, grad = true, prepare = host))
            end
        end
    end
    for (k, data) in ((declared, nothing), (prepared, (:v,)))
        host = k === prepared
        src = jax_source(k; have = host ? (:a, :v) : (:c, :v), data, want = :r)
        for v in ([1.0, 2.0], [-4.0])
            slope = host ? sum(v) : 1.0
            push!(cases, (; name = :declared, src, args = (2.0, v), value = 2slope, slope, grad = true, prepare = host))
        end
    end
    for host in (false, true)
        data = host ? (:v,) : nothing
        source(k) = jax_source(k; have = (:c, :v), data, want = :r, types = (v = Vector{Float64},))
        for (k, message) in ((ask_vector, "`isa` cannot be decided"), (ask_subtype, "`<:` cannot be decided"),
                             (ask_method, "which method of `array_kind`"), (ask_alias, "`isa` cannot be decided"),
                             (ask_rebound, "which method of `array_kind`"))
            @test_throws message source(k)
        end
        for k in (known_alias, known_rank)
            src = source(k)
            for v in ([1.0, 2.0], [-4.0, 3.0, 1.0])
                push!(cases, (; name = :array_argument, src, args = (2.0, v), value = 4.0, slope = 2.0,
                               grad = true, prepare = host))
            end
        end
    end
    if rk_jax_available()
        @testset "$(c.name) at $(c.args)" for (c, got) in zip(cases, rk_jax_evaluate_cases(cases))
            @test haskey(got, :value) && got.value ≈ c.value
            @test haskey(got, :grad) && isapprox(got.grad, c.slope; rtol = 1e-5, atol = 1e-6)
        end
    else
        @test_skip false
    end
end
end

@testset "jax_source: arrays whose entries have a known type" begin
    J = ReactiveKernelsJAX
    A, F = AbstractArray, Float64
    flat, deep = Vector{Vector{F}}, Vector{Vector{Vector{F}}}
    for (given, T, disjoint) in ((deep, A{<:A{<:Number}}, true), (deep, A{<:A{<:Vector}}, false),
                                 (flat, A{<:A{<:Integer}}, true), (flat, A{<:A{<:Number}}, false),
                                 (Tuple{deep,Int}, Tuple{A{<:A{<:Number}},Int}, true),
                                 (Tuple{flat,flat}, Tuple{A{T},A{T}} where {T<:AbstractVector{<:Integer}}, true),
                                 (Tuple{flat,flat}, Tuple{A{T},A{T}} where {T<:AbstractVector}, false),
                                 (Union{flat,Int}, A{<:A{<:Integer}}, true), (Union{flat,Int}, Int, false),
                                 # Nothing is known of the entries, or they have no type.
                                 (AbstractVector, Vector{Union{}}, false),
                                 (flat, Union{A{E,1},A{E,2}} where {E<:AbstractVector}, false),
                                 (Vector{Union{}}, AbstractVector{Union{}}, false),
                                 # Another field leaves its entries open, or this one does.
                                 (Tuple{AbstractVector{<:Real},flat}, Tuple{Any,A{<:A{<:Integer}}}, true),
                                 (Tuple{AbstractVector{<:AbstractVector{F}},flat}, Tuple{A{<:A{<:Integer}},Any}, false),
                                 (Tuple{Tuple{deep,Int},F}, Tuple{Tuple{A{<:A{<:Number}},Int},F}, true),
                                 (Tuple{Tuple{AbstractVector{<:AbstractVector{F}},Int},F}, Tuple{Tuple{A{<:A{<:Integer}},Int},F}, false))
        S = J._jax_any_array(given)
        @test J._jax_no_common_value(S, T, given) == disjoint
        # Where the bound is all that is known, the value can be `Union{}[]`.
        @test !J._jax_no_common_value(S, T, S)
    end
    for (T, stated) in ((Vector{Vector{Float64}}, true), (AbstractVector{Float64}, true), (AbstractArray{Float64}, true),
                        (AbstractVecOrMat{Float64}, true), (Tuple{Vector{Float64},Int}, true), (Float64, true), (Real, true),
                        (@NamedTuple{a::Vector{Float64}}, true), (Vector{Union{}}, true),
                        (AbstractVector{<:Real}, false), (Vector{<:AbstractVector{Float64}}, false), (AbstractVector, false),
                        (Vector{AbstractVector{<:Real}}, false), (Vector{Any}, false), (Any, false), (nothing, false),
                        (Tuple{AbstractVector{<:Real},Int}, false), (Union{Vector{Float64},AbstractVector{<:Real}}, false),
                        (@NamedTuple{a::AbstractVector{<:Real}}, false))
        @test J._jax_states_entries(T) == stated
    end
    ctx = J.Context(J._JaxModule(), J._JaxScope(), nothing, @__MODULE__, Dict{Symbol,J.Operand}(), nothing)
    tested(S, T) = J.call(ctx, isa, [J.Operand("x", S), J.type_value(T)])
    identical(S, T) = J.call(ctx, ===, [J.call(ctx, typeof, [J.Operand("x", S)]), J.type_value(T)])
    for (declared, given, T) in ((AbstractVector{<:AbstractVector{Float64}}, Vector{Vector{Float64}}, AbstractVector{<:AbstractVector{Int}}),
                                 (AbstractVector{<:AbstractVector{Float64}}, Vector{Vector{Float64}}, Vector{Union{}}),
                                 (AbstractVector{<:AbstractVector{<:Number}}, Vector{Vector{Int}}, Vector{Union{}}),
                                 (AbstractVector{<:Real}, Vector{Int}, Vector{Union{}}))
        @test Union{}[] isa declared && Union{}[] isa T
        @test_throws "`isa` cannot be decided" tested(declared, T)
        @test tested(given, T).code == "False"
        isconcretetype(T) || continue
        @test_throws "cannot be decided" identical(declared, T)
        @test identical(given, T).code == "False"
    end
    K, have = JAXTypeIdentity, (:x, :indices, :y)
    # The module that keeps the types of its values also checks which method they select.
    ctx.mod.helper_names[:keeps_types] = true
    selected(S) = J.call(ctx, K.entries_kind, [J.Operand("x", S), J.Operand("s", Float64)])
    @test selected(flat) isa J.Operand
    @test_throws "which method of `entries_kind`" selected(AbstractVector{<:AbstractVector{Float64}})
    for data in ((:indices, :y), ())
        for k in (K.of_nested_kind, K.of_nested_test)
            rk_jax_test_cases([(; name = "$(length(indices)) cells of $(length(y))", kernel = k,
                                 args = (0.4, indices, y), have, data, want = :r, grad = true)
                                for (indices, y) in (([1, 2, 3], [0.1, 0.2]), (Int[], [0.3]), ([2], Float64[]))])
        end
        @test_throws "which method of `nested_storage`" jax_source(K.of_nested_storage; have, data, want = :r)
    end
    # A value of a branch has the type of one of its arms.
    arms(types...) = J._jax_with_origin(J.Operand("x", first(types)),
        (; authored_type_alternatives = types, previous = nothing, authored_direct_branch = false))
    whole = J.type_value(AbstractVector{<:AbstractVector{Int}})
    @test J.call(ctx, isa, [arms(flat, Vector{Vector{Float32}}), whole]).code == "False"
    @test_throws "`isa` cannot be decided" J.call(ctx, isa, [arms(flat, AbstractVector{<:AbstractVector{Float32}}), whole])
    # `types` settles the entries of an input whose declaration leaves them open, as `eltype` reads
    # them. Whether the input is a view or a `Vector` stays open.
    function check(k, args, have, types, grad)
        native = prepare(k; have, want = :r)(args...)
        sources = [jax_source(k; have, want = :r, types), jax_source(k; have, want = :r, types, data = have[2:end])]
        rk_jax_available() || return @test_skip false
        for got in rk_jax_evaluate_cases([(; src, args, grad = true, prepare = src === sources[2]) for src in sources])
            @test got.value ≈ native rtol = 1e-14
            @test got.grad ≈ grad rtol = 1e-14
        end
    end
    have, dense = (:x, :rows), (; rows = Vector{Float64})
    for f in (:kind, :test, :same), from in (:rows, :copied), rows in ([[1.0, 2.0], [3.0]], Vector{Float64}[])
        check(getfield(K, Symbol(:entries_, f, :_of_, from)), (0.4, rows), have, nothing, 3)
    end
    native = prepare(K.entries_same_of_declared; have, want = :r)
    @test (native(0.4, Union{}[]), native(0.4, Float64[])) == (0.8, 3 * 0.4)
    @test_throws "pass a concrete type with `types`" jax_source(K.entries_same_of_declared; have, want = :r)
    check(K.entries_same_of_declared, (0.4, Float64[]), have, dense, 3)
    nested = (; rows = flat)
    @test_throws "pass a concrete type with `types`" jax_source(K.entries_kind_of_nested; have, want = :r)
    for data in ((;), (; data = (:rows,)))
        @test_throws "which method of `entries_storage`" jax_source(K.entries_storage_of_declared; have, want = :r, types = dense, data...)
        @test_throws "which method of `entries_storage`" jax_source(K.entries_storage_of_nested; have, want = :r, types = nested, data...)
        @test jax_source(K.entries_kind_of_nested; have, want = :r, types = nested, data...) isa JAXSource
    end
    # An input with open entries leaves what is known of the others as it is.
    check(K.entries_beside_open, (0.4, [[1.0], [2.0, 3.0]], [0.5], [2.0]), (:x, :rows, :w, :v), (; w = Vector{Float64}),
          3 * 0.5 + 3 + 2 * 0.4)
end

# `eltype` of `AbstractVector{<:AbstractVector{Float64}}` is `Any`, but its entries have one dimension.
@testset "jax_source: rows declared by a bound on their type" begin
    K, F = JAXTypeIdentity, Vector{Float64}
    case(k, rows, data...; types = Vector{F}, grad = true) =
        (; name = "$(k === K.rows_of_reals ? "reals " : "")$rows $data", kernel = k, args = (0.3, rows), have = (:x, :rows),
           data, want = :r, grad, types = (; rows = types))
    some = ([[1.0, 2.0], [3.0]], [[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], Float64[]])
    groups = ([[[1.0, 2.0], [3.0]], [[4.0]]], [[[1.0], Float64[]], F[]], Vector{F}[])
    rk_jax_test_cases([[case(k, rows, data...) for k in (K.rows_by_bound, K.rows_of_reals) for rows in some for data in ((), (:rows,))];
                       [case(K.groups_by_bound, rows, :rows; types = Vector{Vector{F}}) for rows in groups];
                       # No rows, then entries of another type and rows of another number of dimensions.
                       case(K.rows_by_bound, F[], :rows); case(K.rows_by_bound, [[1, 2], [3]]; grad = false);
                       case(K.rows_by_bound, [1.0, 2.0], :rows; grad = false);
                       case(K.rows_by_bound, [[[1.0, 2.0]]], :rows; grad = false);
                       case(K.groups_by_bound, [[1.0, 2.0]], :rows; types = Vector{Vector{F}}, grad = false)])
    @test_throws "checking authored array rank" jax_source(K.rows_of_any_rank; have = (:x, :rows), want = :r, types = (; rows = Vector{F}))
end

@testset "jax_source: division and rounding in each mode" begin
    K, modes = JAXTypeIdentity, (:RoundToZero, :RoundDown, :RoundUp, :RoundNearest)
    case(k, args; have = (:c, :d), data = (), grad = false) =
        (; name = "$args", kernel = k, args, have, data, want = :r, grad)
    rk_jax_test_cases([[case(getfield(K, Symbol(:single_, name, :_, mode)), args) for mode in modes
                        for (name, all) in ((:i64, ((7.5f0, 2), (-7.5f0, 2), (7.5f0, -2), (0.0f0, 3), (1.0f20, 4), (Inf32, 2), (7.5f0, 0))),
                                            (:i32, ((7.5f0, 2), (-7.5f0, 2))),
                                            (:f32, ((7.5f0, 2.0f0), (-7.5f0, 2.5f0))),
                                            (:of_i32, ((-7, 2.5f0),))) for args in all];
                       # The rounded factor has no slope.
                       [case(getfield(K, Symbol(:rounded_, T, :_, mode)), (T(x),); have = (:c,),
                             grad = Float64(round(T(x), getfield(Base, mode))))
                        for mode in modes for T in (Float64, Float32) for x in (2.75, -2.75, 2.5, -0.25)];
                       case(K.prepared_division, (1.5, -7.5f0, 2); have = (:a, :c, :d), data = (:c, :d), grad = -3.0)])
end

# `x / y` of the first three is rounded to a whole number that the exact quotient only comes close to.
@testset "jax_source: quotients and remainders of floats are exact" begin
    K, modes = JAXTypeIdentity, (:RoundToZero, :RoundDown, :RoundUp, :RoundNearest)
    case(k, args; have = (:c, :d), data = (), grad = false) =
        (; name = "$args", kernel = k, args, have, data, want = :r, grad)
    pairs = ((3.0, 0.3), (-7.5, 0.1), (-7.0, 0.1), (1.5e16, 2.9999999999999996), (5.0, 2.0), (-7.0, 2.0), (3.0, -3.0), (0.0, 2.0),
             (1.0, Inf), (-1.0, Inf), (1.0, -Inf), (Inf, 2.0), (1.0, 0.0), (1.0, NaN), (1.7e308, 1.0e308))
    singles = ((0.3f0, 0.1f0), (16777216.0f0, 3.0f0), (-7.0f0, 2.0f0), (-1.0f0, Inf32))
    rk_jax_test_cases([[case(getfield(K, Symbol(:quotient_, T, :_, mode)), (d, c); have = (:d, :c))
                        for mode in modes for (T, all) in ((Float64, pairs), (Float32, singles)) for (c, d) in all];
                       [case(getfield(K, Symbol(:remainder_, T, :_, mode)), args; grad = isfinite(rem(args...)) && 1.0)
                        for mode in modes for (T, all) in ((Float64, pairs), (Float32, singles)) for args in all];
                       [case(getfield(K, Symbol(:remainder_by_, Float64, :_, mode)), (d, c); have = (:d, :c), grad = true)
                        for mode in modes for (c, d) in ((7.6, 2.0), (-7.6, 2.0), (7.6, -2.0), (0.7, 2.0), (1.3, 2.0))];
                       [case(K.raised_by_float, (3, 0.3)), case(K.modulo, (-1.0, Inf)), case(K.modulo, (-1.0, 0.3)),
                        case(K.quotients, ([3.0, -7.5, -7.0], [0.3, 0.1, 2.0])), case(K.whole_remainder, (7, 2)),
                        case(K.whole_remainder, (-9007199254740993, 4)),
                        case(K.known_remainder, (3.0,); have = (:c,), grad = 6.0),
                        case(K.known_modulo, (3.0,); have = (:c,), grad = mod(-1.5, Inf) < 0 ? 1.0 : 6.0),
                        case(K.known_single, (3.0f0,); have = (:c,), grad = -0.5),
                        case(K.prepared_remainder, (1.5, -7.5, 0.1); have = (:a, :c, :d), data = (:c, :d), grad = true)]])
end
