# `jax_source` runs an input check (`input_check!`) where the native cut does:
# as soon as its arguments are known, so before the input it checks is read. It
# ran them after every other statement, and an input of a wrong length was
# refused by the first read past its end, with a message that names neither the
# input nor its size (snag `jax-input-check-feb452e9`).
module JAXInputCheckTests
import ReactiveKernelsJAX
using ReactiveKernels, Test
const RK = ReactiveKernels

isdefined(@__MODULE__, :rk_jax_available) || include(joinpath(@__DIR__, "jax_python.jl"))

for name in (:x, :y)
    check, message = Symbol(:jax_input_size_, name), "$name must have n entries"
    @eval $check(v, n) = (length(v) == n || throw(DimensionMismatch($message)); nothing)
    @eval function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context, ::typeof($check), args::Vector{ReactiveKernelsJAX.Operand})
        v, n = args
        same = ReactiveKernelsJAX.call(ctx, ==, [ReactiveKernelsJAX.call(ctx, length, [v]), n])
        ReactiveKernelsJAX.call(ctx, RK._runtime_check, [same, ReactiveKernelsJAX.Operand(repr($message), DimensionMismatch)])
    end
end

@kernel jax_input_tail(x::Vector{Float64}, n::Int64) = begin
    rest = x[3:n]
    total::Float64 = sum(rest)
    scaled::Float64 = 2.0 * total
end
RK.input_check!(jax_input_tail, :x, jax_input_size_x, :x, :n)

# The size is computed by the kernel, from data.
@kernel jax_input_computed(x::Vector{Float64}, m::Int64) = begin
    n::Int64 = m + 1
    rest = x[2:n]
    total::Float64 = sum(rest)
    scaled::Float64 = 2.0 * total
end
RK.input_check!(jax_input_computed, :x, jax_input_size_x, :x, :n)

# Only the check needs n, supplied directly or computed from m. Request each
# result separately so another entry cannot keep the check's argument alive.
@kernel jax_input_prepared(x::Vector{Float64}, y::Vector{Float64}, m::Int64) = begin
    n::Int64 = m + 1
    simple = x[1] + sum(y)
    values = plate(y) do yi
        yi > 0 ? x[1] + yi : x[1] - yi
    end
    total = sum(values)
    terms = plate(y) do yi
        weight = exp(yi)
        weight * x[1]
    end
    weighted = sum(terms)
    return n, simple, total, weighted
end
RK.input_check!(jax_input_prepared, :x, jax_input_size_x, :x, :n)

# `total_x` does not read `y` and has no check of it. `both` checks `y` first.
@kernel jax_input_pair(x::Vector{Float64}, y::Vector{Float64}, n::Int64) = begin
    head = x[1:n]
    total_x::Float64 = sum(head)
    rest = y[2:n]
    total_y::Float64 = sum(rest)
    both::Float64 = total_x + total_y
end
RK.input_check!(jax_input_pair, :y, jax_input_size_y, :y, :n)
RK.input_check!(jax_input_pair, :x, jax_input_size_x, :x, :n)

# Two entries whose own statements make the same index check.
@kernel jax_input_reads(x::Vector{Float64}, k::Int64) = begin
    above::Float64 = x[k] + 1.0
    double::Float64 = x[k] * 2.0
end

const _CALLS_DRIVER = """
import importlib.util, sys
import jax
import numpy as np
spec = importlib.util.spec_from_file_location("rk_module", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
for name, args in eval(open(sys.argv[2]).read()):
    try:
        # A failed check reaches the caller once its callback has run.
        value = jax.block_until_ready(getattr(module, name)(*args))
        jax.effects_barrier()
        print("value", float(value))
    except Exception as e:
        print("error", " ".join(str(e).split()))
"""
# What each call `(entry, args)` of the module gives: its value, or its error's message.
function jax_input_calls(src, calls)
    dir = mktempdir()
    write(joinpath(dir, "driver.py"), _CALLS_DRIVER)
    write(joinpath(dir, "rk_module.py"), src)
    write(joinpath(dir, "calls.py"), "[" * join(("(" * repr(String(name)) * ", " *
        _rk_py_input(args) * ")" for (name, args) in calls), ", ") * "]")
    map(readlines(`$RK_JAX_PYTHON $dir/driver.py $dir/rk_module.py $dir/calls.py`)) do line
        kind, rest = split(line, ' '; limit = 2)
        kind == "value" ? parse(Float64, rest) : String(rest)
    end
end
jax_input_agrees(native, actual) = false
jax_input_agrees(native::Float64, actual::Float64) = actual ≈ native
jax_input_agrees(native::String, actual::String) = occursin(native, actual)
# Every entry gives the native value, or fails with the native message.
function jax_input_test(kernel, have, functions, inputs; regions = ReactiveKernelsJAX.SourceRegion[])
    src = jax_source(kernel; have, functions, source_regions = regions)
    if !rk_jax_available()
        @test_skip "JAX is needed (RK_JAX_PYTHON)"
        return src
    end
    calls = [(name, args) for name in keys(functions) for args in inputs]
    for ((name, args), actual) in zip(calls, jax_input_calls(src, calls))
        native = try
            prepare(kernel; have, want = functions[name])(args...)
        catch e
            e isa DimensionMismatch || rethrow()
            e.msg
        end
        @testset "$name$args" begin
            @test jax_input_agrees(native, actual)
        end
    end
    src
end
at(text, src) = first(something(findfirst(text, src.text), typemax(Int):typemax(Int)))

@testset "jax_source: an input check comes before the reads of its input" begin
    x = collect(1.0:5.0)
    single, joint = (total = :total,), (total = :total, scaled = :scaled)
    region = ReactiveKernelsJAX.SourceRegion(:tail_sum, [:x, :n], [:total], Dict(:total => :value), "The tail's sum.")
    @testset "size given: $(keys(functions)), $(length(regions)) regions" for functions in (single, joint),
            regions in (ReactiveKernelsJAX.SourceRegion[], [region])
        src = jax_input_test(jax_input_tail, (:x, :n), functions, [(x[1:3], 5), (x, 5), (x, 4)]; regions)
        @test count("x must have n entries", src.text) == 1
        isempty(regions) && @test at("x must have n entries", src) < at("range exceeds array bounds", src)
    end
    @testset "size computed: $(keys(functions))" for functions in (single, joint)
        jax_input_test(jax_input_computed, (:x, :m), functions, [(x[1:3], 4), (x, 4), (x, 3)])
    end
    @testset "entries with other checks" begin
        functions = (total_x = :total_x, total_y = :total_y, both = :both)
        inputs = [(a, b, 4) for a in (x[1:3], x[1:4], x) for b in (x[1:3], x[1:4], x)]
        src = jax_input_test(jax_input_pair, (:x, :y, :n), functions, inputs)
        @test all(count("$name must have n entries", src.text) == 1 for name in (:x, :y))
    end
end

@testset "jax_source: prepare_data keeps a size used only by an input check" begin
    x, y = [2.0], [1.0, -2.0]
    cases = NamedTuple[]
    @testset "prepare $port for $want" for (port, valid) in ((:n, 1), (:m, 0)),
            want in (:simple, :total, :weighted)
        have = (:x, :y, port)
        src = jax_source(jax_input_prepared; have, want, data = (:y, port))
        @test haskey(src.prepared, :n)
        @test !haskey(src.prepared, :m)
        @test haskey(src.prepared, :values_lane_order) == (want === :total)
        @test haskey(src.prepared, :weight) == (want === :weighted)
        @test count("x must have n entries", src.text) == 1
        native = prepare(jax_input_prepared; have, want)
        @test_throws DimensionMismatch native(x, y, valid + 1)
        push!(cases, (; port, want, src, args = (x, y, valid), prepare = true, grad = true,
                       value = native(x, y, valid),
                       slope = rk_fd_gradient(u -> native(u, y, valid), x)))
        push!(cases, (; port, want, src, args = (x, y, valid + 1), prepare = true, grad = false))
    end
    if rk_jax_available()
        results = rk_jax_evaluate_cases(cases)
        @testset "$(c.want) with $(c.port) = $(last(c.args))" for (c, got) in zip(cases, results)
            if c.grad
                @test got.value ≈ c.value
                @test got.grad ≈ c.slope rtol = 1e-5
            else
                @test occursin("x must have n entries", get(got, :error, ""))
            end
        end
    else
        @test_skip "JAX is needed (RK_JAX_PYTHON)"
    end
end

@testset "jax_source: a check in one entry's statements does not stand for another's" begin
    src = jax_source(jax_input_reads; have = (:x, :k), functions = (above = :above, double = :double))
    if rk_jax_available()
        x = [1.0, 2.0, 3.0]
        above, outside_above, double, outside_double =
            jax_input_calls(src, [(f, (x, k)) for f in (:above, :double) for k in (2, 4)])
        @test (above, double) == (3.0, 4.0)
        @test jax_input_agrees("BoundsError: index outside array axis 1", outside_above)
        @test jax_input_agrees("BoundsError: index outside array axis 1", outside_double)
    else
        @test_skip "JAX is needed (RK_JAX_PYTHON)"
    end
end
end
