# `jax_source` runs an input check (`input_check!`) where the native cut does:
# as soon as its arguments are known, so before the input it checks is read. It
# ran them after every other statement, and an input of a wrong length was
# refused by the first read past its end, with a message that names neither the
# input nor its size (snag `jax-input-check-feb452e9`).
module JAXInputCheckTests
import ReactiveKernelsJAX
import Enzyme
using DifferentiationInterface: AutoEnzyme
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

# `total` reads `x` through its sum alone, so with `x` as data only `prepare_data`
# reads it. `scaled` reads `x` in the function too, and `other` not at all.
@kernel jax_input_split(x::Vector{Float64}, m::Int64, c::Float64) = begin
    n::Int64 = m + 1
    s::Float64 = sum(x)
    total::Float64 = s * c
    scaled::Float64 = sum(x .* c)
    other::Float64 = 2.0 * c
end
RK.input_check!(jax_input_split, :x, jax_input_size_x, :x, :n)

# The kernel sets the size itself, and only the check reads it.
@kernel jax_input_fixed(x::Vector{Float64}, y::Vector{Float64}, c::Float64) = begin
    n::Int64 = 3
    total::Float64 = sum(x) * c + sum(y)
end
RK.input_check!(jax_input_fixed, :x, jax_input_size_x, :x, :n)

# The passes that make one operation of a gathered row sum, or read one plate cell,
# build the function's plan again.
@kernel jax_input_gathered(x::Vector{Float64}, n::Int64, W::Matrix{Float64}, rows::Vector{Int64}, U::Matrix{Float64}) = begin
    s::Float64 = sum(x)
    linear = vec(sum(W[rows, :] .* U; dims = 2))
    total::Float64 = s * sum(linear)
end
RK.input_check!(jax_input_gathered, :x, jax_input_size_x, :x, :n)
@kernel jax_input_cells(x::Vector{Float64}, n::Int64, y::Vector{Float64}) = begin
    s::Float64 = sum(x)
    shifted = y .+ 1.0
    entries = plate(shifted) do v
        s * exp(v)
    end
end
RK.input_check!(jax_input_cells, :x, jax_input_size_x, :x, :n)
const jax_input_one_cell = plate_cell(jax_input_cells, :entries; index = :row, name = :selected)

# A check whose translation runs in JAX alone, and one without a translation.
jax_input_device(v, n) = (length(v) == n || throw(DimensionMismatch("x must have n entries")); nothing)
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context, ::typeof(jax_input_device), args::Vector{ReactiveKernelsJAX.Operand})
    v, n = args
    same = ReactiveKernelsJAX.Operand("jax.lax.eq(jnp.shape(" * v.code * ")[0], " * n.code * ")", Bool)
    ReactiveKernelsJAX.call(ctx, RK._runtime_check, [same, ReactiveKernelsJAX.Operand(repr("x must have n entries"), DimensionMismatch)])
end
jax_input_untranslated(v, n) = (ccall(:jl_array_len, Csize_t, (Any,), v) == n || throw(DimensionMismatch("x must have n entries")); nothing)
for (name, check) in ((:jax_input_split_device, :jax_input_device), (:jax_input_split_untranslated, :jax_input_untranslated))
    @eval begin
        @kernel $name(x::Vector{Float64}, n::Int64, c::Float64) = begin
            s::Float64 = sum(x)
            total::Float64 = s * c
            other::Float64 = 2.0 * c
        end
        RK.input_check!($name, :x, $check, :x, :n)
    end
end

# Two entries whose own statements make the same index check.
@kernel jax_input_reads(x::Vector{Float64}, k::Int64) = begin
    above::Float64 = x[k] + 1.0
    double::Float64 = x[k] * 2.0
end

const _CALLS_DRIVER = """
import importlib.util, sys
import jax
import numpy as np
modules = {}
for path, name, args, data in eval(open(sys.argv[1]).read()):
    try:
        if path not in modules:
            spec = importlib.util.spec_from_file_location("rk_module_%d" % len(modules), path)
            modules[path] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(modules[path])
        module = modules[path]
        prepared = {} if data is None else module.prepare_data(**data)
        # A failed check reaches the caller once its callback has run.
        value = jax.block_until_ready(getattr(module, name)(*args, **prepared))
        jax.effects_barrier()
        print("value", float(np.sum(value)))
    except Exception as e:
        print("error", " ".join(str(e).split()))
"""
# What each call `(src, entry, args, data)` gives: its value, summed if it is a vector, or
# its error's message.
# `data` are the arguments of the module's `prepare_data` by name, if it has one.
function jax_input_calls(calls)
    dir = mktempdir()
    write(joinpath(dir, "driver.py"), _CALLS_DRIVER)
    paths = IdDict{Any,String}()
    lines = map(calls) do (src, name, args, data)
        path = get!(paths, src) do
            file = joinpath(dir, "rk_module_$(length(paths)).py")
            write(file, src)
            file
        end
        "(" * join((repr(path), repr(String(name)), _rk_py_input(args),
                    data === nothing ? "None" : _rk_py_input(data)), ", ") * ")"
    end
    write(joinpath(dir, "calls.py"), "[" * join(lines, ", ") * "]")
    map(readlines(`$RK_JAX_PYTHON $dir/driver.py $dir/calls.py`)) do line
        kind, rest = split(line, ' '; limit = 2)
        kind == "value" ? parse(Float64, rest) : String(rest)
    end
end
jax_input_calls(src, calls) = jax_input_calls([(src, name, args, nothing) for (name, args) in calls])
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

# A derivative call splits its own plan inside the outer split. In the first
# kernel the sum already accounts for n, but the live check still needs n.
# In the second, only the check reads n, whether prepared or computed live.
@kernel checked_score(x::Vector{Float64}, n::Int64, y::Vector{Float64}) = begin
    s::Float64 = sum(y) + n
    total::Float64 = x[1] * s
end
RK.input_check!(checked_score, :x, jax_input_size_x, :x, :n)
const score_gradient = ad_value_and_gradient_kernel(checked_score, AutoEnzyme(); active = :x, want = :total)
@kernel nested_score(x::Vector{Float64}, n::Int64, y::Vector{Float64}) = begin
    value, slope = score_gradient(x, n, y)
end

@kernel checked_sum(x::Vector{Float64}, m::Int64, y::Vector{Float64}) = begin
    n::Int64 = m + 1
    s::Float64 = sum(y)
    total::Float64 = sum(x) * s
end
RK.input_check!(checked_sum, :x, jax_input_size_x, :x, :n)
const sum_gradient = ad_value_and_gradient_kernel(checked_sum, AutoEnzyme(); active = :x, want = :total)
@kernel nested_sum(x::Vector{Float64}, m::Int64, y::Vector{Float64}) = begin
    value, slope = sum_gradient(x, m, y)
end

@testset "jax_source: a nested derivative keeps the arguments of its primal's input check" begin
    cases = NamedTuple[]
    want = (:value, :slope)
    for (spec, primal, size, offset) in ((nested_score, checked_score, :n, 0), (nested_sum, checked_sum, :m, 1))
        native = prepare(primal; want = :total)
        src = jax_source(spec; want, data = (size, :y))
        @test haskey(src.prepared, :n)
        @test !haskey(src.prepared, :m)
        @test !haskey(src.prepared, :y)
        for data in (nothing, (:y,), (size, :y))
            module_src = data === nothing ? jax_source(spec; want) :
                         data == (:y,) ? jax_source(spec; want, data) : src
            @test count("x must have n entries", module_src.text) == 1
        end
        for (x, y) in (([2.0], [3.0]), (collect(1.0:8.0), Float64[]), (Float64[], [3.0]))
            isempty(x) && spec === nested_score && continue
            n = length(x) - offset
            @test_throws DimensionMismatch native(x, n + 1, y)
            slope = spec === nested_score ? [sum(y) + n; zeros(length(x) - 1)] : fill(sum(y), length(x))
            push!(cases, (; src, args = (x, n, y), prepare = true, grad = false, value = native(x, n, y), slope))
            push!(cases, (; src, args = (x, n + 1, y), prepare = true, grad = false))
        end
    end
    if rk_jax_available()
        for (c, got) in zip(cases, rk_jax_evaluate_cases(cases))
            if haskey(c, :value)
                @test got.value[1] ≈ c.value
                @test got.value[2] == c.slope
            else
                @test occursin("x must have n entries", get(got, :error, ""))
            end
        end
    else
        @test_skip "JAX is needed (RK_JAX_PYTHON)"
    end
end

# The functions of a module whose text holds the check of `x`.
jax_input_checked(src) = [m[1] for m in eachmatch(r"(?ms)^def (\w+)\(.*?(?=^def |\z)", src.text)
                          if occursin("x must have n entries", m.match)]

@testset "jax_source: a check of data runs in prepare_data, or in the function that has its size" begin
    names, natives, calls = String[], Any[], Any[]
    good, bad = collect(1.0:3.0), collect(1.0:4.0)
    function add!(name, src, kernel, have, want, data, given)
        native = try
            prepare(kernel; have, want)(given...)
        catch e
            e isa DimensionMismatch || rethrow()
            e.msg
        end
        push!(names, name)
        push!(natives, native)
        inputs = NamedTuple{have}(given)
        push!(calls, (src, "kernel", Tuple(inputs[h] for h in have if !(h in data)),
                      NamedTuple{Tuple(h for h in have if h in data)}(inputs)))
    end
    @testset "$want of $size, data $data" for want in (:total, :scaled), (size, value) in ((:n, 3), (:m, 2)),
            data in ((:x,), (:x, size), (size,))
        have = (:x, size, :c)
        src = jax_source(jax_input_split; have, want, data)
        # The first function that knows both the array and its size.
        @test jax_input_checked(src) == [length(data) == 2 ? "prepare_data" : "kernel"]
        # `x` crosses to a function that only checks it. A size does not cross without a use.
        @test haskey(src.prepared, :x) == (:x in data && (want === :scaled || length(data) == 1))
        @test haskey(src.prepared, :n) == (data == (size,))
        for x in (good, bad)
            add!("$want of $size, data $data, $(length(x)) entries", src, jax_input_split, have, want, data, (x, value, 2.0))
        end
    end
    @testset "a size the kernel sets, data $data" for data in ((:x,), (:y,), (:x, :y))
        have = (:x, :y, :c)
        src = jax_source(jax_input_fixed; have, want = :total, data)
        @test jax_input_checked(src) == [:x in data ? "prepare_data" : "kernel"]
        for x in (good, bad)
            add!("a size the kernel sets, data $data, $(length(x)) entries", src, jax_input_fixed, have, :total, data, (x, [5.0], 2.0))
        end
    end
    @testset "a plan built again for $want, data $data" for (kernel, want, inputs) in
            ((jax_input_gathered, :total, (W = [0.1 0.2; 0.3 0.4], rows = [2, 1, 2], U = [1.0 2.0; 3.0 4.0; 5.0 6.0])),
             (jax_input_one_cell, :selected, (y = [0.1, -0.2], row = 2))), data in ((:x,), (:x, :n))
        have = (:x, :n, keys(inputs)...)
        src = jax_source(kernel; have, want, data, types = (; row = Int64))
        @test jax_input_checked(src) == [:n in data ? "prepare_data" : "kernel"]
        for x in (good, bad)
            add!("a plan built again for $want, data $data, $(length(x)) entries", src, kernel, have, want, data, (x, 3, inputs...))
        end
    end
    @testset "a value that only the caller reads" begin
        exported(kernel, want) = jax_source(kernel; have = (:x, :n, :c), want, data = (:x, :n), keep = (:s,))
        @test jax_input_checked(exported(jax_input_split, :other)) == ["prepare_data"]
        # `total` runs the check that `prepare_data` cannot run. `other` does not read `x`.
        @test jax_input_checked(exported(jax_input_split_device, :total)) == ["kernel"]
        @test_throws "no function that reads" exported(jax_input_split_device, :other)
    end
    @testset "a translation for JAX alone" begin
        have = (:x, :n, :c)
        src = jax_source(jax_input_split_device; have, want = :total, data = (:x, :n))
        @test jax_input_checked(src) == ["kernel"]
        for x in (good, bad)
            add!("a translation for JAX alone, $(length(x)) entries", src, jax_input_split_device, have, :total, (:x, :n), (x, 3, 2.0))
        end
        for data in (nothing, (:x,), (:x, :n))
            @test_throws JAXEmissionError jax_source(jax_input_split_untranslated; have, want = :total, data)
        end
    end
    if rk_jax_available()
        @testset "$name" for (name, native, actual) in zip(names, natives, jax_input_calls(calls))
            @test jax_input_agrees(native, actual)
        end
    else
        @test_skip "JAX is needed (RK_JAX_PYTHON)"
    end
end

@testset "jax_source: a function that does not read the data does not check it" begin
    functions = (total = :total, other = :other)
    src = jax_source(jax_input_split; have = (:x, :n, :c), functions, data = (:x,))
    @test count("x must have n entries", src.text) == 1
    if rk_jax_available()
        x = collect(1.0:4.0)
        total, wrong, other = jax_input_calls([(src, name, (n, 2.0), (; x)) for (name, n) in
                                               ((:total, 4), (:total, 3), (:other, 3))])
        @test (total, other) == (20.0, 4.0)
        @test jax_input_agrees("x must have n entries", wrong)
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

# A called kernel checks what each call gives it, in the cells of a plate or the steps of
# a scan too, and `prepare_data` runs the check if it has all that the check reads.
include(joinpath(@__DIR__, "..", "..", "ReactiveKernels", "test", "fixtures", "called_input_checks.jl"))
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context, ::typeof(CalledInputChecks.called_length), args::Vector{ReactiveKernelsJAX.Operand})
    X, n = args
    same = ReactiveKernelsJAX.call(ctx, ==, [ReactiveKernelsJAX.call(ctx, length, [X]), n])
    ReactiveKernelsJAX.call(ctx, RK._runtime_check, [same, ReactiveKernelsJAX.Operand(repr("X must have n entries"), DimensionMismatch)])
end
@testset "jax_source: every call of a kernel runs its input checks" begin
    (; X, n, ts) = CalledInputChecks.data
    calls, expected = Any[], Pair{String,Any}[]
    refused = "X must have n entries"
    for (name, (spec, y)) in pairs(CalledInputChecks.kernels), data in (nothing, (:X,), (:X, :n))
        data === nothing || name in (:straight, :cells, :cell_value, :carried) || continue
        src = jax_source(spec; functions = (; y = :y), data)
        inputs = Any[(X, n, ts) => sum(y), (X, n + 6, ts) => refused, ([X; 4.0], n, ts) => refused]
        name in keys(CalledInputChecks.in_cells) && push!(inputs, (X, n + 6, Float64[]) => 0.0)
        for (values, result) in inputs
            given = NamedTuple{(:X, :n, :ts)}(values)
            live = data === nothing ? values : Tuple(given[k] for k in keys(given) if !(k in data))
            push!(calls, (src, :y, live, data === nothing ? nothing : given[data]))
            push!(expected, "$name, data $data, $(length(values[1])) entries, size $(values[2]), $(length(values[3])) cells" => result)
        end
    end
    if rk_jax_available()
        @testset "$name" for ((name, result), actual) in zip(expected, jax_input_calls(calls))
            @test jax_input_agrees(result, actual)
        end
    else
        @test_skip "JAX is needed (RK_JAX_PYTHON)"
    end
end
end
