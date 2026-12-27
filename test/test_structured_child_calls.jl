module StructuredChildCallTests

using ReactiveKernels, ReactiveKernelsCpp, Test, Enzyme, Libdl
import Statistics
import ReactiveKernelsJS
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

@kernel pair(x, y) = begin
    result = 10x + y
end

@kernel pair_object(x::Float64) = begin
    value(y::Float64)::Float64 = 10x + y
end

@kernel swapped(x::Float64, y::Float64, count::Int64) = begin
    result = begin
        for i in 1:count
            a = y
            b = x
            x = a
            y = b
        end
        pair(x, y)
    end
end

@kernel snapshots(x::Float64, y::Float64, count::Int64) = begin
    result = begin
        before = pair(x, y)
        for i in 1:count
            a = y
            b = x
            x = a
            y = b
        end
        after = StructuredChildCallTests.pair(x + 1.0, y)
        before + after
    end
end

@kernel endpoint_swapped(x::Float64, y::Float64, count::Int64) = begin
    result = begin
        i = 0
        while i < count
            a = y
            b = x
            x = a
            y = b
            i += 1
        end
        pair_object(x).value(y)
    end
end

@kernel assigned(x::Float64, y::Float64, count::Int64) = begin
    result = begin
        x = x + count
        local_y = y + x
        pair(x, local_y)
    end
end

@kernel positive(x) = begin
    result = log(x)
end

@kernel guarded(x::Float64, y::Float64, count::Int64) = begin
    result = begin
        for i in 1:count
            a = y
            b = x
            x = a
            y = b
        end
        x > 0 ? positive(x) : y
    end
end

# The outer block of a plate declares graph recipes. Its local recipe blocks
# still execute in order, and both use the same child-call pass.
@kernel plated(xs::Vector{Float64}, y::Float64, count::Int64) = begin
    values = plate(xs) do x
        first = pair(x, y)
        second = swapped(x, y, count)
        first + second
    end
    result = sum(values)
end

swap_reference(x, y, count) = isodd(max(count, 0)) ? 10y + x : 10x + y
const CASES = (
    (:swapped, swapped, swap_reference),
    (:snapshots, snapshots, (x, y, n) -> 10x + y + swap_reference(x, y, n) + 10),
    (:endpoint_swapped, endpoint_swapped, swap_reference),
    (:assigned, assigned, (x, y, n) -> 11(x + n) + y),
    (:guarded, guarded, (x, y, n) -> begin
        a, b = isodd(max(n, 0)) ? (y, x) : (x, y)
        a > 0 ? log(a) : b
    end),
)
const POINTS = [(x, y, n) for (x, y) in ((1.0, 2.0), (-3.0, 4.0)),
                            n in (-1, 0, 1, 2, 5, 64)] |> vec

@testset "structured recipes call children at the authored position" begin
    for (name, spec, reference) in CASES
        k = prepare(spec; want=:result)
        for (x, y, n) in POINTS
            @test @inferred(k(x, y, n)) == reference(x, y, n)
        end
    end
    k = prepare(swapped; want=:result)
    @test [k(1.0, 2.0, n) for n in 0:4] == [12.0, 21.0, 12.0, 21.0, 12.0]
    for n in (0, 1, 2, 65)
        expected = isodd(n) ? (1.0, 10.0, nothing) : (10.0, 1.0, nothing)
        @test only(Enzyme.autodiff(Enzyme.Reverse, k, Enzyme.Active,
            Enzyme.Active(1.0), Enzyme.Active(2.0), Enzyme.Const(n))) == expected
    end
    cells = prepare(plated; want=:result)
    for xs in (Float64[], [1.0], [1.0, 2.0, 3.0]), n in (0, 1, 4)
        @test cells(xs, 2.0, n) == sum(x -> 10x + 2 + swap_reference(x, 2.0, n), xs; init=0.0)
    end
end

@testset "C++ structured child-call values" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed"
    else
        for runtime in (:exceptions, :portable)
            source = join(cpp_source(spec; want=:result, name, runtime) for (name, spec, _) in CASES)
            mktempdir() do dir
                file = joinpath(dir, "children.cpp")
                library = joinpath(dir, "children." * Libdl.dlext)
                write(file, source)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    for (name, _, reference) in CASES
                        fn = Libdl.dlsym(handle, name)
                        for (x, y, n) in POINTS
                            out = Ref(NaN)
                            value = if runtime === :portable
                                @test ccall(fn, Cint, (Cdouble, Cdouble, Int64, Ref{Cdouble}), x, y, n, out) == 0
                                out[]
                            else
                                ccall(fn, Cdouble, (Cdouble, Cdouble, Int64), x, y, n)
                            end
                            @test value ≈ reference(x, y, n)
                        end
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

@testset "JavaScript structured child-call values" begin
    for (_, spec, reference) in CASES
        source = ReactiveKernels.js_source(spec; want=:result)
        if ReactiveKernelsJS.default_node() === nothing
            @test_skip "Node is needed"
        else
            for (p, result) in zip(POINTS, ReactiveKernels.js_run(source, :kernel, POINTS))
                @test result.error === nothing
                @test result.value ≈ reference(p...)
            end
        end
    end
end

@testset "JAX structured child-call values and retained loops" begin
    mktempdir() do dir
        for (name, spec, reference) in CASES
            source = jax_source(spec; want=:result)
            write(joinpath(dir, "$name.py"), source)
        end
        if !rk_jax_available()
            @test_skip "RK_JAX_PYTHON is needed"
        else
            write(joinpath(dir, "check.py"), raw"""
import importlib
import jax
import jax.numpy as jnp
import numpy as np

def reference(x, y, n):
    return 10*y+x if max(n, 0) % 2 else 10*x+y

for name in ('swapped', 'snapshots', 'endpoint_swapped', 'assigned', 'guarded'):
    f = jax.jit(importlib.import_module(name).kernel)
    for x, y in ((1., 2.), (-3., 4.)):
        for n in (-1, 0, 1, 2, 5, 64):
            a, b = (y, x) if max(n, 0) % 2 else (x, y)
            expected = (10*x+y+reference(x,y,n)+10 if name == 'snapshots' else
                        11*(x+n)+y if name == 'assigned' else
                        (np.log(a) if a > 0 else b) if name == 'guarded' else
                        reference(x,y,n))
            np.testing.assert_allclose(f(jnp.array(x), jnp.array(y), jnp.array(n)), expected)
    if name == 'swapped':
        sizes = []
        for n in (0, 1, 64):
            trace = str(jax.make_jaxpr(f)(jnp.array(1.), jnp.array(2.), jnp.array(n)))
            assert 'while[' in trace or 'scan[' in trace, trace
            sizes.append(len(trace))
            gradient = jax.jacfwd(lambda xy: f(xy[0], xy[1], jnp.array(n)))(jnp.array([1., 2.]))
            np.testing.assert_array_equal(gradient, [1., 10.] if n % 2 else [10., 1.])
        assert len(set(sizes)) == 1, sizes
print('structured child-call JAX parity and runtime iteration passed')
""")
            @test rk_jax_passes(`$(joinpath(dir, "check.py"))`)
        end
    end
end

# A child without HAVE ports called with no arguments (`nullary()`) is its
# value wherever a body calls it, as a straight-line recipe splices it.
# Outside a kernel body, `spec()` is the `extract` graph view. A lazy arm, loop
# or closure used to keep that view: the native kernel returned a `KernelSpec`
# or failed on one, `cpp_source` evaluated the child and `jax_source` refused
# it (snag a-kernel-body-th-07868907).
@traceable nullary_offset(x) = x + 2.5
@kernel nullary() = begin
    offset = nullary_offset(0.0)
end
# A child holding a plate is prepared once and applied, not inlined.
@kernel nullary_cells() = begin
    total = sum(plate(1:3) do i
        0.5 * i
    end)
end
@kernel nullary_straight(x::Float64, y::Float64, count::Int64) = begin
    result = x * nullary() + y
end
@kernel nullary_arm(x::Float64, y::Float64, count::Int64) = begin
    result = x > 0 ? x * nullary() : y
end
@kernel nullary_loop(x::Float64, y::Float64, count::Int64) = begin
    result = begin
        total = y
        for i in 1:count
            total += x * nullary()
        end
        total
    end
end
@kernel nullary_cells_arm(x::Float64, y::Float64, count::Int64) = begin
    result = x > 0 ? x * nullary_cells() : y
end
@kernel unary(u::Float64) = begin
    w = u + 1
end

const NULLARY_CASES = (
    (:nullary_straight, nullary_straight, (x, y, n) -> 2.5x + y, (x, y, n) -> (2.5, 1.0)),
    (:nullary_arm, nullary_arm, (x, y, n) -> x > 0 ? 2.5x : y,
     (x, y, n) -> x > 0 ? (2.5, 0.0) : (0.0, 1.0)),
    (:nullary_loop, nullary_loop, (x, y, n) -> y + max(n, 0) * 2.5x,
     (x, y, n) -> (2.5max(n, 0), 1.0)),
    (:nullary_cells_arm, nullary_cells_arm, (x, y, n) -> x > 0 ? 3.0x : y,
     (x, y, n) -> x > 0 ? (3.0, 0.0) : (0.0, 1.0)),
)

_nullary_construction_error(body) = try
    Core.eval(@__MODULE__, body)
    nothing
catch err
    err isa LoadError ? err.error : err
end

@testset "a child called with no arguments is its value at every position" begin
    for (name, spec, reference, gradient) in NULLARY_CASES
        k = prepare(spec; want=:result)
        for (x, y, n) in POINTS
            @test @inferred(k(x, y, n)) ≈ reference(x, y, n)
            dx, dy, _ = only(Enzyme.autodiff(Enzyme.Reverse, k, Enzyme.Active,
                Enzyme.Active(x), Enzyme.Active(y), Enzyme.Const(n)))
            @test (dx, dy) == gradient(x, y, n)
        end
    end
    # A child with HAVE ports needs its arguments in a lazy arm as on a
    # straight line: both refuse `unary()` when the caller is defined.
    messages = map((:(r = unary()), :(r = u > 0 ? unary() : 0.0))) do recipe
        err = _nullary_construction_error(:(@kernel nullary_refused(u::Float64) = begin
            $recipe
        end))
        @test err isa ArgumentError
        sprint(showerror, err)
    end
    @test allequal(messages)
    @test occursin("nested KernelSpec call has 0 argument(s), but its default HAVE " *
                   "boundary has 1 port(s)", first(messages))
    # A kernel that reaches C++ emission called with no arguments is the graph
    # view native Julia returns for `spec()`, so it has no value to emit.
    err = try
        ReactiveKernelsCpp._cpp_call(ReactiveKernelsCpp._CppContext(), nullary, Any[])
        nothing
    catch e
        e
    end
    @test err isa CppEmissionError
    @test occursin("called with no arguments is a graph view, not a value", sprint(showerror, err))
end

@testset "C++ values of a child called with no arguments" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed"
    else
        for runtime in (:exceptions, :portable)
            source = join(cpp_source(spec; want=:result, name, runtime)
                          for (name, spec, _, _) in NULLARY_CASES)
            mktempdir() do dir
                file = joinpath(dir, "nullary.cpp")
                library = joinpath(dir, "nullary." * Libdl.dlext)
                write(file, source)
                flags = runtime === :portable ? ["-fno-exceptions"] : String[]
                run(`$compiler -std=c++17 -O1 -fPIC -shared $flags $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    for (name, spec, _, _) in NULLARY_CASES
                        fn = Libdl.dlsym(handle, name)
                        native = prepare(spec; want=:result)
                        for (x, y, n) in POINTS
                            out = Ref(NaN)
                            value = if runtime === :portable
                                @test ccall(fn, Cint, (Cdouble, Cdouble, Int64, Ref{Cdouble}), x, y, n, out) == 0
                                out[]
                            else
                                ccall(fn, Cdouble, (Cdouble, Cdouble, Int64), x, y, n)
                            end
                            @test value ≈ native(x, y, n)
                        end
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

@testset "JavaScript and JAX values of a child called with no arguments" begin
    # A prepared child in a lazy arm has no JavaScript translation yet, with
    # or without arguments ("its source plan was discarded"; todo 0g9iqq0 on
    # ReactiveKernels:main-regressions); the other cases run.
    for (name, spec, reference, _) in NULLARY_CASES
        name === :nullary_cells_arm && continue
        source = ReactiveKernels.js_source(spec; want=:result)
        if ReactiveKernelsJS.default_node() === nothing
            @test_skip "Node is needed"
        else
            for (p, result) in zip(POINTS, ReactiveKernels.js_run(source, :kernel, POINTS))
                @test result.error === nothing
                @test result.value ≈ reference(p...)
            end
        end
    end
    mktempdir() do dir
        for (name, spec, _, _) in NULLARY_CASES
            write(joinpath(dir, "$name.py"), jax_source(spec; want=:result))
        end
        if !rk_jax_available()
            @test_skip "RK_JAX_PYTHON is needed"
        else
            write(joinpath(dir, "check.py"), raw"""
import importlib
import jax
import jax.numpy as jnp
import numpy as np

references = {
    'nullary_straight': lambda x, y, n: 2.5*x + y,
    'nullary_arm': lambda x, y, n: 2.5*x if x > 0 else y,
    'nullary_loop': lambda x, y, n: y + max(n, 0)*2.5*x,
    'nullary_cells_arm': lambda x, y, n: 3.0*x if x > 0 else y,
}
for name, reference in references.items():
    f = jax.jit(importlib.import_module(name).kernel)
    for x, y in ((1., 2.), (-3., 4.)):
        for n in (-1, 0, 1, 2, 5, 64):
            np.testing.assert_allclose(f(jnp.array(x), jnp.array(y), jnp.array(n)),
                                       reference(x, y, n))
print('no-argument child JAX values passed')
""")
            @test rk_jax_passes(`$(joinpath(dir, "check.py"))`)
        end
    end
end

# A child kernel applied to elements (`child.(xs)`, `map(child, xs)`,
# `sum(child, xs)`) lowers as its call in a comprehension does. The function
# used to be the `KernelSpec`, prepared at its first call: each element paid
# for a lookup, an empty input gave a `Vector{Any}`, and native Enzyme refused
# the caller (snag dotted-call-of-a-1b021374).
@kernel elem_square(x) = begin
    y = x * x
    return y
end
@kernel elem_affine(x, a) = begin
    t = exp(a)
    y = t * x + a
    return y
end
# A child holding a plate is prepared once and applied, not inlined.
@kernel elem_region(x, w) = begin
    y = sum(plate(w) do wi
        wi * x
    end)
    return y
end
@kernel elem_keyed(x; s = 2.0) = begin
    y = s * x
end
@kernel elem_pair(x) = begin
    a = x * x
    b = 3x
    return a, b
end
@kernel elem_shifted(x; by = 1.0) = begin
    a = x + by
    b = 2x
    return a, b
end
@kernel elem_typed(x::Float64) = begin
    y::Float64 = x > 0 ? log1p(x) : x * x
end
@traceable elem_helper(xs) = sum(elem_square.(xs)) + sum(map(elem_square, xs))

@kernel elem_dotted(xs::Vector{Float64}, a::Float64) = begin
    ys = elem_square.(xs)
    result = sum(ys) + a
end
@kernel elem_fused(xs::Vector{Float64}, a::Float64) = begin
    result = sum(2 .* StructuredChildCallTests.elem_square.(xs .+ a) .- xs)
end
@kernel elem_shared(xs::Vector{Float64}, a::Float64) = begin
    result = sum(elem_affine.(xs, a))
end
@kernel elem_arm(xs::Vector{Float64}, a::Float64) = begin
    result = a > 0 ? sum(elem_typed.(xs)) : a
end
@kernel elem_cell(xs::Vector{Float64}, a::Float64) = begin
    result = sum(plate(xs, Ref(xs)) do x, v
        sum(elem_affine.(v, x))
    end) + a
end
@kernel elem_mapped(xs::Vector{Float64}, a::Float64) = begin
    ys = map(elem_square, xs)
    result = sum(ys) * a
end
@kernel elem_reduced(xs::Vector{Float64}, a::Float64) = begin
    result = sum(elem_square, vcat(xs, a))
end
@kernel elem_reduced_init(xs::Vector{Float64}, a::Float64) = begin
    result = sum(elem_square, xs; init = 0.0) * a
end
@kernel elem_folded(xs::Vector{Float64}, a::Float64) = begin
    result = mapreduce(elem_square, +, xs; init = 0.0) * a
end
# Functions that search, compare or combine elements.
@kernel elem_add(x, y) = begin
    z = x + 2y
    return z
end
@kernel elem_above(x) = begin
    above = x > 0
    return above
end
@kernel elem_searches(xs::Vector{Float64}) = begin
    range = extrema(elem_square, xs)
    found = findfirst(elem_above, xs)
    all_found = findall(elem_above, xs)
    kept = filter(elem_above, xs)
    best = argmax(elem_square, xs)
    average = Statistics.mean(elem_square, xs)
    left = foldl(elem_add, xs; init = 1.0)
    right = foldr(elem_add, xs)
    both = mapreduce(elem_square, elem_add, xs)
    running = accumulate(elem_add, xs)
end
@kernel elem_in_helper(xs::Vector{Float64}, a::Float64) = begin
    result = elem_helper(xs) * a
end
@kernel elem_regions(xs::Vector{Float64}, a::Float64) = begin
    result = sum(elem_region.(xs, Ref(xs))) * a
end
@kernel elem_keywords(xs::Vector{Float64}, a::Float64) = begin
    result = sum(elem_keyed.(xs)) * a + sum([elem_keyed(x) for x in xs])
end

const ELEMENT_CASES = (
    (:elem_dotted, elem_dotted, (xs, a) -> sum(abs2, xs; init = 0.0) + a, (xs, a) -> 2xs),
    (:elem_fused, elem_fused, (xs, a) -> sum(2 .* (xs .+ a) .^ 2 .- xs),
     (xs, a) -> 4 .* (xs .+ a) .- 1),
    (:elem_shared, elem_shared, (xs, a) -> sum(exp(a) .* xs .+ a), (xs, a) -> fill(exp(a), length(xs))),
    (:elem_arm, elem_arm, (xs, a) -> a > 0 ? sum(x -> x > 0 ? log1p(x) : x^2, xs; init = 0.0) : a,
     (xs, a) -> a > 0 ? [x > 0 ? 1 / (1 + x) : 2x for x in xs] : zero(xs)),
    (:elem_cell, elem_cell, (xs, a) -> sum(exp(x) * v + x for x in xs, v in xs; init = 0.0) + a,
     (xs, a) -> exp.(xs) .* sum(xs) .+ length(xs) .+ sum(exp, xs; init = 0.0)),
    (:elem_mapped, elem_mapped, (xs, a) -> a * sum(abs2, xs; init = 0.0), (xs, a) -> 2a .* xs),
    (:elem_reduced, elem_reduced, (xs, a) -> sum(abs2, xs; init = a^2), (xs, a) -> 2xs),
    (:elem_reduced_init, elem_reduced_init, (xs, a) -> a * sum(abs2, xs; init = 0.0), (xs, a) -> 2a .* xs),
    (:elem_folded, elem_folded, (xs, a) -> a * sum(abs2, xs; init = 0.0), (xs, a) -> 2a .* xs),
    (:elem_in_helper, elem_in_helper, (xs, a) -> 2a * sum(abs2, xs; init = 0.0), (xs, a) -> 4a .* xs),
    (:elem_regions, elem_regions, (xs, a) -> a * sum(xs)^2, (xs, a) -> fill(2a * sum(xs), length(xs))),
    (:elem_keywords, elem_keywords, (xs, a) -> 2(a + 1) * sum(xs), (xs, a) -> fill(2(a + 1), length(xs))),
)
const ELEMENT_POINTS = [(xs, a) for xs in (Float64[], [0.5], [1.0, -2.0, 3.0]) for a in (0.5, -0.25)]

@testset "a child kernel applied to elements" begin
    for (name, spec, reference, gradient) in ELEMENT_CASES
        k = prepare(spec; want=:result)
        for (xs, a) in ELEMENT_POINTS
            @test @inferred(k(xs, a)) ≈ reference(xs, a)
            dxs = zero(xs)
            Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
                Enzyme.Duplicated(copy(xs), dxs), Enzyme.Const(a))
            @test dxs ≈ gradient(xs, a)
        end
    end
end

@testset "a child kernel in $name" for (name, f) in (
        (:range, xs -> extrema(abs2, xs)), (:found, xs -> findfirst(>(0), xs)),
        (:all_found, xs -> findall(>(0), xs)), (:kept, xs -> filter(>(0), xs)),
        (:best, xs -> argmax(abs2, xs)), (:average, xs -> Statistics.mean(abs2, xs)),
        (:left, xs -> foldl((x, y) -> x + 2y, xs; init = 1.0)),
        (:right, xs -> foldr((x, y) -> x + 2y, xs)),
        (:both, xs -> mapreduce(abs2, (x, y) -> x + 2y, xs)),
        (:running, xs -> accumulate((x, y) -> x + 2y, xs)))
    k = prepare(elem_searches; want = name)
    xs = [1.0, -2.0, 3.0, 0.5]
    @test k(xs) == f(xs)
    # The specification itself looked its kernel up for every element, which
    # inference cannot see through.
    @test only(Base.return_types(k, (Vector{Float64},))) == only(Base.return_types(f, (Vector{Float64},)))
end

@testset "the elements' types, and names that are not Julia's functions" begin
    dotted = prepare(@eval @kernel elem_results(xs) = begin
        squares = elem_square.(xs)
        pairs = elem_pair.(xs)
        typed = elem_typed.(xs)
        return squares, pairs, typed
    end)
    for xs in (Float64[], [1.0, -2.0])
        squares, pairs, typed = @inferred dotted(xs)
        @test squares isa Vector{Float64} && squares == xs .^ 2
        @test pairs isa Vector{@NamedTuple{a::Float64, b::Float64}} && pairs == [(a = x^2, b = 3x) for x in xs]
        @test typed isa Vector{Float64}
    end
    # Each function that applies the child gives the record of a call in a
    # comprehension, also where the child fills a default of its own.
    for (body, value) in ((:(sum(p.a - p.b for p in map(elem_pair, xs); init = 0.0)), xs -> sum(x^2 - 3x for x in xs; init = 0.0)),
                          (:(sum(p.a - p.b for p in broadcast(elem_pair, xs); init = 0.0)), xs -> sum(x^2 - 3x for x in xs; init = 0.0)),
                          (:(sum(p.a - p.b for p in elem_shifted.(xs); init = 0.0)), xs -> sum(1 - x for x in xs; init = 0.0)))
        read = prepare(@eval @kernel $(gensym(:elem_read))(xs) = begin
            r = $body
        end)
        for xs in (Float64[], [1.0, -2.0])
            @test @inferred(read(xs)) == value(xs)
        end
    end
    # The child's own input declaration checks each element.
    @test_throws MethodError dotted([1, 2])
    # A child named by an input or a local is that value, and so is `sum`.
    @kernel elem_named(xs, elem_square) = begin
        r = sum(elem_square.(xs))
    end
    @test prepare(elem_named)([1.0, -2.0], abs) == 3.0
    @kernel elem_named_sum(xs, sum) = begin
        r = sum(elem_square, xs)
    end
    @test prepare(elem_named_sum)([1.0, -2.0], (f, v) -> f === elem_square ? length(v) : -1) == 2
    @kernel elem_named_local(xs) = begin
        r = sum(sum(elem_square.(xs)) for elem_square in (sin, cos))
    end
    @test prepare(elem_named_local)([1.0, -2.0]) ≈ sum(sin.([1.0, -2.0]) .+ cos.([1.0, -2.0]))
end

@testset "C++ values of a child applied to elements" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed"
    else
        # `sum(f, xs; init)` and `mapreduce(f, +, xs; init)` of a vector have no
        # C++ translation yet, for any `f`.
        cases = filter(case -> !(first(case) in (:elem_reduced_init, :elem_folded)), ELEMENT_CASES)
        source = join(cpp_source(spec; want=:result, name, runtime = :portable)
                      for (name, spec, _, _) in cases)
        mktempdir() do dir
            file = joinpath(dir, "elements.cpp")
            library = joinpath(dir, "elements." * Libdl.dlext)
            write(file, source)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                for (name, _, reference, _) in cases, (xs, a) in ELEMENT_POINTS
                    out = Ref(NaN)
                    @test ccall(Libdl.dlsym(handle, name), Cint,
                        (Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}), xs, length(xs), a, out) == 0
                    @test out[] ≈ reference(xs, a)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "JavaScript and JAX values of a child applied to elements" begin
    # A `Ref` operand of a dotted call and `sum(f, xs; init)` or
    # `mapreduce(f, +, xs; init)` of a vector have no JavaScript translation yet,
    # for any `f`.
    for (name, spec, reference, _) in ELEMENT_CASES
        name in (:elem_regions, :elem_reduced_init, :elem_folded) && continue
        source = ReactiveKernels.js_source(spec; want=:result)
        if ReactiveKernelsJS.default_node() === nothing
            @test_skip "Node is needed"
        else
            for (p, result) in zip(ELEMENT_POINTS, ReactiveKernels.js_run(source, :kernel, ELEMENT_POINTS))
                @test result.error === nothing
                @test result.value ≈ reference(p...)
            end
        end
    end
    # Nor has `mapreduce(f, +, xs; init)` a JAX translation, for any `f`.
    for (name, spec, reference, gradient) in ELEMENT_CASES
        name === :elem_folded && continue
        source = jax_source(spec; want=:result)
        if rk_jax_available()
            xs, a = [1.0, -2.0, 3.0], 0.5
            got = rk_jax_evaluate(source, :kernel, (xs, a); grad = :joint)
            @test got.joint_value ≈ reference(xs, a)
            @test collect(Float64, got.grad) ≈ gradient(xs, a)
        else
            @test_skip "RK_JAX_PYTHON is needed"
        end
    end
end

# A child's call takes the arguments that Julia's own call would: keywords,
# omitted defaults and splats (snag nested-kernel-ca-cc598abd). On a straight
# line the child's graph still takes the place of the call.
@kernel arg_scaled(x; s = 2.0) = begin
    out = s * x
end
@kernel arg_optional(x, s = 3.0) = begin
    out = s * x
end
@kernel arg_required(x; s) = begin
    out = s * x
end
# A default can read the arguments before it, given or not.
@kernel arg_chained(x; first = x + 1, second = 2first) = begin
    out = first * second
end
@kernel arg_defaults(; a = 1.5, b = a + 1) = begin
    out = a * b
end
@kernel arg_region(v; s = 2.0) = begin
    ys = plate(v) do t
        s * t
    end
    out = sum(ys)
end
@kernel arg_two(x; s = 2.0) = begin
    a = x + s
    b = x * s
    return a, b
end
@kernel arg_object(x) = begin
    minus(z) = z - x
end

@kernel args_keywords(x::Float64, y::Float64) = begin
    result = arg_scaled(x; s = y) + arg_scaled(x, s = 2y) + arg_scaled(x) + arg_required(x; s = y)
end
@kernel args_shorthand(x::Float64, y::Float64) = begin
    s = 2y
    result = arg_scaled(x; s)
end
@kernel args_chained(x::Float64, y::Float64) = begin
    result = arg_chained(x) + arg_chained(x; first = y) + arg_chained(x; second = y)
end
@kernel args_optional(x::Float64, y::Float64) = begin
    result = arg_optional(x) + arg_optional(x, y)
end
@kernel args_defaults(x::Float64, y::Float64) = begin
    result = arg_defaults() * x + arg_defaults(; a = y)
end
@kernel args_tuple(x::Float64, y::Float64) = begin
    result = pair((2x, y)...) + pair(x, (y,)...)
end
@kernel args_region(x::Float64, y::Float64) = begin
    result = arg_region([x, y]; s = y) + arg_region([x, y])
end
@kernel args_two(x::Float64, y::Float64) = begin
    (p, q) = arg_two(x; s = y)
    result = p * q + arg_two(x).b
end
@kernel args_nested(x::Float64, y::Float64) = begin
    result = arg_scaled(arg_scaled(x); s = arg_scaled(y; s = 3.0))
end
@kernel args_plate(x::Float64, y::Float64) = begin
    result = sum(plate([x, y]) do t
        arg_scaled(t; s = t) + arg_scaled(t)
    end)
end
@kernel args_endpoint(x::Float64, y::Float64) = begin
    result = arg_object(x).minus((2y,)...)
end
# Off the straight line the child is prepared, and its signature binds the call.
@kernel args_arm(x::Float64, y::Float64) = begin
    result = x > 0 ? arg_scaled(x; s = y) : arg_chained(y)
end
@kernel args_loop(x::Float64, y::Float64) = begin
    v = [x, y]
    result = sum([arg_scaled(t; s = y) + arg_optional(t) for t in v])
end
# The cells of a `plate` in an arm call the child only when the arm runs.
@kernel args_lazy_plate(x::Float64, y::Float64) = begin
    v = [x, y]
    result = x > 0 ? sum(plate(v) do t
        arg_scaled(t; s = y) + arg_optional(t)
    end) : arg_scaled(y; s = 3.0)
end
# The function of a `do` block is the first argument.
@kernel arg_applied(f, x; s = 2.0) = begin
    out = s * f(x)
end
@kernel args_do(x::Float64, y::Float64) = begin
    given = arg_applied(x; s = y) do v
        w = v * y
        w + 1
    end
    omitted = arg_applied(y) do v
        v + x
    end
    result = given + omitted
end
@kernel args_scan(x::Float64, y::Float64) = begin
    v = [x, y]
    totals = scan(v; init = 0.0) do carry, t
        next = carry + arg_scaled(t; s = 3.0) + arg_scaled(t)
        (next, next)
    end
    result = sum(totals)
end
# A child that is a function's argument is spliced when the function runs.
args_builder(child) = @kernel args_built(x::Float64, y::Float64) = begin
    filled = child(x)
    result = filled * y
end
const args_built = args_builder(arg_chained)

const ARGUMENT_CASES = (
    (:args_keywords, args_keywords, (x, y) -> 4x * y + 2x, (x, y) -> (4y + 2, 4x)),
    (:args_shorthand, args_shorthand, (x, y) -> 2x * y, (x, y) -> (2y, 2x)),
    (:args_chained, args_chained, (x, y) -> 2(x + 1)^2 + 2y^2 + (x + 1) * y,
     (x, y) -> (4(x + 1) + y, 4y + x + 1)),
    (:args_optional, args_optional, (x, y) -> 3x + x * y, (x, y) -> (3 + y, x)),
    (:args_defaults, args_defaults, (x, y) -> 3.75x + y * (y + 1), (x, y) -> (3.75, 2y + 1)),
    (:args_tuple, args_tuple, (x, y) -> 30x + 2y, (x, y) -> (30.0, 2.0)),
    (:args_region, args_region, (x, y) -> (y + 2) * (x + y), (x, y) -> (y + 2, x + 2y + 2)),
    (:args_two, args_two, (x, y) -> (x + y) * x * y + 2x,
     (x, y) -> (2x * y + y^2 + 2, x^2 + 2x * y)),
    (:args_nested, args_nested, (x, y) -> 6x * y, (x, y) -> (6y, 6x)),
    (:args_plate, args_plate, (x, y) -> x^2 + y^2 + 2(x + y), (x, y) -> (2x + 2, 2y + 2)),
    (:args_endpoint, args_endpoint, (x, y) -> 2y - x, (x, y) -> (-1.0, 2.0)),
    (:args_arm, args_arm, (x, y) -> x > 0 ? x * y : 2(y + 1)^2,
     (x, y) -> x > 0 ? (y, x) : (0.0, 4(y + 1))),
    (:args_loop, args_loop, (x, y) -> (x + y) * (y + 3), (x, y) -> (y + 3, x + 2y + 3)),
    (:args_lazy_plate, args_lazy_plate, (x, y) -> x > 0 ? (x + y) * (y + 3) : 3y,
     (x, y) -> x > 0 ? (y + 3, x + 2y + 3) : (0.0, 3.0)),
    (:args_do, args_do, (x, y) -> y * (x * y + 1) + 2(x + y),
     (x, y) -> (y^2 + 2, 2x * y + 3)),
    (:args_scan, args_scan, (x, y) -> 10x + 5y, (x, y) -> (10.0, 5.0)),
    (:args_built, args_built, (x, y) -> 2(x + 1)^2 * y, (x, y) -> (4(x + 1) * y, 2(x + 1)^2)),
)
const ARGUMENT_POINTS = [(1.0, 2.0), (-3.0, 4.0)]

@testset "a child's call takes keywords, defaults and splats" begin
    for (name, spec, reference, gradient) in ARGUMENT_CASES
        k = prepare(spec; want=:result)
        for (x, y) in ARGUMENT_POINTS
            @test @inferred(k(x, y)) ≈ reference(x, y)
            dx, dy = only(Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(k), Enzyme.Active,
                Enzyme.Active(x), Enzyme.Active(y)))
            @test collect((dx, dy)) ≈ collect(gradient(x, y))
        end
    end
    # The child's recipes, not the child, are in the caller's graph: here
    # `s * x` and nothing that applies a kernel.
    for call in (:(arg_scaled(x; s = y)), :(arg_scaled(x)), :(arg_optional(x)), :(arg_required(x; s = y)))
        caller = @eval @kernel $(gensym(:args_spliced))(x::Float64, y::Float64) = begin
            result = $call
        end
        text = string(code_expr(prepare(caller; want=:result)))
        @test !occursin("KernelPreparedChild", text) && !occursin("KernelSignatureCallable", text)
    end
    # Only the running program knows the length of `both`, so its splat applies
    # the prepared child, in either place.
    for call in (:(pair(both...)), :(first(both) > 0 ? pair(both...) : 0.0))
        splat = prepare(@eval @kernel $(gensym(:args_splat))(both) = begin
            result = $call
        end)
        @test splat((1.0, 2.0)) == 12.0
        @test_throws MethodError splat((1.0, 2.0, 3.0))
    end
    # So does a splat of keywords.
    named = prepare(@kernel args_named(x, given) = begin
        result = arg_scaled(x; given...)
    end)
    @test named(3.0, (; s = 4.0)) == 12.0
    # A child that only the run knows, here a function's argument, is the
    # `KernelSpec` itself, called as `prepare(child)` is.
    @test arg_scaled(3.0; s = 4.0) == prepare(arg_scaled)(3.0; s = 4.0) == 12.0
    @test_throws MethodError pair(1.0, 2.0; y = 3.0)
    build(child) = @kernel args_local(x) = begin
        result = child(x; s = 3.0) + (x > 0 ? child(x; s = x) : child(x))
    end
    built = prepare(build(arg_scaled); want=:result)
    @test (built(2.0), built(-2.0)) == (10.0, -10.0)
    # `child(x)` alone is spliced when the graph is built, defaults included.
    omit(child) = @kernel args_omitted(x) = begin
        result = child(x)
    end
    named(child) = @kernel args_given(x, y) = begin
        result = child(x; s = y)
    end
    both(child) = @kernel args_both(x, y) = begin
        result = child(x, y)
    end
    @test prepare(omit(arg_scaled))(3.0) == 6.0
    @test prepare(omit(arg_optional))(3.0) == 9.0
    @test prepare(omit(arg_chained))(3.0) == 32.0
    @test prepare(omit(arg_two))(3.0) == (a = 5.0, b = 6.0)
    @test prepare(named(arg_scaled))(3.0, 4.0) == 12.0
    @test prepare(both(arg_optional))(3.0, 4.0) == 12.0
    @test_throws "`child(x, y)` gives 2 argument(s) by position, but the kernel `child` takes 1" both(arg_scaled)
    @test_throws "`child(x)` leaves out the keyword `s`" omit(arg_required)
    # A dotted call shares its keywords among the elements.
    dotted = prepare(@kernel args_dotted(xs) = begin
        result = arg_scaled.(xs; s = 3.0)
    end)
    @test dotted([1.0, -2.0]) == [3.0, -6.0]
end

@testset "a child's call with a `do` block in a branch" begin
    @kernel args_do_arm(x::Float64, y::Float64) = begin
        result = x > 0 ? arg_applied(y; s = x) do v
            v + 1
        end : arg_applied(v -> v - 1, y)
    end
    @test prepare(args_do_arm)(3.0, 4.0) == 15.0
    @test prepare(args_do_arm)(-3.0, 4.0) == 6.0
end

@testset "a child's call that Julia would refuse is refused where it is written" begin
    # `x` and `y` are ports of the caller. The words are the same on a straight
    # line, in a lazy arm and in a plate cell.
    for (call, words) in (
            (:(pair(x, y = y)), "`pair(x; y = y)` gives the keyword `y`, but the kernel `pair` " *
                "takes `y` by position: write `pair(x, y)`"),
            (:(pair(y = 2 .* y, x = x)), "`pair(y = 2 .* y, x = x)` gives the keyword `y`, but the " *
                "kernel `pair` takes `y` by position: write `pair(x, 2 .* y)`"),
            (:(StructuredChildCallTests.pair(x; y)), "takes `y` by position: write " *
                "`StructuredChildCallTests.pair(x, y)`"),
            (:(pair(y = y)), "takes `y` by position; its call is `pair(x, y)`"),
            (:(arg_scaled(x = x, s = y)), "takes `x` by position: write `arg_scaled(x; s = y)`"),
            (:(arg_scaled(x; w = y)), "gives the keyword `w`, which the kernel `arg_scaled` does " *
                "not take; its call is `arg_scaled(x; s)`"),
            (:(arg_scaled(x, y)), "`arg_scaled(x, y)` gives 2 argument(s) by position, but the " *
                "kernel `arg_scaled` takes 1; its call is `arg_scaled(x; s)`"),
            (:(arg_optional(x, y, y)), "gives 3 argument(s) by position, but the kernel " *
                "`arg_optional` takes 1 to 2; its call is `arg_optional(x, s)`"),
            (:(arg_required(x)), "`arg_required(x)` leaves out the keyword `s`, which the kernel " *
                "`arg_required` needs; its call is `arg_required(x; s)`"),
            (:(arg_object(x).minus(z = y)), "gives the keyword `z`, but the kernel " *
                "`(arg_object(x)).minus` takes `z` by position"),
            (:(arg_object(x).minus(y...)), "splats an argument whose length is not known here, " *
                "but the endpoint `(arg_object(x)).minus` takes its arguments by position"),
            (:(arg_scaled(x; s = y, s = x)), "gives the keyword `s` twice"))
        for recipe in (:(r = $call), :(r = x > 0 ? $call : 0.0),
                       :(r = plate([1.0, 2.0]) do t
                           $call + t
                       end))
            err = _nullary_construction_error(:(@kernel args_refused(x::Float64, y::Float64) = begin
                $recipe
            end))
            @test err isa ArgumentError
            @test occursin(words, sprint(showerror, err))
        end
    end
end

# The methods of an object call each other, and `inv` one of them, through a
# graph that only the object's builder has.
@kernel arg_methods(a::Float64) = begin
    scaled(x::Float64)::Float64 = a * x
    inv(scaled, y::Float64)::Float64 = y / a
    shifted(x::Float64)::Float64 = begin
        z = scaled(x)
        z + 1
    end
    unshifted(y::Float64)::Float64 = begin
        z = y - 1
        inv(scaled, z)
    end
end

@testset "a method's call of another method" begin
    @kernel args_methods(x::Float64, a::Float64) = begin
        up = arg_methods(a).shifted(x)
        down = arg_methods(a).unshifted(up)
    end
    @test prepare(args_methods; want = :up)(3.0, 2.0) == 7.0
    @test prepare(args_methods; want = :down)(3.0, 2.0) == 3.0
    err = _nullary_construction_error(:(@kernel args_method_refused(a::Float64) = begin
        scaled(x::Float64)::Float64 = a * x
        shifted(x::Float64)::Float64 = scaled(unknown) + x
    end))
    @test err isa ArgumentError
    @test occursin("a call of one of this object's methods gives the argument `unknown`, which " *
                   "is no name of this kernel's text", sprint(showerror, err))
end

@testset "C++ values of a child's keywords, defaults and splats" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed"
    else
        source = join(cpp_source(spec; want=:result, name, runtime = :portable)
                      for (name, spec, _, _) in ARGUMENT_CASES)
        mktempdir() do dir
            file = joinpath(dir, "arguments.cpp")
            library = joinpath(dir, "arguments." * Libdl.dlext)
            write(file, source)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                for (name, _, reference, _) in ARGUMENT_CASES, (x, y) in ARGUMENT_POINTS
                    out = Ref(NaN)
                    @test ccall(Libdl.dlsym(handle, name), Cint,
                        (Cdouble, Cdouble, Ref{Cdouble}), x, y, out) == 0
                    @test out[] ≈ reference(x, y)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "JavaScript and JAX values of a child's keywords, defaults and splats" begin
    for (name, spec, reference, _) in ARGUMENT_CASES
        # `js_source` takes no function as an argument of a child.
        name === :args_do && continue
        source = ReactiveKernels.js_source(spec; want=:result)
        if ReactiveKernelsJS.default_node() === nothing
            @test_skip "Node is needed"
        else
            for (p, result) in zip(ARGUMENT_POINTS, ReactiveKernels.js_run(source, :kernel, ARGUMENT_POINTS))
                @test result.error === nothing
                @test result.value ≈ reference(p...)
            end
        end
    end
    sources = [jax_source(spec; want=:result) for (_, spec, _, _) in ARGUMENT_CASES]
    if rk_jax_available()
        cases = [(; src, args, prepare = false, grad = true) for src in sources for args in ARGUMENT_POINTS]
        results = Iterators.Stateful(rk_jax_evaluate_cases(cases))
        for (_, _, reference, gradient) in ARGUMENT_CASES, p in ARGUMENT_POINTS
            got = popfirst!(results)
            @test got.value ≈ reference(p...)
            @test got.grad ≈ first(gradient(p...))
        end
    else
        @test_skip "RK_JAX_PYTHON is needed"
    end
end

end
