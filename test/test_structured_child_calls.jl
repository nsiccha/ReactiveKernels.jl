module StructuredChildCallTests

using ReactiveKernels, Test, Enzyme, Libdl
include("jax_python.jl")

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
        if ReactiveKernels._js_default_node() === nothing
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
            @test success(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`)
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
        ReactiveKernels._cpp_call(ReactiveKernels._CppContext(), nullary, Any[])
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
        if ReactiveKernels._js_default_node() === nothing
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
            @test success(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`)
        end
    end
end

end
