module NestedRecordTests

# A kernel with several results, called by another kernel: a named tuple with
# one field per result, natively, in JAX, JavaScript and C++.

using ReactiveKernels, ReactiveKernelsCpp
import ReactiveKernelsJS
using Libdl
using Test
include("../packages/ReactiveKernelsJAX/test/jax_python.jl")

const RK = ReactiveKernels

@kernel pair(x::Float64) = begin
    shifted::Float64 = x + 1
    squared::Float64 = x * x
    return (shifted, squared)
end
@kernel moments(v::Vector{Float64}, w::Float64) = begin
    total::Float64 = w * sum(v)
    scaled = w .* v
    return (total, scaled)
end

@kernel by_name(x::Float64) = begin
    p = pair(x)
    y::Float64 = 2 * p.squared + p.shifted + p[1]
end
@kernel in_place_of_a_name(x::Float64) = begin
    y::Float64 = pair(x).squared - pair(2 * x).shifted
end
@kernel by_property(x::Float64) = begin
    (; squared, shifted) = pair(x)
    y::Float64 = squared - 3 * shifted
end
@kernel of_columns(X::Matrix{Float64}, w::Float64) = begin
    terms = [moments(X[:, j], w) for j in axes(X, 2)]
    y::Float64 = sum([t.total for t in terms]) + terms[1].scaled[2]
end
@kernel of_values(xs::Vector{Float64}) = begin
    terms = [pair(x) for x in xs]
    y::Float64 = sum(t.squared for t in terms; init = 0.0) + sum([t.shifted for t in terms])
end
@kernel of_data(theta::Float64, xs::Vector{Float64}) = begin
    terms = [pair(x) for x in xs]
    squares = [t.squared for t in terms]
    y::Float64 = theta * sum(squares) + terms[2].shifted
end
@kernel in_an_arm(x::Float64) = begin
    y::Float64 = x > 0 ? pair(x).squared : pair(x).shifted
end
@kernel in_cells(xs::Vector{Float64}) = begin
    ys = plate(xs) do x
        p = pair(x)
        p.squared + p.shifted
    end
    y::Float64 = sum(ys)
end
@kernel in_a_loop(x::Float64) = begin
    p = pair(x)
    y::Float64 = begin
        total = 0.0
        for v in p
            total = 2 * total + v
        end
        total
    end
end
# A branch gives one type: a plain tuple where its arms have no names in common.
@kernel other_names(x::Float64) = begin
    low::Float64 = -x
    high::Float64 = 2 * x
    return (low, high)
end
@kernel or_a_tuple(x::Float64) = begin
    p = x > 0 ? pair(x) : (x, -x)
    y::Float64 = p[1] - 2 * p[2]
end
@kernel or_others(x::Float64) = begin
    p = if x > 0
        pair(x)
    else
        other_names(x)
    end
    y::Float64 = p[1] - 2 * p[2]
end
# A called kernel's own names are not the caller's: `moved` has a value `w` too.
@kernel moved(x::Vector{Float64}, h::Float64) = begin
    w = x .+ h
end
@kernel around(x::Float64) = begin
    y::Float64 = begin
        w = 100 * x
        z = [x, 2 * x]
        for i in 1:2
            z = moved(z, 1.0)
        end
        sum(z) + w
    end
end
# Julia reads and folds the fields of a record by position, as a tuple's.
@traceable second_of(t) = t[2]
@kernel by_position(x::Float64) = begin
    p = pair(x)
    n = x > 0 ? 2 : 1
    y::Float64 = p[n] + 10 * first(p) + 100 * last(p) + 1000 * length(p) + 1e4 * second_of(p)
end
@kernel folded(x::Float64) = begin
    p = pair(x)
    y::Float64 = sum(p) + 100 * sum(abs2, p) + 1e5 * prod(p)
end
@kernel mapped(x::Float64) = begin
    p = pair(x)
    y::Float64 = maximum(p) + 100 * minimum(p) + 1e4 * sum(map(abs, p))
end
const X = [1.0 2.0 -1.0; 0.5 4.0 3.0]
# A local declared as a tuple, in a block, a loop and a branch.
@kernel tuple_locals(x::Float64) = begin
    y::Float64 = begin
        p::Tuple{Float64,Float64} = pair(x)
        total = p[1] - p[2]
        for i in 1:2
            q::NTuple{2,Float64} = x > 0 ? pair(x + i) : pair(x)
            total += q[1] * q[2]
        end
        total
    end
end
# `(; p.squared)` is `(; squared = p.squared)`.
@kernel shorthand(x::Float64) = begin
    p = pair(x)
    q = (; p.squared, x, last = p.shifted)
    y::Float64 = q.squared + 10 * q.x + 100 * q.last
end
const CASES = (; shorthand = (shorthand, (3.0,), 439.0), tuple_locals = (tuple_locals, (3.0,), 80.0 + 150.0 - 5.0), around = (around, (1.0,), 107.0), by_name = (by_name, (3.0,), 26.0), in_place_of_a_name = (in_place_of_a_name, (3.0,), 2.0),
    by_property = (by_property, (3.0,), -3.0), of_columns = (of_columns, (X, 2.0), 2 * sum(X) + 1.0),
    of_values = (of_values, ([1.0, 2.0, 3.0],), 23.0), of_no_values = (of_values, (Float64[],), 0.0),
    by_position = (by_position, (3.0,), 9.0 + 40.0 + 900.0 + 2000.0 + 9e4), by_position_first = (by_position, (-3.0,), -2.0 - 20.0 + 900.0 + 2000.0 + 9e4),
    folded = (folded, (3.0,), 13.0 + 9700.0 + 3.6e6), mapped = (mapped, (3.0,), 9.0 + 400.0 + 13e4),
    in_an_arm = (in_an_arm, (3.0,), 9.0), in_a_loop = (in_a_loop, (3.0,), 17.0),
    or_a_tuple = (or_a_tuple, (3.0,), -14.0), or_the_tuple = (or_a_tuple, (-3.0,), -9.0),
    or_others = (or_others, (3.0,), -14.0), or_the_others = (or_others, (-3.0,), 15.0), in_cells = (in_cells, ([1.0, 2.0],), 10.0))

@testset "the results of a called kernel by name" begin
    @testset "$name" for (name, (spec, arguments, expected)) in pairs(CASES)
        @test @inferred(prepare(spec; want = :y)(arguments...)) ≈ expected
    end
    @kernel whole(x::Float64) = begin
        p = pair(x)
        return p
    end
    @test @inferred(prepare(whole)(3.0)) === (shifted = 4.0, squared = 9.0)
    # A record that is given supplies what it holds.
    @test prepare(whole; have = :p, want = :p)((shifted = 1.0, squared = 2.0)) === (shifted = 1.0, squared = 2.0)
    @kernel tupled(x::Float64) = begin
        p::Tuple{Float64,Float64} = pair(x)
        return p
    end
    @test @inferred(prepare(tupled)(3.0)) === (4.0, 9.0)
    @kernel tupled_branch(x::Float64) = begin
        p::Tuple{Float64,Float64} = x > 0 ? pair(x) : pair(-x)
        return p
    end
    @test @inferred(prepare(tupled_branch)(-3.0)) === (4.0, 9.0)
    @kernel same_names(x::Float64) = begin
        p = x > 0 ? pair(x) : pair(-x)
        return p
    end
    @test @inferred(prepare(same_names)(-3.0)) === (shifted = 4.0, squared = 9.0)
end

@testset "binding by name" begin
    # Only what is read is computed, and what nothing reads is no result.
    @kernel one(x::Float64) = begin
        (; squared) = pair(x)
    end
    @test Tuple(one.want_names) == (:squared,)
    @test prepare(one)(3.0) === 9.0
    @test !any(r -> any(o -> o.name === :shifted, r.outputs), plan(one).recipes)
    @test length(plan(one).recipes) == 1
    @kernel typed(x::Float64) = begin
        (; squared::Float64, shifted) = pair(x)
        return (shifted, squared)
    end
    @test prepare(typed)(3.0) === (4.0, 9.0)
    @test_throws "reads `cubed`, but the kernel's results are `shifted`, `squared`" @eval @kernel wrong(x::Float64) = begin
        (; cubed) = pair(x)
    end
end

@testset "a call of an input whose value is read by name" begin
    @kernel supplied(f, x::Float64) = begin
        (; value, slope) = f(x)
        y = value + 2 * slope
    end
    recipes = plan(supplied).recipes
    @test count(calls_input, recipes) == 1
    call = only(filter(calls_input, recipes))
    @test [v.name for v in call.inputs] == [:f, :x]
    @test prepare(supplied)(x -> (slope = 2x, value = x^2), 3.0) == 21.0
end

@testset "in JAX" begin
    # A JAX loop runs over a range or a vector, not over a tuple or a record.
    cases = Base.structdiff(CASES, NamedTuple{(:in_a_loop,)})
    sources = Dict(name => jax_source(spec; want = :y) for (name, (spec, _, _)) in pairs(cases))
    if rk_jax_available()
        for (name, (_, arguments, expected)) in pairs(cases)
            @test only(rk_jax_evaluate(sources[name], "kernel", arguments)) ≈ expected
        end
        # A kernel prepared for named results, some of them grouped, as a binding.
        shape = (; both = (:squared, :shifted), again = :squared)
        shaped = KernelSpec(:(shaped(x::Float64) = begin
                r = prepared_pair(x)
                y = r.both[1] + 10 * r.both[2] + 100 * r.again
            end); mod = @__MODULE__, bindings = (; prepared_pair = prepare(pair; want = shape)))
        @test prepare(shaped; want = :y)(3.0) == 949.0
        @test only(rk_jax_evaluate(jax_source(shaped; want = :y), "kernel", (3.0,))) == 949.0
        # Of data alone: `prepare_data` computes the records.
        prepared = jax_source(of_data; want = :y, data = (:xs,))
        @test only(rk_jax_evaluate(prepared, "kernel", (0.5, [1.0, 2.0, 3.0]); prepare = true)) ≈ prepare(of_data; want = :y)(0.5, [1.0, 2.0, 3.0])
        # A reduction takes numbers.
        @kernel reduced(xs::Vector{Float64}) = begin
            y = sum(pair(x) for x in xs)
        end
        @test_throws "a generator whose elements are" jax_source(reduced; want = :y)
    else
        @test_skip "RK_JAX_PYTHON is not set"
    end
end

@testset "in JavaScript" begin
    source = RK.js_source(by_position; want = :y)
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "Node.js is needed for numerical checks"
    else
        @test [r.value for r in RK.js_run(source, :kernel, [(3.0,), (-3.0,)])] == [CASES.by_position[3], CASES.by_position_first[3]]
    end
end

@testset "in C++" begin
    # C++ takes the extremum and the map of a vector, not of a tuple or a record.
    scalars = filter(((name, case),) -> case[2] isa Tuple{Float64} && name !== :mapped, collect(pairs(CASES)))
    @test length(scalars) == 15
    sources = [cpp_source(spec; want = :y, name, runtime = :portable) for (name, (spec, _, _)) in scalars]
    @test occursin("of_columns", cpp_source(of_columns; want = :y, name = :of_columns, runtime = :portable))
    @test occursin("in_cells", cpp_source(in_cells; want = :y, name = :in_cells, runtime = :portable))
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed for numerical checks"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "unit.cpp"), joinpath(dir, "unit." * Libdl.dlext)
            write(file, join(sources, "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            Libdl.dlopen(library) do handle
                for (name, (_, (x,), expected)) in scalars
                    out = Ref(NaN)
                    status = ccall(Libdl.dlsym(handle, name), Cint, (Cdouble, Ref{Cdouble}), x, out)
                    @test status == 0 && out[] ≈ expected
                end
            end
        end
    end
end

end
