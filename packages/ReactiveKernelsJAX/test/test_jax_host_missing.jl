module JAXHostMissingTests
using ReactiveKernels, Test, Enzyme
include("jax_python.jl")

# The lookup exposes the first-occurrence order, not merely the number of
# classes. Dict and unique must agree on missing, NaN and signed zeros.
@traceable function missing_unique_positions(labels, queries)
    levels = collect(unique(labels))
    lookup = Dict{eltype(labels),Int}()
    for i in eachindex(levels)
        lookup[levels[i]] = i
    end
    positions = zeros(Int, length(queries))
    for i in eachindex(queries)
        positions[i] = get(lookup, queries[i], 0)
    end
    positions
end
@kernel missing_unique(theta::Float64, labels::Vector, queries::Vector) = begin
    positions = missing_unique_positions(labels, queries)
    result = theta * sum(positions)
    return result
end

# A caller's natural missing-label level coding (BayesianRegressionModels'
# grouping levels): deduplicate, drop missing into a vector of the column's
# nonmissing element type, sort, then look each label up among the levels of
# a multi-membership block's joint labels. A missing label has position 0.
@traceable function missing_sorted_labels(source::AbstractVector)
    labels = collect(unique(source))
    if Missing <: eltype(source)
        present = Vector{Base.nonmissingtype(eltype(source))}()
        for k in 1:length(labels)
            if !ismissing(labels[k])
                push!(present, labels[k])
            end
        end
        sorted = sort(present)
    else
        sorted = sort(labels)
    end
    sorted
end
@traceable function missing_level_positions(labels::AbstractVector, source::AbstractVector)
    levels = missing_sorted_labels(source)
    lookup = Dict{eltype(levels),Int}()
    for k in 1:length(levels)
        lookup[levels[k]] = k
    end
    positions = zeros(Int, length(labels))
    for r in 1:length(labels)
        positions[r] = get(lookup, labels[r], 0)
    end
    positions
end
@kernel missing_member_codes(theta::Float64, g_level::Vector{Int}, g2_level::Vector{Int}) = begin
    positions = vcat(g_level, g2_level)
    result = theta * sum(positions)
    return result
end
const MEMBER_DEFINITIONS = [:members => :(vcat(g, g2)),
                            :g_level => :($missing_level_positions(g, members)),
                            :g2_level => :($missing_level_positions(g2, members))]
function member_data(raw)
    members = vcat(raw.g, raw.g2)
    (; raw..., members, g_level = missing_level_positions(raw.g, members),
       g2_level = missing_level_positions(raw.g2, members))
end

prepare_names(source) =
    Set(first.(only(f for f in source.functions if f.name == "prepare_data").inputs))

@testset "host unique retains missing equality and first-occurrence order" begin
    strings = Union{Missing,String}["b", "a", missing, "a", "b", missing]
    floats = Union{Missing,Float64}[NaN, missing, -0.0, 0.0, NaN, -0.0, 2.0]
    integers = Union{Missing,Int}[2^53 + 1, missing, 2^53, 2^53 + 1]
    mixed = Union{Missing,Int,Float64}[1, 1.0, missing, -0.0, 0, NaN, NaN]
    datasets = [(; labels = x, queries = reverse(x)) for x in
                (strings, floats, integers, mixed, Missing[missing, missing])]
    mktempdir() do dir
        checks = String[]
        case = 0
        function check!(family, source, raw, expected, derivative)
            case += 1
            name = family * "_case_$(case)"
            write(joinpath(dir, name * ".py"), source)
            push!(checks, "check(" * repr(family) * ", " * repr(name) * ", " *
                _rk_py_input(raw) * ", " * _rk_py_input(expected) * ", " *
                repr(Float64(derivative)) * ")")
        end
        # The positions are host code, so `prepare_data` takes the raw labels.
        native = prepare(missing_unique; have=(:theta, :labels, :queries), want=:result)
        for initial in datasets
            source = jax_source(missing_unique; have=(:theta, :labels, :queries),
                functions=(kernel=:result, positions=:positions), data=initial)
            @test prepare_names(source) == Set(["labels", "queries"])
            for data in (initial,
                         (; labels=empty(initial.labels), queries=initial.queries),
                         (; labels=repeat(initial.labels, 4), queries=repeat(initial.queries, 3)),
                         (; labels=initial.labels, queries=empty(initial.queries)))
                @test string(jax_source(missing_unique; have=(:theta, :labels, :queries),
                    functions=(kernel=:result, positions=:positions), data)) == string(source)
                expected = missing_unique_positions(data.labels, data.queries)
                @test native(0.7, data.labels, data.queries) ≈ 0.7sum(expected)
                derivative = Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                    Enzyme.Active(0.7), Enzyme.Const(data.labels),
                    Enzyme.Const(data.queries))[1][1]
                check!("unique", source, data, expected, derivative)
            end
        end
        # Data-only definitions: none is UNTRANSLATED, so `prepare_data` takes
        # the raw member columns, not derived level codes.
        native = prepare(missing_member_codes; have=(:theta, :g_level, :g2_level), want=:result)
        g = Union{Missing,String}["b", "a", missing, "a", "b", "b"]
        g2 = Union{Missing,String}["d", missing, "a", "c", "b", "d"]
        source = jax_source(missing_member_codes; have=(:theta, :g_level, :g2_level),
            functions=(kernel=:result, positions=:positions),
            data=member_data((; g, g2)), definitions=MEMBER_DEFINITIONS)
        @test occursin("\nUNTRANSLATED = {}\n", string(source))
        @test prepare_names(source) == Set(["g", "g2"])
        for raw in ((; g, g2),
                    (; g=empty(g), g2=empty(g2)),
                    (; g=Union{Missing,String}[missing, missing],
                       g2=Union{Missing,String}[missing, missing]),
                    (; g=repeat(g, 8), g2=repeat(g2, 8)),
                    (; g=Union{Missing,String}["z", "b", "a"],
                       g2=Union{Missing,String}["a", "q", "z"]))
            data = member_data(raw)
            @test string(jax_source(missing_member_codes; have=(:theta, :g_level, :g2_level),
                functions=(kernel=:result, positions=:positions), data,
                definitions=MEMBER_DEFINITIONS)) == string(source)
            expected = vcat(data.g_level, data.g2_level)
            @test native(0.7, data.g_level, data.g2_level) ≈ 0.7sum(expected)
            derivative = Enzyme.autodiff(Enzyme.Reverse, native, Enzyme.Active,
                Enzyme.Active(0.7), Enzyme.Const(data.g_level),
                Enzyme.Const(data.g2_level))[1][1]
            check!("member", source, raw, expected, derivative)
        end
        @test member_data((; g, g2)).g_level == [2, 1, 0, 1, 2, 2]
        @test member_data((; g, g2)).g2_level == [4, 0, 1, 3, 2, 4]
        if rk_jax_available()
            driver = joinpath(dir, "check.py")
            write(driver, raw"""
import copy, importlib, math
import jax
import numpy as np

def regions(value):
    if hasattr(value, "eqns"):
        return len(value.eqns) + sum(regions(e.params) for e in value.eqns)
    if hasattr(value, "jaxpr"):
        return regions(value.jaxpr)
    if isinstance(value, dict):
        return sum(map(regions, value.values()))
    if isinstance(value, (tuple, list)):
        return sum(map(regions, value))
    return 0

def equal(a, b):
    if isinstance(a, (list, tuple, np.ndarray)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is b
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return a == b and (a != 0 or np.signbit(a) == np.signbit(b))

# Each family's functions trace to one program whatever the data's size.
counts = {}
def check(family, name, raw, expected, derivative):
    module = importlib.import_module(name)
    before = copy.deepcopy(raw)
    prepared = module.prepare_data(**raw)
    assert all(equal(raw[k], before[k]) for k in raw), (name, raw, before)
    np.testing.assert_array_equal(module.positions(0.7, **prepared), expected)
    np.testing.assert_allclose(jax.jit(module.kernel)(0.7, **prepared), 0.7 * sum(expected))
    np.testing.assert_allclose(jax.jit(jax.grad(module.kernel))(0.7, **prepared), derivative)
    if len(expected):
        counts.setdefault(family, set()).add(
            tuple(regions(jax.make_jaxpr(f)(0.7, **prepared))
                  for f in (module.kernel, jax.grad(module.kernel))))
""" * join(checks, "\n") * raw"""

assert all(len(c) == 1 for c in counts.values()), counts
print("MISSING_UNIQUE_OK", {family: sorted(c) for family, c in sorted(counts.items())})
""")
            result = read(`$RK_JAX_PYTHON $driver`, String)
            @test startswith(result, "MISSING_UNIQUE_OK")
            print(result)
        else
            @test_skip "RK_JAX_PYTHON is not set"
        end
    end
end
end
