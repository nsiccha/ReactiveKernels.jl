module JAXSliceEndsTests
using ReactiveKernels, Test
include("jax_python.jl")

# A slice `x[lo:hi]` has Julia's bounds check, and is empty where `hi` precedes `lo`. A Python
# slice cuts off a stop past the end and counts a negative one from the end, so without the
# check other rows come back, or fewer.
const V = Vector{Float64}
@traceable function sliceends_total(rows::Vector{Vector{Float64}})
    s = 0.0
    for i in eachindex(rows)
        s += i * (1.0 + sum(rows[i]))
    end
    s
end
@kernel sliceends(p::V, y::V, A::Matrix{Float64}, j::Int, k::Int, use::Bool, a::Vector{V}) = begin
    # Rows that a plate computes, from prepared rows and from numbers.
    cells = plate(a, p) do x, t; t .* x; end
    wide = plate(p, Ref(y)) do t, ys; t .* ys; end
    cells2 = sliceends_total(cells[1:2])
    cells4 = sliceends_total(cells[1:4])
    cellslast = sliceends_total(cells[3:end])
    cellszero = sliceends_total(cells[0:2])
    cellsback = sum(p) + sliceends_total(cells[5:4])
    cellseach = sum(sum.(cells[1:4]))
    # JAX traces both arms. Only the one that runs reports its slice.
    cellsarm = use ? sliceends_total(cells[1:4]) : -sum(p)
    cellsk = sum(p) + sliceends_total(cells[1:k])
    wide2 = sliceends_total(wide[1:2])
    wide4 = sliceends_total(wide[1:4])
    widek = sum(p) + sliceends_total(wide[1:k])
    # Prepared rows. `prepare_data` computes a slice with fixed ends.
    given2 = sum(p) * sliceends_total(a[1:2])
    given4 = sum(p) * sliceends_total(a[1:4])
    givenk = sum(p) * sliceends_total(a[1:k])
    givenj = sum(p) * sliceends_total(a[j:k])
    givenbefore = sum(p) * sliceends_total(a[1:k-1])
    # Columns and rows of a matrix.
    columnsk = sum(p) * sum(A[:, 1:k])
    columnsj = sum(p) * sum(A[:, j:k])
    rowsk = sum(p) * sum(A[1:k, 2])
end
# The rows of each group, which are stored as wide as the largest group: an end within that
# size and past the group's own rows would read its padding.
@kernel sliceends_groups(p::V, g::Vector{Vector{V}}) = begin
    upto = plate(g, p) do rows, t; t * sliceends_total(rows[1:4]); end
    middle = plate(g, p) do rows, t; t * sliceends_total(rows[2:3]); end
    back = plate(g, p) do rows, t; t * (1.0 + sliceends_total(rows[5:4])); end
    own = plate(g, p) do rows, t
        z = map(x -> t .* x, rows)
        sliceends_total(z[1:4])
    end
    groups4 = sum(upto)
    groupsmiddle = sum(middle)
    groupsback = sum(back)
    groupsown = sum(own)
end
const FIXED = (:cells2, :cells4, :cellslast, :cellszero, :cellsback, :cellseach, :cellsarm, :wide2, :wide4)
# Ends that are data. JAX has to know them while it traces, so they are constants there.
const CONSTANT = (:cellsk, :widek, :givenk, :columnsk, :rowsk)
const BOTH = (:givenj, :columnsj)
# JAX computes such an end as it traces, so it is no constant: this works without `jax.jit` only.
const COMPUTED = (:givenbefore,)
const GIVEN = (:given2, :given4)
const GROUPS = (:groups4, :groupsmiddle, :groupsback, :groupsown)
have(want) = want in GROUPS ? (:p, :g) :
    want in (:wide2, :wide4, :widek) ? (:p, :y, :k) :
    want in (:columnsk, :columnsj, :rowsk) ? (:p, :A, :j, :k) : (:p, :j, :k, :use, :a)
spec(want) = want in GROUPS ? sliceends_groups : sliceends
data(want) = Tuple(intersect(have(want), (:a, :g)))
source(mode, want) = jax_source(spec(want); have = have(want), functions = (; density = want),
    (isempty(data(want)) ? (;) : (; data = data(want)))...,
    (mode === :chains ? (; plate_layout = :chains) : (; runtime_checks = mode))...,
    (mode === :nan ? (; rejecting = (:density,)) : (;))...)

@testset "which slices have a check that runs with the module" begin
    for want in (FIXED..., CONSTANT..., BOTH..., COMPUTED..., GROUPS...)
        @test (want, occursin("BoundsError: range exceeds array bounds", source(:raise, want).text)) == (want, true)
    end
    # JAX checks fixed ends of whole tables while it traces. A group's number of rows is data.
    for (want, refuses) in ((:cells2, false), (:cellsback, false), (:wide4, false), (:given2, false),
                            (:cellsk, true), (:columnsk, true), (:groups4, true))
        @test (want, occursin("\n    raise ImportError(", source(:nan, want).text)) == (want, refuses)
    end
end

python(x::Bool) = x ? "True" : "False"
python(::Nothing) = "None"
python(x::Real) = repr(x)
python(x::AbstractVector) = "[" * join(map(python, x), ", ") * "]"
python(x::AbstractMatrix) = python(collect(eachrow(x)))
python(x::NamedTuple) = "dict(" * join(("$k=" * python(v) for (k, v) in pairs(x)), ", ") * ")"
const DRIVER = raw"""
import importlib, logging, math, sys
import jax, jax.numpy as jnp, numpy as np
jax.config.update("jax_enable_x64", True)
logging.disable(logging.CRITICAL)
sys.path.insert(0, sys.argv[1])
from cases import CASES


def nested(rows):
    return [nested(r) if r and isinstance(r[0], list) else np.array(r, float) for r in rows]


def outcome(call, mode):
    # The value, or None for the error of a slice as this mode reports it.
    try:
        value = float(call())
        jax.effects_barrier()
    except IndexError as e:
        # `prepare_data` reads a list.
        assert "list index out of range" in str(e), e
        return None
    except Exception as e:
        assert "BoundsError: range exceeds array bounds" in str(e), e
        return None
    assert mode == "nan" or not math.isnan(value)
    return None if math.isnan(value) else value


wrong = []
for name, mode, names, traced, constant, cases in CASES:
    module = importlib.import_module(f"{name}_{mode}")
    for given, want, slope in cases:
        arrays = {n: jnp.array(v, float) for n, v in given.items() if n in ("p", "y", "A")}
        ends = {n: given[n] for n in names if n in ("j", "k", "use")}
        rows = {n: nested(given[n]) for n in names if n in ("a", "g")}

        def density(p, ends):
            return module.density(*({**arrays, "p": p, **ends}[n] for n in names if n not in rows), **prepared)

        def prepare():
            global prepared
            prepared = module.prepare_data(**rows) if rows else {}

        def call(how):
            prepare()
            p = arrays["p"]
            at = {n: jnp.asarray(v) for n, v in ends.items()}
            return {"traced": lambda: jax.jit(density)(p, at), "constant": lambda: jax.jit(lambda p: density(p, at))(p),
                    "eager": lambda: density(p, at)}[how]()

        for how in (["traced"] if traced else []) + (["constant"] if constant else []) + ["eager"]:
            got = outcome(lambda: call(how), mode)
            if not (got is None if want is None else got is not None and abs(got - want) < 1e-12):
                wrong.append((name, mode, how, given, got, want))
        if want is not None and len(arrays["p"]):
            prepare()
            at = {n: jnp.asarray(v) for n, v in ends.items()}
            got = jax.grad(lambda p: density(p, at))(arrays["p"])
            np.testing.assert_allclose(got, slope, rtol=1e-6, atol=1e-8, err_msg=f"{name} {mode} {given}")
assert not wrong, "\n".join(map(str, wrong))
print("slices as in Julia")
"""
if !rk_jax_available()
    @test_skip "RK_JAX_PYTHON not set"
else
    @testset "each slice as in Julia" begin
        y, A = [0.5, 2.0], [1.0 2.0 4.0; 0.5 0.25 8.0]
        table = (; p = [0.7, -0.4, 1.3], a = [[0.5], [0.6, 0.7], [0.2, 0.1, -0.3]])
        none = (; p = Float64[], a = V[])
        row(n) = [0.1 * n + 0.2 * i for i in 1:(n % 3 + 1)]
        # Groups of 3 and 5 rows, where `rows[1:4]` misses in the first, and of 5 and 4.
        grouped = ((; p = [0.7, -0.4], g = [map(row, 1:3), map(row, 4:8)]),
                   (; p = [0.7, -0.4], g = [map(row, 1:5), map(row, 5:8)]))
        mktempdir() do dir
            lines = String[]
            for want in (FIXED..., CONSTANT..., BOTH..., COMPUTED..., GIVEN..., GROUPS...)
                f = prepare(spec(want); have = have(want), want)
                inputs = want in GROUPS ? collect(grouped) :
                    [(; t..., y, A, j, k, use) for t in (want in (FIXED..., :cellsk, :widek) ? (table, none) : (table,))
                     for (j, k) in (want in (CONSTANT..., COMPUTED...) ? ((1, 2), (1, 3), (1, 4), (1, 5), (1, 0), (1, -1)) :
                                    want in BOTH ? ((1, 2), (2, 3), (0, 2), (3, 1), (2, 4), (5, 4)) : ((1, 2),))
                     for use in (want === :cellsarm ? (true, false) : (true,))]
                cases = map(inputs) do input
                    at(p) = f((h === :p ? p : input[h] for h in have(want))...)
                    value = try
                        at(input.p)
                    catch e
                        e isa BoundsError || rethrow()
                        nothing
                    end
                    slope = value === nothing ? nothing : rk_fd_gradient(at, input.p)
                    "(" * join((python(NamedTuple{have(want)}(input)), python(value),
                                python(slope)), ", ") * ")"
                end
                for mode in (want in GROUPS || want in (:cells4, :cellsk) ? (:raise, :nan, :chains) :
                             want in COMPUTED ? (:raise,) : (:raise, :nan))
                    write(joinpath(dir, "$(want)_$mode.py"), source(mode, want))
                    push!(lines, "(\"$want\", \"$mode\", (" * join(("\"$h\"" for h in have(want)), ", ") * ",), " *
                        python(!(want in (CONSTANT..., BOTH..., COMPUTED...))) * ", " * python(!(want in COMPUTED)) *
                        ", [" * join(cases, ", ") * "]),")
                end
            end
            write(joinpath(dir, "cases.py"), "CASES = [\n" * join(lines, "\n") * "\n]\n")
            write(joinpath(dir, "driver.py"), DRIVER)
            @test rk_jax_passes(`$(joinpath(dir, "driver.py")) $dir`)
        end
    end
end
end
