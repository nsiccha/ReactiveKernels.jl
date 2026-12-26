module JAXIntegerDataTests
# `prepare_data` casts its raw data to the declared types. A number that an integer type or
# `Bool` does not hold raises an error that names the entry, where NumPy's cast alone made
# 1.5 a 1 and the module computed with it (snag `prepare-data-cas-307a5ccb`).
using ReactiveKernels, Test
include("jax_python.jl")

struct Layout
    m::Int
    w::Float64
end
const Config = @NamedTuple{m::Int, inner::@NamedTuple{level::Int32}}
# `n` sets a size, `offset` is read by the functions, `k` by `prepare_data`.
@kernel scalars(x::Vector{Float64}, n::Int, offset::Int, k::Int, one::UInt8, flag::Bool, big::BigInt,
                cfg::Config, pair::Tuple{Int,Float64}, layout::Layout) = begin
    head = sum(x[i] for i in 1:n)
    total = head + offset + 2.0 * k + one + flag + Float64(big) + cfg.m + cfg.inner.level +
            pair[1] * pair[2] + layout.m * layout.w
    return total
end
@kernel arrays(x::Vector{Float64}, counts::Vector{Int}, table::Matrix{Int}, small::Vector{UInt8},
               mask::Vector{Bool}, rows::Vector{Vector{Int}}, nested::Vector{Vector{Vector{Int}}},
               pairs::Vector{Tuple{Int,Float64}}, cells::Vector{Tuple{Int,Vector{Int}}}) = begin
    s = sum(x)
    by_row = plate(rows, Ref(s)) do r, t
        t * sum(r)
    end
    by_group = plate(nested, Ref(s)) do group, t
        parts = plate(group) do r
            t * sum(r)
        end
        sum(parts)
    end
    weighted = s * sum(p[1] * p[2] for p in pairs) + s * sum(c[1] + sum(c[2]) for c in cells)
    total = s * (sum(counts) + sum(table) + sum(small) + sum(mask)) + sum(by_row) + sum(by_group) + weighted
    return total
end
@kernel floats(x::Vector{Float64}, y::Vector{Float64}, rows::Vector{Vector{Float64}}, w::Float64) = begin
    parts = plate(rows, Ref(w)) do r, a
        a * sum(r)
    end
    total = sum(x .* y) + sum(parts)
    return total
end

const X = [1.0, 10.0, 100.0]
const SCALARS = (n = 2, offset = 1, k = 1, one = 0x03, flag = true, big = big(5),
                 cfg = (m = 4, inner = (level = Int32(6),)), pair = (7, 0.5), layout = Layout(8, 0.25))
const ARRAYS = (counts = [1, 2], table = [1 2; 3 4], small = UInt8[1, 2], mask = [true, false],
                rows = [[1, 2], [3]], nested = [[[1, 2], [3]], [[4]]], pairs = [(1, 2.0), (3, 4.0)],
                cells = [(1, [1, 2]), (2, [3])])
source(kernel, data) = jax_source(kernel; have = (:x, keys(data)...), want = :total, data = keys(data))
native(kernel, data) = prepare(kernel; have = (:x, keys(data)...), want = :total)(X, data...)

@testset "the native kernel refuses a Float64 for an integer" begin
    for (name, bad) in (:n => 2.5, :offset => 1.5, :k => 1.5, :flag => 2.0, :pair => (1.5, 0.5))
        @test_throws MethodError native(scalars, merge(SCALARS, (; name => bad)))
    end
    @test_throws MethodError native(arrays, merge(ARRAYS, (counts = [1.5, 2.0],)))
end

@testset "only integers and Bools are checked" begin
    text = source(floats, (y = X, rows = [[1.0], [2.0, 3.0]], w = 2.0)).text
    @test !occursin("_rk_integer", text)
    @test occursin("rows = [np.asarray(a, dtype=np.float64) for a in rows]", text)
end

@testset "prepare_data refuses a number that the type does not hold" begin
    if rk_jax_available()
        mktempdir() do dir
            write(joinpath(dir, "scalars.py"), source(scalars, SCALARS))
            write(joinpath(dir, "arrays.py"), source(arrays, ARRAYS))
            write(joinpath(dir, "expected.py"), "SCALARS = $(native(scalars, SCALARS))\nARRAYS = $(native(arrays, ARRAYS))\n")
            write(joinpath(dir, "check.py"), raw"""
import warnings
import numpy as np
import arrays, scalars, expected

warnings.simplefilter("error")
x = np.array([1.0, 10.0, 100.0])
nan, inf = float("nan"), float("inf")


def check(module, good, value, kept, refused):
    def run(**changed):
        return float(module.kernel(x, **module.prepare_data(**{**good, **changed})))
    np.testing.assert_allclose(run(), value, rtol=1e-14)
    # A cast that keeps the numbers is made.
    for name, given in kept:
        np.testing.assert_allclose(run(**{name: given}), value, rtol=1e-14, err_msg=repr((name, given)))
    for name, given, message in refused:
        try:
            got = run(**{name: given})
        except ValueError as e:
            assert str(e) == message + " does not hold", (name, given, str(e))
        else:
            raise AssertionError((name, given, got))


config = lambda m, level: dict(m=m, inner=dict(level=level))
check(scalars, dict(n=2, offset=1, k=1, one=3, flag=True, big=5, cfg=config(4, 6), pair=(7, 0.5), layout=(8, 0.25)),
      expected.SCALARS,
      [("n", 2.0), ("n", np.int8(2)), ("n", np.float32(2)), ("offset", 1.0), ("offset", True), ("offset", np.True_),
       ("k", np.array(1.0)), ("one", 3.0), ("one", np.int64(3)), ("flag", 1), ("flag", 1.0), ("flag", np.True_),
       ("big", 5.0), ("cfg", config(4.0, 6.0)), ("cfg", config(np.int16(4), np.int64(6))), ("pair", (7.0, 0.5)),
       ("layout", (8.0, 0.25))],
      [("n", 2.5, "`n` is 2.5, which Int64"), ("offset", 1.5, "`offset` is 1.5, which Int64"),
       ("k", 1.5, "`k` is 1.5, which Int64"), ("k", np.float64(1.5), "`k` is 1.5, which Int64"),
       ("k", nan, "`k` is nan, which Int64"), ("k", inf, "`k` is inf, which Int64"),
       ("k", 2.0**63, "`k` is 9.223372036854776e+18, which Int64"), ("k", None, "`k` is None, which Int64"),
       ("one", 300, "`one` is 300, which UInt8"), ("one", -1, "`one` is -1, which UInt8"),
       ("flag", 2, "`flag` is 2, which Bool"), ("flag", "0", "`flag` is '0', which Bool"),
       ("big", 5.5, "`big` is 5.5, which BigInt"), ("big", inf, "`big` is inf, which BigInt"),
       ("cfg", config(1.5, 6), "`cfg.m` is 1.5, which Int64"),
       ("cfg", config(4, 2**31), "`cfg.inner.level` is 2147483648, which Int32"),
       ("pair", (1.5, 0.5), "`pair[0]` is 1.5, which Int64"),
       ("layout", (1.5, 0.25), "`layout.m` is 1.5, which Int64")])

nested, pairs, cells = [[[1, 2], [3]], [[4]]], [(1, 2.0), (3, 4.0)], [(1, [1, 2]), (2, [3])]
check(arrays, dict(counts=[1, 2], table=[[1, 2], [3, 4]], small=[1, 2], mask=[True, False], rows=[[1, 2], [3]],
                   nested=nested, pairs=pairs, cells=cells), expected.ARRAYS,
      [("counts", [1.0, 2.0]), ("counts", np.array([1.0, 2.0], np.float16)), ("counts", np.array([1, 2], np.uint64)),
       ("counts", np.array([1, 2], object)), ("counts", ["1", "2"]), ("table", np.array([[1.0, 2.0], [3.0, 4.0]])),
       ("small", np.array([1, 2])), ("mask", [1, 0]), ("mask", np.array([1.0, 0.0])), ("rows", [[1.0, 2.0], [3]]),
       ("nested", [[[1.0, 2.0], [3]], [[4]]]), ("pairs", [(1.0, 2.0), (3, 4.0)]), ("cells", [(1.0, [1, 2]), (2, [3.0])])],
      [("counts", [1.5, 2.0], "`counts[0]` is 1.5, which Int64"),
       ("counts", np.array([1.0, 2.5], np.float32), "`counts[1]` is 2.5, which Int64"),
       ("counts", np.array([1.0, nan]), "`counts[1]` is nan, which Int64"),
       ("counts", [1, None], "`counts[1]` is None, which Int64"),
       # 2^63 - 1 as a float is 2^63: only the range tells the two apart where a cast saturates.
       ("counts", np.array([2.0**63, 0.0]), "`counts[0]` is 9.223372036854776e+18, which Int64"),
       ("counts", np.array([1, 2**63], np.uint64), "`counts[1]` is 9223372036854775808, which Int64"),
       ("table", np.array([[1.0, 2.0], [3.5, 4.0]]), "`table[1][0]` is 3.5, which Int64"),
       ("small", np.array([1, 300]), "`small[1]` is 300, which UInt8"),
       ("small", np.array([-1, 2]), "`small[0]` is -1, which UInt8"),
       ("mask", [1, 2], "`mask[1]` is 2, which Bool"), ("mask", ["0", "1"], "`mask[0]` is '0', which Bool"),
       ("rows", [[1, 2], [3.5]], "`rows[1][0]` is 3.5, which Int64"),
       ("nested", [[[1, 2], [3]], [[4.5]]], "`nested[1][0][0]` is 4.5, which Int64"),
       ("pairs", [(1, 2.0), (1.5, 4.0)], "`pairs[1][0]` is 1.5, which Int64"),
       ("cells", [(1, [1, 2]), (2, [3.5])], "`cells[1][1][0]` is 3.5, which Int64")])

# Integers beside a float in one list are not rounded with it.
counts = arrays._rk_integers([2**60 + 1, 1.0, 2**63 - 1], "counts", "Int64", np.int64)
assert counts.dtype == np.int64 and counts.tolist() == [2**60 + 1, 1, 2**63 - 1]
assert arrays._rk_integers([], "counts", "Int64", np.int64).dtype == np.int64
print("ok")
""")
            errors = joinpath(dir, "stderr.txt")
            output = try
                read(pipeline(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`; stderr = errors), String)
            catch
                read(errors, String)
            end
            @test output == "ok\n"
            output == "ok\n" || println(output)
        end
    else
        @test_skip "JAX is needed (RK_JAX_PYTHON)"
    end
end
end
