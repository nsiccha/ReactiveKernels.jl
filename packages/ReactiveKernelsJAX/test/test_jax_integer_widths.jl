module JAXIntegerWidthsTests
# Julia converts integers of different types to one type before it computes with
# them: `1 - n` of the `UInt8` 200 is the `Int64` -199. In JAX a Python integer, as
# `jax_source` writes a literal or a size, takes the type of the value beside it, so
# the module gave 57, silently (snag jax-integer-lite-b886fab3). Each module here runs
# in JAX, jitted and not, on inputs of their declared types. Values and types are
# those of the native kernel, and where it throws an `InexactError` so does the module.

using LinearAlgebra: dot
using ReactiveKernels, Test
include("jax_python.jl")

@traceable function counted(n)
    s = 0
    for i in 1:n
        s += i
    end
    s
end
@traceable function counted_down(n)
    s = 0
    for i in n:-1:1
        s = 2s % 1000 + i
    end
    s
end
@traceable function waited(n)
    k = 0
    while k + 100 < n
        k += 1
    end
    k
end
@traceable scaled(a, b) = a * b + 1

# --- arithmetic
@kernel below(n::UInt8) = 1 - n
@kernel above(n::Int32) = n + 1
@kernel twice(n::Int32) = 2 * n
@kernel sum_then_one(n::UInt8, m::UInt8) = n + m + 1
@kernel one_then_sum(n::UInt8, m::UInt8) = 1 + n + m
@kernel long_product(n::Int8, m::Int32) = n * n * m * 3
@kernel with_float(n::UInt8, x::Float64) = n * 300 * x
@kernel mixed_signs(n::UInt32, k::Int32) = n + k
@kernel mixed_bytes(n::UInt8, k::Int8) = n + k
@kernel unsigned_plus(n::UInt64, k::Int64) = n + k
@kernel unsigned_minus(n::UInt64) = n - 3
@kernel unsigned_plus_negative(n::UInt64) = n + (-3)
@kernel masked(n::Int8) = n & 255
@kernel flipped(n::UInt8) = xor(n, -1)
@kernel largest(n::UInt8) = max(n, -1)
@kernel smallest(n::UInt8) = min(n, 300)
@kernel largest_signs(n::UInt64, k::Int64) = max(n, k)
@kernel clamped(n::UInt8) = clamp(n, 0, 300)
@kernel either(c::Bool, n::UInt8) = ifelse(c, n, 300) + 1
@kernel either_signs(c::Bool, n::UInt32, k::Int32) = ifelse(c, n, k) + 1
@kernel arms(n::UInt32, k::Int32) = (n > 3 ? n : k) + 1
@kernel same_type(n::UInt8, m::UInt8) = n * m
@kernel declared(n::UInt8) = begin
    y::Int64 = 1 - n
    declared = y
end
# --- comparisons
@kernel less(n::UInt8) = n < 300
@kernel greater(n::UInt8) = n > -1
@kernel equal(n::UInt8) = n == 456
@kernel fits(n::UInt8) = n < 100
@kernel signed_less(n::Int32, k::UInt32) = n < k
@kernel unsigned_less(n::UInt64, k::Int64) = n < k
@kernel unsigned_equal(n::UInt64, k::Int64) = n == k
@kernel at_least(k::Int64, n::UInt64) = k >= n
@kernel above_negative(n::UInt64) = n > -1
# --- division and powers
@kernel modulus(n::UInt8) = mod(n, 256)
@kernel remaining(n::Int8) = rem(n, 300)
@kernel modulus_scaled(n::Int32) = mod(n, 7) * 1_000_000_000
@kernel modulus_signs(n::UInt64, k::Int64) = mod(n, k)
@kernel remaining_signs(k::Int64, n::UInt64) = rem(k, n)
@kernel halved(n::UInt64) = n ÷ 2
@kernel halved_product(n::Int32) = (n ÷ Int32(2)) * n
@kernel quotient_signs(n::UInt64, k::Int64) = div(n, k)
@kernel power(n::Int32) = 2^n
@kernel power_wide(n::Int32, k::Int64) = n^k
@kernel unit_power(n::Int32) = (-1)^n
# --- floats
@kernel half(n::Int32) = n / 2
@kernel logarithm(n::Int32) = log(n)
@kernel root(n::Int32) = sqrt(n)
# --- arrays
@kernel dotted_minus(x::Vector{UInt8}) = 1 .- x
@kernel dotted_twice(x::Vector{Int32}) = 2 .* x
@kernel dotted_power(x::Vector{UInt8}) = 2 .^ x
@kernel dotted_modulus(x::Vector{UInt8}) = mod.(x, 256)
@kernel dotted_greater(x::Vector{UInt8}) = x .> -1
@kernel dotted_unsigned(x::Vector{UInt64}, y::Vector{Int64}) = x .< y
@kernel dotted_logarithm(x::Vector{Int32}) = log.(x)
@kernel dotted_helper(x::Vector{Int32}) = scaled.(x, 2)
@kernel summed(x::Vector{Int32}) = sum(2v for v in x)
@kernel comprehended(x::Vector{UInt8}) = [v + 100 for v in x]
@kernel written(n::UInt8) = [n, 300, -1]
@kernel written_unsigned(n::UInt64) = [n, 3]
@kernel appended(x::Vector{UInt8}) = vcat(x, 300)
@kernel appended_signs(x::Vector{UInt8}, y::Vector{Int8}) = vcat(x, y)
@kernel columns(x::Vector{UInt64}, y::Vector{Int64}) = hcat(x, y)
@kernel cumulative(x::Vector{Int32}) = cumsum(x)
@kernel cumulative_bytes(x::Vector{UInt8}) = cumsum(x)
@kernel summed_from(x::Vector{UInt8}) = sum(x; init = -600)
@kernel member(n::UInt64) = n in (2^60, 5)
@kernel paired(x::Vector{UInt64}, y::Vector{Int64}) = dot(x, y)
@kernel multiplied(a::Matrix{UInt64}, y::Vector{Int64}) = a * y
# --- calls that Julia computes through `signed` and `unsigned`
@kernel as_signed(m::UInt8) = signed(m)
@kernel as_unsigned(n::Int32) = unsigned(n)
@kernel signed_flag(b::Bool) = signed(b)
@kernel converted_signed(m::UInt8) = convert(Signed, m) + 1
@kernel converted_unsigned(n::Int32) = convert(Unsigned, n)
@kernel wide_product(n::Int32, m::UInt8) = widemul(n, m)
@kernel wide_square(n::Int32) = widemul(n, n)
@kernel floored(n::Int32, m::UInt8) = fld(n, m)
@kernel floored_unsigned(m::UInt8, n::Int32) = fld(m, n)
@kernel floored_long(n::UInt64, k::Int64) = fld(n, k)
@kernel floored_widths(n::Int32, k::Int64) = fld(n, k)
@kernel ceiled(m::UInt8) = cld(m, 2)
@kernel ceiled_signed(n::Int32, m::UInt8) = cld(n, m)
@kernel ceiled_unsigned(m::UInt8, n::Int32) = cld(m, n)
@kernel floored_entries(x::Vector{Int32}, y::Vector{UInt8}) = fld.(x, y)
@traceable rounded_product(n, m) = cld(widemul(n, m), m)
@kernel guarded(n::Int32, m::UInt8) = m == 0 ? Int64(0) : rounded_product(n, m)
@kernel wide_too_wide(n::Int64, k::Int64) = widemul(n, k) > 0
# --- sizes, indices and loops
@kernel plus_length(n::UInt8, x::Vector{Float64}) = n + length(x)
@kernel below_length(n::UInt8, x::Vector{Float64}) = n < length(x)
@kernel read_at(n::UInt8, x::Vector{Float64}) = x[n]
@kernel read_after(n::UInt8, x::Vector{Float64}) = x[n + 60]
@kernel read_or(n::Int8, x::Vector{Float64}) = get(x, n, -1.0)
@kernel gathered(i::Vector{UInt8}, x::Vector{Float64}) = x[i]
@kernel sliced(n::UInt8, x::Vector{Float64}) = sum(x[1:n])
@kernel loop(n::UInt8) = counted(n)
@kernel loop_down(n::UInt8) = counted_down(n)
@kernel loop_while(n::UInt8) = waited(n)

const BYTES = UInt8[200, 100, 3]
const WORDS = Int32[2_000_000_000, -5, 7]
const LONG = collect(1.0:300.0)
const LARGE = typemax(Int32)
const CASES = (
    (:below, below, [(UInt8(200),)]), (:above, above, [(LARGE,), (Int32(3),)]),
    (:twice, twice, [(Int32(2_000_000_000),)]),
    (:sum_then_one, sum_then_one, [(UInt8(200), UInt8(100))]),
    (:one_then_sum, one_then_sum, [(UInt8(200), UInt8(100))]),
    (:long_product, long_product, [(Int8(100), Int32(1_000_000_000))]),
    (:with_float, with_float, [(UInt8(200), 0.5)]),
    (:mixed_signs, mixed_signs, [(typemax(UInt32), Int32(1))]),
    (:mixed_bytes, mixed_bytes, [(UInt8(200), Int8(-1)), (UInt8(200), Int8(100))]),
    (:unsigned_plus, unsigned_plus, [(UInt64(2)^63 + 1, 1), (UInt64(3), -5)]),
    (:unsigned_minus, unsigned_minus, [(UInt64(1),), (UInt64(2)^63 + 9,)]),
    (:unsigned_plus_negative, unsigned_plus_negative, [(UInt64(1),), (UInt64(2)^63 + 9,)]),
    (:masked, masked, [(Int8(-1),)]), (:flipped, flipped, [(UInt8(3),)]),
    (:largest, largest, [(UInt8(200),)]), (:smallest, smallest, [(UInt8(200),)]),
    (:largest_signs, largest_signs, [(UInt64(2)^60 + 1, 7), (UInt64(3), -7)]),
    (:clamped, clamped, [(UInt8(200),)]), (:same_type, same_type, [(UInt8(200), UInt8(3))]),
    (:declared, declared, [(UInt8(200),)]), (:either, either, [(true, UInt8(200)), (false, UInt8(200))]),
    (:arms, arms, [(UInt32(7), Int32(-7)), (UInt32(2), Int32(-7))]),
    (:either_signs, either_signs, [(true, UInt32(7), Int32(-7)), (false, UInt32(7), Int32(-7))]),
    (:less, less, [(UInt8(200),)]), (:greater, greater, [(UInt8(200),)]),
    (:equal, equal, [(UInt8(200),)]), (:fits, fits, [(UInt8(200),), (UInt8(3),)]),
    (:signed_less, signed_less, [(Int32(-1), typemax(UInt32)), (Int32(3), UInt32(2))]),
    (:unsigned_less, unsigned_less, [(UInt64(2)^60, 2^60 + 1), (UInt64(5), -5)]),
    (:unsigned_equal, unsigned_equal, [(UInt64(2)^60 + 1, 2^60), (UInt64(5), 5), (typemax(UInt64), -1)]),
    (:at_least, at_least, [(2^60, UInt64(2)^60 + 1), (-1, UInt64(5)), (6, UInt64(5))]),
    (:above_negative, above_negative, [(UInt64(3),)]),
    (:modulus, modulus, [(UInt8(200),)]), (:remaining, remaining, [(Int8(-100),)]),
    (:modulus_scaled, modulus_scaled, [(Int32(13),)]),
    (:modulus_signs, modulus_signs, [(UInt64(10), -7), (UInt64(2)^63 + 5, -7), (UInt64(14), 7)]),
    (:remaining_signs, remaining_signs, [(-10, UInt64(7)), (10, UInt64(7)), (-10, UInt64(2)^63)]),
    (:halved, halved, [(typemax(UInt64),)]), (:halved_product, halved_product, [(Int32(2_000_000_000),)]),
    (:quotient_signs, quotient_signs, [(UInt64(10), -7), (UInt64(2)^63 + 5, -7), (UInt64(14), 7)]),
    (:power, power, [(Int32(40),)]), (:power_wide, power_wide, [(Int32(10), 12)]),
    (:unit_power, unit_power, [(Int32(-3),), (Int32(4),)]),
    (:half, half, [(LARGE,)]), (:logarithm, logarithm, [(LARGE,)]), (:root, root, [(LARGE,)]),
    (:dotted_minus, dotted_minus, [(BYTES,)]), (:dotted_twice, dotted_twice, [(WORDS,)]),
    (:dotted_power, dotted_power, [(UInt8[40, 3],)]), (:dotted_modulus, dotted_modulus, [(BYTES,)]),
    (:dotted_greater, dotted_greater, [(BYTES,)]),
    (:dotted_unsigned, dotted_unsigned, [(UInt64[1, 2, typemax(UInt64)], [2, -1, -1])]),
    (:dotted_logarithm, dotted_logarithm, [(Int32[LARGE, 5],)]), (:dotted_helper, dotted_helper, [(WORDS,)]),
    (:summed, summed, [(WORDS,)]), (:comprehended, comprehended, [(BYTES,)]),
    (:written, written, [(UInt8(200),)]), (:written_unsigned, written_unsigned, [(UInt64(2)^60 + 1,)]),
    (:appended, appended, [(BYTES,)]), (:appended_signs, appended_signs, [(BYTES, Int8[100, 1]), (BYTES, Int8[100, -1])]),
    (:columns, columns, [(UInt64[2^60 + 1, 3], [300, 1]), (UInt64[2^60 + 1, 3], [300, -1])]),
    (:summed_from, summed_from, [(BYTES,)]), (:member, member, [(UInt64(2)^60 + 1,), (UInt64(5),)]),
    (:paired, paired, [(UInt64[2^60 + 1, 3], [1, -1])]),
    (:multiplied, multiplied, [(UInt64[2^60+1 6; 5 6], [3, -1])]),
    (:cumulative, cumulative, [(Int32[LARGE, LARGE],)]), (:cumulative_bytes, cumulative_bytes, [(BYTES,)]),
    (:as_signed, as_signed, [(UInt8(200),), (UInt8(3),)]), (:as_unsigned, as_unsigned, [(Int32(-7),), (LARGE,)]),
    (:signed_flag, signed_flag, [(true,)]), (:converted_signed, converted_signed, [(UInt8(100),), (UInt8(200),)]),
    (:converted_unsigned, converted_unsigned, [(Int32(7),), (Int32(-1),)]),
    (:wide_product, wide_product, [(LARGE, UInt8(200)), (Int32(-7), UInt8(3))]),
    (:wide_square, wide_square, [(LARGE,), (typemin(Int32),)]),
    (:floored, floored, [(Int32(7), UInt8(2)), (Int32(-7), UInt8(2)), (Int32(-8), UInt8(2)), (typemin(Int32), UInt8(3))]),
    (:floored_unsigned, floored_unsigned, [(UInt8(7), Int32(2)), (UInt8(7), Int32(-2)), (UInt8(8), Int32(-2))]),
    (:floored_long, floored_long, [(UInt64(2)^60 + 1, 3), (UInt64(2)^63 + 9, 7), (UInt64(2)^60 + 1, -3)]),
    (:floored_widths, floored_widths, [(Int32(-7), 2), (Int32(7), -2)]),
    (:ceiled, ceiled, [(UInt8(7),), (UInt8(8),), (UInt8(255),)]),
    (:ceiled_signed, ceiled_signed, [(Int32(7), UInt8(2)), (Int32(-7), UInt8(2))]),
    (:ceiled_unsigned, ceiled_unsigned, [(UInt8(7), Int32(2)), (UInt8(7), Int32(-2))]),
    (:floored_entries, floored_entries, [(Int32[7, -7, -8], UInt8[2, 2, 2]), (Int32[], UInt8[])]),
    (:guarded, guarded, [(Int32(-7), UInt8(0)), (LARGE, UInt8(201))]),
    (:plus_length, plus_length, [(UInt8(200), LONG)]), (:below_length, below_length, [(UInt8(200), LONG)]),
    (:read_at, read_at, [(UInt8(200), LONG)]), (:read_after, read_after, [(UInt8(200), LONG)]),
    (:read_or, read_or, [(Int8(100), LONG), (Int8(-3), LONG)]),
    (:gathered, gathered, [(UInt8[200, 3], LONG)]), (:sliced, sliced, [(UInt8(255), LONG), (UInt8(0), LONG)]),
    (:loop, loop, [(UInt8(255),)]), (:loop_down, loop_down, [(UInt8(255),), (UInt8(0),)]),
    (:loop_while, loop_while, [(UInt8(200),)]),
)

# The first recipes of this kernel run in NumPy, whose rules are its own too.
@kernel prepared(k::Int32, u::UInt8, v::Vector{UInt8}, x::Float64) = begin
    a = 2 * k
    b = 1 - u
    c = sum(v .+ 100)
    d = k / 2
    e = 2^u
    f = log(u)
    g = counted(u)
    prepared = x * a + b + c + d + e + f + g
end
const PREPARED = (k = Int32(2_000_000_000), u = UInt8(40), v = BYTES)
# Keep each prepared result separate. A floating-point sum can hide a one-unit
# rounding error next to a UInt64 quotient.
@kernel prepared_calls(n::Int32, m::UInt8, l::UInt64, x::Float64) = begin
    a = signed(m)
    b = unsigned(n)
    c = widemul(n, m)
    d = fld(n, m)
    e = fld(m, n)
    f = cld(m, 2)
    g = cld(n, m)
    h = fld(l, n)
    prepared_calls = (a, b, c, d, e, f, g, h, x * a)
end
const PREPARED_CALLS = (n = Int32(-7), m = UInt8(201), l = UInt64(2)^63 + 9)
# A prepared integer that sets a shape is a Python integer while JAX traces, and stays one.
@kernel sized(n::UInt8, x::Vector{Float64}) = sum(x[1:(n + 60)])

# A value as NumPy holds it, with its Julia type.
number(x::Bool) = x ? "True" : "False"
number(x::Integer) = string(BigInt(x))
number(x::AbstractFloat) = repr(Float64(x))
dtype(T) = T === Bool ? "np.bool_" : "np." * lowercase(string(T))
typed(x::Number) = dtype(typeof(x)) * "(" * number(x) * ")"
listed(x::AbstractVector) = "[" * join(number.(x), ", ") * "]"
listed(x::AbstractMatrix) = "[" * join(listed.(eachrow(x)), ", ") * "]"
typed(x::AbstractArray) = "np.asarray(" * listed(x) * ", dtype=" * dtype(eltype(x)) * ")"

# Julia converts the entries of an array with `convert`, which throws where `%` wraps.
typed(::InexactError) = "None"
answer(native, args) = try native(args...) catch e; e isa InexactError ? e : rethrow() end

@testset "jax_source computes with integers of two types as Julia does" begin
    mktempdir() do dir
        open(joinpath(dir, "cases.py"), "w") do io
            println(io, "import numpy as np\nCASES = [")
            for (name, k, cases) in CASES
                write(joinpath(dir, "w_$name.py"), jax_source(k; want = name))
                native = prepare(k; want = name)
                for args in cases
                    println(io, "    (\"w_", name, "\", (", join(typed.(args), ", "), ",), ", typed(answer(native, args)), "),")
                end
            end
            println(io, "]\nDATA = dict(", join(("$name=" * typed(v) for (name, v) in pairs(PREPARED)), ", "), ")")
            println(io, "PREPARED = ", typed(prepare(prepared; want = :prepared)(PREPARED..., 1.5)))
            println(io, "CALLS = dict(", join(("$name=" * typed(v) for (name, v) in pairs(PREPARED_CALLS)), ", "), ")")
            expected = prepare(prepared_calls; want = :prepared_calls)(PREPARED_CALLS..., 1.5)
            println(io, "PREPARED_CALLS = (", join(typed.(expected), ", "), ")")
            println(io, "LONG = ", typed(LONG), "\nSIZED = ", typed(prepare(sized; want = :sized)(UInt8(200), LONG)))
        end
        write(joinpath(dir, "w_prepared.py"), jax_source(prepared; want = :prepared, data = keys(PREPARED)))
        write(joinpath(dir, "w_prepared_calls.py"), jax_source(prepared_calls; want = :prepared_calls, data = keys(PREPARED_CALLS)))
        write(joinpath(dir, "w_sized.py"), jax_source(sized; want = :sized, data = (:n,)))
        write(joinpath(dir, "w_narrow.py"), jax_source(below; want = :below, float_type = Float32))
        write(joinpath(dir, "check.py"), raw"""
import importlib, sys, warnings
import jax, numpy as np

warnings.simplefilter("error")
# NumPy reports that `n * m` of two of its scalars wraps, as Julia's does.
warnings.filterwarnings("ignore", "overflow encountered in scalar", RuntimeWarning)
sys.path.insert(0, sys.argv[1])

# A module of 32-bit numbers, before another one turns 64 bits on.
narrow = importlib.import_module("w_narrow").kernel
assert int(jax.jit(narrow)(np.uint8(200))) == -199

from cases import CALLS, CASES, DATA, LONG, PREPARED, PREPARED_CALLS, SIZED

failures = []
def check(label, call, want):
    try:
        got = np.asarray(call())
    except Exception as e:
        if want is None and "InexactError" in str(e):
            return
        failures.append((label, type(e).__name__, str(e).splitlines()[:1], want))
        return
    if want is None:
        failures.append((label, got, "no InexactError"))
        return
    same = np.allclose(got, want, rtol=1e-15, atol=0) if want.dtype.kind == "f" else np.array_equal(got, want)
    if got.dtype != want.dtype or got.shape != want.shape or not same:
        failures.append((label, got.dtype, got, want))

for name, args, want in CASES:
    kernel = importlib.import_module(name).kernel
    check((name, "jit"), lambda: jax.jit(kernel)(*args), want)
    check((name, "eager"), lambda: kernel(*args), want)
module = importlib.import_module("w_prepared")
check("prepared", lambda: jax.jit(module.kernel)(1.5, **module.prepare_data(**DATA)), PREPARED)
module = importlib.import_module("w_prepared_calls")
prepared = module.prepare_data(**CALLS)
results = jax.jit(module.kernel)(1.5, **prepared)
assert len(results) == len(PREPARED_CALLS)
for i, want in enumerate(PREPARED_CALLS):
    check(("prepared calls", i), lambda: results[i], want)
assert jax.grad(lambda x: module.kernel(x, **prepared)[-1])(1.5) == PREPARED_CALLS[0]
module = importlib.import_module("w_sized")
check("sized", lambda: jax.jit(module.kernel)(LONG, **module.prepare_data(n=np.uint8(200))), SIZED)
for failure in failures:
    print(*failure)
sys.exit(1 if failures else 0)
""")
        if rk_jax_available()
            @test rk_jax_passes(`$(joinpath(dir, "check.py")) $dir`)
        else
            @test_skip "JAX is needed (RK_JAX_PYTHON)"
        end
    end
end

@testset "only operands of different types are converted" begin
    text(k, want) = jax_source(k; want).text
    @test occursin("1 - jnp.asarray(n, dtype=jnp.int64)", text(below, :below))
    @test occursin("n * m", text(same_type, :same_type))
    # The literal 100 is a `uint8` too.
    @test occursin("n < 100", text(fits, :fits))
end

@testset "a product that needs 128 bits is refused by name" begin
    # Neither the device nor the NumPy preparation path has an Int128 dtype.
    for data in (nothing, (:n, :k))
        refused = try
            jax_source(wide_too_wide; want = :wide_too_wide, data)
            nothing
        catch e
            e
        end
        @test refused isa JAXEmissionError
        @test occursin("`widemul` of `Int64` and `Int64`", sprint(showerror, refused))
    end
end

end
