module TestJSComplex

# Complex numbers and AbstractFFTs' transforms in `js_source` modules
# (src/js_complex.jl), run in Node.js and compared with native Julia: the
# kernel's `prepare` for arithmetic, and a direct O(n^2) discrete Fourier sum
# for the transforms, which need no native FFT provider.

using ReactiveKernels, Test
import ReactiveKernelsJS

const SCALARS = (:add, :sub, :mul, :radd, :addr, :rsub, :subr, :rmul, :mulr, :divr, :neg, :mul3, :add3,
                 :re, :imz, :norm2, :conjugate, :ipow, :bpow, :square, :cube, :built, :built2, :widened,
                 :imaginary, :imaginary2, :shifted, :rotated, :eq, :ne, :eqr, :ner, :zz, :oo, :imx,
                 :modulus, :inverse, :rpow, :half, :reciprocal, :reciprocal2, :npow,
                 :lifted, :lowered, :turned)
# Julia's `muladd` may fuse in `inv`, and `abs`, `cis` and a real power use
# JavaScript's `Math`: these agree to rounding, the others exactly. `unit`
# (`cis(x)`, which raises a DomainError for an infinite `x`) is checked alone.
const ROUNDED = (:modulus, :inverse, :rpow, :half, :reciprocal, :reciprocal2, :npow)

@kernel complex_ops(z::ComplexF64, w::ComplexF64, x::Float64, n::Int, p::Float64, b::Bool) = begin
    add = z + w
    sub = z - w
    mul = z * w
    radd = x + z
    addr = z + x
    rsub = x - z
    subr = z - x
    rmul = x * z
    mulr = z * x
    divr = z / x
    neg = -z
    mul3 = z * w * z
    add3 = z + w + x
    re = real(z)
    imz = imag(z)
    norm2 = abs2(z)
    conjugate = conj(z)
    ipow = z^abs(n)
    bpow = z^b
    square = z^2
    cube = z^3
    built = complex(x, p)
    built2 = Complex(x, p)
    widened = ComplexF64(x)
    imaginary = x * im
    imaginary2 = im * x
    shifted = x + im
    rotated = z * im
    eq = z == w
    ne = z != w
    eqr = z == x
    ner = x != z
    zz = zero(z)
    oo = one(z)
    imx = imag(x)
    modulus = abs(z)
    inverse = inv(z)
    rpow = z^p
    half = z^0.5
    unit = cis(x)
    reciprocal = z^-1
    reciprocal2 = z^-2
    npow = z^n
    # Julia's `Complex` `+`, `-` and `*` keep `im`'s `Bool` parts: `im + z`
    # keeps a `-0.0` real part and `im * z` the strong zero of `false * Inf`.
    lifted = im + z
    lowered = z - im
    turned = im * z
end

same(a, b) = isequal(a, b)
close(a::Number, b::Number) = isequal(a, b) ||
    (isfinite(a) && isfinite(b) && isapprox(a, b; rtol = 1e-13, atol = 1e-300))
close(a::Complex, b::Complex) = close(real(a), real(b)) && close(imag(a), imag(b))
close(a::Bool, b::Bool) = a == b

@testset "JavaScript complex numbers" begin
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "no node on the PATH"
    else
        have = (:z, :w, :x, :n, :p, :b)
        native = prepare(complex_ops; have, want = SCALARS)
        source = ReactiveKernels.js_source(complex_ops; have, want = SCALARS, name = :ops,
            types = (; z = ComplexF64, w = ComplexF64, x = Float64, n = Int, p = Float64, b = Bool))
        zs = (1.5 - 2.25im, -0.0 + 0.0im, 0.0 - 0.0im, 3.0 + 0.0im, -2.0 - 0.0im, -1.0 + 1e-300im,
              1e300 + 1e300im, 1e-310 - 2e-310im, Inf + 1.0im, 1.0 - Inf * im, NaN + 0.0im, 0.6 + 0.8im,
              1.0 + 0.0im)
        cases = [(z, w, x, n, p, b) for (k, z) in enumerate(zs)
                 for (w, x, n, p, b) in ((0.5 + 4.0im, 0.75, 3, 0.5, true), (z, -2.0, -2, -1.25, false),
                                         (2.0 - 1.0im, Inf, 0, 0.0, iseven(k)), (1.0im, -0.0, 7, 2.0, true),
                                         # Julia's `1.0^NaN` and `1.0^-Inf` are `1.0`
                                         (-0.5 + 0.0im, NaN, 1, NaN, false), (Inf - 0.0im, 1.0, -3, -Inf, true))]
        results = ReactiveKernels.js_run(source, :ops, cases)
        for (c, r) in zip(cases, results)
            @test r.error === nothing
            r.error === nothing || continue
            expected = native(c...)
            for (k, name) in enumerate(SCALARS)
                ok = name in ROUNDED ? close(r.value[k], expected[k]) : same(r.value[k], expected[k])
                ok || @info "complex operation differs" name c js = r.value[k] native = expected[k]
                @test ok
            end
        end

        # A real input for a complex one is refused at the boundary.
        bad = ReactiveKernels.js_run(source, :ops, [(1.0, 1.0im, 0.0, 1, 1.0, true)])
        @test only(bad).error == "ArgumentError"

        # `cis(x)` is Julia's `sincos(x)`: a DomainError for `x = ±Inf`.
        cis_native = prepare(complex_ops; have, want = :unit)
        cis_source = ReactiveKernels.js_source(complex_ops; have, want = :unit, name = :unit,
            types = (; z = ComplexF64, w = ComplexF64, x = Float64, n = Int, p = Float64, b = Bool))
        cis_cases = [(0.0im, 0.0im, x, 1, 1.0, true) for x in (0.75, -2.0, -0.0, 1e300, NaN, Inf, -Inf)]
        for (c, r) in zip(cis_cases, ReactiveKernels.js_run(cis_source, :unit, cis_cases))
            expected = try cis_native(c...) catch e; e end
            if expected isa Exception
                @test r.error == string(nameof(typeof(expected)))
            else
                @test r.error === nothing && close(r.value, expected)
            end
        end
    end
end

# Complex vectors: built, read, written (with Julia's conversion of a real
# value), broadcast and copied, inputs left unchanged.
function complex_buffer(v::Vector{ComplexF64}, xs::Vector{Float64})
    out = zeros(ComplexF64, length(v))
    for i in eachindex(v)
        out[i] = v[i] * xs[i] + xs[i]
    end
    length(xs) > 0 && (out[1] = xs[1])
    out
end
function complex_fill(z::ComplexF64, n::Int)
    a = fill(z, n)
    b = ones(ComplexF64, n)
    c = Vector{ComplexF64}(undef, n)
    for i in 1:n
        c[i] = a[i] - b[i] * i
    end
    s = similar(c)
    for i in eachindex(s)
        s[i] = conj(c[i])
    end
    s
end
@kernel complex_vectors(v::Vector{ComplexF64}, xs::Vector{Float64}, z::ComplexF64, n::Int) = begin
    parts = complex.(xs, 2 .* xs)
    products = v .* parts
    sums = v + parts
    differences = v - parts
    scaled = 2.5 * v
    halved = v / 2.0
    negated = -v
    reals = real.(v)
    imags = imag.(v)
    squares = abs2.(v)
    buffer = complex_buffer(v, xs)
    filled = complex_fill(z, n)
    copied = copy(v)
    total = length(v)
end
const VECTORS = (:parts, :products, :sums, :differences, :scaled, :halved, :negated, :reals, :imags,
                 :squares, :buffer, :filled, :copied, :total)

@testset "JavaScript complex vectors" begin
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "no node on the PATH"
    else
        have = (:v, :xs, :z, :n)
        native = prepare(complex_vectors; have, want = VECTORS)
        source = ReactiveKernels.js_source(complex_vectors; have, want = VECTORS, name = :vectors,
            types = (; v = Vector{ComplexF64}, xs = Vector{Float64}, z = ComplexF64, n = Int))
        cases = [(complex.(sin.(1.0:m), cos.(1.0:m)), collect(-1.0:(m - 2)), 0.5 - 1.5im, m)
                 for m in (0, 1, 2, 5, 17)]
        for vectors in (:array, :float64array)
            for (c, r) in zip(cases, ReactiveKernels.js_run(source, :vectors, cases; vectors))
                @test r.error === nothing
                @test isequal(r.value, native(c...))
                @test !r.inputs_mutated
            end
        end
        mismatched = ReactiveKernels.js_run(source, :vectors, [(ComplexF64[1, 2], [1.0], 0.0im, 1)])
        @test only(mismatched).error == "DimensionMismatch"
        malformed = ReactiveKernels.js_run(source, :vectors, [([1.0, 2.0], [1.0, 2.0], 0.0im, 1)])
        @test only(malformed).error == "ArgumentError"
    end
end

include("fixtures/js_fourier.jl")

# FFTA or FFTW loaded by a previous test makes Julia infer a native result
# and can mask the missing return. Repeat just the Fourier cases in isolation.
if any(m -> nameof(m) in (:FFTA, :FFTW, :FourierTools), Base.loaded_modules_array())
    @testset "JavaScript Fourier transforms without a native provider" begin
        file = joinpath(@__DIR__, "fixtures", "js_fourier.jl")
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $file`
        @test success(pipeline(cmd; stdout = stdout, stderr = stderr))
    end
end

# Translation refusals: the operations outside `cpp_source`'s complex set
# raise `JSEmissionError` naming the operation (js_source's contract for an
# untranslated construct).
complex_quotient(z, w) = z / w
@kernel complex_division(z::ComplexF64, w::ComplexF64) = begin
    q = complex_quotient(z, w)
end
@kernel complex_exp(z::ComplexF64) = begin
    e = exp(z)
end
@kernel single_precision(x::Float32) = begin
    c = Complex(x, x)
end

@testset "JavaScript complex refusals" begin
    @test_throws r"division by a complex number" ReactiveKernels.js_source(complex_division;
        have = (:z, :w), want = :q, types = (; z = ComplexF64, w = ComplexF64))
    @test_throws r"`exp` of a complex number" ReactiveKernels.js_source(complex_exp;
        have = (:z,), want = :e, types = (; z = ComplexF64))
    @test_throws ReactiveKernels.JSEmissionError ReactiveKernels.js_source(single_precision;
        have = (:x,), want = :c, types = (; x = Float32))
end

end
