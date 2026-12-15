module TestJSComplex

# Complex numbers and AbstractFFTs' transforms in `js_source` modules
# (src/js_complex.jl), run in Node.js and compared with native Julia: the
# kernel's `prepare` for arithmetic, and a direct O(n^2) discrete Fourier sum
# for the transforms, so no FFT provider is loaded.

using ReactiveKernels, Test
import AbstractFFTs
using AbstractFFTs: fft, ifft, bfft, rfft, irfft, brfft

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
    if ReactiveKernels._js_default_node() === nothing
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
    if ReactiveKernels._js_default_node() === nothing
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

# The six transforms against the direct sum, at power-of-two lengths (radix 2)
# and others (Bluestein).
dft(v, sign) = [sum(v[k + 1] * cis(sign * 2pi * j * k / length(v)) for k in 0:(length(v) - 1); init = 0.0im)
                for j in 0:(length(v) - 1)]
@kernel js_transforms(x::Vector{Float64}, z::Vector{ComplexF64}) = begin
    forward = fft(z)
    forward_real = fft(x)
    inverse = ifft(z)
    inverse_real = ifft(x)
    backward = bfft(z)
    half = rfft(x)
    restored = irfft(rfft(x), length(x))
    unscaled = brfft(rfft(x), length(x))
end
const TRANSFORMS = (:forward, :forward_real, :inverse, :inverse_real, :backward, :half, :restored, :unscaled)
@kernel js_irfft(X::Vector{ComplexF64}, d::Int) = begin
    y = irfft(X, d)
end
@kernel js_brfft(X::Vector{ComplexF64}, d::Int) = begin
    y = brfft(X, d)
end

@testset "JavaScript Fourier transforms" begin
    if ReactiveKernels._js_default_node() === nothing
        @test_skip "no node on the PATH"
    else
        source = ReactiveKernels.js_source(js_transforms; have = (:x, :z), want = TRANSFORMS, name = :transforms,
            types = (; x = Vector{Float64}, z = Vector{ComplexF64}))
        ns = (1, 2, 3, 4, 5, 8, 12, 16, 17, 31, 64, 100)
        cases = [(sin.(1.0:n) .+ 0.25, complex.(cos.(0.5 .* (1:n)), sin.(1.0:n) .- 0.5)) for n in ns]
        for (c, r) in zip(cases, ReactiveKernels.js_run(source, :transforms, cases))
            @test r.error === nothing
            r.error === nothing || continue
            x, z = c
            n = length(x)
            F, Fx = dft(z, -1), dft(complex.(x), -1)
            expected = (F, Fx, dft(z, 1) ./ n, dft(complex.(x), 1) ./ n, dft(z, 1), Fx[1:(n ÷ 2 + 1)], x, n .* x)
            for (k, name) in enumerate(TRANSFORMS)
                scale = n * max(maximum(abs, x), maximum(abs, z))
                ok = length(r.value[k]) == length(expected[k]) &&
                    isapprox(r.value[k], expected[k]; rtol = 1e-12, atol = 1e-13 * scale)
                ok || @info "transform differs" name n
                @test ok
            end
            @test !r.inputs_mutated
        end
        # The errors cpp_source's transforms raise, in their order.
        empty = only(ReactiveKernels.js_run(source, :transforms, [(Float64[], ComplexF64[])]))
        @test empty.error == "DimensionMismatch"
        for (kernel, name) in ((js_irfft, :irfft_check), (js_brfft, :brfft_check))
            check = ReactiveKernels.js_source(kernel; have = (:X, :d), want = :y, name,
                types = (; X = Vector{ComplexF64}, d = Int))
            X = ComplexF64[4 + 5im, 1 + 2im, 3im, -1 + 0.5im]
            outcomes = ReactiveKernels.js_run(check, name, [(X, 7), (X, 6), (ComplexF64[1], 0), (X[1:1], 1), (X, 5)])
            @test outcomes[3].error == "DimensionMismatch"
            @test outcomes[5].error == "AssertionError"
            # Only the real part of the zero frequency, and of the last for an
            # even length, is read.
            inner = X[2:end-1]
            hermitian = Dict(7 => [real(X[1]); X[2:end]; conj.(reverse(X[2:end]))],
                             6 => [real(X[1]); inner; real(X[end]); conj.(reverse(inner))],
                             1 => [real(X[1])])
            for (k, d) in ((1, 7), (2, 6), (4, 1))
                expected = real.(dft(hermitian[d], 1)) ./ (kernel === js_irfft ? d : 1)
                @test outcomes[k].error === nothing
                @test outcomes[k].error === nothing && outcomes[k].value ≈ expected
            end
        end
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
