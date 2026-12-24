module TestJSFourier

using ReactiveKernels, Test
import ReactiveKernelsJS
using AbstractFFTs: fft, ifft, bfft, rfft, irfft, brfft

# The six transforms against the direct sum at powers of two, composite
# lengths and primes. This file must also run with AbstractFFTs alone.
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

@testset "JavaScript FFT inference stays private" begin
    ext = Base.get_extension(ReactiveKernelsJS, :ReactiveKernelsJSAbstractFFTsExt)
    @test ext !== nothing
    for (f, args, result) in ((rfft, (Vector{Float64},), Vector{ComplexF64}),
                              (irfft, (Vector{ComplexF64}, Int), Vector{Float64}),
                              (brfft, (Vector{ComplexF64}, Int), Vector{Float64}),
                              ((f, (Vector{T},), Vector{ComplexF64})
                               for f in (fft, ifft, bfft) for T in (Float64, ComplexF64))...)
        @test ext._js_fft_return_type(f, args) === result
        @test which(f, args).module !== ext
    end
end

@testset "JavaScript Fourier transforms" begin
    before = Core.Compiler.return_type(fft, Tuple{Vector{ComplexF64}})
    source = ReactiveKernels.js_source(js_transforms; have = (:x, :z), want = TRANSFORMS, name = :transforms,
        types = (; x = Vector{Float64}, z = Vector{ComplexF64}))
    @test Core.Compiler.return_type(fft, Tuple{Vector{ComplexF64}}) === before
    # Check the export before decoding it, even when Node is unavailable.
    @test occursin("return [", last(split(source, "export function transforms(")))
    @test length(findall("dsp-collection 1.0.1 (", source)) == 1
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "no node on the PATH"
    else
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

function choose_roundtrip(x, active)
    active || return copy(x)
    irfft(rfft(x), length(x))
end

@kernel js_conditional_fft(x::Vector{Float64}, active::Bool) = begin
    y = choose_roundtrip(x, active)
end

function fail_after_transform(x)
    rfft(x)
    throw(ArgumentError("after transform"))
end

@kernel js_throw_after_fft(x::Vector{Float64}) = begin
    y::Float64 = fail_after_transform(x)
    z = fma(y, y, y) # unreachable and unsupported
end

@testset "FFT helpers keep branch and exception order" begin
    branch = ReactiveKernels.js_source(js_conditional_fft; have = (:x, :active), want = :y,
        name = :branch, types = (; x = Vector{Float64}, active = Bool))
    reject = ReactiveKernels.js_source(js_throw_after_fft; have = (:x,), want = :z,
        name = :reject, types = (; x = Vector{Float64}))
    if ReactiveKernelsJS.default_node() === nothing
        @test_skip "no node on the PATH"
    else
        x = [1.0, -0.5, 2.0]
        cases = [(Float64[], false), (Float64[], true), (x, true)]
        for vectors in (:array, :float64array)
            a, b, c = ReactiveKernels.js_run(branch, :branch, cases; vectors)
            @test a.error === nothing && isempty(a.value)
            @test b.error == "DimensionMismatch"
            @test c.error === nothing && c.value ≈ x
            first_error, later = ReactiveKernels.js_run(reject, :reject, [(Float64[],), (x,)]; vectors)
            @test first_error.error == "DimensionMismatch"
            @test later.error == "ArgumentError"
        end
    end
end

end
