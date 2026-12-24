module NativeFFTTests

using ReactiveKernels, AbstractFFTs, FFTA, Enzyme, DifferentiationInterface, Test
using AbstractFFTs: fft, bfft, ifft, rfft, irfft, brfft
using LinearAlgebra: dot

const ext = Base.get_extension(ReactiveKernels, :ReactiveKernelsAbstractFFTsExt)
const backend = AutoEnzyme(; mode = Enzyme.Reverse)
transform(f, x, ::Nothing) = f(x)
transform(f, x, n::Int) = f(x, n)
loss(f, x, w, n) = real(dot(w, transform(f, x, n)))
function fft_gradient(f, x, w, n)
    dx = zero(x)
    Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(loss), Enzyme.Active,
        Enzyme.Const(f), Enzyme.Duplicated(x, dx), Enzyme.Const(w), Enzyme.Const(n))
    dx
end

function finite_gradient(f, input, weights, n)
    # The loss is linear, so a unit central difference has no truncation
    # error. Evaluate the reference in double precision for Float32 too.
    x = eltype(input) <: Real ? Float64.(input) : ComplexF64.(input)
    w = eltype(weights) <: Real ? Float64.(weights) : ComplexF64.(weights)
    result = zero(x)
    for i in eachindex(x)
        saved = x[i]
        x[i] = saved + 1
        plus = loss(f, x, w, n)
        x[i] = saved - 1
        result[i] = (plus - loss(f, x, w, n)) / 2
        if eltype(x) <: Complex
            x[i] = saved + im
            plus = loss(f, x, w, n)
            x[i] = saved - im
            result[i] += im * (plus - loss(f, x, w, n)) / 2
        end
        x[i] = saved
    end
    result
end

no_runtime_fallbacks(report) = all(pair -> last(pair).kind !== :enzyme_runtime_fallback, report.unstable)

@testset "Fourier graph adapters agree with ordinary Enzyme" begin
    @test Base.get_extension(ReactiveKernels, :ReactiveKernelsEnzymeExt) !== nothing
    for T in (Float32, Float64), n in (1, 2, 7, 8, 17, 64, 97, 250)
        x = T[sin(i) for i in 1:n]
        z = complex.(x, T[cos(2i) for i in 1:n])
        half = z[1:(n ÷ 2 + 1)]
        for (f, rule, input, length_arg) in (
                (fft, ext.fourier_fft, z, nothing),
                (bfft, ext.fourier_bfft, z, nothing),
                (ifft, ext.fourier_ifft, z, nothing),
                (fft, ext.fourier_fft_real, x, nothing),
                (bfft, ext.fourier_bfft_real, x, nothing),
                (ifft, ext.fourier_ifft_real, x, nothing),
                (rfft, ext.fourier_rfft, x, nothing),
                (brfft, ext.fourier_brfft, half, n),
                (irfft, ext.fourier_irfft, half, n))
            original = copy(input)
            y = transform(f, input, length_arg)
            w = eltype(y)[eltype(y) <: Real ? T(cos(i)) :
                Complex{T}(cos(i), sin(2i)) for i in eachindex(y)]
            @test transform(rule, input, length_arg) ≈ y
            actual = fft_gradient(rule, input, w, length_arg)
            difference_tolerance = T === Float32 ? 100eps(T) : 1e-10
            @test actual ≈ finite_gradient(f, input, w, length_arg) rtol=difference_tolerance atol=difference_tolerance
            ordinary = try
                fft_gradient(f, input, w, length_arg)
            catch err
                # Ordinary irfft currently fails in AbstractFFTs'
                # plan normalization on dogfood libEnzyme 9dcddc17
                # (Enzyme snag ordinary-irfft-f-64997d13).
                # Keep the upstream failure visible; never alter Enzyme's
                # settings or the transform to make the reference pass.
                f === irfft && err isa Enzyme.Compiler.IllegalTypeAnalysisException || rethrow()
                @test_broken false
                nothing
            end
            if ordinary !== nothing
                @test actual ≈ ordinary rtol=50eps(T) atol=50eps(T)
            end
            # First-order forward/reverse adjoint pairing, with nonzero real
            # and imaginary covectors (including real-FFT edge frequencies).
            direction = input ./ T(3)
            args = length_arg === nothing ? (input,) : (input, length_arg)
            _, tangent = forward_cut(rule, args..., direction)
            cotangent = only(reverse_cut(rule, Val(1), args..., w))
            @test real(dot(w, tangent)) ≈ real(dot(cotangent, direction)) rtol=100eps(T) atol=100eps(T)
            @test input == original
        end
    end
end

@kernel complex_loss(x::Vector) = begin
    z = complex.(x, reverse(x))
    y = fft(z)
    loss = sum(abs2, y)
end
@kernel real_loss(x::Vector) = begin
    y = rfft(x)
    z = irfft(y, length(x))
    loss = sum(abs2, z)
end
const fft_alias = AbstractFFTs.fft
@traceable traced_fft(x) = AbstractFFTs.bfft(AbstractFFTs.ifft(fft_alias(x)))
@kernel traced_loss(x::Vector) = begin
    y = traced_fft(complex.(x))
    loss = sum(abs2, y)
end
@kernel lazy_loss(x::Vector, enabled::Bool) = begin
    loss = if enabled
        sum(abs2, fft(complex.(x)))
    else
        sum(x)
    end
end
@kernel ragged_loss(x::Vector, lengths::Vector{Int}) = begin
    loss = begin
        total = zero(eltype(x))
        for n in lengths
            y = fft(complex.(x[1:n]))
            total += sum(abs2, y)
        end
        total
    end
end

@testset "native kernel source selects owned Fourier rules" begin
    for T in (Float32, Float64)
        x = T[sin(i) for i in 1:7]
        for spec in (complex_loss, real_loss, traced_loss)
            prepared = prepare_ad(spec, backend, x; active=:x, want=:loss)
            for n in (1, 8, 17, 97)
                a = T[cos(i) for i in 1:n]
                factor = spec === complex_loss ? 4n : spec === traced_loss ? 2n : 2
                @test ad_gradient(prepared, a) ≈ factor .* a rtol=100eps(T) atol=100eps(T)
            end
            # The derivative report inspects generated code, not just the
            # numerical result: no run-time FFT-plan differentiation remains.
            @test no_runtime_fallbacks(ad_derivative_report(prepared, x))
        end
    end
    inactive = prepare_ad(lazy_loss, backend, Float64[], false; active=:x, want=:loss)
    @test isempty(ad_gradient(inactive, Float64[], false))
    @test ad_gradient(inactive, [1.0, 2.0], false) == [1.0, 1.0]
    @test ad_gradient(inactive, [1.0, 2.0], true) ≈ [4.0, 8.0]
    bound_inactive = prepare(lazy_loss; bound=(; enabled=false), want=:loss)
    bound_ad = prepare_ad(bound_inactive, backend, Float64[]; active=:x)
    @test isempty(ad_gradient(bound_ad, Float64[]))
    @test ad_gradient(bound_ad, [1.0, 2.0]) == [1.0, 1.0]
    for ns in (Int[], [1, 3, 7], [2, 5])
        x = sin.(1:7)
        prepared = prepare_ad(ragged_loss, backend, x, ns; active=:x, want=:loss)
        expected = [sum((2n * x[i] for n in ns if i <= n); init=0.0) for i in eachindex(x)]
        @test ad_gradient(prepared, x, ns) ≈ expected
        @test no_runtime_fallbacks(ad_derivative_report(prepared, x, ns))
    end
end

# A signal that counts its transforms.
const TRANSFORMS = Ref(0)
struct CountedSignal <: AbstractVector{Float64}
    values::Vector{Float64}
end
Base.size(s::CountedSignal) = size(s.values)
Base.getindex(s::CountedSignal, i::Int) = s.values[i]
AbstractFFTs.rfft(s::CountedSignal) = (TRANSFORMS[] += 1; rfft(s.values)::Vector{ComplexF64})

# A plate of its own that reads data alone shares only the calls of packages.
@kernel spectrum_plate(rows, eta, theta) = begin
    spectra = plate(rows) do row
        rfft(row)
    end
    cells = plate(spectra, eta) do s, e
        sum(abs2, s) * (theta + e)
    end
    return cells
end

@testset "equal cells of a plate share a transform" begin
    for kind in ReactiveKernels.Emission.FOURIER_KINDS
        @test ReactiveKernels._shared_call_op(getfield(ReactiveKernels, Symbol(:_native_, kind)))
    end
    @test !ReactiveKernels._shared_call_op(ReactiveKernels._native_exp)
    etas = [0.1 0.2 0.3; 0.4 0.5 0.6; 0.7 0.8 0.9; 1.0 1.1 1.2]
    thetas = [0.5, 1.5, 2.5]
    scalar = prepare(spectrum_plate; have = (:rows, :eta, :theta), want = :cells)
    reader = vectorize(scalar; batched = (:eta, :theta))
    equal = [CountedSignal(sin.(1:8)) for _ in 1:4]     # equal, not identical
    different = [CountedSignal(sin.(k .* (1:8))) for k in 1:4]
    for (rows, transforms) in ((equal, 1), (different, 4))
        expected = reduce(hcat, [scalar(rows, etas[:, k], thetas[k]) for k in 1:3])
        reader(rows, etas, thetas)
        TRANSFORMS[] = 0
        @test reader(rows, etas, thetas) == expected
        @test TRANSFORMS[] == transforms
    end
end

@testset "other AbstractFFTs signatures retain native dispatch" begin
    x = sin.(1:8)
    for (f, kind) in ext._KINDS
        native = getfield(ReactiveKernels, Symbol(:_native_, kind))
        if kind in (:irfft, :brfft)
            z = rfft(x)
            @test native(view(z, :), 8) == f(view(z, :), 8)
            @test native(z, 8, 1) == f(z, 8, 1)
        else
            @test native(view(x, :)) == f(view(x, :))
            @test native(reshape(x, 2, 4), 1) == f(reshape(x, 2, 4), 1)
        end
    end
    # A same-named local binding must not be rewritten.
    @test ReactiveKernels._kernel_native_calls(:(fft(x)), @__MODULE__, Set([:fft])) == :(fft(x))
end

end
