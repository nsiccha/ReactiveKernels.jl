# Backend-only reproducer: a subtractive `@simd` reduction loses its
# vectorized Reverse. No RK code is loaded.
#
# Each function below sums one term per entry in a `@simd` loop whose shared
# values (a location and a scale) are loaded before it. Enzyme's
# `simd_adjoint_reduction` repair (libEnzyme build `eed19f79`) carries the
# primal reduction's `reassoc` permission to the scale's and location's
# adjoint sums, so their reverse loop vectorizes. It does so for an additive
# reduction (`s = s + t`). LLVM writes `s + (-0.5) * z^2` (and `s + -z`) as a
# subtraction `s - 0.5 * z^2`; with that primal reduction the adjoint sums
# stay scalar and the gradient is several times slower, although both
# primals vectorize and cost the same.
#
# RK's summed-plate factor pass emits such terms: a LogNormal observation
# plate whose Jacobian leaves the cell (the additive `logkernel` and
# `lognormalizer` endpoints) sums `-0.5 * z^2` per cell. Until the backend
# keeps the permission for a subtractive reduction, that plate's gradient is
# about 4.5 times slower than when the cell also subtracted its Jacobian.
#
# Run with an environment containing Enzyme:
# julia --project=<env> benchmark/enzyme_subtractive_simd_reduction.jl [rows]
using Enzyme

for (name, term) in (
        :additive_square => :(0.5 * z^2),      # s + 0.5 z^2
        :subtractive_square => :(-0.5 * z^2),  # s - 0.5 z^2 after LLVM
        :explicit_subtraction => nothing,      # s - 0.5 z^2 as written
        :additive_linear => :(2.0 * z),
        :subtractive_linear => :(-z))
    update = term === nothing ? :(partial - 0.5 * z * z) : :(partial + $term)
    @eval function $name(x, data)
        location = x[1]; scale = exp(x[2]); partial = 0.0
        @simd for i in eachindex(data)
            @inbounds z = (data[i] - location) / scale
            partial = $update
        end
        partial
    end
end

function best_ns(f; seconds = 0.2)
    f(); start = time_ns(); f(); once = max(time_ns() - start, 1)
    reps = max(1, round(Int, 5e6 / once)); best = Inf; stop = time() + seconds
    while time() < stop || best == Inf
        start = time_ns()
        for _ in 1:reps; f(); end
        best = min(best, (time_ns() - start) / reps)
    end
    best
end

rows = isempty(ARGS) ? 2000 : parse(Int, ARGS[1])
data = [sin(0.37 * i) + 0.1 * cos(1.3 * i) for i in 1:rows]
x = [0.1, -0.2]
println((julia = VERSION, enzyme = pkgversion(Enzyme), rows,
         libenzyme = isdefined(Enzyme, :dogfood_libenzyme) ? Enzyme.dogfood_libenzyme().declared : "registered"))
for f in (additive_square, subtractive_square, explicit_subtraction, additive_linear, subtractive_linear)
    gradient = zero(x)
    call() = (fill!(gradient, 0.0);
              Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active,
                              Enzyme.Duplicated(x, gradient), Enzyme.Const(data)))
    call()
    # The gradient by central differences, to show the derivative is right.
    h = 1e-6
    fd = [(f(x .+ h .* (1:2 .== k), data) - f(x .- h .* (1:2 .== k), data)) / 2h for k in 1:2]
    println(rpad(string(nameof(f)), 22),
            " value ", lpad(round(best_ns(() -> f(x, data)); digits = 1), 8), " ns",
            "  value+gradient ", lpad(round(best_ns(call); digits = 1), 8), " ns",
            "  max relative gradient error ", round(maximum(abs.(gradient .- fd) ./ max.(abs.(fd), 1)); sigdigits = 2))
end
