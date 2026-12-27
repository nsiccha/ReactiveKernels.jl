# Standalone CPU reproducer: only Enzyme is required.
#
#     julia --project=<environment with Enzyme> \
#         benchmark/repro_enzyme_guarded_read_split.jl
#
# A value read from a fresh array behind a branch, `i > 0 ? p[i] : 0.0`, and
# then used in a dense matrix-vector product loses its whole derivative, with
# no error, when Enzyme compiles the reverse pass in two halves:
# - `picked`: split mode (`autodiff_thunk(ReverseSplitWithPrimal, ...)`)
#   returns zero, while ordinary `Reverse` is right;
# - `nested` and `branchy`: ordinary `Reverse` is wrong too, because the read
#   and the product sit in a callee that is not inlined, which Enzyme splits;
# - `unguarded` (no branch) and `loop_product` (a written-out product instead
#   of BLAS) are right in both modes. `BLAS.axpy!` in place of the product
#   loses the derivative too; `dot` does not.
#
# ReactiveKernels meets this in `prepare_ad_pullback` of a scalar output, which
# DifferentiationInterface evaluates in split mode: the pullback with seed 1.0
# returned 0.0 for a parameter whose derivative is not zero, while
# `prepare_ad` was right (snag `scalar-pullback-5e4ac6e0`). There the read sat
# in a helper the kernel calls; `packages/ReactiveKernels/test/test_ad_guarded_read_pullback.jl` covers
# that case.
#
# Recorded on a Linux fleet host, Julia 1.10.12, 2026-12-17:
#
#                   registered Enzyme     Enzyme dogfood
#                   0.13.224,             `d1fdb960`, libEnzyme `d106f97c`, and
#                   Enzyme_jll 0.0.317    `5d5bbff0`, libEnzyme `cc7c8a45`
#     picked        right                 split wrong
#     loop_product  right                 right
#     unguarded     right                 right
#     nested        right                 Reverse and split wrong
#     branchy       right                 Reverse and split wrong
#
# So only the dogfood line was affected. The cause was its libEnzyme repair
# `array_grow_callee_shadow_address` (from `d106f97c`): the read's bounds check
# made libEnzyme tape the address of `p`'s shadow, which the reverse pass
# allocates anew. `reverse_only_array_shadows` repairs it from dogfood
# `7153b0a7`, libEnzyme `9e85705d` (Enzyme snag `guarded-read-spl-d4824409`).
# On dogfood `589c06f9` with `9e85705d`, all five are right in both modes
# (Julia 1.10.12, 2026-12-18). Julia 1.12 and 1.13 were not affected.
#
# The script exits with an error while any derivative is wrong.
using Enzyme, LinearAlgebra

function loop_mul(P, x)
    y = zeros(size(P, 1))
    for j in axes(P, 2), k in axes(P, 1)
        y[k] += P[k, j] * x[j]
    end
    y
end

function picked(u, i, P, w)
    p = 2 .* u
    a = i > 0 ? p[i] : 0.0
    (P * (a .* w))[1]
end
function loop_product(u, i, P, w)
    p = 2 .* u
    a = i > 0 ? p[i] : 0.0
    loop_mul(P, a .* w)[1]
end
function unguarded(u, i, P, w)
    p = 2 .* u
    a = p[i]
    (P * (a .* w))[1]
end

@noinline picked_call(u, i, P, w) = picked(u, i, P, w)
nested(u, i, P, w) = picked_call(u, i, P, w) * u[1]
function branchy(u, i, P, w)
    y = picked_call(u, i, P, w)
    y > 0 ? y^2 : -y
end

const POINT = [-0.5, 0.2, 0.3]
const DATA = (1, [0.1i * j for i in 1:4, j in 1:2], [0.3, 0.7])

function central_difference(f, u; h = 1e-6)
    map(eachindex(u)) do k
        above, below = copy(u), copy(u)
        above[k] += h
        below[k] -= h
        (f(above, DATA...) - f(below, DATA...)) / 2h
    end
end

function combined_reverse(f, u)
    du = zero(u)
    autodiff(Reverse, Const(f), Active, Duplicated(copy(u), du), map(Const, DATA)...)
    du
end

function split_reverse(f, u)
    du = zero(u)
    x = Duplicated(copy(u), du)
    data = map(Const, DATA)
    forward, reverse = autodiff_thunk(ReverseSplitWithPrimal, Const{typeof(f)},
                                      Active{Float64}, typeof(x),
                                      map(typeof, data)...)
    tape = first(forward(Const(f), x, data...))
    reverse(Const(f), x, data..., 1.0, tape)
    du
end

verdict(value, reference) =
    isapprox(value, reference; atol = 1e-6) ? "right" : "WRONG $value"

println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), ", ",
        Enzyme.API.libEnzyme)
wrong = String[]
for f in (picked, loop_product, unguarded, nested, branchy)
    reference = central_difference(f, POINT)
    results = ("Reverse" => combined_reverse(f, POINT),
               "split" => split_reverse(f, POINT))
    println(rpad(f, 13), "central ", round.(reference; digits = 6),
            join("   $mode $(verdict(value, reference))" for (mode, value) in results))
    for (mode, value) in results
        isapprox(value, reference; atol = 1e-6) || push!(wrong, "$f ($mode)")
    end
end
isempty(wrong) || error("wrong derivatives: ", join(wrong, ", "))
