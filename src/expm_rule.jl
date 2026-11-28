# Owned matrix-exponential primitive with generated AD rules.
#
# Raw `LinearAlgebra.exp` on a matrix cannot reverse under Enzyme
# (`EnzymeNoDerivativeError` on its LAPACK `ccall`). This general numerical
# primitive lives in ReactiveKernels itself: one pure-math `@kernel` graph
# authors the primal plus its forward (JVP) and reverse (VJP) branches, and
# `derivative_rule` generates the owned callable plus every AD-protocol adapter
# from that graph's cuts. No hand-written rule, no rule on a foreign function
# (see `CONTRIBUTING.md`).
#
# Native authored calls resolving to Base.exp use this owned primitive for
# Matrix{Float64}; `_native_exp` preserves Base dispatch on all other inputs.
using LinearAlgebra: exp

# Keep the rule graph's built-in calls distinct from the authored `exp`
# lowering. Its primal and derivative cuts evaluate the built-in directly;
# routing these calls back through rk_expm would recurse into this rule.
@inline _expm_builtin(A) = exp(A)

@inline _native_exp(args...) = exp(args...)
@inline _native_exp(A::Matrix{Float64}) = rk_expm(A)
# Julia compiles `exp` of a machine float as a call, and a call in a summed
# plate's `@simd` loop keeps the whole loop scalar. `_native_scalar_exp` is the
# scalar exponential with Base's method inlined at its call, so that loop
# vectorizes; a native program's float `exp` is that call. Enzyme's compiler
# keeps `exp` a call whatever the call site requests, so ordinary reverse
# still applies Enzyme's own rule for it.
@inline _native_scalar_exp(x) = @inline exp(x)
@inline _native_exp(x::Union{Float32,Float64}) = _native_scalar_exp(x)
# The exponential of a statement a plate runs once per call, above a row loop
# that is not vector code (`_plate_invariant_exp_calls!`). Nothing vectorizes
# there, and inlined it leaves the plate's function without a call before its
# row loop. The compiler clears wide-register state before the first call on
# a path; with none before the loop it does so in every row, before the cell's
# own call. That is one `vzeroupper` per cell, and it made a Student-t
# plate's density 6 to 10 % slower than with a call standing before the loop.
@noinline _plate_invariant_exp(x::Float64) = exp(x)
@inline _plate_invariant_exp(x) = _native_exp(x)

# Both derivative branches are one augmented-matrix exponential plus
# top-right-block extraction: the JVP is the Frechet derivative
# `L(A, A_dot)`, and the VJP identity `A_bar = L(A', Y_bar)` follows from its
# integral form (verified against finite differences in `test_expm_rule.jl`).
@kernel rk_expm_rule(A::Matrix{Float64}, A_dot::Matrix{Float64},
        Y_bar::Matrix{Float64}) = begin
    Y::Matrix{Float64} = _expm_builtin(A)
    Zf::Matrix{Float64} = zero(A)
    Topf::Matrix{Float64} = hcat(A, A_dot)
    Botf::Matrix{Float64} = hcat(Zf, A)
    Mf::Matrix{Float64} = vcat(Topf, Botf)
    Ef::Matrix{Float64} = _expm_builtin(Mf)
    nf::Int = size(A, 1)
    nf2::Int = 2 * nf
    nf1::Int = nf + 1
    rf1::UnitRange{Int} = UnitRange(1, nf)
    rf2::UnitRange{Int} = UnitRange(nf1, nf2)
    Y_dot::Matrix{Float64} = Ef[rf1, rf2]
    # Eager by design: a lazy `transpose` would stage a view aliasing the
    # input as a reverse residual, which the retain logic keeps unstaged.
    At::Matrix{Float64} = permutedims(A)
    Zr::Matrix{Float64} = zero(A)
    Topr::Matrix{Float64} = hcat(At, Y_bar)
    Botr::Matrix{Float64} = hcat(Zr, At)
    Mr::Matrix{Float64} = vcat(Topr, Botr)
    Er::Matrix{Float64} = _expm_builtin(Mr)
    A_bar::Matrix{Float64} = Er[rf1, rf2]
    return Y, Y_dot, A_bar
end

"""
    rk_expm(A::Matrix{Float64}) -> Matrix{Float64}

Matrix exponential as an RK-owned primitive: `rk_expm(A) == exp(A)`, with
forward- and reverse-mode rules generated from the one pure-math graph
`rk_expm_rule` (JVP and VJP via augmented-matrix exponentials).
Differentiating through it with Enzyme — directly or via
`DifferentiationInterface` with `AutoEnzyme` — uses those generated cuts, so
the LAPACK `ccall` inside is never differentiated. Native `@kernel` and
`@traceable` source also selects this callable for resolved `exp` calls on
`Matrix{Float64}` (see `docs/src/manual-derivative-rules.md`).
"""
const rk_expm = derivative_rule(rk_expm_rule; primal = :Y,
    directions = (A = :A_dot,), tangent = :Y_dot,
    covector = :Y_bar, cotangents = (A = :A_bar,), name = :rk_expm)
