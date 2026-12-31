# Standalone CPU reproducer: only Enzyme is required.
#
# A function that is not inlined copies a `Const` array and returns the copy with a
# reshape of it. The derivative of `reshaped_constant` with respect to `q` is `w`. Native
# reverse mode raises `EnzymeNoDerivativeError`, "No create nofree of empty function
# (ijl_reshape_array)". The same function inlined (`reshaped_inlined`), and given an array
# that carries a derivative (`reshaped_active`), is differentiated.
#
# Recorded on a Linux fleet host (x86_64), Julia 1.10.12, 2026-12-31, at -O2. The `dogfood`
# line has a repair since `fe200e1fb`, `Enzyme.has_dogfood_repair(:constant_copy_reshape)`:
#                       registered 0.13.242       dogfood 0.13.234, repaired
#   reshaped_constant   EnzymeNoDerivativeError   right
#   reshaped_inlined    right                     right
#   reshaped_active     right                     right
# Another error, and any wrong gradient, fails the run.
#
#   julia --startup-file=no --project=<env with Enzyme> benchmark/repro_enzyme_constant_copy_reshape.jl
import Enzyme

@noinline two_shapes(a) = (own = copy(a); (own, reshape(own, (3, 1))))
@inline two_shapes_inlined(a) = (own = copy(a); (own, reshape(own, (3, 1))))
reshaped_constant(q, w) = sum(q .* first(two_shapes(w)))
reshaped_inlined(q, w) = sum(q .* first(two_shapes_inlined(w)))
reshaped_active(q, w) = sum(last(two_shapes(q .* w)))
const CASES = (reshaped_constant, reshaped_inlined, reshaped_active)
const REPAIRED = isdefined(Enzyme, :has_dogfood_repair) && Enzyme.has_dogfood_repair(:constant_copy_reshape)
const EXPECTED = (reshaped_constant = REPAIRED ? :right : :EnzymeNoDerivativeError, reshaped_inlined = :right, reshaped_active = :right)

println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), " at ", pkgdir(Enzyme), ", -O", Base.JLOptions().opt_level)
println("libEnzyme ", Enzyme.API.libEnzyme)
Enzyme.Compiler.VERBOSE_ERRORS[] = "verbose" in ARGS
unexpected = String[]
for f in CASES
    q, w = [1.0, 0.5, 2.0], [1.5, 4.0, 1.2]
    dq = zero(q)
    outcome, text = try
        Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active, Enzyme.Duplicated(q, dq), Enzyme.Const(w))
        dq ≈ w ? (:right, "") : (:WRONG, "got $dq, want $w")
    catch err
        nameof(typeof(err)), sprint(showerror, err)
    end
    println("== ", rpad(nameof(f), 20), outcome)
    isempty(text) || println(text)
    outcome === EXPECTED[nameof(f)] || push!(unexpected, "$(nameof(f)): $outcome instead of $(EXPECTED[nameof(f)])")
end
isempty(unexpected) || error("not as recorded: " * join(unexpected, "; "))
