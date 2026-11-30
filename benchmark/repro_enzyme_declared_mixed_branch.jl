# Backend-only reproducer: Julia 1.10.12 / Enzyme 0.13.221 raised
# IllegalTypeAnalysisException with default strictAliasing for this ordinary
# reverse, before any ReactiveKernels code was involved. Both branches assign
# to a declared Float64 local, but the source branch mixes Float64 and Int.
# Run with a project containing Enzyme; no RK dependency or derivative rule.
import Enzyme

function declared_mixed_branch(xs, active)
    total = 0.0
    for i in eachindex(xs, active)
        y::Float64 = active[i] ? sqrt(xs[i]) : 0
        total += y * y
    end
    total
end

xs = Float64[]
active = Bool[]
Enzyme.autodiff(Enzyme.Reverse, declared_mixed_branch, Enzyme.Active,
               Enzyme.Duplicated(xs, zero(xs)), Enzyme.Const(active))
