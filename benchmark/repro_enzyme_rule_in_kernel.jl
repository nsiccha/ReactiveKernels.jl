# Enzyme and KernelAbstractions alone: a kernel that is compiled for a device ignores a custom rule.
#
#   julia --project=<Enzyme, KernelAbstractions 0.10> benchmark/repro_enzyme_rule_in_kernel.jl
#
# The rule gives 6 and the code of the function 2. Repaired when both lines print [6.0, 6.0].
# Printed [2.0, 2.0] for the kernel, without an error, on Julia 1.10.12 with KernelAbstractions
# 0.10.11 and Enzyme `dogfood` ba7f7f8a with its libEnzyme d136b28b. Reported to Enzyme as
# `custom-rule-igno-79b2107d`. Until then `check_rules_compile` refuses such a launch.
import Enzyme
using KernelAbstractions
using Enzyme: Reverse, Active, Const, Duplicated, autodiff_deferred, EnzymeRules

twice(x) = 2 * x
EnzymeRules.augmented_primal(c, f::Const{typeof(twice)}, ::Type{<:Active}, x::Active) =
    EnzymeRules.AugmentedReturn(EnzymeRules.needs_primal(c) ? f.val(x.val) : nothing, nothing, nothing)
EnzymeRules.reverse(c, f::Const{typeof(twice)}, d::Active, tape, x::Active) = (6 * d.val,)

@inline total(q) = @inbounds twice(q[1]) + twice(q[2])
@kernel function slope!(q, dq)
    i = @index(Global)
    autodiff_deferred(Reverse, Const(total), Active, Duplicated(q, dq))
end

dq = zeros(2)
autodiff_deferred(Reverse, Const(total), Active, Duplicated([1.0, 0.5], dq))
println("ordinary call:   ", dq)
q, dk = allocate(CPU(), Float64, 2), allocate(CPU(), Float64, 2)
q .= [1.0, 0.5]
dk .= 0
slope!(CPU())(q, dk; ndrange = 1)
synchronize(CPU())
println("compiled kernel: ", dk)
