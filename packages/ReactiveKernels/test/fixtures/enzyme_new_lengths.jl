# For files that call a gradient by Enzyme, prepared for a non-allocating kernel, at other lengths
# than it was prepared with or in another branch. Needs `Enzyme` and `Test`.
#
# A step whose stored array has another length than the call needs makes a new one
# (`_ad_na_materialize_loop!`). Registered Enzyme 0.13.234 and 0.13.235 do not get this right. On
# Julia 1.12 they give a wrong value or gradient without an error, and write past the end of a stored
# array; on Julia 1.10 they end in an `EnzymeRuntimeActivityError`, as 0.13.233 does. On Enzyme's
# `dogfood` line (`94ead067`) the kernels are right (`noinline_replaced_calls`).
# `benchmark/repro_enzyme_new_or_filled_array.jl` shows the fault without ReactiveKernels. On Julia
# 1.13 these kernels were not tried; `repro_enzyme_callsite_noinline_rewrite.jl` there has the same
# call end in an internal error.
const NEW_ARRAY_REPAIRED = isdefined(Enzyme, :has_dogfood_repair) &&
    Enzyme.has_dogfood_repair(:noinline_replaced_calls)

# Whether checks with such calls are skipped: wherever the repair is not known to be there. Prints
# their name, the kind of `calls` they make, how many checks do not run, and what `stays`. A check
# that stays at the prepared lengths does not show that a gradient comes back to them.
# `fails_on_1_10`: whether they end in that error on Julia 1.10. There only those are skipped, and the
# others run. On later versions a call can be wrong without an error, and processes that made such
# calls ended in a segmentation fault, also after right numbers. There checks that pass show nothing
# either, and all of them are skipped.
function new_lengths_skipped(name, calls, checks; stays = "nothing", fails_on_1_10 = true)
    NEW_ARRAY_REPAIRED && return false
    fails_on_1_10 || VERSION >= v"1.11" || return false
    println("SKIPPED on Julia $VERSION, Enzyme $(pkgversion(Enzyme)) reports no repair `noinline_replaced_calls`: ",
            "$name, calls $calls, $checks checks; $stays stays")
    @test_skip NEW_ARRAY_REPAIRED
    true
end
