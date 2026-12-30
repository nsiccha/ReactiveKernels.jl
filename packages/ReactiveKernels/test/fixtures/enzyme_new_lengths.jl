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

# Independent of the flag the package sets when it loads the extension.
# On Julia 1.12 the derivative must stop before an affected broadcast,
# including in forward mode. The same call in ordinary Julia still works.
const NEW_ARRAY_REFUSED = VERSION.major == 1 && VERSION.minor == 12 && !NEW_ARRAY_REPAIRED

# On a changed input, recognize only a stop for the expected broadcast.
# Check the repair independently so a wrong package flag cannot hide a failure.
# Enzyme report registered-enzym-f927f683, repro_enzyme_new_or_filled_array.jl.
function mark_changed_axes(err, name, stored, needed)
    NEW_ARRAY_REFUSED && ReactiveKernels._AD_NEW_ARRAY_LOST[] || return false
    err isa ReactiveKernels.NewArrayGradientError || return false
    stored != needed && (err.stored, err.needed, err.reason) == (stored, needed, :axes) || return false
    println("registered-enzym-f927f683 ", name, " Julia ", VERSION, " Enzyme ", pkgversion(Enzyme),
            " missing noinline_replaced_calls, NewArrayGradientError stored ", stored, " needed ", needed, " reason axes")
    @test_broken false
    true
end

# Check the actual call, including both sizes. Preparation warnings alone
# do not establish that the affected derivative stopped.
function check_new_array_refusal(f, stored, needed, reason = :axes)
    err = try
        f()
        nothing
    catch e
        e isa ReactiveKernels.NewArrayGradientError || rethrow()
        e
    end
    @test err isa ReactiveKernels.NewArrayGradientError
    if err isa ReactiveKernels.NewArrayGradientError
        @test (err.stored, err.needed, err.reason) == (stored, needed, reason)
        @test occursin("`noinline_replaced_calls`", sprint(showerror, err))
    end
    return err
end

# Check a single direction against the hand-derived slopes of the first
# argument. Forward and reverse mode can differ even on the same input.
function check_new_array_pushforward(k, active, from, to, reference, stored, needed, reason = :axes)
    direction(x) = reshape([1.0 - 0.3i for i in 1:length(x)], size(x))
    backend = AutoEnzyme(; mode = Enzyme.Forward)
    push = prepare_ad_pushforward(k, backend, (direction(first(from)),), from...; active)
    v = direction(first(to))
    call() = ad_value_and_pushforward(push, (v,), to...)
    if NEW_ARRAY_REFUSED
        check_new_array_refusal(call, stored, needed, reason)
    else
        @test NEW_ARRAY_REPAIRED
        value, derivative = call()
        expected, slopes = reference
        @test value ≈ expected
        @test only(derivative) ≈ sum(slopes .* v)
    end
end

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
