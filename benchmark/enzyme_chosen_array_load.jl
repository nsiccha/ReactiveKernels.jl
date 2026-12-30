# Plain-Enzyme reproducer; no ReactiveKernels dependency.
# A loop reads one of two arrays, chosen at each step. With only one of them
# active, registered Enzyme refuses the reverse pass when the read is inlined
# (`EnzymeRuntimeActivityError`): the two addresses merge into one pointer whose
# activity is known only at run time. With the read in a call of its own, with
# both arrays active, and on the dogfood line, the gradient is right.
# No build tried here returned a wrong gradient.
# Output, 28 December 2026, Julia 1.10.12:
#     Enzyme 0.13.234 (dogfood 450d6d986, declared and loaded library f534cd912): 12 of 12 right.
#     Enzyme 0.13.235 (registered, Enzyme_jll 0.0.322): 8 of 12 right, 4 refused:
#         load_inlined, Reverse, active: x: refused, EnzymeRuntimeActivityError
#         load_inlined, Reverse, active: y: refused, EnzymeRuntimeActivityError
#         load_inlined, ReverseWithPrimal, active: x: refused, EnzymeRuntimeActivityError
#         load_inlined, ReverseWithPrimal, active: y: refused, EnzymeRuntimeActivityError
# Run in an environment with Enzyme:
#     julia --project=<environment> benchmark/enzyme_chosen_array_load.jl

using Enzyme

@noinline load_in_a_call(a, i) = a[i]
@inline load_inlined(a, i) = a[i]

function chosen(load::F, x, y, first_one) where {F}
    s = 0.0
    @inbounds for i in eachindex(x, y, first_one)
        s += (first_one[i] ? load(x, i) : load(y, i))^2
    end
    return s
end

let x = [1.0, 2.0, 3.0, 4.0], y = [5.0, 6.0, 7.0, 8.0], first_one = [true, false, false, true], wrong = 0
    library = Enzyme.Compiler.Enzyme_jll.libEnzyme_path
    declared = isdefined(Enzyme, :dogfood_libenzyme) ? Enzyme.dogfood_libenzyme().declared : "none"
    println("CHOSEN Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), ", Enzyme_jll ", pkgversion(Enzyme.Compiler.Enzyme_jll),
            ", declared library ", declared, ", loaded library ", library)
    slopes = (ifelse.(first_one, 2x, 0.0), ifelse.(first_one, 0.0, 2y))
    for load in (load_in_a_call, load_inlined), mode in (Reverse, ReverseWithPrimal), active in ((true, false), (false, true), (true, true))
        shadows = (zero(x), zero(y))
        args = map((v, d, on) -> on ? Duplicated(v, d) : Const(v), (x, y), shadows, active)
        answer = try
            result = Enzyme.autodiff(mode, Const(chosen), Active, Const(load), args..., Const(first_one))
            right = all(map((on, d, slope) -> !on || d == slope, active, shadows, slopes)) &&
                (mode === Reverse || result[2] == 1 + 16 + 36 + 49)
            wrong += !right
            right ? "right" : "WRONG $shadows"
        catch e
            nameof(typeof(e)) === :EnzymeRuntimeActivityError || rethrow()
            "refused, EnzymeRuntimeActivityError"
        end
        println("CHOSEN ", load, ", ", mode === Reverse ? "Reverse" : "ReverseWithPrimal", ", active: ", join(("x", "y")[collect(active)], " and "), ": ", answer)
    end
    println("CHOSEN ", wrong, " of 12 wrong")
    exit(wrong == 0 ? 0 : 1)
end
