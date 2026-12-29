# Standalone CPU reproducer: only Enzyme is required.
#
# Reverse mode (static activity analysis, the default) stops on Julia 1.12 with
#   IllegalTypeAnalysisException: Enzyme compilation failed due to illegal type analysis
# where a `Float64` whose type Julia does not know goes through
# `Base.reduce_first(Base.add_sum, x)`, as in `sum(::Vector{Any})`. Every value is
# right and no slope is wrong: Enzyme stops before it gives one. `reduce_first` widens
# small integers, so its result is a new box of an `Int64`, a new box of a `UInt64`, or
# `x` itself. The report (`verbose`) is about that choice:
#   Illegal updateAnalysis prev:{[-1]:Pointer, [-1,-1]:Integer} new: {[-1]:Pointer, [-1,0]:Float@double}
#   val: %box_Int64 = call ... @ijl_box_int64(...)
#   origin= phi ptr addrspace(10) [ %box_Int64, ... ], [ %box_UInt64, ... ], [ %box_Int64124, ... ], [ %9, ... ]
#
# Reported to the Enzyme tree: snag `reverse-stops-at-ed2a5cc6`.
# Recorded on a Linux fleet host, 2026-12-28, slopes that are right of nine:
#   Julia 1.12.7   registered Enzyme 0.13.234, EnzymeCore 0.8.31                          4
#   Julia 1.12.7   dogfood 94ead06784811d2b09f35db913427baf9b652a82, libEnzyme 9ed4dae4   4
#   Julia 1.10.12  registered Enzyme 0.13.233, EnzymeCore 0.8.31                          9
#   Julia 1.10.12  dogfood 94ead06784811d2b09f35db913427baf9b652a82, libEnzyme 9ed4dae4   9
# The five that stop are `add_then_first`, `first_of_array` and `sum_of_array`.
#
#   julia --project=ENV benchmark/repro_enzyme_total_of_any.jl [verbose]
#
# The exit code is the number of values and slopes that are not right.
import Enzyme

println("Julia ", VERSION, " | Enzyme ", pkgversion(Enzyme), " ", pkgdir(Enzyme),
        " | EnzymeCore ", pkgversion(Enzyme.EnzymeCore), " ", pkgdir(Enzyme.EnzymeCore))
println("library ", Enzyme.API.libEnzyme)
isdefined(Enzyme, :dogfood_libenzyme) && println("dogfood_libenzyme ", Enzyme.dogfood_libenzyme())
"verbose" in ARGS && (Enzyme.Compiler.VERBOSE_ERRORS[] = true)

hidden(x, i) = Base.inferencebarrier(x[i] * x[i])

# The smallest case, without a loop or an array of its own.
add_then_first(x) = Base.reduce_first(Base.add_sum, Base.add_sum(hidden(x, 1), hidden(x, 2)))::Float64
first_of_array(x) = (a = Any[x[1] * x[1]]; Base.reduce_first(Base.add_sum, a[1])::Float64)
sum_of_array(x) = sum(Any[hidden(x, i) for i in eachindex(x)])::Float64
# Neighbours that are right.
only_first(x) = Base.reduce_first(Base.add_sum, hidden(x, 1))::Float64
only_add(x) = Base.add_sum(hidden(x, 1), hidden(x, 2))::Float64
running_total(x) = (t = hidden(x, 1); for i in 2:length(x); t = Base.add_sum(t, hidden(x, i)); end; t::Float64)

failed = 0
for (f, n) in ((add_then_first, 2), (first_of_array, 1), (sum_of_array, 1), (sum_of_array, 3), (sum_of_array, 40),
               (only_first, 1), (only_add, 2), (running_total, 3), (running_total, 40))
    x = [sin(i) for i in 1:n]
    slope = zero(x)
    result = try
        Enzyme.autodiff(Enzyme.Reverse, Enzyme.Const(f), Enzyme.Active, Enzyme.Duplicated(x, slope))
        slope ≈ 2x ? "right" : "WRONG $slope, not $(2x)"
    catch e
        e isa InterruptException && rethrow()
        text = sprint(showerror, e)
        "STOPS\n" * ("verbose" in ARGS ? text : first(split(text, '\n')))
    end
    value = f(x) ≈ sum(abs2, x)
    global failed += (!value) + (result != "right")
    println(rpad(f, 15), " ", lpad(n, 2), " numbers | value ", value ? "right" : "WRONG", " | slope ", result)
    flush(stdout)
end
println("END, not right: ", failed)
exit(failed)
