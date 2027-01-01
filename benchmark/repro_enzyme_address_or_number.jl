# Standalone CPU reproducer: only Enzyme is required.
#
# One UInt is an array's address on one path and a small number from a table on the
# other. It never reaches the result, only a comparison, so the derivative with respect
# to `q` is `w`. Native reverse mode raises `IllegalTypeAnalysisException` at
# `pointer(x)`, unless Enzyme has the repair `integer_address_keys`. With the number alone
# in the variable (`number_only`) the `dogfood` line differentiates the lookup without that
# repair too, and the registered release refuses it.
#
# ReactiveKernels looks an array up by its address in this way where a prepared kernel
# returns an array that it may have stored at binding (`_bound_array`).
#
# Recorded on a Linux fleet host (x86_64), Julia 1.10.12, at -O2, 2026-12-30 and, with the
# repair, 2027-01-01. "Refused" stands for `IllegalTypeAnalysisException`:
#                       dogfood 0.13.234   with `integer_address_keys`   registered 0.13.242
#   address_or_number   refused            right                         refused
#   number_only         right              right                         refused
# Another error, and any wrong gradient, fails the run. `verbose` as an argument prints
# the types that clash.
#
#   julia --startup-file=no --project=<env with Enzyme> benchmark/repro_enzyme_address_or_number.jl
import Enzyme

const TABLE = Dict{UInt,UInt}(UInt(7) => UInt(1))
function address_or_number(q, w)
    x = q .* w
    address = UInt(pointer(x))
    id = haskey(TABLE, address) ? TABLE[address] : address
    id == 0x3 ? 0.0 : sum(x)
end
function number_only(q, w)
    x = q .* w
    get(TABLE, UInt(pointer(x)), UInt(0)) == 0x3 ? 0.0 : sum(x)
end
const CASES = (address_or_number, number_only)
repaired(name) = isdefined(Enzyme, :has_dogfood_repair) && Enzyme.has_dogfood_repair(name)
const EXPECTED = (address_or_number = repaired(:integer_address_keys) ? :right : :IllegalTypeAnalysisException,
    number_only = isdefined(Enzyme, :has_dogfood_repair) ? :right : :IllegalTypeAnalysisException)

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
