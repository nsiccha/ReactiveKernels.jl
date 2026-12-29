# Standalone CPU reproducer: only Enzyme is required.
#
# A step fills a stored array, or makes a new one where the stored array has
# another length. The call that makes the new one is marked `@noinline`, and
# Enzyme replaces the `materialize` in it by a function of its own (see
# `repro_enzyme_callsite_noinline_rewrite.jl`, the same cause on Julia 1.13).
# The program is ordinary Julia. With registered Enzyme the gradient of
# `one_step` and `two_steps` is
# - on Julia 1.12 (0.13.234): wrong without an error where the stored arrays
#   are empty. With three entries stored and five needed, the numbers can be
#   right and the next garbage collection can still end the process with a
#   segmentation fault;
# - on Julia 1.10.12 (0.13.233): all six changes of length raised an
#   `EnzymeRuntimeActivityError`. Both calls at unchanged length were right.
# Enzyme's `dogfood` line gives these eight rows right on Julia 1.12
# (`94ead067`, `noinline_replaced_calls`).
#
# All twelve reverse rows, each run once on Julia 1.12.7 with `--check-bounds=yes`:
# - registered Enzyme 0.13.240: the five rows of `one_step`, `two_steps` and
#   `scaled` that need a longer array than the stored one stop with a
#   `BoundsError` at the first entry past it. The other seven are right.
# - the `dogfood` line at `ec4822d26`, with its own library: all are right.
#   Which commit of that line is the first to have `scaled` right is not known.
#
# ReactiveKernels reaches this in `_ad_na_materialize_loop!`: a prepared
# gradient is called with arrays of another length, or takes the arm of a
# branch that did not run before (`test_nonallocating_gradient_lengths.jl`,
# "steps as long as the active input"; snag `registered-enzym-f927f683`).
#
# Each row runs in a process of its own, since a row can end its process:
#   julia --project=<environment with Enzyme> repro_enzyme_new_or_filled_array.jl
# `scaled` is to be read with bounds checks on. Without them a row can print
# "right" where the checks stop at a write past the stored array:
#   julia --check-bounds=yes --project=<environment with Enzyme> repro_enzyme_new_or_filled_array.jl
using Enzyme

lazy(f, args...) = Base.broadcasted(f, args...)
@inline function fill_or_make(slot, bc)
    stored, ready = slot[], Base.Broadcast.instantiate(bc)
    axes(stored) == axes(ready) || return Base.@noinline Base.Broadcast.materialize(bc)
    for i in eachindex(stored)
        stored[i] = ready[i]
    end
    return stored
end

# Forward mode, one invocation per length. Only the length of the
# buffer changes. The value is 5.25 and the slope along e₁ is 3.5.
#   julia --check-bounds=yes --project=ENV repro_enzyme_new_or_filled_array.jl forward 0
# Repeat with 2 (one entry short) and 3 (the buffer fits).
forward_total(b, r, slot) = sum(fill_or_make(slot, lazy(*, b[1], r)))
function forward_row(n)
    n in (0, 2, 3) || error("pass forward 0, forward 2 or forward 3")
    b, r = [1.5, 2.0, -1.0], [0.5 + i / 3 for i in 1:3]
    # Keep space for all three products even if Enzyme loses the allocating
    # call. Compare both owners as well as the numbers for a short buffer.
    marks = fill(-98765.25, 131)
    marks[65:64+n] .= 0
    original, shadow = copy(marks), copy(marks)
    GC.@preserve original shadow begin
        slot = Ref(unsafe_wrap(Vector{Float64}, pointer(original, 65), n))
        delta = Ref(unsafe_wrap(Vector{Float64}, pointer(shadow, 65), n))
        slope, value = autodiff(ForwardWithPrimal, Const(forward_total),
            Duplicated(b, [1.0, 0.0, 0.0]), Const(r), Duplicated(slot, delta))
        println("forward, stored $n, needed 3, value $value for 5.25, slope $slope for 3.5")
        intact = true
        for (name, data) in (("original", original), ("shadow", shadow))
            changed = [i - 64 for i in eachindex(data) if !isequal(data[i], marks[i])]
            println(name, " changed positions ", changed)
            intact &= n == 3 ? all(i -> 1 <= i <= n, changed) : isempty(changed)
        end
        @assert intact
        @assert value ≈ 5.25 && slope ≈ 3.5
    end
end

function one_step(x, y, slots)
    w = fill_or_make(slots[1], lazy(*, y, x))
    total = 0.0
    for v in w
        total += v^2
    end
    total
end
function two_steps(x, y, slots)
    w = fill_or_make(slots[1], lazy(*, y, x))
    v = fill_or_make(slots[2], lazy(+, w, 1.0))
    total = 0.0
    for i in eachindex(v, w)
        total += v[i] * w[i]
    end
    total
end
# The active vector `b` keeps its length, and one entry of it scales a constant
# vector: `beta[1] .* r` beside a regression. `plain_scaled` is the same step
# without a stored array.
scaled(b, r, slots) = sum(fill_or_make(slots[1], lazy(*, b[1], r)))
plain_scaled(b, r, slots) = sum(b[1] .* r)
by_hand(::Union{typeof(scaled),typeof(plain_scaled)}, b, r) = (b[1] * sum(r), [sum(r), 0.0, 0.0])
by_hand(::typeof(one_step), x, y) = (sum(abs2, y .* x), 2 .* y .* y .* x)
by_hand(::typeof(two_steps), x, y) = (w = y .* x; (sum((w .+ 1) .* w), y .* (2 .* w .+ 1)))

same(got, expected) = iszero(expected) ? iszero(got) : got ≈ expected
inputs(f, n) = [0.5 + i / n for i in 1:n], [0.25 + sin(i) / 9 for i in 1:n]
inputs(::Union{typeof(scaled),typeof(plain_scaled)}, n) = [1.5, 2.0, -1.0], [0.5 + i / n for i in 1:n]
function row(f, stored, n)
    x, y = inputs(f, n)
    slots() = (Ref(zeros(stored)), Ref(zeros(stored)))
    slope = zeros(length(x))
    outcome = try
        _, value = autodiff(ReverseWithPrimal, Const(f), Active, Duplicated(x, slope), Const(y),
                            Duplicated(slots(), slots()))
        right, expected = by_hand(f, x, y)
        value ≈ right && all(same.(slope, expected)) ? "right" :
            "WRONG: value $value for $right, gradient $slope for $expected"
    catch err
        "ERROR: " * first(eachsplit(sprint(showerror, err), '\n'))
    end
    println(rpad("$(nameof(f)), stored $stored, needed $n", 36), outcome)
    flush(stdout)
    GC.gc()   # Can end the process if the call damaged memory. That it passes shows nothing.
end

# What this process loaded: Enzyme's commit where it is a checkout, and the native library.
function loaded(k)
    at = pkgdir(Enzyme)
    commit = ispath(joinpath(at, ".git")) ? readchomp(`git -C $at rev-parse HEAD`) : "no checkout"
    library = isdefined(Enzyme, :dogfood_libenzyme) ? Enzyme.dogfood_libenzyme() : Enzyme.Compiler.Enzyme_jll.libEnzyme_path
    println("row $k: Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme), ", ", commit, ", ", library,
            ", check-bounds ", Base.JLOptions().check_bounds)
    flush(stdout)
    # On the `dogfood` line another library than the declared one shows nothing about the repair.
    library isa NamedTuple && !library.matches && exit(3)
end

const ROWS = [[(f, sizes...) for f in (one_step, two_steps) for sizes in ((3, 3), (3, 5), (5, 3), (0, 3))];
              [(scaled, sizes...) for sizes in ((2, 2), (2, 3), (3, 2))]; (plain_scaled, 0, 3)]
if isempty(ARGS)
    for k in eachindex(ROWS)
        run = Base.run(ignorestatus(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $(@__FILE__) $k`))
        success(run) || println("row $k ended its process: ", run)
    end
elseif first(ARGS) == "forward"
    n = parse(Int, only(ARGS[2:end]))
    loaded("forward $n")
    forward_row(n)
else
    loaded(only(ARGS))
    row(ROWS[parse(Int, only(ARGS))]...)
end
