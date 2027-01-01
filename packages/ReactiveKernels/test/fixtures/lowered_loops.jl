# Functions with loops, read back from their lowered code by `_lowered_source(f, types; loops = true)`.
# Each taken one has the arguments to compare its source with it, and the number of its loops. The
# module that includes this file has `_lowered_source`.
module LoopShapes
over_a_range(n::Int) = (s = 0; for i in 2:n; s += i * i; end; s)
over_an_array(z) = (s = 0.0; for x in z; s = s * 0.5 + x; end; s)
over_indices(z) = (s = 0.0; for i in eachindex(z); s += i * z[i]; end; s)
# Two carried numbers, one of them read in the inner loop, whose passes depend on the outer one.
in_a_loop(z, K) = begin
    lp = 0.0
    k = 1
    for i in 2:K
        rest = z[k] * z[k]
        k += 1
        for j in 2:(i - 1)
            lp += 0.5 * log(1.0 + rest)
            rest += z[k] * j
            k += 1
        end
    end
    lp + k
end
pairs_of(z) = (s = 0.0; for (k, x) in enumerate(z); s += k * x; end; s)
three_at_once(z) = (s = 0.0; for (i, (a, b)) in enumerate(zip(z, 2z)); s += i * a - b; end; s)
with_a_branch(z) = (s = 0.0; n = 0; for x in z; if x > 0; s += x; elseif x < -1; n += 1; else; s -= x; end; end; s * n)
# `continue` is an `if` with an `else` in lowered code.
goes_on(z) = (s = 0.0; for x in z; x < 0 && continue; s += x; end; s)
# The inner loops copy the variables of the outer ones for each pass.
several_heads(z) = (s = 0.0; for i in 1:2, x in z; s += i * x; i += 1; end; s)
three_heads(z) = (s = 0.0; for i in 1:2, j in 1:i, (k, x) in enumerate(z); i += 1; s += x * i * j - k; j = 0; end; s)
chosen_in_several(z) = (s = 0.0; for j in 1:2, x in z; if x > 1; y = j * x; else; y = -j; end; s += y; end; s)
named_again(z) = (s = 0.0; for i in 1:2, x in z; for k in 1:2; s += x * k; end; k = i; s += k; end; s)
two_of_one_name(z) = (s = 0.0; for (x, y) in enumerate(z), x in 1:3; s += x * y; end; s)
fills(z) = (y = zeros(length(z), 2); for i in 1:length(z); y[i, 1] = z[i]; y[i, 2] = y[i, 1] * i; end; y)
one_after_another(z) = (s = 0.0; for x in z; s += x; end; for x in 1:3; s *= x; end; s)
sets_its_variable(n) = (s = 0; for i in 1:n; s += i; i = 10i; s += i; end; s)
sets_its_argument(z, a) = (for x in z; a = a + x; end; a)
once_over(z) = (z = z .+ 1; for x in z; z = x .* z; end; z)
kept_between_loops(z) = (s = 0.0; local y = 0.0; for x in z; y = x; end; for x in z; s += y; end; s)
set_behind_it(z) = (s = 0.0; for x in z; y = 2x; s += y; end; y = s + 1; y)
chosen(z) = (s = 0.0; for x in z; if x > 0; y = x; else; y = 2x; end; s += y; end; s)
set_in_some(z) = (s = 0.0; for x in z; x > 0 && (y = x); x > 0 && (s += y); end; s)
set_in_the_outer(z) = (s = 0.0; for x in z; y = 0.0; for w in z; y += w * x; end; s += y * y; end; s)
in_bounds(z) = (s = 0.0; @inbounds for i in eachindex(z); s += z[i]; end; s)
value_before(z, c) = (w = sum(z) / c; s = 0.0; for x in z; s += x * w; end; s + w)
gives_nothing(z) = for i in 1:length(z); z[i] = i; end
in_an_arm(z, c) = begin
    s = 1.0
    if c > 0
        for x in z
            s += x * c
        end
    else
        s = c
    end
    s
end
# Two variables of one name.
shadows(z) = (s = 0.0; for x in z; for x in 1:2; s += x; end; s *= x; end; s)
chooses_behind(z) = (s = 0.0; for x in z; s += x; end; s > 1 ? 2s : -s)
returns_before(z) = (isempty(z) && return -1.0; s = 0.0; for x in z; s += x; end; s)
splatted(z...) = (s = 0.0; for x in z; s += x; end; s)
# `@simd` allows any order. Sums of whole numbers are the same in each.
at_once(z) = (s = 0.0; @simd for i in eachindex(z); s += z[i]; end; s)
at_once_in_bounds(z) = (s = 0.0; @inbounds @simd for i in eachindex(z); s += z[i]; end; s)
independent(z) = (y = zeros(length(z)); @simd ivdep for i in 1:length(z); @inbounds y[i] = 2z[i]; end; y)
at_once_in_a_loop(z) = (s = 0.0; for i in 1:3; t = 0.0; @simd for x in z; t += x * i; end; s += t; end; s)
two_at_once(z) = (s = 0.0; n = 0; @simd for x in z; if x > 3; y = x; n += 1; else; y = 2x; end; s += y; end; s * n)
one_after_the_other(z) = (s = 0.0; @simd for x in z; s += x; end; @simd for x in 1:4; s += x; end; s)
loop_in_it(z) = (s = 0.0; @simd for x in z; for k in 1:2; s += x * k; end; end; s)
only_counts(z) = (n = 0; @simd for _ in z; n += 1; end; n)
over_both(z) = (A = z * z'; s = 0.0; @simd for i in CartesianIndices(A); s += A[i] * i[1]; end; s)
# Loops whose value, `nothing`, is kept: Julia 1.14 lowers these in another way.
in_bounds_in_a_loop(z) = (s = 0.0; for i in 1:2; @inbounds for x in z; s += i * x; end; s *= 2; end; s)
in_bounds_twice(z) = (s = 0.0; @inbounds for x in z; s += x; end; @inbounds for x in z; s *= x; end; s)
in_bounds_over_two(z) = (s = 0.0; @inbounds for i in 1:2, x in z; s += i * x; end; s)
ends_an_arm(z, c) = c > 0 ? (for i in 1:length(z); z[i] = c; end) : c
named_value(z) = (s = 0.0; y = for x in z; s += x; end; y === nothing ? s : -s)
const Z = [0.5, -2.0, 1.5]
const WHOLE = collect(1.0:40.0)
const TAKEN = [
    (over_a_range, (5,), 1), (over_a_range, (1,), 1), (over_an_array, (Z,), 1), (over_an_array, (Float64[],), 1),
    (over_indices, (Z,), 1), (in_a_loop, ([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], 4), 2), (in_a_loop, (Z, 1), 2),
    (pairs_of, (Z,), 1), (three_at_once, (Z,), 1), (with_a_branch, ([Z; -0.5; -3.0],), 1), (goes_on, (Z,), 1),
    (fills, (Z,), 1), (one_after_another, (Z,), 2), (sets_its_variable, (4,), 1), (sets_its_argument, (Z, 0.25), 1),
    (once_over, (Z,), 1), (set_behind_it, (Z,), 1), (kept_between_loops, (Z,), 2), (chosen, (Z,), 1),
    (set_in_some, (Z,), 1), (set_in_the_outer, (Z,), 2), (in_bounds, (Z,), 1), (value_before, (Z, 3.0), 1),
    (gives_nothing, (zeros(3),), 1), (in_an_arm, (Z, 2.0), 1), (in_an_arm, (Z, -2.0), 1), (shadows, (Z,), 2),
    (chooses_behind, (Z,), 1), (chooses_behind, ([3.0],), 1), (returns_before, (Z,), 1), (returns_before, (Float64[],), 1),
    (splatted, (1.0, 2.5), 1), (several_heads, (Z,), 2), (several_heads, (Float64[],), 2), (three_heads, (Z,), 3),
    (chosen_in_several, (Z,), 2), (named_again, (Z,), 3), (two_of_one_name, (Z,), 2),
    (at_once, (WHOLE,), 1), (at_once, (Float64[],), 1), (at_once_in_bounds, (WHOLE,), 1), (independent, (WHOLE,), 1),
    (at_once_in_a_loop, (WHOLE,), 2), (two_at_once, (WHOLE,), 1), (one_after_the_other, (WHOLE,), 2),
    (in_bounds_in_a_loop, (Z,), 2), (in_bounds_twice, (Z,), 2), (in_bounds_over_two, (Z,), 2),
    (ends_an_arm, (zeros(3), 2.0), 1), (ends_an_arm, (zeros(3), -2.0), 1), (named_value, (Z,), 1),
    (loop_in_it, (WHOLE,), 2), (only_counts, (WHOLE,), 1), (over_both, (WHOLE,), 1),
]

counted(n) = (s = 0; while s < n; s += 2; end; s)
stops(z) = (s = 0.0; for x in z; x < 0 && break; s += x; end; s)
one_name(z) = (s = 0.0; for x in z, x in 1:3; s += x; end; s)
stops_both(z) = (s = 0.0; for x in z, y in z; y < x && break; s += y; end; s)
stops_inside(z) = (s = 0.0; for x in z; for y in z; y < x && break; s += y; end; end; s)
stops_in_bounds(z) = (s = 0.0; @inbounds for x in z; x < 0 && break; s += x; end; s)
returns(z) = (for x in z; x < 0 && return x; end; 0.0)
tries(z) = (s = 0.0; for x in z; try; s += sqrt(x); catch; s = -1.0; end; end; s)
tries_alone(x) = try; sqrt(x); catch; -1.0; end
# The mark of `@simd` in a `while` of the author's own, also behind Julia's first steps for `@simd`.
@eval marked(n) = (s = 0; while s < n; s += 2; $(Expr(:loopinfo, Symbol("julia.simdloop"), nothing)); end; s)
@eval marked_in_a_for(z) = (s = 0.0; for j in Base.simd_outer_range(z); n = Base.simd_inner_length(z, j); i = 0
    while i < n; s += z[i + 1]; i += 1; $(Expr(:loopinfo, Symbol("julia.simdloop"), nothing)); end; end; s)
# All of Julia's steps for `@simd`, with a body that sets what they run over. A `for` reads it once.
@eval marked_over_another(r) = (s = 0.0; for i in Base.simd_outer_range(r); n = Base.simd_inner_length(r, i); if zero(n) < n; j = zero(n)
    while j < n; x = Base.simd_index(r, i, j); s += x; r = 2 .* r; j += 1; $(Expr(:loopinfo, Symbol("julia.simdloop"), nothing)); end; end; end; s)
# As source, the loop's variable would be new in each pass.
the_outer_one(z) = (x = 0.0; for outer x in z; end; x)
an_argument(z, x) = (for outer x in z; end; x)
# And so would `y`, which only a pass sets.
kept_behind(z) = (local y; for x in z; y = x; end; y)
kept_for_the_next(z) = (s = 0.0; local y; for (k, x) in enumerate(z); k > 1 && (s += y); y = x; end; s)
kept_for_an_arm(z) = (s = 0.0; local y; for x in z; if x > 0; y = x; end; s += y; end; s)
kept_at_once(z) = (local y; @simd for x in z; y = x; end; y)
kept_in_the_outer(z) = (s = 0.0; for x in z; local y; for (k, w) in enumerate(z); k > 1 && (s += y); y = w * x; end; end; s)
while_in_a_for(z) = (s = 0.0; for x in z; while s < x; s += 1; end; end; s)
const REFUSED = [
    (counted, (5,)), (stops, (Z,)), (stops_inside, (Z,)), (returns, (Z,)), (tries, (Z,)), (tries_alone, (2.0,)),
    (stops_in_bounds, (Z,)), (stops_both, (Z,)), (one_name, (Z,)), (marked, (5,)), (marked_in_a_for, (Z,)), (marked_over_another, (Z,)), (the_outer_one, (Z,)), (an_argument, (Z, 1.0)), (while_in_a_for, (Z,)),
]
# Read by name: `y` would have to be set in front of the loop.
const KEPT = [(kept_behind, (Z,)), (kept_for_the_next, (Z,)), (kept_for_an_arm, (Z,)), (kept_in_the_outer, (Z,)), (kept_at_once, (Z,))]
# Without a loop, both ways to read give the same.
halves(x, y) = (a = x / 2; b = x > y ? a : y; if b > 1; b = b - 1; end; a * b)
end

loops_in(x) = x isa Expr ? (x.head === :for) + sum(loops_in, x.args; init = 0) : 0
# The source as a function, in the module of the one it was read from.
function read_back(f, args)
    source = _lowered_source(f, map(typeof, args); loops = true)
    source isa Tuple || return source
    names, body, mod, trailing = source
    trailing === nothing || (body = Expr(:block, :($(trailing[1]) = ($(trailing[2]...),)), body))
    (; body, call = Core.eval(mod, Expr(:->, Expr(:tuple, names...), Expr(:block, body))))
end
kept_refusal(f) = "in the function `$f`, only a loop sets `y`, which is read behind the loop or in its next pass, " *
    "so its lowered code is not translated; set `y` in front of the loop"
refusal(f) = "the function `$f` has loops or exception handlers, so its lowered code is not translated"
