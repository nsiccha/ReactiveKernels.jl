# C++ vector chains

This guide continues [C++ broadcasts](cpp-broadcasts.md). A chain of vector
operations, such as a transform to a simplex, computes each step from the one
before. Where the portable runtime proves that no other name holds a step's
storage, it writes the next step there, or computes it where its reader stores
it, instead of allocating an array for each step. Values, errors and gradients
stay Julia's.

From 0.2.123 a portable broadcast writes its result over an operand array
whose storage only one name holds (see
[Storage within a call](cpp-workspace.md#storage-within-a-call)) where every
remaining read of that name lies in the expression: at the index of its loop,
and in calls that run before the loop and return a number. In
`z .- logsumexp(z)`, `logsumexp(z)` runs first, and the loop then writes each
entry where it read it. The result takes the storage when it has the name's
element type and length; an operand of extent 1 under a longer result keeps
its array, and so does a name read again, in a loop, or whole by each entry,
as `Ref(z)` is. A statement computed in a stable form reads the array too: for
`b = exp.(a)` and `c = log.(b)`, `c` is computed from `a`, so `a` keeps its
array for `c`. From 0.2.327 `exp.(a)` is then left out if nothing else reads
`b`, as in Julia. A plan recipe that calls a function hands such storage to the
function's recorded source, as a call in a source body does.

A vertical `vcat` computes its last dotted operand, when only names and
literals follow it, straight into its result, with no array of its own. From
0.2.125 the portable runtime also sums a `cumsum` of a name that such an
operand reads directly into that operand's part of the result: in
`vcat(0.0, .-(cumsum(w) .+ j .* w))` the loop reads each sum before it
stores the entry there. A sum of one entry under a longer operand takes the
last entry of that part. A sum of another element type than the result's,
such as a `Float32` sum under a `Float64` `vcat`, keeps an array of its own,
and a `cumsum` over storage that only its input holds still writes over that
storage instead.

From 0.2.134 a dotted vector that one recipe of a plan computes for the next
recipe alone has no array of its own in the portable runtime where that
recipe is such a `vcat` and reads the vector only in the dotted operand's
tree, at the loop's index or through `cumsum`. That is the step vector `w` of
`w = u ./ sqrt.(j .* (j .+ 1))` and `z = vcat(0.0, .-(cumsum(w) .+ j .* w))`.
The loop computes each entry once if every array it reads has the vector's
length. It checks those lengths without reporting an error. From 0.2.138
only a reader that uses `cumsum` needs the length to be at most 128: up to
that length a running sum matches Julia's rounding. For longer sums or
unequal lengths the vector is computed first, as before.
The `vcat`'s other operands must be names, numbers or
`zero`/`one` of a type, and its loop's own code must set no error, so the
vector's errors still come first, as in Julia.

From 0.2.136 the recursion that sums a `cumsum` pairwise past 128 entries,
a call the compiler cannot inline, has internal linkage and takes only the
arrays it reads and writes, by value. As an opaque call that could reach the
portable runtime's context, it kept Enzyme from bounding a later loop over the
sum's result, which then grew a cache on every gradient call, even where the
recursion never ran, as in a step vector's fallback. For the simplex transform
of snag `cpp-1d-vector-op-1c364436` the gradient takes 5–6 % less time at
K = 5, 20 and 50, level with a hand-fused copy. Values, statuses and gradients
are unchanged.

From 0.2.126 the portable runtime marks every branch that reports a status
as unlikely (`RK_CPP_UNLIKELY`, `__builtin_expect` under GCC and Clang).
Without the mark, Clang assumes each such branch is taken half the time. A
few checks in, it then counts every later call as cold and keeps the
program's called functions out of line, and a
[gradient entry](cpp-gradient.md) differentiates each one through a tape of
its own. With the mark, Clang inlines them into the entry. For the simplex
transform of snag `cpp-1d-vector-op-1c364436` at K = 5 the gradient takes
19 % less time. Values, statuses and gradients are unchanged.
