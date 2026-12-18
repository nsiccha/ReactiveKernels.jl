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
as `Ref(z)` is. A plan recipe that calls a function hands such storage to the
function's recorded source, as a call in a source body does.
