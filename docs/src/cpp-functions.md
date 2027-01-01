# C++ function arguments

A kernel or `@traceable` helper may take a function that its caller writes in
place (0.2.8 and later): `v -> a * v`, a call's `do` block or
`function (v) … end`.

```@example cpp-functions
using ReactiveKernels, ReactiveKernelsCpp

@kernel apply_each(f, x) = begin
    y = plate(eachindex(x)) do i
        f(x[i])
    end
    return y
end
@kernel scaled(x::Vector{Float64}, a::Float64) = begin
    y = apply_each(x) do v
        a * v
    end
    lp = sum(y)
end
source = ReactiveKernels.cpp_source(scaled; want = :lp, name = :scaled, runtime = :portable)
print(ReactiveKernels.cpp_header(source))
```

`cpp_source` emits the function's body where it is called, also inside a plate,
a scan or another function. What the body reads from around it, here `a`, stays
a runtime value, so changing it needs no new source, and a
[gradient entry](cpp-gradient.md) differentiates with respect to it. The
portable runtime passes these values to the functions it emits, and calls that
differ only in them share one. The program may also name the function
(`apply_each(abs, x)`), keep it in a local (`g = v -> a * v`), or call a helper
that returns one (`scaled_by(a) = v -> a * v`).

## Which functions translate

A function has no C++ value, so which one runs must be known when the source is
emitted. `CppEmissionError` names a function that is a WANT or part of a tuple,
one that a condition on runtime values selects, and one in a local that also
holds another value. It also names a body that assigns a local of the scope
around it, a destructured, optional, keyword or splatted parameter, and a call
with other argument counts or types than the function declares.

From 0.2.336 a local function with a name may have default arguments and keywords, as in
`g(a, p = 2a; q = 1.0) = a * p + q`. In a kernel, define it within the value that calls it,
`y = let … end`: written directly in the kernel's body, it is a method of the kernel. A
default is computed at the call, from the arguments before it. The name needs one
definition, and every use of it must be a call after that: for `map(g, x)`, write
`map(a -> g(a), x)`.

## Dispatch tags and plain helpers

A struct without fields, such as `Val{:+}()` or a package's `struct Columns
end`, is a dispatch tag: `Tag()` constructs it in both runtimes (0.2.94 and
later), and the methods it selects are translated, as `jax_source` does. Its
type alone represents it, so it costs nothing at run time. A tag that stands
alone as a statement, such as `(Val{:+}(); x)`, is dropped, as Julia drops it.
From 0.2.167, a test such as `tag isa Columns` on a dispatch tag selects the
branch during translation, even when the tag is a default argument. A local
assigned the result of a type test just once keeps that result known.

A plain function of a package that has no C++ translation and no recorded or
provided source is read from its lowered code (0.2.94 and later), the code
[`jax_source` translates](jax-helpers.md) for it too. From 0.2.111 this includes
code that builds a tuple or a named tuple and code that branches only forward,
such as `a ? b : c`, `&&`, `if`/`elseif` and an early return; the branches
stay lazy. From 0.2.141 it includes a destructuring assignment `(a, b) = f(x)`,
on Julia 1.11 and later from 0.2.162.
It covers the methods a package generates per size with a top-level
`@eval` loop, a Vararg method, helpers that call one another, and StanBlocks'
`jcall(Val{:+}(), scope, a, b)`, through which a `@deffun` body calls each
function: its callee is a global of a module the scope's type names
(`getglobal(M, name)`), and it passes its trailing arguments on with
`f(args...)`. `@traceable` and provided sources come first, and a function of
Julia, a standard library or ReactiveKernels keeps its own translation. A loop
or an exception handler, and a closure or struct built field by field in the
lowered code raise `CppEmissionError`: author such a helper with `@traceable`, or
supply its source with a provider. In the exception runtime, so does a Vararg helper that
reads its trailing arguments as one tuple holding an array, as the literal
`(x, a)` does; one that reads them at literal positions (`args[2]`) or only
passes them on to a function that never reads them translates.

A helper that calls itself is written once per call, so its argument types have
to end the recursion, as they do for `f(x, a, rest...)` that calls
`f(x, rest...)`. A helper that only a value ends, such as a count that reaches
zero, raises `CppEmissionError`, with or without `@traceable`. Write a loop
instead.

## Symbols

A `Symbol` that a run-time operation reads is its name, as Julia prints it
(0.2.94 and later). A vector of symbols, such as the column names
`[:x, :group, :axis]` a data check holds, is a vector of those names. An
element read at a run-time position can be passed to helpers that declare
`::Symbol` and interpolated into an error message, which the exception
runtime prints as Julia does. Comparisons such as `t.mode === :plain` and
`t.mode == :plain` compare the names. As in Julia, a `Symbol` never equals a
string, even with the same text. Before ReactiveKernelsCpp 0.1.34, `===`
with a literal `Symbol` could give `false` where Julia gives `true`, and `==`
with a string could give `true`.

## Messages written as calls

From 0.2.150 `string("got ", n, " rows")` is translated as the interpolation
it equals, `"got $n rows"` ([Base operations](base-operations.md)). So is
`join(parts, ", ", " and ")` of a vector, a tuple or a generator, such as
`join((string(s[1], " = ", s[2]) for s in sizes), ", ")`. The exception runtime
builds Julia's text. The portable runtime reports the status alone: it computes
each element in order, so an element that fails reports its own error, and
keeps no text. Keywords, as in `string(n; base = 2)`, are not translated.

## Ranges with a step

An integer range may have a step of either sign that is known only when the code
runs: `for i in length(x):-1:1`, `x[n:-k:1]` and `sum(a:s:b)` translate for
`Int64` ends and steps (ReactiveKernelsCpp 0.1.11+). A loop stays one loop however
long the range is. A step of 0 is Julia's `ArgumentError`. `length` of a range
with more than `typemax(Int64)` entries is an overflow error, where Julia's wraps.

`promote_type` of types that follow from the inputs is known while translating,
so `convert(promote_type(Float64, typeof(a)), a)` is a plain conversion. The
operand of `typeof` is still evaluated once, with its effects and errors.

## Loops over tuples

A `for` loop over a tuple, such as the tuple of columns a data check
iterates, runs its body once per element with that element's type (0.2.94
and later), so its elements may differ in type. A tuple's length is part of
its type, not data, so the loop is unrolled: the tuple is evaluated once and
each element is bound in a scope of its own, as Julia scopes each iteration.
`continue` and `break` leave it as Julia's do (0.2.127 and later): `continue`
ends that element's iteration and `break` also skips every later element. A
loop over a tuple of unknown length raises `CppEmissionError`.
