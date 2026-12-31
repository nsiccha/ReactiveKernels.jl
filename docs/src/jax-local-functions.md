# Local functions in JAX

A `@traceable` function may define functions of its own, and so may a value of a kernel,
`y = let … end`. `jax_source` translates `g = (a, p) -> …` and, from RK 0.2.336,
`g(a, p) = …` and `function g(a, p) … end` with default arguments and keywords:

```@example jax-local-functions
using ReactiveKernels, ReactiveKernelsJAX

@traceable function shifted(x)
    g(a, p = 2a; q = p + 1) = a * p + q
    g(x[1]) + g(x[2], 3.0) + g(x[2]; q = 1.0)
end

@kernel shifts(x::Vector{Float64}) = begin
    y = shifted(x)
end

print(jax_source(shifts; have = :x, want = :y))
```

A function written directly in the body of a kernel is a method of that kernel instead, and
`jax_source` takes no kernel with methods. Write it within the value that calls it.

As in Julia, a default is computed at the call, from the arguments before it and the
variables around the definition. `JAXEmissionError` names the signature of a function
that calls itself, whose name has a second definition or another value, or that is called
with `g(args...)`. It also names one with defaults or keywords that is used other than in
a call after its definition, as in `map(g, x)`. Write `map(a -> g(a), x)` there.

## Variables that change

A local function reads the variables around it when it is called (RK 0.2.292): in
`f = y -> y * c; c = 2.0; f(3.0)` it reads the new `c`. Where `c` may have changed since `f`
was made, the module has the body of `f` at the place of the call. `JAXEmissionError` names
the variable where that is not possible: another `c` hides the one `f` reads, the call that
receives `f` writes the array it reads, or `f` is part of another value, as in
`Base.Fix2(f, 2.0)`. Make the function where it is used instead.

## Variables without a value

After `let a` or `local a`, the variable `a` has no value until it is assigned. The same holds
above an assignment `a = …` further down in the same function, `let`, loop or comprehension.
Julia throws `UndefVarError` for a read that comes first. `jax_source` raises
`JAXEmissionError` and names the variable (ReactiveKernelsJAX 0.1.51 and later). It never reads
an outer variable or a global `a` instead.

A loop may take no step, so a variable that only a loop assigns counts as unassigned after it.
Give it a value before the loop. A `for` loop over a range with literal ends, such as `1:3`, does
assign it. For a conditional, see [helpers](jax-helpers.md).

## Keywords in a dotted call

In `f.(x; k = v)` only `x` broadcasts. As in Julia, `v` is computed once and goes whole to
every call, also when it is an array (ReactiveKernelsJAX 0.1.12 and later). Here each entry
of `x` is compared with the mean of all of `w`:

```@example jax-local-functions
@traceable centred(x; ref) = x - sum(ref) / length(ref)

@kernel deviations(x::Vector{Float64}, w::Vector{Float64}) = begin
    y = centred.(x; ref = w)
end

print(jax_source(deviations; have = (:x, :w), want = :y))
```

A splat beside a keyword, as in `f.(args...; k = v)` or `f.(x; options...)`, raises
`JAXEmissionError`.

## A dotted chain of comparisons

`lo .< x .< hi` is `(lo .< x) .& (x .< hi)`, as in Julia (ReactiveKernelsJAX 0.1.22 and
later). Unlike `lo < x < hi` it computes every operand. One in the middle, such as `exp.(x)`
in `lo .< exp.(x) .< hi`, is computed once.

## A dotted call over a tuple

`f.((a, b), c)` calls `f` for each field and gives the tuple `(f(a, c), f(b, c))`, as in Julia
(ReactiveKernelsJAX 0.1.17 and later; export modules of earlier versions again, since they could
call `f` once with the whole tuple). The module has one call for each field:

```@example jax-local-functions
@kernel scaled_pair(a::Float64, b::Float64, c::Float64) = begin
    pair = (v -> v * c + 1).((a, b))
    y = pair[1] - pair[2]
end

print(jax_source(scaled_pair; have = (:a, :b, :c), want = :y))
```

Beside an array the fields are the entries of a vector, as in `(a, b) .* x` and `y .= (a, b)`.
They then need one type: `JAXEmissionError` names a tuple such as `(1, 2.5)`. In `+`, `-`, `*`,
`/`, `min` and `max` of such a tuple and an array of floats, Julia converts the integer, and so
does the module. An empty tuple beside an array also raises `JAXEmissionError`.
