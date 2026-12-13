# C++ function arguments

A kernel or `@traceable` helper may take a function that its caller writes in
place (0.2.6 and later): `v -> a * v`, a call's `do` block or
`function (v) … end`.

```@example cpp-functions
using ReactiveKernels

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
