# Text and rounded numbers in JavaScript

From ReactiveKernelsJS 0.1.23, a kernel for `js_source` can take a `String` or a
`Vector{String}`. A rule that reads what a user typed is then written once, in
Julia:

```@example text_input
using ReactiveKernels, ReactiveKernelsJS
@traceable function amounts(text)
    out = Float64[]
    for item in split(text, ',')
        isempty(strip(item)) || push!(out, parse(Float64, item))
    end
    out
end
@kernel typed(text::String) = begin
    numbers = amounts(text)
    shown = round(sum(numbers); digits = 2)
end
javascript = ReactiveKernels.js_source(typed; want = (:numbers, :shown));
prepare(typed; want = (:numbers, :shown))("1, 2.675,, 4")
```

`split`, `strip`, `lstrip`, `rstrip`, `occursin`, `contains`, `startswith`,
`endswith`, `isempty`, `length`, `==` and `repr` of a text translate. So do
`parse` and `tryparse` of a `Float64` or an `Int64`: the module accepts what
Julia accepts and raises Julia's `ArgumentError` otherwise. A position in a text
(`text[1]`), a `Regex` and `a < b` of texts raise `JSEmissionError`, because
JavaScript counts and orders other units than Julia.

## Rounding to digits

`round`, `floor`, `ceil` and `trunc` take `digits` or `sigdigits` and compute
Julia's steps, ties included. With `sigdigits`, a number within a few rounding
errors of a power of ten can keep one digit more or fewer than in Julia.
