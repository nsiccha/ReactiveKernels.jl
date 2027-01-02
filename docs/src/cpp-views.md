# C++ views

In generated C++, a view sees a later write to its parent, as in Julia, in both
runtimes (0.2.152 and later):

```@example views
using ReactiveKernels, ReactiveKernelsCpp

@kernel reread(x::Vector{Float64}) = begin
    y = begin
        a = copy(x)
        w = view(a, 1:2)
        a[1] = 100.0
        sum(w)
    end
end

source = cpp_source(reread; want = :y, name = :reread, runtime = :portable)
prepare(reread; want = :y)([1.0, 2.0, 3.0])
```

Before 0.2.152, the exception runtime's views and every `view(v, idx)` kept the
old entries without an error.

A view of a range, `view(v, a:b)`, of a whole vector, `view(v, :)`, or of a
matrix column or its run, `view(A, :, j)` or `view(A, a:b, j)`, points into its
parent. A helper, a closure or a conditional that holds one sees the write too. A view at integer
positions, `view(v, idx)`, copies its entries and takes them again where it is
read after a write to `v` or `idx`, in a loop too. Only such reads copy again.

## Reads that are refused

A read that would miss a write raises a `CppEmissionError` that names the local
or port:

```@example views
@kernel chosen(x::Vector{Float64}) = begin
    y = begin
        a = copy(x)
        w = x[3] > 0 ? view(a, [1, 2]) : view(a, [2, 3])
        a[1] = 100.0
        sum(w)
    end
end

try
    cpp_source(chosen; want = :y, name = :chosen)
catch err
    println(sprint(showerror, err))
end
```

This happens where a `view(v, idx)`

- is chosen by a conditional, returned by a helper, or kept in a tuple or a
  port, and is read after the write;
- is held by a list, such as `[view(v, idx), x]` or `[view(v, idx) for idx in rows]`,
  and any element of the list is read after the write. So is one held by a list
  inside a list or a tuple, by a gather, join or copy of a list, or by a list that
  a helper returns. `length(list)` and `eachindex(list)` still translate
  (ReactiveKernelsCpp 0.1.43 and later; before, such a read gave the old entry
  without an error);
- may be in a local that an arm or a loop assigned another view, and is read
  after the write; a loop that takes the view again after each write, before
  the next read, translates;
- is what a `for` loop runs over while its body writes `v`, or is read in a
  comprehension whose element writes `v`;
- is passed, in the portable runtime, to a function that also receives `v` and
  writes it.

In the exception runtime the same holds for a range view in a local that is
assigned more than once, and for one where the other arm of its conditional, or
another `return` of its helper, gives a new array: there the value is a copy.

To keep the old entries, write `copy(view(v, idx))`. A `push!` onto a viewed
vector is [refused](cpp-growth.md#One-name-while-it-grows).

Two array arguments of a helper may be one array in its caller. In the portable
runtime a write to one therefore counts as a write to every other of the same
element type. It does not where the call passes a new array that nothing else
holds, such as `zeros(n)` or a local read there for the last time (0.2.242 and
later):

```@example views
@kernel fill_bank(x::Vector{Float64}, start::Vector{Float64}, empty_bank::Vector{Float64}) = begin
    bank = begin
        bank = copy(empty_bank)
        s = start
        for i in eachindex(bank)
            s = x
            bank[i] = 1.0
            bank[i] += s[i]
        end
        bank
    end
end
@kernel filled(x::Vector{Float64}) = begin
    y = sum(fill_bank(x, zeros(length(x)), zeros(length(x))))
end

source = cpp_source(filled; want = :y, name = :filled, runtime = :portable)
prepare(filled; want = :y)([1.0, 2.0, 3.0])
```

## Views that outlive their parent's name

A view of an array made in a helper, a `let` or a block may be returned from it.
The portable runtime keeps every array until the call ends. The exception
runtime returns a copy, which no later write could reach.

A view also keeps reading its parent after the parent's name is assigned another
array. The exception is a loop or an arm that assigns a name from outside it:
the exception runtime has then freed the first array, so a view of it that is
read after that raises `CppEmissionError`. Copy the view, or give the new array
its own name.

## A loop over an array its body changes

As in Julia, a `for` loop sees each write into the array it runs over, also
through `zip` and `enumerate`, which read their parts as an iteration starts. A
loop goes on with the array it started with where its body assigns the array's
name another one:

```@example views
@traceable function drift(x)
    y = copy(x)
    total = 0.0
    for (v, i) in zip(y, 1:length(y))
        y = y .+ 1.0
        total += i * v
    end
    total + sum(y)
end
@kernel drifted(x::Vector{Float64}) = begin
    total = drift(x)
end

source = cpp_source(drifted; want = :total, name = :drifted)
# Two copies: the one `drift` makes, and the one its loop reads.
prepare(drifted; want = :total)([1.0, 2.0, 3.0]), count("rk_cpp::copy(", source)
```

The exception runtime frees the first array at that assignment, so there the
loop reads a copy, made before it starts. A body that also writes entries of the
array raises `CppEmissionError` in this runtime.

The same holds for a generator sum or a comprehension whose body assigns a local
of the function around it (ReactiveKernelsCpp 0.1.10 and later). In
`sum((b = b .* 2.0; b[1]) for t in 1:3)` each step reads the `b` of the step
before it, and the code after the sum reads the last one.
`[(b = b .* 2.0; v) for v in b]` runs over the first `b`.

A step's own variable is that step's alone (ReactiveKernelsCpp 0.1.12 and later):
`sum((v = v * 2.0; v) for v in x)` changes neither `x` nor the next `v`. Where a step
may leave an array's name holding an input, a write into that array in a later step or
after the loop raises `CppEmissionError`, as a call does not change its inputs.

## An operand that a later one changes

Operands run in Julia's order (ReactiveKernelsCpp 0.1.8 and later). An array
operand stays the array it was where a later operand of the same expression
assigns its name another one, and shows the writes made into it:

```@example views
@traceable first_plus(a, b) = a[1] + b
@traceable function reassigned(x)
    a = x .* 2.0
    first_plus(a, (a = zeros(length(x)); 1.0))
end
@kernel reassigning(x::Vector{Float64}) = begin
    y = reassigned(x)
end

source = cpp_source(reassigning; want = :y, name = :reassigning)
prepare(reassigning; want = :y)([1.0, 2.0, 3.0]), count("rk_cpp::copy(", source)
```

As in a loop, the exception runtime passes a copy, and raises `CppEmissionError`
where a later operand also writes entries of that array. The portable runtime
keeps the array itself.
