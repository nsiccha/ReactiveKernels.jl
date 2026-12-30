# Graphs and queries

Prepare different computations from one authored graph by selecting its inputs
and outputs.

## Definition

Every signature argument is an input port, and each assigned name is a graph
value. An explicit `return` chooses the default output without hiding the
other names.

```@example graphs
using ReactiveKernels

@kernel calibration(x, slope, intercept) = begin
    scaled = slope * x
    prediction = scaled + intercept
    squared = prediction * prediction
    return prediction
end
predict = prepare(calibration)
(; prediction=predict(2.0, 3.0, 1.0),
   changed_input=predict(4.0, 3.0, 1.0))
```

Supply arguments in signature order. The prepared function specializes on
their types. Annotations are optional. As in Julia, `x::Float64` rejects
an `Int` or array without conversion. Use `::Real` to accept other real
numbers or `::AbstractVector{Float64}` for vectors including views.

Each child call checks every declared argument, even inside a kernel passed
as an input. Bound data obey the same declarations. A plate with cached
rows still checks live arguments. An empty plate makes no child call.

A typed assignment like `y::Float64 = x` converts, even in a recipe for
an input. Supplying `y` through `have` checks its type instead. This also
applies to another name for the same result inside a wrapper. If a
child declares `score(x)::Float64`, supply its result as `4.0`. Supplying
`4` skips the conversion and raises `MethodError`. Inferred types impose
no restrictions.

Calls and operators follow Julia's dotted and undotted forms. For example,
`x + y` on vectors requires matching axes, while `x .+ y` can expand a
singleton. An undotted call keeps the selected Julia method; it does not
become an elementwise call because an argument is an array.

An authored plate with only scalar operands evaluates one cell, following
Julia's zero-axis broadcast. Rebinding the same source to array operands
supplies broadcast axes normally.

Native lowering composes adjacent plates when their declarations or operations
establish an array axis or a numerical cell result. Collected loop indices
(`collect(a:b)`, `collect(axes(x, d))`, and `collect(eachindex(x))`) count as axes,
as do gathers through declared vector indices. A zero-dimensional `eachindex`
iterator is also treated as an axis here: if its cell returns a collection,
composition passes that collection as the cell value to its consumer.

Nonescaping `fill`, concatenation, and supported arithmetic broadcasts can stay
unmaterialized through an embedded kernel's concrete array argument check. The
check uses the type of the dense array the expression represents; a rejected
argument is reported as that dense array. Selecting the intermediate as a query
result still returns its authored array, and user-defined checks retain access
to its storage.

A literal power also retains Julia's lowering: `x .^ -1` and `(^).(x, -1)`
use `Base.literal_pow`, so integer entries produce floating-point inverses.
An exponent supplied at runtime, or a call through an alias such as
`power.(x, -1)` with `power = ^`, keeps ordinary `^` dispatch. The ordinary
operator `..` remains an ordinary call when the caller defines it.

## A kernel called by another kernel

A kernel can call another one. The called kernel becomes part of the graph, so
only what is needed is computed. Several results come back as a named tuple
with one field for each result:

```@example graphs
@kernel pair(x::Float64) = begin
    shifted = x + 1
    squared = x * x
end
@kernel caller(x::Float64) = begin
    p = pair(x)
    y = p.squared + p.shifted
end
prepare(caller)(3.0)
```

`(shifted, squared) = pair(x)` binds the results in order and
`(; squared) = pair(x)` binds them by name. In both, a result that nothing
reads is not computed. The record of `p = pair(x)` holds all of them. A caller
that needs a plain tuple declares it, `p::Tuple{Float64,Float64} = pair(x)`.

To extend or change an existing kernel, [merge it with another one](merging.md).

## Helpers supplied at runtime

When a provider gives you a function definition as a Julia expression, pass
it to [`compile_helper`](@ref). Supply the provider's module for global names
and a named tuple for local values. The helper name is never installed in
the provider's module. The builder can call the result immediately, including with
required keywords.

```@example graphs
function build_pair(def, provider)
    a = compile_helper(def; mod = provider, bindings = (; leaf = identity))
    b = compile_helper(def; mod = provider, bindings = (; leaf = abs))
    (a(-2.0; offset = 1.0), b(-2.0; offset = 1.0))
end
def = :(function shift(x; offset)
    return leaf(x) .+ offset
end)
build_pair(def, @__MODULE__)
```

From ReactiveKernels 0.2.43, you can pass modules and types directly in
`bindings` and keep calls through them type stable. Each build uses the
module and type you supply. Ordinary values such as a numerical offset
remain runtime inputs to the helper.

```@example graphs
import Statistics
function build_average(scope, T, offset)
    def = :(average(x) = T(scope.mean(x)) + offset)
    f = compile_helper(def; mod = @__MODULE__, bindings = (; scope, T, offset))
    spec = @kernel summarize(x::Vector{Float64}) = begin
        result = f(x)
        return result
    end
    prepare(spec; type_stability = :error, type_stability_level = :all)
end
average = build_average(Statistics, Float64, 0.5)
average([1., 3., 5.])
```

An ordinary helper can also serve as a callback. Each call here gives the
nested function its own local `f`. The inputs can have different lengths.

```@example graphs
def = :(function center(x)
    let f = bound
        sum(v -> f(v), x)
    end
end)
center_row = compile_helper(def; mod = @__MODULE__, bindings = (; bound = abs))
map(center_row, [[-2.0, 3.0], [-4.0]])
```

A helper can call another helper or a kernel supplied in `bindings`. From
ReactiveKernels 0.2.160 these calls are type stable. The outer helper holds a
kernel it calls as prepared when the helper is built.

```@example graphs
shifted = compile_helper(:(shifted(x) = x .+ offset);
                         mod = @__MODULE__, bindings = (; offset = 0.25))
doubled = KernelSpec(:(doubled(x) = begin
    y = 2 .* x
    return y
end); mod = @__MODULE__)
both = compile_helper(:(both(x, a) = shifted(doubled(x .* a)));
                      mod = @__MODULE__, bindings = (; shifted, doubled))
both([1.0, -2.0], 3.0)
```

A nested function can assign its own locals, and so can the helper around it.
From ReactiveKernels 0.2.151, `do` blocks with several statements work as in
Julia:

```@example graphs
def = :(function spread(x)
    center = sum(x) / length(x)
    sum(x) do v
        distance = v - center
        distance^2
    end
end)
spread = compile_helper(def; mod = @__MODULE__)
spread([1.0, 3.0])
```

A nested function keeps the values its surroundings have when it is created.
`compile_helper` refuses one that assigns a variable of the scope around it, or
reads one that is assigned again later. Give the new value a name of its own:

```@example graphs
def = :(function rescale(x)
    x = map(v -> v / sum(x), x)
    return x
end)
try
    compile_helper(def; mod = @__MODULE__)
catch e
    showerror(stdout, e)
end
```

A name that the definition assigns hides an entry of `bindings`. Use trusted
definitions. An `@kernel` recipe can call the helper.

## Graphs supplied at runtime

Use `KernelSpec` when the definition arrives as an `Expr` and you need a
graph with selectable results. Pass the provider's module as `mod` and
local values as a named tuple. Here the child becomes part of the graph.
The builder can immediately query both the result `y` and the intermediate
value `v`.

```@example graphs
@kernel twice(x) = 2x
function evaluate(definition, mod, child, x)
    spec = KernelSpec(definition; mod, bindings = (; child))
    (; y = prepare(spec)(x), v = prepare(spec; want = :v)(x))
end
definition = :(score(x::Float64) = begin
    v = child(x)
    y = v + x
    return y
end)
evaluate(definition, @__MODULE__, twice, 3.0)
```

Free names in `bindings` take precedence over globals in `mod`. Each build
gets its own values and leaves `score` unbound. Supply trusted, stateless
definitions. The constructor rejects Julia macros and `try` blocks that
require Julia's own lowering.

Use `kernel_from_expr` instead when a definition can also contain named methods.
It returns a `KernelSpec` for a function graph and a kernel object for a
definition with pure methods. Pass the object to the next build as a binding:

```@example graphs
child_definition = :(child(input) = begin
    scaled = gain * input
    value() = scaled + offset
end)
child_graph = kernel_from_expr(child_definition; mod = @__MODULE__,
                               bindings = (; gain = 2.0, offset = 1.0))
entry_definition = :(entry(input) = child(input).value())
entry_graph = kernel_from_expr(entry_definition; mod = @__MODULE__,
                               bindings = (; child = child_graph))
prepare(entry_graph)(3.0)  # 7.0
```

The call to `value()` becomes part of the graph during construction. Neither
`child` nor `entry` is installed in the module. For calls on numeric object
values outside a graph, define the object with `@kernel` instead: those
calls use Julia methods installed at the definition site.

Both constructors look up every global name in `mod`, `plate` and `scan`
included. Pass a module with `using ReactiveKernels` when a definition
contains either one; otherwise construction raises `ArgumentError`.

## Boundary

`have` selects supplied values; `want` selects results. A value computed in one
query can be supplied directly to another.

```@example graphs
square = prepare(calibration; have=:prediction, want=:squared)
parts = prepare(calibration; want=(:scaled, :prediction))
(; square=square(7.0), parts=parts(2.0, 3.0, 1.0))
```

A scalar `want` returns one value. A tuple of requested names returns a tuple in
that order. Supplying `prediction` means the square query needs neither `x`
nor the calibration coefficients.

Distinct requested `have` names keep one positional argument each, in the
requested order, even when identical computations or an explicit alias make
them names for one graph value. Their supplied values must be the same object,
or have the same type and be `isequal`; conflicting values raise an
`ArgumentError` naming the ports. This includes a supplied value beside a bound
alias. Binding one requested name removes only that argument. Binding all the
names checks their agreement before caching the result.

For example, if `left = sin(x)` and `right = sin(x)`, a reader requested with
`have=(:left, :right, :scale)` takes three arguments. Both aliases represent
one value: they do not become independent variables. In `prepare_ad`, either
alias selects its first requested representative; selecting both as active
would select the same input twice. Position batching still names each
requested argument separately. Equal array copies are accepted without
modifying them; checking their agreement reads their elements.
Binding either alias fixes the shared value, so derivatives through the
remaining arguments are zero. Every function of one `jax_source`
module (its `functions`) takes the names in the same argument slots and checks
their agreement; with bound data, `prepare_data` computes each name once for
all the functions.

[Inputs stay unchanged](inputs.md).

## Plan

The plan exposes the selected recipes. The graph below contains the
prediction-to-square computation, so it has no coefficient inputs.

```@example graphs
using Main.Tutorials # hide
selected = plan(calibration; have=:prediction, want=:squared)
Tutorials.html(visualize(selected))
```

Planning chooses an executable set of recipes from the available boundary.
Dependencies shared by several requested values are computed once. Declared
alternative producers are selected by cost; a cost describes planning
preference, not a timing measurement.

Suppose two calls can produce the same result. One takes a mean and the
other takes its logarithm. Even if the first call uses the mean only in an
argument check, that call still needs the mean. When only the logarithm is
available, the planner can take the second call and check the logarithm.
This also applies when another call needs the result only to check an
argument. Supplying the result itself bypasses both producers. The call
that receives it still checks its argument.

The planner first minimizes the cost of the recipes that produce the
requested values. If argument checks need extra inputs, it estimates the
cost of reaching each call through those inputs and tries an alternative
plan. It compares the costs of the complete plans, counting shared work
once. Several calls can share the same check arguments. The planner does
not try every combination of those calls, so a cheaper combination can
remain undiscovered.

### Choose the inputs for a smaller cut

The calibration's `scaled` value needs only `x` and `slope`. To discover these
names before binding data, ask `required_input_names` about the desired output
and use the result as the new input list.

```@example graphs
available = (:x, :slope, :intercept)
have = required_input_names(calibration; have=available, want=:scaled)
scale_only = prepare(calibration; have, want=:scaled)
(; have, scaled=scale_only(2.0, 3.0))
```

The tuple follows the supplied order. It includes inputs read by selected
recipes, returned directly or needed for shape, alias and nested call checks.
An otherwise unused argument can be omitted even when it has a declared type.
The original function still checks that argument. `inputs` and `extract` keep
the full requested boundary.

Use the same `have` and `want` with `cpp_entry` to pass just these arguments
at runtime. For an extracted view, `required_input_names(view)` uses its
defaults. For an existing plan, `required_input_names(selected)` uses the
planned names, which can differ from a requested alias.

## Generated expression

The expression below is the program returned by `code_expr`, with only line
number nodes removed from a copy.

```@example graphs
Tutorials.generated(square)
```

A generated expression may reference the prepared object's `constants` and
`callables` tuples. It is an inspection view of that object, not necessarily a
standalone function that can be pasted into another session. The
[visualization guide](visualization.md) covers graph and expression exports.

Use [bound regression](bound-regression.md) to select predictions and residuals
from a graph that also prepares its data.
