"""
    gradient_kernel(kernel::KernelSpec; active, want, types = (;)) -> KernelSpec

A kernel that returns the value `want` of `kernel` and its gradient in the inputs
`active`, for the same inputs as `kernel`. `active` is one name or several, and
`want` a floating-point number, by default the kernel's only result. The gradient
in `x` is named `x_bar`.

The gradient is taken by reverse mode, and written in the same terms as the
kernel. It can be prepared, called from another kernel, used as a step of a
method and printed for the other targets. A printer that has no form for one of its
steps refuses it with an error that names the step. `cpp_source` needs
`runtime = :portable` for most gradients, and has no form yet for the slope of
`effect[group]` or of a whole column. `jax_source` has no form for the slope of
`maximum` and `minimum`. For a slope that is added into an entry of an array, such as that
of `q[1]`, it needs the version of ReactiveKernelsJAX that the changelog names.

```jldoctest
julia> using ReactiveKernels, ReactiveKernelsDerivatives

julia> @kernel spring(x::Vector{Float64}, rest::Vector{Float64}, stiffness::Float64) = begin
           energy = stiffness * sum(abs2, x .- rest) / 2
       end;

julia> slope = prepare(gradient_kernel(spring; active = :x));

julia> slope([1.0, 2.0], [3.0, 5.0], 2.0)
(13.0, [-4.0, -6.0])
```

It covers arithmetic, elementwise expressions, `sum`, `dot`, products of a matrix
and a vector or a matrix, reads such as `effect[group]` with `group` a vector or a
matrix of positions, branches, tuples and named tuples, `hcat`, `vcat`, `maximum`,
`minimum`, `cumsum`, functions and kernels that the kernel calls, functions with a
reverse of their own by `derivative_rule`, plates and `for` loops.

- **Loops** run over a range, `eachindex`, `enumerate`, `zip`, a vector, or the columns
  or rows of a matrix, `eachcol(A)` and `eachrow(A)`, which they only read. They may
  carry numbers from one pass to the next, and vectors and matrices that keep their size,
  and write into arrays that their statement makes with `zeros`, `ones`, `fill` or `copy`.
  The number of passes is data. So is that of a `scan`, which may carry the same and whose
  output is numbers or vectors of one length.
- **Plates** have cells that give one number each. They run over arrays, and over tuples
  whose entries are numbers of one type. A cell can decide a branch for
  itself, read entries of vectors and matrices, run over a row of data, also where the
  rows have different lengths, and contain another plate. What the cells share runs
  only if there is a cell. A plate that no gradient flows through can be any plate.
  Over `eachcol(A)` or `eachrow(A)` of a matrix that the gradient flows through, a cell
  can compute elementwise with its column, read an entry of it, and take its `sum`,
  `dot`, `maximum`, `minimum` or `logsumexp`.
- **Linear algebra:** `cholesky`, `rk_cholesky_lower`, `logdet` of a factorization or a
  triangle, `\\` with either, `diag`, `tr`, `LowerTriangular`, `UpperTriangular`,
  `Symmetric`, `Hermitian`, `Diagonal`, `A + s * I`, `rk_symmetric_eigvals` and
  `rk_symmetric_eigvecs`. JavaScript and WebGPU have no
  form of the factorization and the triangles, and refuse a kernel with them. The gradient
  of `rk_symmetric_eigvals` and `rk_symmetric_eigvecs` is the core's rule, as with Enzyme.
  Both read the upper triangle alone: an entry above the diagonal has the slope of both places
  it stands for, and an entry below it the slope 0.

The sum of an array that a loop fills is added up in that loop, for a `for` loop in
order. `sum` of an array adds in another order, so the last digits of the value can
differ from the kernel's. Where the terms cancel, these are the last digits of the
terms, not of their sum, and where a part of the sum overflows, the order decides
between `Inf` and a finite number. In 32 bits it is more than the last digits for a long
array: a million times `0.1f0` is 1 % off, in the value and in the slope, and the sum of
a million numbers from `rand(Float32)` is typically 1e-5 off, and up to 4.5e-5 in 2,000
draws. With `sum(Float64, x)` the value is right, and the slope is as far off.

A number that a loop or a `scan` carries has one type in every pass. Where it starts as
an `Int` and a pass makes a `Float64` of it, as `s = 0` in a sum, it is a `Float64` from
the start. That differs from the kernel only for whole numbers above 2^53, or 2^24 where
it becomes a `Float32`, where whole numbers overflow, and in the sign of a zero, as in
`atan(-s, -1.0)`. After a loop without a pass the kernel still has the `Int`, and the
gradient kernel the `Float64` of the same value. Where a pass or a step behind the loop goes by
the type of such a number, as `c === 0`, a function with a method of your own or a function that
the gradient does not know, the loop is refused. A law that takes a `Float64` and no `Int` throws
in the kernel after no pass, and gives a number here. A start of another type that a pass changes
is refused, such as `c = 0xff`, and so is one of 32 bits, such as `c = 1f0`, unless it
is 0 and every step that reads it computes with a number of 64 bits. A loop over the
entries of `x` that writes into all of `x`, as in `x .= 2 .* x`, is refused too. So is a
loop that carries a range or a sparse vector from pass to pass, as `r = r .* 2`:
`collect(r)` makes a plain vector of it.

A factor that all entries share is multiplied with the sum over the entries, not with
each entry. With `n` entries the slope can therefore be infinite or `NaN` where a number
on the way to it, for one entry, is within a factor of `n` of the largest one.

The reverse multiplies the slope of one step by that of the step before it, as Enzyme's does. The
first can be infinite where the product is not. With `sigma = exp(t)`, the slope in `t` of the log
density of `normal(mu, sigma)` is `Inf` once `sum(abs2, y .- mu) / sigma^3` is above the largest
number. With a sum of squares of 200 this happens at `t = -235`, where the correct slope is about 2.6e206.

Where a factor is infinite, the result may be `NaN` where Julia's own method leaves a zero
out: `dot(x, A, y)` is computed as `dot(x, A * y)`, and Julia skips the columns of `A` for
which `y` is 0. The slope in such an entry of `y` is then that of the product, not 0.
A solve with `cholesky(Diagonal(d))` divides each entry of the right side by that of `d`;
where one of them is infinite, Julia's own method gives `NaN` for the others on some
versions.

A loop whose number of passes depends on `active`, a `while` loop, `break`, a vector
that gets longer from pass to pass, as in `x = [x; y[t]]`, a scan's `history`, a loop or
a scan in the cell of a plate, a cell that gives an array, a plate over the vectors of a
list in `active`, other factorizations and functions that have no known derivative and
cannot be taken apart raise a [`GradientError`](@ref) that names them.

The matrices of one elementwise expression must have one size, and so must the
arrays of one plate and of one dotted call of a function. In an expression a vector, `x'`, or a `sum`, `logsumexp`,
`maximum` or `minimum` with `dims` may stand beside matrices, with one number per row or per column. Where Julia
would repeat any other axis of length 1, the kernel throws a `DimensionMismatch`.

A value that the result does not use may be left out, and with it the error that it would
throw. With a line `t = sqrt(q[1])` and `t` read nowhere, the gradient gives a number for a
negative `q[1]`, where the kernel throws, and Enzyme with it. The same holds for a part of a
tuple, of a named tuple or of a pair, such as `sqrt(q[1])` in `p = (q[2], sqrt(q[1]))` where
only `p[1]` is read, and for an argument that a helper does not read. A call on a line of its
own, such as `sqrt(q[1])`, throws here too.

Where the slope of a function is infinite or undefined at a single point and Enzyme
gives 0 there, the slope here is 0 too: for `sqrt` at 0, `hypot` where all its operands
are 0, `acosh` and `asech` at 1, `xlogx` at 0, `0^x` at `x = 0`, and `sqrt`, `acosh` and
`pow` of NaNMath. So `sqrt(q[1])` at 0 has the slope 0 where the true one is infinite,
and `sqrt(q[1])^2` at 0 has the slope 0 where the true one is 1. This is what Enzyme's
development line gives (`dogfood`, 0.13.228). The released Enzyme 0.13.233 gives other
numbers at `x = 0`: `NaN` for `xlogx(x)` and for `x^k` with `k = 0`, also with `pow` of
NaNMath, and 1 for `hypot(x, 2x)` in 64 bits.

Where several entries are equal to the `maximum`, the first of them has its slope, and
where several are equal to the `minimum`, the last, as with Enzyme.

A matrix that is read by one triangle, as by `Symmetric(A)`, has a gradient in that
triangle and zeros in the other. An entry that stands for two places has the sum of
both, as with Enzyme.

A composition that ReactiveKernels computes as one function, such as
`log1p(-logistic(x))` or `log1p.(-(1 ./ (1 .+ exp.(-x))))`, has the slope of that
function, which keeps its digits where the value does.

In a loop, a term `-z^2 / 2` with `z = x / sigma` below 2.7e-162 (4.6e-23 in 32 bits) has the
slope 0 in `sigma`, as it has the value 0. Between that and 2.1e-154 (1.5e-19) the slope
loses the digits that the term has lost. For each pass and a factor of 1 that is at
most 3.2e-154 (2.3e-19). A parameter that `sigma` is computed from loses that times the
slope of `sigma` in it. A number of 32 bits that a loop hands from pass to pass, or reads
from an array, has its slope in 32 bits too, also beside data of 64.

Where a sum `s` that a loop has added up is multiplied by an infinite number or by `NaN`, as in
`c * s`, an entry of `q` that no pass reads has the slope `NaN` instead of 0. If `c` is known before
the loop, multiply inside it, `s += c * q[i]`: then `c` reaches only what the passes read.

A function that has no derivative of its own is taken apart into the steps of its
body. The gradient holds that body as it is when `gradient_kernel` is called. If you
define the function again, call `gradient_kernel` again too: the old gradient goes on to
give the old value and the old slope, without an error, where Enzyme follows the new
definition. A function that writes into an array it is given is refused, whatever its name. One
that makes its array itself and hands it back is taken. A statement that writes into the
array of another statement is refused too, also under a name of its own, such as
`v = same(w)` where `same` hands back `w`. So is a call of Julia's, such as `dot(p, q)`,
`q - p`, `p' * q` or `y[p]`, that gets an array beside an array type of yours that holds no
memory, unless it runs your own method: Julia's code may hand both to another method of
yours. `p .* q`, `dot(Array(p), q)` and an `SVector` are taken.

A call must not change its inputs. The check for that reads the code and does not see every
write, such as one by a method of yours that only Julia's code calls, or one into a global array
by a function under a dot over data. There you are responsible: the gradient can be wrong without
an error.
The package's changelog lists what the check does not see.

The slopes come from rules for Julia's functions. You may have a method for a function of Julia's or
of its standard libraries that takes Julia's own numbers or arrays, such as
`Base._mapreduce(…, ::Vector{Float64})`, `LinearAlgebra.BLAS.dot(::Vector{Float64}, ::Vector{Float64})`
or `evalpoly(::Float64, ::Tuple)`. Julia can run it inside another function, and the gradient can use
that function where your kernel does not name it. Many such kernels are refused, but not all: the
value or the slope can then be wrong without an error.

The gradient has some matrices under another type than Julia, such as `cholesky(S).L`, `Diagonal(q) .* 2`
and `q[1] * Symmetric(A)`. A function that has no rule can go by the type: by a method for
`LowerTriangular{Float64,Matrix{Float64}}` beside one for `AbstractMatrix`, by `isa` or `typeof`, or by
`parent`. The gradient is refused where the function can tell the two types apart, or reads the half of
a triangle that does not count, and also where its code does not show that. A function that has one
method for all matrices and does not ask is taken.

`gradient_kernel` of a gradient does not find a method that you have for a function of Julia's, such
as a `+` for a type of yours, where the kernel gets it from another package than the one its lines are
written in. That second gradient can be wrong without an error.

The gradient follows from the inputs' types. `types` gives those that the kernel
does not declare, such as `types = (; x = Vector{Float64})`. The kernel it returns
takes exactly these types: a call with others throws. An input declared for several,
such as `AbstractVector{Float64}` or `Real`, is taken as `Vector{Float64}` or
`Float64` unless `types` says otherwise.

Compiling this package takes two to three minutes, because it also stores the code that the
first gradient of every process needs. To leave that out, write this into the
`LocalPreferences.toml` of your environment:

```toml
[ReactiveKernelsDerivatives]
precompile_workload = false
```

The first gradient of each process then takes about half a minute on Julia 1.10 and a minute or more on Julia 1.12.
"""
function gradient_kernel(spec::KernelSpec; active, want::Union{Symbol,Nothing} = nothing,
                         types::NamedTuple = NamedTuple())
    result = want !== nothing ? want : length(spec.want_names) == 1 ? only(spec.want_names) :
        refuse("the kernel has the results ", join(spec.want_names, ", "), "; name one with `want`")
    wrt = active isa Symbol ? (active,) : Tuple(active)
    isempty(wrt) && refuse("`active` names no input")
    allunique(wrt) || refuse("`active` names an input twice")
    foreach(n -> n in spec.have_names || refuse("`", n, "` is not an input of the kernel"), wrt)

    p = plan(spec; want = (result,))
    mods = unique!(Module[s.module_ for s in map(recipe_statement, p.recipes) if s !== nothing])
    task_local_storage(AUTHORS, authors_of(line_modules!(Any[], p.recipes))) do
        backwards(spec, p, result, wrt, types, length(mods) == 1 ? only(mods) : @__MODULE__)
    end
end
function backwards(spec::KernelSpec, p, result::Symbol, wrt, types::NamedTuple, mod::Module)
    b = Builder(mod)
    values = Dict{Any,Any}()       # what each value of the graph is called here
    signature = Any[]
    names = Dict{Symbol,Symbol}()
    for (name, v) in zip(spec.have_names, p.have)
        T = haskey(types, name) ? types[name] : typical_type(name, valtype(v))
        T isa Type && isconcretetype(T) && T <: valtype(v) || refuse("the input `", name, "` is a ", valtype(v),
            ", and `types` gives ", T, " for it; give the type of the values it is called with")
        n = names[name] = fresh!(b, name)
        n === name || refuse("the input name `", name, "`")
        b.types[n] = T
        keep_maker!(b, n, T)
        values[canon_id(p.graph, v.id)] = n
        # The reverse is right for this type only: a function can have other methods
        # for others, and whole numbers wrap around.
        push!(signature, Expr(:(::), n, T))
        name in wrt || continue
        carries(T) || refuse("the input `", name, "` is a ", T, ", not a floating-point number or array")
        push!(b.active, n)
    end
    foreach(r -> kept_plate!(b, spec, p, values, r) || recipe!(b, p, values, r), p.recipes)

    total = values[canon_id(p.graph, only(p.want).id)]
    is_number(atom_type(b, total)) && carries(atom_type(b, total)) ||
        refuse("the result `", result, "` is a ", atom_type(b, total), ", not a floating-point number")
    # Whoever asks for the gradient alone gets the check of the sizes too.
    total = sized!(b, total, b.sizes)
    check_types_behind!(b)
    refuse_other_methods!(b)
    b.forward = false
    w = Sweep(b)
    # One is written as a number, so it takes part in no product.
    give!(w, total, 1)
    backwards!(w, copy(b.steps))

    outputs, given = Any[total], Set{Any}()
    for name in wrt
        x = names[name]
        c = of_type!(b, x, total!(w, x))
        # A result never shares an array with an input or with another result.
        is_array(b.types[x]) && (c in given || !made_here(b, c)) && (c = write!(b, copy, c))
        push!(given, c)
        push!(outputs, sized!(b, c, b.sizes))
    end
    kernel_of(b, signature, result, wrt, outputs)
end

# Whether `c` is an array that the kernel itself has just made. An unknown case
# counts as not, which costs a copy.
function made_here(b::Builder, c, steps = b.steps)
    s = get(b.definitions, c, nothing)
    s isa Statement && return s.dotted || is_one_of(s.f, (transposed_times, *, \, solve_factored))
    any(steps) do s
        s isa Written && return s.new && s.name === c
        if s isa Region
            k = findfirst(==(c), s.names)
            return k !== nothing && made_inside(b, s.results[k], s.results, s.steps)
        end
        s isa Choice || return false
        # Made inside both arms, and handed out once. What an arm hands on from
        # outside may be handed out there as well.
        k = findfirst(==(c), s.names)
        k !== nothing && all(block -> made_inside(b, block.results[k], block.results, block.steps), (s.yes, s.no))
    end
end
# A second name that the way back of a loop gives to an array of the way forward is not a new one.
made_inside(b::Builder, a, results, steps) = a isa Symbol &&
    any(s -> a in results_of(s) && !(s isa Written && !s.new), steps) &&
    count(==(a), results) == 1 && made_here(b, a, steps)

# The assignments as a kernel's definition. The results get their names last.
function kernel_of(b::Builder, signature, result::Symbol, wrt, outputs)
    steps, atoms = written(b, Block(b.steps, outputs))
    there = union!(Set{Symbol}(x.args[1] for x in signature), keys(b.bindings))
    foreach(x -> only_assigned_line!(b, there, x), steps)
    foreach(x -> only_assigned!(b, there, x), atoms)
    published = Symbol[result; (Symbol(x, "_bar") for x in wrt)...]
    # A name the kernel already uses inside gives way to a result's name.
    renamed = Dict{Symbol,Any}()
    for (name, a) in zip(published, atoms)
        name in b.used && a !== name && !haskey(b.bindings, name) || continue
        any(x -> x === name || Meta.isexpr(x, :(::)) && x.args[1] === name, signature) &&
            refuse("`", name, "` is an input and would be the name of a result")
        renamed[name] = fresh!(b, name)
    end
    rename(x) = x
    rename(x::Symbol) = get(renamed, x, x)
    rename(x::Expr) = Expr(x.head, map(rename, x.args)...)
    body = Any[rename(s) for s in steps]
    foreach((name, a) -> rename(a) === name || push!(body, Expr(:(=), name, rename(a))), published, atoms)
    definition = Expr(:(=), Expr(:call, :gradient, signature...),
        Expr(:block, body..., Expr(:return, Expr(:tuple, published...))))
    KernelSpec(definition; mod = b.mod, bindings = (; b.bindings...))
end

"A concrete type that stands for the declared type `T` while the reverse is written."
function typical_type(name, T::Type)
    isconcretetype(T) && return T
    T === Any || for typical in (Float64, Vector{Float64}, Matrix{Float64})
        typical <: T && return typical
    end
    refuse("the type of the input `", name, "` is not declared; give it in `types`")
end

# One recipe of the plan: taken apart when the gradient flows through it or when
# that is simple, else called as it is.
function recipe!(b::Builder, p, values, r::Recipe)
    inputs = Any[values[canon_id(p.graph, v.id)] for v in r.inputs]
    flows = any(a -> is_active(b, a), inputs)
    b.as_a_loop === nothing || any(a -> a === b.as_a_loop.value, inputs) || (b.as_a_loop = nothing)
    before = mark(b)
    results = try
        statement = recipe_statement(r)
        any(a -> a isa Union{Each,Column}, inputs) && (recipe_kind(r) === :scan || statement !== nothing && has_loop(statement.source)) &&
            refuse("a loop in the cell of a plate")
        if statement !== nothing
            names = Dict{Symbol,Any}(zip(statement.names, inputs))
            for (name, value) in pairs(statement.captures)
                names[name] = value isa Core.Box ? ASSIGNED_AGAIN : bound!(b, name, value)
            end
            has_loop(statement.source) && !flows && refuse("a loop that no gradient flows through")
            only_here = Symbol[n for (n, v) in zip(statement.names, r.inputs) if read_by_one(p, values, v)]
            refuse_late_dots(statement.module_, statement.source)
            taken = taken_apart!(b, Scope(names, statement.module_, statement.source, only_here), statement.source, r)
            # Under a name that the core does not see through, such as what a function hands back.
            # A statement that writes is one step of its own, so the steps before it are all there.
            only_into_its_own(b, inputs, @view b.steps[length(before.steps)+1:end])
            taken
        elseif recipe_kind(r) === :scan && flows
            Any[made_as_a_whole!(b, r, inputs, scan!(b, r, inputs))]
        elseif recipe_kind(r) === :plate
            outside, b.in_cells = b.in_cells, true
            try
                Any[made_as_a_whole!(b, r, inputs, plate!(b, r, inputs, made_in_a_pass(b, p, values, r, inputs)))]
            finally
                b.in_cells = outside
            end
        elseif recipe_kind(r) !== :ordinary
            refuse("a ", recipe_kind(r))
        elseif !ismissing(packed_names(r.op))
            Any[Parts(inputs, packed_names(r.op))]
        elseif destructured_element(r.op) !== nothing && only(inputs) isa Parts
            Any[part(only(inputs), destructured_element(r.op))]
        elseif called_function(r.op) isa Union{Function,Type}
            f = called_function(r.op)
            f === sum && length(inputs) == 1 && read_by_one(p, values, only(r.inputs)) && (inputs[1] = for_a_sum!(b, inputs[1]))
            one_for_each_name!(b, r, apply!(b, f, f isa Type ? type_name(f) : reference!(b, f), inputs, false))
        else
            refuse("an operation of type ", typeof(r.op))
        end
    catch e
        e isa GradientError || rethrow()
        # What gives whole numbers, such as an index, hands no gradient back.
        types = Type[atom_type(b, a) for a in inputs]
        told = any(a -> tells_of_moving(b, a), inputs)
        T = flows || told ? result_type(r, types) : Any
        flows && !(isconcretetype(T) && is_discrete(T) && (T === Bool || !takes_bits(Tuple{Core.Typeof(r.op),types...}))) &&
            refuse_inside(e, "`", join((v.name for v in r.outputs), ", "), "`: ")
        told && !(T <: ONLY_TELLS) && refuse("`", join((v.name for v in r.outputs), ", "), "`: ", e.message)
        # No gradient flows through this one, so it can stay whole.
        take_back!(b, before)
        try
            called_whole!(b, r, inputs)
        catch second
            second isa GradientError || rethrow()
            # Whether a loop may do it follows from why it could not be taken apart.
            throw(GradientError(second.message, e.try_a_loop))
        end
    end
    # The kernel adds up the cells of a plate from `0.0` on. Julia's `sum` of nothing but
    # `-0.0` is `-0.0`.
    adds_up_cells(p, r) && (results = Any[from_zero!(b, only(results))])
    # Without this a name would go without its value, and the first could stand for all of them.
    length(results) == length(r.outputs) || error("the gradient has ", length(results), " values for the names `", join((v.name for v in r.outputs), ", "), "`")
    for (v, a) in zip(r.outputs, results)
        T = valtype(v)
        isconcretetype(T) && (a isa Symbol || atom_type(b, a) !== T) && (a = with_type!(b, a, T))
        values[canon_id(p.graph, v.id)] = a
    end
end

# Where a recipe starts, and how to leave nothing of it. The steps before it are kept as
# they are, not only counted: `for_a_sum!` can take some of them away.
mark(b::Builder) = (; steps = copy(b.steps), sizes = copy(b.sizes), parent = copy(b.parent), asked = copy(b.held.asked))
function take_back!(b::Builder, before)
    copy!(b.steps, before.steps)
    copy!(b.sizes, before.sizes)
    copy!(b.parent, before.parent)
    copy!(b.held.asked, before.asked)
    forget!(b.calls)
end

function taken_apart!(b::Builder, s::Scope, source, r::Recipe)
    one_for_each_name!(b, r, has_loop(source) ? region!(b, s, source, Symbol[v.name for v in r.outputs]) : lower!(b, s, source))
end
"Whether `T` is the type of a tuple with at least `n` parts."
is_tuple_of(T, n::Int) = isconcretetype(T) && T <: Union{Tuple,NamedTuple} && fieldcount(T) >= n
"What each name on the left of the recipe `r` gets of the `value` on its right: `(a, b) = f(q)` gives `a` the first part, also where nothing reads `b`."
function one_for_each_name!(b::Builder, r::Recipe, value)
    names = r.outputs
    length(names) == 1 && return Any[value]
    never(b, value) && return Any[value for _ in names]
    # A tuple of data, which a call gave whole.
    value isa Parts || !is_tuple_of(atom_type(b, value), length(names)) || return Any[part_of_tuple!(b, value, k) for k in eachindex(names)]
    value isa Parts && length(value.atoms) >= length(names) || refuse("one expression with several results")
    value.atoms[1:length(names)]
end

function bound!(b::Builder, name, value)
    for (n, v) in b.bindings
        v === value && return n
    end
    n = fresh!(b, name)
    b.bindings[n] = value
    b.types[n] = Core.Typeof(value)
    n
end

# A value known while the reverse is written: a number as it is, else by name.
known_value(b::Builder, a) = a isa Symbol ? get(b.bindings, a, nothing) : a
constant!(b::Builder, name, value) = value isa Union{Number,Function,Type} ? value : bound!(b, name, value)

function called_whole!(b::Builder, r::Recipe, inputs)
    inputs = Any[whole!(b, a) for a in inputs]
    why = why_it_writes(r, Type[atom_type(b, a) for a in inputs], code_around(b))
    why === nothing || refuse("`", only_name(r), "`", why)
    any(a -> a isa Column, inputs) && refuse("`", only_name(r), "`, which is called whole, of a column in the cell of a plate")
    any(a -> a isa Each, inputs) && return whole_in_cells!(b, r, inputs)
    op = bound!(b, string("whole_", only_name(r)), r.op)
    T = result_type(r, Type[atom_type(b, a) for a in inputs])
    length(r.outputs) == 1 || is_tuple_of(T, length(r.outputs)) || refuse("`", only_name(r), "` and others come from one call that cannot be taken apart")
    isconcretetype(T) || refuse("the type of `", only_name(r), "` does not follow from its inputs' types")
    looks = look_inside!(b, r, inputs)
    name = fresh!(b, only_name(r))
    b.types[name] = T
    push!(b.steps, Written(name, Expr(:call, op, inputs...), false))
    made_by!(b, last(b.steps))
    name = checked!(b, name, looks)
    made_as_a_whole!(b, r, inputs, name)
    push!(b.held.asked, GivenTo(r, GlobalRef(b.mod, only_name(r)), inputs, false))
    one_for_each_name!(b, r, name)
end
only_name(r::Recipe) = first(r.outputs).name
