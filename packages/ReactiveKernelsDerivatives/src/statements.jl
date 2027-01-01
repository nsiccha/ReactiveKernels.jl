# The kernel as a list of small steps, each one call with named operands. The
# reverse is written in the same steps. An operand (an "atom") is a name, a
# number written in the source, or a `GlobalRef`.

"One call. `dotted` says that it runs over the entries of its arrays."
struct Statement
    name::Symbol
    f::Any
    ref::Any
    args::Vector{Any}
    dotted::Bool
end

"An expression of calls that is kept as written; nothing looks inside it."
struct Written
    name::Symbol
    expression::Any
    # Whether its value is an array that nobody else can hold.
    new::Bool
end

struct Block
    steps::Vector{Any}
    results::Vector{Any}
    # Pairs of arrays that must have one size for the block's reverse to be right.
    sizes::Vector{Tuple{Symbol,Symbol}}
end
Block(steps, results) = Block(steps, results, Tuple{Symbol,Symbol}[])

"A branch. Only the chosen block runs; `names` take its results."
struct Choice
    names::Vector{Symbol}
    condition::Any
    yes::Block
    no::Block
end
results_of(s::Union{Statement,Written}) = (s.name,)
results_of(s::Choice) = s.names

pure(::Statement) = true
pure(::Written) = true       # it writes only into an array of its own
pure(s::Choice) = all(pure, s.yes.steps) && all(pure, s.no.steps)
# A copy is made because a second array is wanted.
# (Two arrays made to be written into are two.)
found_again(s::Statement) = !any(f -> f === s.f, (copy, zeros, ones, fill, similar, columns))

"""
What is known of the values under Julia's own types: what gives each in the kernel, the type that follows from it as far as somebody has asked, and the
calls that can go by a type.
"""
struct HeldTypes
    makers::Dict{Symbol,Vector{Any}}
    types::Dict{Symbol,Any}
    asked::Vector{Any}
    # The values whose type is being found out, and whether it was asked for on the way.
    open::Dict{Symbol,Bool}
    # The arrays under a name that is declared with a type, where it is not known whether Julia has made a copy for that name.
    perhaps_copied::Set{Symbol}
end
HeldTypes() = HeldTypes(Dict{Symbol,Vector{Any}}(), Dict{Symbol,Any}(), Any[], Dict{Symbol,Bool}(), Set{Symbol}())

"""
    Builder

Where steps are written. `types` holds the type of every name, `active` the
names the gradient flows through, and `bindings` the values the kernel closed
over. `own` holds the names of the density's own steps: the reverse reads those
and does not take them apart. `calls` finds what this block computes already.
`axes` names the matrices that have one row or one column by their making.
`parent` links arrays known to have one size; `sizes` are the pairs whose
sizes this block still has to compare. `forward` is off while the reverse is
written.
"""
mutable struct Builder
    const mod::Module
    const types::Dict{Symbol,Type}
    const active::Set{Symbol}
    const bindings::Dict{Symbol,Any}
    const definitions::Dict{Symbol,Any}
    const own::Set{Symbol}
    const used::Set{Symbol}
    const held::HeldTypes
    const calls::Calls
    const axes::Dict{Symbol,Symbol}
    const parent::Dict{Symbol,Symbol}
    const sizes::Vector{Tuple{Symbol,Symbol}}
    const steps::Vector{Any}
    forward::Bool
    # Set where the author may write into an array: two equal calls then give two.
    apart::Bool
    # Set while the cell of a plate is written, where no loop can stand.
    in_cells::Bool
    # How the last dotted call can be written as one loop instead, if that does better in a sum.
    # Forgotten where something other than that sum may come to hold its value or a step of it:
    # when a step is found again, and where another name is given to it.
    as_a_loop::Any
    # Set in an arm of a branch, which holds no loop (`only_computes`).
    in_an_arm::Bool
end
Builder(fields::Vararg{Any,16}) = Builder(fields..., nothing, false)
Builder(mod::Module) = Builder(mod, Dict{Symbol,Type}(), Set{Symbol}(), Dict{Symbol,Any}(),
    Dict{Symbol,Any}(), Set{Symbol}(), Set{Symbol}(), HeldTypes(), Calls(), Dict{Symbol,Symbol}(), Dict{Symbol,Symbol}(), Tuple{Symbol,Symbol}[], Any[], true, false, false)
# A block of a branch. What it finds out about sizes holds only inside it.
nested(b::Builder, steps = Any[], parent = copy(b.parent)) =
    Builder(b.mod, b.types, b.active, b.bindings, b.definitions, b.own, b.used, b.held,
        Calls(), b.axes, parent, Tuple{Symbol,Symbol}[], steps, b.forward, b.apart, b.in_cells, nothing, b.in_an_arm)

function fresh!(b::Builder, base)
    text = replace(String(base), r"[^\p{L}\p{N}_]" => "_")
    isempty(text) || isdigit(first(text)) || all(==('_'), text) ? (text = string("v", text)) : nothing
    name, k = Symbol(text), 1
    while name in b.used
        name = Symbol(text, "_", k += 1)
    end
    push!(b.used, name)
    name
end

atom_type(b::Builder, a::Symbol) = b.types[a]
atom_type(::Builder, a::GlobalRef) = Core.Typeof(getglobal(a.mod, a.name))
atom_type(::Builder, a::QuoteNode) = Core.Typeof(a.value)
atom_type(::Builder, a) = Core.Typeof(a)

is_array(T::Type) = T <: AbstractArray
is_number(T::Type) = T <: Number
"Whether a value of this type can carry a derivative."
carries(T::Type) = T <: AbstractFloat || T <: AbstractArray{<:AbstractFloat}
# The type of what never returns is below every other type.
carries(::Type{Union{}}) = false
"""
Whether a value of this type has no part that could carry a derivative. What is
neither this nor `carries` (a tuple of numbers, say) is refused where the
gradient flows into it, as the way out of it could not be followed.
"""
is_discrete(T::Type) = T <: Union{Integer,AbstractArray{<:Integer},Nothing,Symbol,AbstractChar,AbstractString,Type,Colon,Exception} ||
    T <: Union{Tuple,NamedTuple} && isconcretetype(T) && all(is_discrete, fieldtypes(T))
is_active(b::Builder, a) = a isa Symbol && a in b.active

# Functions whose result does not move with their argument, except in jumps. `similar(x)`
# takes the size and the type of `x` only.
const FLAT = identity_table(Any[zero, one, oneunit, floor, ceil, round, trunc, sign, eps, typemin, typemax, similar])

# The name that stands for the size of `a`.
function size_name(b::Builder, a::Symbol)
    while haskey(b.parent, a)
        a = b.parent[a]
    end
    a
end

found(b::Builder, f, args::Vector{Any}, dotted::Bool) = written_already(b.calls, b.steps, f, args, dotted)

show_call(ref, dotted) = string("`", ref isa GlobalRef ? ref.name : ref, dotted ? "." : "", "`")

# Not `broadcast`: that makes a row of a row, where a dot makes a matrix with one row.
with_dots(f, xs...) = f.(xs...)
plain!(b::Builder, args::Vector{Any}) = Any[keeps_zeros(atom_type(b, a)) ? write!(b, dense, a) : a for a in args]

"""
The operands of a dotted step that stands for the calls `f(entry, …)`. Julia answers `r ./ c`
and the like with a new range for a range `r`, whose entries are not those of `r[k] / c`: for
`c == 0` each is `NaN`, and `r .+ 0x03` of a `UInt8` range can be empty. Such a step reads the
entries of `r`, not `r`.
"""
function entries_of_ranges!(b::Builder, f, args::Vector{Any}, types)
    any(is_range, types) && is_range(Base.promote_op(with_dots, Core.Typeof(f), types...)) || return args
    Any[no_range!(b, a) for a in args]
end

# The entries that cells, or a function under a dot, give: an array of their own, no range.
# One that is a constant of a module, or stands in the source itself, gets a name for that.
no_range!(b::Builder, a) = a isa Union{Each,Column} || !is_range(atom_type(b, a)) ? a : copied!(b, named_array!(b, a))
# `Union{}`, the type of what always throws, is below every type.
is_range(T) = T <: AbstractRange && T !== Union{}

literal_property(f, args) = f === getproperty && length(args) == 2 && args[2] isa QuoteNode && args[2].value isa Symbol
inferred_property(T, k) = Base.promote_op(ReadBy{k}(), typeof(getproperty), T)

# A Cholesky computes .L and .U from the same fields. Even a property with a field of
# its own name can have a different type. Use the field only where inference falls short.
function type_of_property(T, k)
    R = inferred_property(T, k)
    R === Union{} || isconcretetype(R) || !hasfield(T, k) ? R : fieldtype(T, k)
end

function uses_field_type(b::Builder, a)
    a isa Symbol && !is_active(b, a) || return false
    s = get(b.definitions, a, nothing)
    s isa Statement && !s.dotted && literal_property(s.f, s.args) || return false
    !isconcretetype(inferred_property(atom_type(b, s.args[1]), s.args[2].value))
end

"""
Write one call and return the name of its result. `by_entry`: a dotted call stands for the
calls of single entries, and not for a dot of the author's. On the way back each does.
"""
function call!(b::Builder, f, ref, args::Vector{Any}; dotted::Bool = false, base = :v, as_written::Bool = false, by_entry::Bool = !b.forward)
    args = Any[whole!(b, a) for a in args]
    any(a -> a isa Column, args) && return call_with_columns!(b, f, ref, args, dotted; base)
    any(a -> a isa Each, args) && return call_in_cells!(b, f, ref, args; base)
    if f === sum && b.forward && !dotted && length(args) == 1 && only(args) isa Symbol &&
            own_fold(b, sum, typeof(identity), only(args)) === nothing && !has_an_own_way(b, sum, typeof(identity), Any[atom_type(b, only(args))])
        total = sum_in_the_loop!(b, only(args))
        total === nothing || return total
    end
    # What a dot makes of a triangle depends on the numbers. Its entries as a plain
    # matrix are the same numbers and always give a plain matrix.
    dotted && any(a -> keeps_zeros(atom_type(b, a)), args) && (!b.forward || any(a -> is_active(b, a), args) ||
        !isconcretetype(Base.promote_op(with_dots, Core.Typeof(f), (atom_type(b, a) for a in args)...))) && (args = plain!(b, args))
    types = Type[atom_type(b, a) for a in args]
    # A dot over numbers alone is an ordinary call.
    dotted = dotted && any(is_array, types)
    if dotted && by_entry
        args = entries_of_ranges!(b, f, args, types)
        types = Type[atom_type(b, a) for a in args]
    end
    # Before a step that is there already answers the call: that one can be the kernel's own, which runs what the author wrote.
    b.forward || refuse_for_the_reverse(b, f, args, types, dotted)
    b.forward && refuse_an_own_inside(b, f, types, dotted, any(a -> is_active(b, a), args))
    # A power of data runs what the author wrote for it, in a line of the kernel.
    dotted && !(b.forward && is_literal(f, args) && !is_active(b, args[1])) && refuse_dots_of_the_authors(b, by_julia(f, args, types)...)
    # A `sum` of data runs what the author wrote for it, in a line of the kernel.
    dotted || !is_one_of(f, (sum, maximum, minimum)) || length(args) != 1 || b.forward && !is_active(b, only(args)) ||
        refuse_an_own_fold(b, f, typeof(identity), only(args))
    dotted || refuse_own_ways_inside(b, f, args)
    value = dotted ? nothing : worked_out(f, args)
    value === nothing || return value
    if b.forward
        # One number: the value and the slope share an exponential.
        f === log1pexp && !dotted && length(args) == 1 && is_number(only(types)) && is_active(b, only(args)) &&
            return softplus_number!(b, only(args); base)
        x = as_written ? nothing : as_the_core!(b, f, ref, args, dotted; base)
        x === nothing || return x
        is_softplus_sum(b, f, args, dotted) && return softplus_sum!(b, args...; dotted, base)
    end
    # A function of the author may give another value each time, like `rand`.
    known = b.forward && (!(f in ALWAYS_THE_SAME) || b.apart && dotted) ? nothing : found(b, f, args, dotted)
    moves = b.forward && !(f in FLAT) && any(a -> is_active(b, a), args)
    # A step of a rule carries no gradient, so it does not answer a call that needs one.
    skipped = known !== nothing && moves && (carries(b.types[known]) || is_followed(b.types[known])) && !is_active(b, known)
    if known !== nothing && !skipped
        # Two places read it now, so no loop may take its step away.
        b.as_a_loop = nothing
        return known
    end
    Union{} in types && refuse("an operand of ", show_call(ref, dotted), " always throws")
    # `2^-1` is a `Float64`, since Julia calls `literal_pow` for it, for which the author can have a method too.
    g, over = by_julia(f, args, types)
    T = dotted ? Base.promote_op(with_dots, Core.Typeof(g), over...) :
        literal_property(f, args) ? type_of_property(types[1], args[2].value) :
        Base.promote_op(g, over...)
    # A call that always throws has this type too.
    T === Union{} && (dotted || !hasmethod(g, Tuple{over...})) &&
        refuse(show_call(ref, dotted), " cannot be called with ", join(types, ", "))
    # `eltype(x)` is known here. A type with parameters has no name that stands for it alone.
    N = T isa DataType && T <: Type{<:Number} ? only(T.parameters) : nothing
    N isa DataType && isempty(N.parameters) && pure_nothrow(g, over) && return type_name(N)
    isconcretetype(T) || T === Union{} || only_read_one_at_a_time(b, ref, dotted, args)
    isconcretetype(T) || T === Union{} || refuse("the type of the result of ", show_call(ref, dotted),
        " does not follow from its arguments' types ", join(types, ", "))
    name = fresh!(b, base)
    b.types[name] = T
    if moves
        is_discrete(T) || only_read_one_at_a_time(b, ref, dotted, args)
        carries(T) || is_followed(T) || is_discrete(T) || refuse("the result of ", show_call(ref, dotted), " is a ", T,
            ", and no gradient is followed through that")
        if carries(T) || is_followed(T)
            # The slope is that of Julia's `f`. A method of the author's is taken apart, and then no step names `f`.
            runs_an_own_method(b, f, dotted ? map(entries_under_a_dot, types) : types) &&
                refuse(show_call(ref, dotted), " runs a method of yours for ", join(types, ", "), " here, which the gradient does not take apart")
            push!(b.active, name)
        end
    end
    s = Statement(name, f, ref, args, dotted)
    note_axes!(b, s)
    dotted && is_array(T) && one_size!(b, name, ref, args, types)
    # `-x` has the size of `x`, with a dot or without.
    f === (-) && length(args) == 1 && is_array(T) && only(args) isa Symbol && shaped_like!(b, name, only(args))
    b.definitions[name] = s
    # The same call finds this step from now on.
    skipped && (b.calls.names[call_key(f, args, dotted)] = name)
    b.forward && push!(b.own, name)
    push!(b.steps, s)
    name
end
write!(b::Builder, f::Function, args...; kw...) = call!(b, f, name_at_home(f), Any[args...]; kw...)

# Whether to run over entries follows from the operands.
over_entries!(b::Builder, f::Function, args...; kw...) = write!(b, f, args...; dotted = true, by_entry = true, kw...)

# The arrays of an elementwise expression the gradient flows through must have
# one size. Their number of axes is known here, their lengths when it runs.
function one_size!(b::Builder, name, ref, args, types)
    arrays = Symbol[a for (a, T) in zip(args, types) if is_array(T) && a isa Symbol]
    if name in b.active
        all(T -> is_array(T) || is_number(T), types) && length(arrays) == count(is_array, types) &&
            several_axes!(b, name, arrays) && return
        length(arrays) == count(is_array, types) &&
            all(a -> ndims(b.types[a]) == ndims(b.types[name]), arrays) || refuse(show_call(ref, true),
            " combines arrays with different numbers of axes, or an array that has no name")
        all(T -> is_array(T) || is_number(T), types) ||
            refuse(show_call(ref, true), " runs over something that is neither a number nor an array")
        first_size = size_name(b, first(arrays))
        for a in arrays[2:end]
            other = size_name(b, a)
            other === first_size && continue
            push!(b.sizes, (first_size, other))
            b.parent[other] = first_size
        end
    elseif length(arrays) != count(!is_number, types) || !allequal(size_name(b, a) for a in arrays)
        # The result can be larger than any one operand: it has a size of its own.
        return
    end
    b.parent[name] = size_name(b, first(arrays))
    nothing
end

"`a`, handed on only when the arrays of each pair in `sizes` have one size."
function sized!(b::Builder, a, sizes)
    for (x, y) in sizes
        checked = write!(b, size_check(b, x, y), a, x, y; base = a isa Symbol ? a : :v)
        a isa Symbol && is_array(b.types[a]) && shaped_like!(b, checked, a)
        a = checked
    end
    a
end

# --- writing the steps out as source ---------------------------------------------

count_names!(uses, x) = nothing
count_names!(uses, x::Symbol) = (uses[x] = get(uses, x, 0) + 1; nothing)
count_names!(uses, x::Expr) = foreach(a -> count_names!(uses, a), x.args)
count_names!(uses, s::Statement) = (count_names!(uses, s.ref); foreach(a -> count_names!(uses, a), s.args))
count_names!(uses, s::Written) = count_names!(uses, s.expression)
function count_names!(uses, s::Choice)
    count_names!(uses, s.condition)
    foreach(block -> count_names!(uses, block), (s.yes, s.no))
end
function count_names!(uses, block::Block)
    foreach(a -> count_names!(uses, a), block.results)
    foreach(s -> count_names!(uses, s), written_steps(block))
end
"The steps of an arm that count: with a write among them all, as it counts for what follows."
written_steps(block::Block) = isempty(stored_arrays(block.steps)) ? live(block) : block.steps

"The steps of a block that its results need."
function live(block::Block)
    uses = Dict{Symbol,Int}()
    foreach(a -> count_names!(uses, a), block.results)
    kept = Any[]
    for s in Iterators.reverse(block.steps)
        any(n -> haskey(uses, n), results_of(s)) || continue
        s isa Choice && (s = with_used(s, uses))
        pushfirst!(kept, s)
        count_names!(uses, s)
    end
    kept
end

# A name in the module the kernel is built in when it means the same there.
function spelled(b::Builder, ref::GlobalRef)
    n = ref.name
    n in b.used || !isdefined(b.mod, n) || getglobal(b.mod, n) !== getglobal(ref.mod, n) ? ref : n
end
spelled(::Builder, x) = x
"In place of a function's name: a named tuple with these names is made."
struct Record
    names::Vector{Symbol}
end
Base.show(io::IO, r::Record) = print(io, "(; ", join(r.names, ", "), ")")
"In place of `/` in the reverse: by a fixed power of two it is written as a product."
struct ByReciprocal end
Base.show(io::IO, ::ByReciprocal) = print(io, "/")
# `1 / y` where `y` is a fixed power of two, else `nothing`. Then the product has the same bits as the quotient. The
# reciprocal of any other number is rounded: a product with it can be infinite where the quotient is not, and `1 - t / 49`
# is 0 for `t = 49`, where that with the reciprocal is not.
function reciprocal(T::Type, y)
    y isa Number && T <: AbstractFloat && !isone(y) || return nothing
    y = T(y)
    isfinite(y) && ispow2(abs(y)) && floatmin(T) <= abs(inv(y)) <= floatmax(T) ? inv(y) : nothing
end
function spelled(b::Builder, s::Statement, args)
    # A division takes several times as long as a product, and the slopes of single numbers
    # wait for theirs at the end. The rules above see a division in either case.
    if s.ref isa ByReciprocal
        by = reciprocal(eltype(b.types[s.name]), args[2])
        return by === nothing ? called(spelled(b, GlobalRef(Base, :/)), args, s.dotted) :
            called(spelled(b, GlobalRef(Base, :*)), Any[args[1], by], s.dotted)
    end
    # The names are quoted, so that none is taken for a variable.
    s.ref isa Record && return Expr(:call, Expr(:curly, GlobalRef(Core, :NamedTuple),
        Expr(:tuple, map(QuoteNode, s.ref.names)...)), Expr(:tuple, args...))
    # ReactiveKernels has a buffer for a row, a column or a block `A[:, j]`, and for the matrix
    # that `x[M]` gives at positions `M`, in this form only.
    at_positions(T) = T <: AbstractMatrix && eltype(T) !== Bool
    s.f === getindex && !s.dotted && is_array(b.types[s.name]) &&
        (length(args) > 2 || length(args) == 2 && at_positions(atom_type(b, s.args[2]))) && return Expr(:ref, args...)
    if s.f === unless_zero
        x, root = args
        call(name, args...) = called(spelled(b, GlobalRef(Base, name)), args, s.dotted)
        nothing_at(a) = zero(eltype(atom_type(b, a)))
        return call(:ifelse, call(:(==), root, nothing_at(s.args[2])), nothing_at(s.name), x)
    end
    # With its full name, as `v = sum(x)` of a plain name is no part of a loop for the core.
    is_one_of(s.f, (sum, dot)) && !s.dotted && return Expr(:call, GlobalRef(s.f === sum ? Base : LinearAlgebra, nameof(s.f)), args...)
    if is_one_of(s.f, (totals_of_rows, totals_of_columns))
        squares = sum_of_squares(b, s, args)
        squares === nothing || return squares
    end
    s.dotted || return Expr(:call, s.f === exp && is_number(b.types[s.name]) ? NATIVE_EXP : spelled(b, s.ref), args...)
    s.f === raised && return called(spelled(b, GlobalRef(Base, :+)), Any[Expr(:., spelled(b, GlobalRef(Base, :max)), Expr(:tuple, args[1:2]...)), args[3]], true)
    called(s.f === exp ? NATIVE_EXP : spelled(b, s.ref), args, true)
end
function called(head, args, dotted::Bool)
    dotted || return Expr(:call, head, args...)
    head isa Symbol && Base.isoperator(head) && length(args) <= 2 &&
        return Expr(:call, Symbol(".", head), args...)
    Expr(:., head, Expr(:tuple, args...))
end

size_of(x) = 1
size_of(x::Expr) = 1 + sum(size_of, x.args; init = 0)
# An expression longer than this gets a name of its own, for the compiler's sake.
const LONGEST = 80

# What costs less to compute again than to keep in an array of its own.
is_cheap(f) = is_one_of(f, (identity, abs, -, +, *, <, <=, >, >=, ==, !=, !, &, |, iszero, isnan, isinf, isfinite, ifelse))

# Of these the compiler makes a loop that runs several entries at a time. Any other
# function is called entry by entry.
is_arithmetic(f) = is_cheap(f) || is_one_of(f, (/, abs2, max, min, muladd, inv, sqrt, float, exp))
calls_out(s::Statement) = s.dotted && !is_arithmetic(s.f) && !(s.f === (^) && s.args[2] isa Integer)
reads_an_array(f) = f === exp
# What takes longer in each entry of a matrix than an array for its rows or columns. `sqrt`
# and `exp` run one entry at a time in a loop that does more; a division does not.
is_slow(s::Statement) = s.dotted && s.f !== of_kind && (calls_out(s) || is_one_of(s.f, (sqrt, exp)))
# Whether it makes floating-point numbers of the whole numbers in an array.
whole(T::Type) = T <: AbstractArray{<:Integer} && !(eltype(T) <: Bool)
converts(b::Builder, s::Statement) = s.dotted && eltype(b.types[s.name]) <: AbstractFloat &&
    any(a -> whole(atom_type(b, a)), s.args)

"""
    written(builder, block) -> (assignments, results)

The block as Julia assignments. A step that is read once goes where it is read,
so that elementwise steps become one loop, as an author would write them. Cheap
arithmetic goes there each time it is read, if only elementwise steps read it: that
takes less time than an array of its own. So does a comparison of entries for every
reader, as an array of `Bool` packs its bits.

A step of the reverse with one entry for each row or column goes to an array before a step
over the whole matrix reads it, if it calls a function (`is_slow`). With `s = sum(A; dims =
1)` the slope of `sum(sin, s)` has a `cos` for each column, which would run for each entry of
`A`. Arithmetic, a division too, stays in the loop over the matrix: with an array for it, 3
by 40 entries took up to twice as long. The author's own steps stay where they are: `log.(x)
.* A` takes no `log` of a negative `x` if `A` has no columns. So does the slope of a function
that the author calls inside such a loop (`called_in_a_matrix`). With a single entry in each
column there is nothing to save, and the array would cost time (`unless_single!`).

The operand of `exp` goes to an array first if it takes several steps. The loop that
Julia fills an array with picks each entry's index anew, and with both in it, it runs
one entry at a time: `exp.(q[1] .+ q[2] .* x)` took 1.8 times as long as the two loops.

A loop that calls a function converts no whole numbers: these go to an array first.
On x86 the conversion keeps half of the register it writes to, which the call before
it has used. So each entry would wait for the last one, and `loggamma.(k .+ 1.0)`
would take twice as long.

A `dot` whose number goes into one entry of an array gets a statement of its own. Beside
`add_at!`, which writes, the core gives a `dot` with an input a loop of its own, and otherwise
it adds up in the loop that computes the entries, which then need no array.

`steps` are those of the block that count. A step that reads or makes one of the
arrays `stored`, which other steps write into, stays where it is.
"""
function written(b::Builder, block::Block; steps = live(block), stored = ())
    uses = Dict{Symbol,Int}()
    foreach(a -> count_names!(uses, a), block.results)
    foreach(s -> count_names!(uses, s), steps)
    kept = Set{Symbol}(a for a in block.results if a isa Symbol)
    # Only a call's operand is a place to write another call.
    read_by_calls = Dict{Symbol,Int}()
    by_entry = Dict{Symbol,Int}()
    for s in steps
        s isa Statement && foreach(a -> count_names!(read_by_calls, a), s.args)
        s isa Statement && s.dotted && foreach(a -> count_names!(by_entry, a), s.args)
        s isa Written && count_names!(read_by_calls, s.expression)
        # A whole column gets a name first: then its array takes the place of the last one.
        s isa Union{Store,StoreAll} && !(s isa Store && is_column(s)) && count_names!(read_by_calls, s.value)
    end
    moved, cheap = Dict{Symbol,Any}(), Set{Symbol}()
    stays(s) = s.name in stored || any(a -> a isa Symbol && a in stored, s.args)
    again(s) = s.dotted && is_cheap(s.f) && all(a -> !haskey(moved, a) || a in cheap, s.args)
    operand(a) = a isa Symbol ? get(moved, a, a) : spelled(b, a)
    assignments = Any[]
    waits(a) = a isa Symbol && haskey(moved, a) && is_array(b.types[a])
    several_steps(a) = waits(a) && any(waits, b.definitions[a].args)
    # The steps that wait for their reader, and have a call or a conversion inside.
    calling, converting = Set{Symbol}(), Set{Symbol}()
    # Those with one entry for each row or column that are not to run in each entry of a matrix,
    # and those that must run there and nowhere else.
    costly, bound, shared = Set{Symbol}(), Set{Symbol}(), Dict{Symbol,Any}()
    is_thin(a) = axes_of(b, a) in (:row, :column)
    has_its_own_array(a) = any(x -> Meta.isexpr(x, :(=)) && x.args[1] === a, assignments)
    must_stay(s) = reads_one_of(b, s, called_in_a_matrix(has_its_own_array, b))
    function keep!(names, args)
        for a in args
            a isa Symbol && a in names && haskey(moved, a) || continue
            push!(assignments, Expr(:(=), a, pop!(moved, a)))
            foreach(set -> delete!(set, a), (calling, converting, cheap, costly, bound))
        end
    end
    for s in steps
        if s isa Statement
            inside(names) = any(a -> a isa Symbol && a in names, s.args)
            if s.dotted
                if axes_of(b, s.name) === :full
                    foreach(a -> a isa Symbol && a in costly && haskey(moved, a) && (shared[a] = moved[a]), s.args)
                    keep!(costly, s.args)
                end
                reads_an_array(s.f) && keep!(Set{Symbol}(a for a in s.args if several_steps(a)), s.args)
                calls_out(s) && keep!(converting, s.args)
                (converts(b, s) || inside(converting)) && keep!(calling, s.args)
            end
            args = Any[operand(a) for a in s.args]
            ex = spelled(b, s, args)
            once = uses[s.name] == 1 || again(s) &&
                (eltype(b.types[s.name]) === Bool || uses[s.name] == get(by_entry, s.name, 0))
            alone = s.dotted && runs_alone(s.f) || stays(s)
            # Not every target has arrays of tuples.
            pairs = s.dotted && uses[s.name] == 1 && eltype(b.types[s.name]) <: Tuple
            if once && !alone && uses[s.name] == get(read_by_calls, s.name, 0) && !(s.name in kept) &&
                    (pairs || size_of(ex) <= LONGEST)
                again(s) && push!(cheap, s.name)
                s.dotted && (calls_out(s) || inside(calling)) && push!(calling, s.name)
                s.dotted && (converts(b, s) || inside(converting)) && push!(converting, s.name)
                if s.dotted && is_thin(s.name) && !(s.name in b.own)
                    inside(bound) || is_slow(s) && must_stay(s) ? push!(bound, s.name) :
                        (inside(costly) || is_slow(s)) && push!(costly, s.name)
                end
                moved[s.name] = ex
            else
                push!(assignments, Expr(:(=), s.name, ex))
            end
        elseif s isa Written
            parts = Dict{Symbol,Int}()
            count_names!(parts, s.expression)
            products = sort!([a for a in keys(parts) if has_dot(b, a, moved)])
            keep!(Set(products), products)
            push!(assignments, Expr(:(=), s.name, with_moved(s.expression, moved)))
        elseif s isa Union{Region,Loop,Store,StoreAll}
            append!(assignments, lines_of(b, s, uses, operand, stored))
        else
            chosen = Expr(:if, s.condition, inner(b, s.yes, stored), inner(b, s.no, stored))
            names = length(s.names) == 1 ? only(s.names) : Expr(:tuple, s.names...)
            push!(assignments, isempty(s.names) ? chosen : Expr(:(=), names, chosen))
        end
    end
    unless_single!(b, assignments, shared), Any[spelled(b, a) for a in block.results]
end
"""
The lines of `written`, where each of the arrays `shared`, one entry for each row or column, is
made only if the matrix of the line that reads it has several entries there. Otherwise that
line computes the entry itself: `G = if size(A, 1) > 1 (c = cos.(s); c .* A) else cos.(s) .* A end`.
With one row in `A` the array took up to 1.3 times as long.
"""
function unless_single!(b::Builder, lines, shared)
    isempty(shared) && return lines
    made(x) = Meta.isexpr(x, :(=), 2) && get(shared, x.args[1], nothing) === x.args[2]
    taken = Set{Symbol}()
    for (i, x) in enumerate(lines)
        # `G = value`, or a call that adds the value to an array, as in a loop over passes.
        assigns = Meta.isexpr(x, :(=), 2) && !made(x)
        value = assigns ? x.args[2] : x
        Meta.isexpr(value, (:call, :.)) || continue
        names = Dict{Symbol,Int}(); count_names!(names, value)
        here = Any[y for y in lines if made(y) && haskey(names, y.args[1])]
        matrices = sort!(Symbol[a for a in keys(names) if get(b.types, a, Any) <: AbstractMatrix && axes_of(b, a) === :full])
        (isempty(here) || isempty(matrices)) && continue
        single = unique!(Any[axes_of(b, y.args[1]) === :row ? 1 : 2 for y in here])
        several = foldl((p, q) -> Expr(:&&, p, q), Any[Expr(:call, spelled(b, GlobalRef(Base, :>)), Expr(:call, GlobalRef(Base, :size), first(matrices), d), 1) for d in single])
        arms = Expr(:if, several, Expr(:block, here..., value), with_moved(value, shared))
        lines[i] = assigns ? Expr(:(=), x.args[1], arms) : arms
        union!(taken, Symbol[y.args[1] for y in here])
    end
    filter!(x -> !(made(x) && x.args[1] in taken), lines)
end
# What the author passes to a function inside a loop over a matrix, as `u` in `sin.(u) .* A`.
# If `A` has no columns, that `sin` never runs, and `cos.(u)` must not run either: `u` can be
# infinite. A `sin.(u)` with an array of its own always runs, and so may the `cos`.
function called_in_a_matrix(has_its_own_array, b::Builder)
    found, seen = Set{Any}(), Set{Symbol}()
    # Of any name: a check of the sizes takes over the name of the author's step.
    steps = Any[s for s in values(b.definitions) if s isa Statement && s.dotted && axes_of(b, s.name) === :full]
    while !isempty(steps)
        for a in pop!(steps).args
            a isa Symbol && a in b.own && !(a in seen) && axes_of(b, a) in (:row, :column) &&
                !has_its_own_array(a) || continue
            push!(seen, a); s = get(b.definitions, a, nothing)
            s isa Statement && s.dotted || continue
            push!(steps, s); is_slow(s) && union!(found, Symbol[x for x in s.args if x isa Symbol])
        end
    end
    found
end
# Whether the slope's step `s` reads one of `names`, itself or through other steps of the
# slope: that of `asin.(u)` takes the `sqrt` of `(1 .- u) .* (1 .+ u)`.
reads_one_of(b::Builder, s::Statement, names, seen = Set{Symbol}()) = any(s.args) do a
    a isa Symbol && !(a in seen) || return false
    a in names && return true
    push!(seen, a)
    made = a in b.own ? nothing : get(b.definitions, a, nothing)
    made isa Statement && made.dotted && reads_one_of(b, made, names, seen)
end
# Whether the number `a` waits for its reader and has a `dot` inside.
function has_dot(b::Builder, a, moved)
    a isa Symbol && haskey(moved, a) && is_number(b.types[a]) || return false
    s = b.definitions[a]
    s isa Statement && (s.f === dot || any(x -> has_dot(b, x, moved), s.args))
end
with_moved(x, moved) = x
with_moved(x::Symbol, moved) = get(moved, x, x)
with_moved(x::Expr, moved) = Expr(x.head, (with_moved(a, moved) for a in x.args)...)
function inner(b::Builder, block::Block, stored = ())
    # Its writes count for what follows it, whatever its own results are.
    steps = isempty(stored) ? live(block) :
        needed_steps!(union!(stored_arrays(block.steps), Symbol[a for a in block.results if a isa Symbol]), block.steps)
    assignments, results = written(b, block; steps, stored)
    Expr(:block, assignments..., length(results) == 1 ? only(results) : isempty(results) ? :nothing : Expr(:tuple, results...))
end
