# --- writes that a second name can see ------------------------------------------

# The stable rewrites (`stable_rewrites.jl`) read a name's definition at a later
# statement: `log.(e)` with `e = exp.(x)` is `x`. That holds only while no
# statement between the two has written `x`, and a body can write `x` without
# naming it:
#
#     x = 2 .* q
#     e = exp.(x)
#     y = x              # also view(x, 1:1), (x, q)[1], a function that returns x
#     y[1] = 3
#     sum(log.(e))       # of `x` as it was, which nothing holds any more
#
# Which arrays share memory is not decided here. A write is harmless if its
# array is alone: made new on every way to the write, and handed to nothing that
# can give it a second name before the write. A write into an array that was made
# new and has a second name drops the definitions made since: an earlier one reads
# memory that was there before the array. Any other write drops every definition
# made before it (`_rw_drop_stale!`). Each value is then computed as written, and
# definitions made after the write are read as before. A definition of numbers is
# not lost: no write into an array changes one, and the types say which definitions
# are of numbers (`_rw_number_arms`).
#
# A function of the body (`() -> (x[1] = 3)`) runs where it is called. If it
# writes an array of the body, every statement from there on may be the call. A
# name it assigns (`() -> (s = 3)`) can change at any time, so no definition
# reads through it.

# How much of an array something holds: nothing, an entry (which can be a view of
# it, where the type of the array is not known), or the array itself.
const _RW_NOT_HELD, _RW_ENTRY_HELD, _RW_HELD = 0, 1, 2
# What a name was given: any value, a new array, a new `Array`, or an array that
# the lowering made for its own output.
const _RW_GIVEN, _RW_NEW, _RW_NEW_ARRAY, _RW_OUTPUT = 0, 1, 2, 3

struct _RwShared
    at::Int
    path::Vector{Int}
    held::Int
    result::Union{Nothing,Symbol}  # the name given to the result of reading an entry
end
struct _RwMade
    at::Int
    path::Vector{Int}
    kind::Int
    copied::Vector{Symbol}  # the names whose copies these are, which must be arrays (`_rw_is_array`)
    value::Any             # the right side of a simple assignment
end
struct _RwWrite
    name::Union{Nothing,Symbol}  # `nothing` where the write is through an expression
    ex::Expr
    at::Int
    path::Vector{Int}
    # Of an expression that makes the array written, which no name reaches: the
    # names that must be arrays for that (`_rw_new`).
    copied::Union{Nothing,Vector{Symbol}}
end

# When both names still mean what they did at the read, their types
# can rule out the only possible alias of the new array.
struct _RwRead
    operand::Symbol
    result::Symbol
end

# A definition made before a write that another name may see. No write into an
# array changes a number, so it still holds where its name and all that it reads
# are numbers, which the types say once they are known (`_rw_number_arms`).
struct _RwBeforeWrite
    value::Any
    read::Union{Nothing,_RwRead}
end

# What a walk over a body in the order of its statements finds. `path` holds the
# branches, loops, `let`s and functions around the current place, each with its
# number.
mutable struct _RwNotes
    at::Int
    ids::Int
    path::Vector{Int}
    starts::Dict{Int,Int}        # the loops and functions, which can run again: where each starts
    closures::Set{Int}           # the functions among them
    bound::Set{Symbol}           # the names the body binds
    made::Dict{Symbol,Vector{_RwMade}}
    shared::Dict{Symbol,Vector{_RwShared}}
    writes::Vector{_RwWrite}
    functions::Vector{Expr}
    statements::Vector{Tuple{Int,Expr}}   # with the place where each ends
    # Where a function that writes is passed on as a value.
    unknown::Vector{Tuple{Int,Vector{Int}}}
    patterns::Vector{Tuple{Expr,Symbol}}  # `(a, b) = t` and `a::T = t`
    held::Vector{Expr}           # dotted calls that are not computed where they stand
    jumps::Bool                  # `@goto`: the order of the statements says nothing
    params::Vector{Symbol}       # of the body
    spare::Set{Symbol}           # outputs that a scan makes ahead of its branches (`_rw_spare`)
    body::Any
    recipes::Any                 # what the body calls through its table of callables
    occurrences::Dict{Symbol,Int}   # of each name in the body, once they are needed
    bare::Set{Symbol}            # declarations without an assignment
    alone::Set{Symbol}           # names whose assignment is a statement that nothing reads the value of
end
_RwNotes(params::Vector{Symbol}, body = nothing, @nospecialize(recipes = ())) = _RwNotes(0, 0, Int[], Dict{Int,Int}(), Set{Int}(), Set{Symbol}(), Dict{Symbol,Vector{_RwMade}}(),
    Dict{Symbol,Vector{_RwShared}}(), _RwWrite[], Expr[], Tuple{Int,Expr}[], Tuple{Int,Vector{Int}}[],
    Tuple{Expr,Symbol}[], Expr[], false, params, Set{Symbol}(), body, recipes, Dict{Symbol,Int}(), Set{Symbol}(), Set{Symbol}())

# `x .= v` and `x .+= v`, beside the updates of `owned_inputs.jl` (`_write_updating`).
const _RW_DOTTED_UPDATES = (:(.=), (Symbol(".", op) for op in _WRITE_UPDATING)...)

# `f(x) = …` and `f(x)::T where S = …`, a function in the short form.
function _rw_short_function(ex)
    Meta.isexpr(ex, :(=), 2) || return false
    Meta.isexpr(_rw_signature(ex.args[1]), :call)
end
# `f(x)` of `f(x)::T where S`.
function _rw_signature(ex)
    while Meta.isexpr(ex, (:where, :(::))) && Meta.isexpr(ex.args[1], (:call, :where, :(::), :tuple))
        ex = ex.args[1]
    end
    ex
end
_rw_is_function(ex) = ex isa Expr && (_symbol_in(ex.head, _RW_CLOSURES) || _rw_short_function(ex))

# Whether `ex` writes in place anywhere or holds a function: most bodies do neither.
function _rw_may_write(ex)
    ex isa Expr || return false
    (_symbol_in(ex.head, _RW_CLOSURES) || _rw_jumps(ex)) && return true
    ex.head in _RW_OPAQUE && return false
    if ex.head === :(=)
        left = ex.args[1]
        left isa Symbol || return true
    elseif _symbol_in(ex.head, _RW_DOTTED_UPDATES) || _write_updating(ex.head) && !(ex.args[1] isa Symbol)
        return true
    end
    _any_of(a -> _rw_may_write(a) || _rw_names_writer(a), ex.args)
end

# Whether what `ex` does can be done again later. Julia computes the type in `z::T = v`
# at every assignment to `z`, so a type that assigns or writes is a jump too. So is quoted
# code with a `$`, whose value is computed: the rewrites read no quoted code.
_rw_jumps(ex::Expr) = ex.head === :symbolicgoto || ex.head === :macrocall && _called_name(ex.args[1]) === Symbol("@goto") ||
    ex.head === :(::) && (_rw_may_write(last(ex.args)) || !isempty(_rw_closure_assigned!(Dict{Symbol,Int}(), last(ex.args), nothing))) ||
    ex.head === :quote && _rw_interpolates(ex)
_rw_interpolates(ex) = ex isa Expr && (ex.head === :$ || _any_of(_rw_interpolates, ex.args))

# A function `f!`, but for the lowering's own that take and give back buffers.
# Where the lowering puts a call of these, the first argument is a slot, a table
# of buffers or the place of an output, and no array that the body names.
_rw_writer(f) = _is_writing_name(f) && !(_symbol_in(_called_name(f), _RW_SLOT_FUNCTIONS) && _rw_own(f))
# `fill!`, `Base.fill!`, the function itself, and the name in `getfield(Base, :fill!)`.
_rw_names_writer(x) = x isa QuoteNode ? x.value isa Symbol && _is_writing_name(x.value) :
    (x isa Symbol || x isa GlobalRef || x isa Function || Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode) && _rw_writer(x)
const _RW_SLOT_FUNCTIONS = (:_lane_release!, :_lane_cell_release!, :_lane_cell_take!, :_lane_tables_release!,
    :_discard_batch_scratch!, :_array_header!, :_replicated_lane!, :_replicated_output!,
    :_replicated_passthrough_output!, :_ad_na_arith_loop!, :_ad_na_materialize_loop!, :_ad_na_plate_loop!)
function _rw_own(f)
    f isa GlobalRef && f.mod === @__MODULE__() && return true
    resolved = _rw_resolve(f, @__MODULE__)
    resolved isa Function && _parentmodule(resolved) === @__MODULE__()
end
# The functions that write two arrays when they are given two.
_rw_writes_two(f) = _any_of(g -> g === f, (LinearAlgebra.rotate!, LinearAlgebra.reflect!, LinearAlgebra.eigen!,
    LinearAlgebra.eigvals!, LinearAlgebra.schur!, LinearAlgebra.svd!, LinearAlgebra.svdvals!))

# What a function that says it of all its methods (`_traceable_form` with
# `Val{:writes}`) does with `operands`: `_call_effect` reads what it says. No other
# function has an answer, and no call with keywords or a splat.
function _rw_said(f, operands)
    f isa Function && !isempty(operands) && !_any_of(a -> Meta.isexpr(a, (:kw, :parameters, :...)), operands) &&
        !isempty(_seen_methods(_traceable_form, Tuple{Type{typeof(f)},Val{:writes}})) || return nothing
    _call_effect(f, Any[Any for _ in operands], 0, (), _StoreMemo())
end
# Whether it writes no argument, and gives none back nor holds one in its result.
function _rw_gives_own(f, operands)
    effect = _rw_said(f, operands)
    effect !== nothing && !effect.loose && isempty(effect.maybe) && _all_of(isempty, (effect.written, effect.own, effect.held))
end
# Which argument the call `ex` of `f` writes alone and gives back, among the
# positional ones, or 0.
function _rw_gives_back(f, ex::Expr)
    effect = _rw_said(f, @view ex.args[2:end])
    effect === nothing && return 0
    only_(places) = !isempty(places) && _all_of(p -> p === (first(first(places)), 0), places)
    !effect.loose && isempty(effect.maybe) && only_(effect.written) && only_(effect.own) &&
        first(effect.written) === first(effect.own) ? first(first(effect.own)) : 0
end
# What `ex` is an array of, seen through such calls: `y` or `zeros(2)` in
# `add!(add!(y, a), b)` and `add!(zeros(2), a)`.
function _rw_given_back(n, ex)
    Meta.isexpr(ex, :call) && _rw_writer(ex.args[1]) || return ex
    k = _rw_gives_back(_rw_known(n, ex.args[1]), ex)
    k == 0 ? ex : _rw_given_back(n, ex.args[k + 1])
end

# The functions that make an array each time they are called: an `Array`, one of
# the type that they are given, or the lowering's own output. No other function
# is one, `sort` and `vcat` neither: an author's method can give its argument back.
function _rw_makes(f)
    _any_of(g -> g === f, (zeros, ones, fill, trues, falses)) && return _RW_NEW_ARRAY
    _any_of(g -> g === f, (similar, copy, deepcopy)) && return _RW_NEW
    _any_of(g -> g === f, (_plate_similar_output, _plate_similar, _scan_similar_output, _lane_acquire)) ?
        _RW_OUTPUT : _RW_GIVEN
end
# The functions that give an array of the entries of the one they are given.
_rw_gives_array(f) = f !== identity && f !== parent && _any_of(g -> g === f, _VIEWING_FUNCTIONS)
# How much of an array the result of `f` holds, where the result itself is held.
function _rw_holds(f)
    _any_of(g -> g === f, (length, size, axes, eachindex, isempty, any, all, count, eltype, typeof, isfinite,
        LinearAlgebra.dot, LinearAlgebra.norm, CartesianIndices, zeros, ones, trues, falses, similar, deepcopy,
        _plate_similar_output, _plate_similar, _scan_similar_output, _lane_acquire)) && return _RW_NOT_HELD
    _any_of(g -> g === f, (sum, prod, maximum, minimum, first, last, getindex, copy,
        Base.Broadcast._broadcast_getindex, _plate_read, _plate_row_read)) && return _RW_ENTRY_HELD
    _RW_HELD
end
# A function of numbers. Its result is never the array that it was given.
_rw_of_numbers(f) = _rw_is_exp(f) || _rw_logistic(f) || _any_of(g -> g === f, (zero, one, exp2, exp10, expm1, log, log2, log10,
    log1p, sqrt, cbrt, abs, abs2, sin, cos, tan, sinh, cosh, tanh, inv, LogExpFunctions.logit, LogExpFunctions.log1pexp,
    LogExpFunctions.log1mexp, LogExpFunctions.loglogistic, LogExpFunctions.log1mlogistic))
# Whether `f` of `operands` makes a value of its own. `+x` is `x`, and so may be
# `o * x` for an operator `o` of the author's, but not `2 * x`.
_rw_new_value(f, operands) = f !== nothing && (_rw_of_numbers(f) || f === (-) && length(operands) == 1 ||
    _any_of(g -> g === f, (+, -, *, /, \, ^)) && length(operands) == 2 && _any_of(a -> a isa Number, operands) ||
    _rw_gives_own(f, operands))

_rw_is_dotted(ex) = Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple) || _rw_dotted_operator(ex) !== nothing
function _rw_dotted_operator(ex)
    Meta.isexpr(ex, :call) && ex.args[1] isa Symbol && Base.isoperator(ex.args[1]) || return nothing
    name = String(ex.args[1])
    startswith(name, ".") && !_symbol_in(ex.args[1], (:.., :..., :.)) ? Symbol(chop(name; head = 1, tail = 0)) : nothing
end
# `materialize` computes a dotted call, and gives anything else back as it is.
_rw_materializes(f) = f === _native_broadcast_materialize || f === Base.Broadcast.materialize
_rw_dotted_node(n, x) = Meta.isexpr(x, :call) && _rw_is_broadcasted(_rw_known(n, x.args[1]))
# The function that `ex` applies to the entries of its operands, these, and how
# `ex` names the function:
# `f.(x)`, `a .+ b`, `map(f, x)`, and the same as the lowering spells it.
function _rw_applied(n, ex)
    ex isa Expr || return nothing
    if Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)
        return (_rw_known(n, ex.args[1]), ex.args[2].args, ex.args[1])
    elseif ex.head === :call
        operator = _rw_dotted_operator(ex)
        operator === nothing || return (_rw_known(n, operator), ex.args[2:end], operator)
        f = _rw_known(n, ex.args[1])
        f === nothing && return nothing
        _rw_is_broadcasted(f) && length(ex.args) > 1 && return (_rw_known(n, ex.args[2]), ex.args[3:end], ex.args[2])
        _rw_materializes(f) && length(ex.args) == 2 && _rw_dotted_node(n, ex.args[2]) && return _rw_applied(n, ex.args[2])
        (f === map || f === broadcast) && length(ex.args) > 1 && return (_rw_known(n, ex.args[2]), ex.args[3:end], ex.args[2])
    end
    nothing
end

# What a callee names, unless the body binds that name itself.
_rw_known(n::_RwNotes, f) = f isa Symbol && f in n.bound ? nothing : _rw_resolve(f, @__MODULE__)

# Whether the value of `ex` is an array that no name reaches yet, and which. A
# dotted call over what has no dimension gives the entry: `identity.(Ref(x))` is `x`,
# and so is the `copy` of such a call that is not computed yet, while its `deepcopy`
# is another such call. The names that must
# be arrays for that reason are put into `copied`.
function _rw_new(n::_RwNotes, ex, copied::Vector{Symbol})
    ex isa Number && return _RW_NEW_ARRAY
    ex isa Expr || return _RW_GIVEN
    applied = _rw_applied(n, ex)
    applied === nothing || return _rw_new_value(applied[1], applied[2]) ? _RW_NEW : _RW_GIVEN
    if ex.head === :call
        if length(ex.args) >= 2 && ex.args[2] === :undef
            T = _rw_named_type(n, ex.args[1])
            return T === nothing ? _RW_GIVEN : T <: Array ? _RW_NEW_ARRAY : _RW_NEW
        end
        base = _rw_given_back(n, ex)
        base === ex || return _rw_new(n, base, copied)
        _rw_step_holds(_rw_step(n, ex)) == _RW_HELD || return _RW_NEW_ARRAY
        f = _rw_known(n, ex.args[1])
        f === nothing && return _RW_GIVEN
        (f === copy || f === deepcopy) && !(length(ex.args) == 2 && _rw_copies_array(n, ex.args[2], copied)) &&
            return _RW_GIVEN
        return _rw_makes(f)
    elseif _symbol_in(ex.head, (:vect, :comprehension, :typed_comprehension))
        return _RW_NEW_ARRAY
    elseif ex.head === :ref
        # `Float64[a, b]` is written as an index is.
        T = _rw_named_type(n, ex.args[1])
        return T !== nothing && (T <: Number || T <: Array) ? _RW_NEW_ARRAY : _RW_GIVEN
    elseif _symbol_in(ex.head, (:if, :elseif)) && length(ex.args) == 3
        _rw_takes_spare(n, ex) && return _RW_OUTPUT
        return min(_rw_new(n, ex.args[2], copied), _rw_new(n, ex.args[3], copied))
    elseif ex.head === :block && !isempty(ex.args)
        return _rw_new(n, last(ex.args), copied)
    end
    _RW_GIVEN
end
# The step that `__cache_apply__(__caches__[j], __callables__[k], …)` runs
# (`prepare_nonallocating`), or `nothing`.
function _rw_step(n::_RwNotes, ex::Expr)
    ex.head === :call && length(ex.args) >= 3 && ex.args[1] === _CACHE_APPLY_ARG || return nothing
    k = _callable_slot(ex.args[3])
    k !== nothing && 1 <= k <= length(n.recipes) ? n.recipes[k] : nothing
end
# How much of its operands the array of a step holds. The first three stand for
# `zeros`, a comprehension and the `copy` of an `Array`, and their array is as new:
# a buffer is filled again only if no operand shares memory with it, and in a loop
# only if no value still in use lives in it. Of no other step is this said here.
_rw_step_holds(::Union{_FillForUpdate,_CollectStep}) = _RW_NOT_HELD
_rw_step_holds(::_CopyForUpdate) = _RW_ENTRY_HELD
_rw_step_holds(@nospecialize(op)) = _RW_HELD
# `y = x`, where `x` got a new array in the same block and stands nowhere else in the
# body: `y` is the array's only name. The assignment to `x` must be a statement of its own:
# that of `h = (x = zeros(2))` gives its value on. The non-allocating lowering names a step's array
# before it gives it the name that the body has for it. What the lowering says of an
# output of its own it does not say of `y`, which the body can write at any time.
function _rw_handed_on(n::_RwNotes, name::Symbol, copied::Vector{Symbol})
    made = get(n.made, name, _RwMade[])
    length(made) == 1 && !(name in n.params) || return _RW_GIVEN
    m = only(made)
    m.kind != _RW_GIVEN && m.path == n.path && name in n.alone || return _RW_GIVEN
    isempty(n.occurrences) && _rw_occurrences!(n.occurrences, n.body)
    get(n.occurrences, name, 0) == 2 || return _RW_GIVEN
    append!(copied, m.copied)
    min(m.kind, _RW_NEW_ARRAY)
end
# A scan makes its output ahead of its branches where it knows the type, and each
# branch takes that one or makes its own (`_lower_authored_scan_native!`):
#
#     spare = concrete ? _scan_similar_output(…) : nothing
#     x = spare === nothing ? _scan_similar_output(…) : spare
#
# `spare` is a name of the lowering that nothing else reads, so `x` has no second
# name by it. A body cannot say this of a name of its own: only the lowering
# calls the functions that make its outputs.
_rw_nothing(x) = x === nothing || x === :nothing || x isa GlobalRef && x.name === :nothing
_rw_spare(n::_RwNotes, ex) = Meta.isexpr(ex, :if, 3) && _rw_nothing(ex.args[3]) && _rw_new(n, ex.args[2], Symbol[]) == _RW_OUTPUT
function _rw_takes_spare(n::_RwNotes, ex::Expr)
    test, name = ex.args[1], ex.args[3]
    name isa Symbol && name in n.spare && length(n.made[name]) == 1 && Meta.isexpr(test, :call, 3) &&
        _called_name(test.args[1]) === :(===) && test.args[2] === name && _rw_nothing(test.args[3]) &&
        _rw_new(n, ex.args[2], Symbol[]) == _RW_OUTPUT
end
function _rw_copies_array(n::_RwNotes, ex, copied::Vector{Symbol})
    ex isa Symbol && return (push!(copied, ex); true)
    Meta.isexpr(ex, :ref) && return _rw_slices(ex) && _rw_copies_array(n, ex.args[1], copied)
    f = Meta.isexpr(ex, :call) ? _rw_known(n, ex.args[1]) : nothing
    f !== nothing && _rw_gives_array(f) || _rw_new(n, ex, copied) != _RW_GIVEN
end
# `x[2:3]` and `x[:, 1]`, an array whatever the entries of `x` are.
_rw_slices(ex) =
    _any_of(i -> i === :(:) || Meta.isexpr(i, :call) && _called_name(i.args[1]) === :(:), @view ex.args[2:end])
# Whether `name` holds an array whenever it is read. What a parameter holds at
# first is not known, whatever the body assigns to it later: another statement
# can give it a dotted call that is not computed yet.
function _rw_is_array(n::_RwNotes, name::Symbol, seen::Vector{Symbol} = Symbol[])
    name in seen && return true
    push!(seen, name)
    made = get(n.made, name, _RwMade[])
    !isempty(made) && !(name in n.params) && _all_of(m -> m.kind != _RW_GIVEN && _all_of(c -> _rw_is_array(n, c, seen), m.copied), made)
end
# The type that `x` names (`Vector` for `Vector{T}`), or `nothing`.
function _rw_named_type(n::_RwNotes, x)
    Meta.isexpr(x, :curly) && (x = x.args[1])
    T = x isa Symbol || x isa GlobalRef || Meta.isexpr(x, :.) ? _rw_known(n, x) : x
    T isa Type ? T : nothing
end

_rw_made!(n::_RwNotes, name::Symbol, kind::Int, copied::Vector{Symbol} = Symbol[], value = nothing) = (push!(n.bound, name);
    push!(get!(Vector{_RwMade}, n.made, name), _RwMade(n.at += 1, copy(n.path), kind, copied, value)); nothing)
_rw_share!(n::_RwNotes, name::Symbol, held::Int, result = nothing) = held == _RW_NOT_HELD ? nothing :
    (push!(get!(Vector{_RwShared}, n.shared, name), _RwShared(n.at += 1, copy(n.path), held, result)); nothing)
_rw_write!(n::_RwNotes, name, ex::Expr, copied = nothing) =
    (push!(n.writes, _RwWrite(name, ex, n.at += 1, copy(n.path), copied)); nothing)

# The name whose array `ex` writes, or `nothing`. Julia reads the name before what
# stands beside it: `y[(y = zeros(2); 1)] = 3` writes the array that `y` was.
_rw_target(ex::Expr, target) =
    target isa Symbol && !haskey(_rw_closure_assigned!(Dict{Symbol,Int}(), ex, nothing), target) ? target : nothing

# Runs `f` inside a branch, a loop, a `let` or a function of its own.
function _rw_inside(f, n::_RwNotes, again::Bool, closure::Bool = false)
    id = n.ids += 1
    again && (n.starts[id] = n.at + 1)
    closure && push!(n.closures, id)
    push!(n.path, id)
    f()
    pop!(n.path)
    nothing
end

# The names that an assignment's left side, a loop (`for outer x in xs`) or a parameter binds.
function _rw_binds!(names::Vector{Symbol}, left)
    if left isa Symbol
        push!(names, left)
    elseif left isa Expr && _symbol_in(left.head, (:tuple, :parameters))
        foreach(a -> _rw_binds!(names, a), left.args)
    elseif left isa Expr && _symbol_in(left.head, (:(::), :kw, :..., :(=), :where, :outer)) && !isempty(left.args)
        _rw_binds!(names, left.args[1])
    end
    names
end

# Notes what `ex` does. `held` says how much of its value something holds: then a
# name that gives this value has a second name from here on.
# In t = sum(x), t = x[i] or t = sum(x .* r), follow t back only through
# the operations that can give it an entry. An index, a nested assignment and
# the arguments of an unknown call can hold an array separately.
function _rw_note!(n::_RwNotes, ex, held::Int, result = nothing)
    ex isa Symbol && ex in n.bound || !_rw_names_writer(ex) || push!(n.unknown, (n.at += 1, copy(n.path)))
    ex isa Symbol && _rw_share!(n, ex, held, result)
    ex isa Expr || return
    head = ex.head
    _rw_jumps(ex) && (n.jumps = true)
    head in _RW_OPAQUE && return
    if head === :do
        # `map!(y, x) do a … end` is `map!(a -> …, y, x)`.
        call = ex.args[1]
        _rw_note_call!(n, Expr(:call, call.args[1], ex.args[2], @view(call.args[2:end])...), held, nothing, call)
    elseif _rw_is_function(ex)
        _rw_note_function!(n, ex)
    elseif head === :block
        last_ = something(findlast(a -> !(a isa LineNumberNode), ex.args), 0)
        for i in eachindex(ex.args)
            st, value = ex.args[i], i >= last_
            value || Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol && push!(n.alone, st.args[1])
            _rw_note!(n, st, value ? held : _RW_NOT_HELD)
            st isa Expr && push!(n.statements, (n.at, st))
        end
    elseif head === :(=) && length(ex.args) == 2
        copied, value = Symbol[], ex.args[2]
        _rw_note!(n, value, _RW_HELD, ex.args[1] isa Symbol ? ex.args[1] : nothing)
        kind = value isa Symbol ? _rw_handed_on(n, value, copied) : _rw_new(n, value, copied)
        _rw_note_left!(n, ex, ex.args[1], kind, copied)
        ex.args[1] isa Symbol && _rw_spare(n, ex.args[2]) && push!(n.spare, ex.args[1])
        foreach(name -> _rw_share!(n, name, held), _rw_binds!(Symbol[], ex.args[1]))
    elseif _symbol_in(head, _RW_DOTTED_UPDATES)
        _rw_note!(n, ex.args[2], _RW_ENTRY_HELD)
        left = ex.args[1]
        # `x[2:3] .= v` writes `x`; `xs[1] .= v` can write the array that `xs` holds there.
        slice = Meta.isexpr(left, :ref) && left.args[1] isa Symbol && _rw_slices(left)
        _rw_note!(n, left, held)
        _rw_write!(n, _rw_target(ex, left isa Symbol ? left : slice ? left.args[1] : nothing), ex)
    elseif _write_updating(head)
        _rw_note!(n, ex.args[2], _RW_HELD)
        _rw_note_left!(n, ex, ex.args[1], _RW_GIVEN)
    elseif head === :local || head === :global
        for a in ex.args
            Meta.isexpr(a, :(=)) || union!(n.bare, _rw_binds!(Symbol[], a))
        end
        # `h = (local x = zeros(2))` gives the value on as `h = (x = zeros(2))` does.
        foreach(a -> a isa Expr && _rw_note!(n, a, a.head === :(::) ? _RW_NOT_HELD : held), ex.args)
    elseif head === :let && length(ex.args) == 2
        bindings = ex.args[1]
        _rw_inside(n, false) do
            for b in (Meta.isexpr(bindings, :block) ? bindings.args : Any[bindings])
                Meta.isexpr(b, :(=)) || union!(n.bare, _rw_binds!(Symbol[], b))
                b isa Expr && _rw_note!(n, b, _RW_NOT_HELD)
            end
            _rw_note!(n, ex.args[2], held)
        end
    elseif _symbol_in(head, (:if, :elseif, :&&, :||))
        _rw_note!(n, ex.args[1], head === :if || head === :elseif ? _RW_NOT_HELD : held)
        foreach(a -> _rw_inside(() -> _rw_note!(n, a, held), n, false), @view ex.args[2:end])
    elseif head === :for && length(ex.args) == 2
        spec = ex.args[1]
        _rw_inside(n, true) do
            for s in (Meta.isexpr(spec, :block) ? spec.args : Any[spec])
                Meta.isexpr(s, :(=), 2) || continue
                _rw_note!(n, s.args[2], _RW_ENTRY_HELD)
                _rw_note_left!(n, ex, s.args[1], _RW_GIVEN)
            end
            _rw_note!(n, ex.args[2], _RW_NOT_HELD)
        end
    elseif head === :while
        _rw_inside(() -> foreach(a -> _rw_note!(n, a, _RW_NOT_HELD), ex.args), n, true)
    elseif head === :try
        # `try`, the name of what was thrown, `catch`, `finally` and `else`. What
        # follows a part cannot count on it: it may have ended anywhere.
        for (i, a) in enumerate(ex.args)
            _rw_inside(() -> i == 2 && a isa Symbol ? _rw_made!(n, a, _RW_GIVEN) : _rw_note!(n, a, held), n, false)
        end
    elseif head === :ref
        base = ex.args[1]
        _rw_note!(n, base, _rw_named_type(n, base) === nothing ? min(held, _RW_ENTRY_HELD) : _RW_NOT_HELD, result)
        # `A[x]` is a list that holds `x` where `A` is a type, which a name of the body can be.
        foreach(a -> _rw_note!(n, a, _RW_HELD), @view ex.args[2:end])
    elseif head === :call && !isempty(ex.args)
        _rw_note_call!(n, ex, held, result)
    elseif _rw_is_dotted(ex)
        _rw_note_applied!(n, ex, held, result)
    elseif head === :. || head === :(::)
        # The name of a field can be computed: `r.((h = g; :f))`.
        foreach(i -> _rw_note!(n, ex.args[i], i == 1 ? held : _RW_NOT_HELD), eachindex(ex.args))
    elseif head === :kw && length(ex.args) == 2
        _rw_note!(n, ex.args[2], _RW_HELD)
    elseif head === :tuple
        # `(a = x,)` names a field.
        foreach(a -> _rw_note!(n, Meta.isexpr(a, :(=), 2) ? a.args[2] : a, _RW_HELD), ex.args)
    elseif head === :curly
        # No type holds an array, but `Vector{eltype((h = g))}` gives one a second name.
        foreach(a -> _rw_note!(n, a, _RW_NOT_HELD), ex.args)
    else
        # What a macro makes of its arguments is not known.
        head === :macrocall && !_symbol_in(_called_name(ex.args[1]), _RW_PLAIN_MACROS) && _rw_write!(n, nothing, ex)
        # Nor is it known of other syntax that each part runs: `a > b > (y = zeros(2))[1]`.
        for a in (head === :macrocall ? @view(ex.args[2:end]) : ex.args)
            _rw_inside(() -> _rw_note!(n, a, _RW_HELD), n, false)
        end
    end
    nothing
end
# A dotted call that is computed where it stands reads the entries of its operands.
function _rw_note_applied!(n::_RwNotes, ex::Expr, held::Int, result = nothing)
    f, operands, name = _rw_applied(n, ex)
    if _rw_writer(name) && !(name isa Symbol && name in n.bound)
        _rw_write!(n, nothing, ex)
    else
        _rw_note!(n, name, _RW_HELD)
    end
    entries = _rw_new_value(f, operands) ? _RW_NOT_HELD : min(held, _RW_ENTRY_HELD)
    _each(a -> _rw_dotted_node(n, a) ? _rw_note_applied!(n, a, entries, result) : _rw_note!(n, a, entries, result), operands)
end
const _RW_PLAIN_MACROS = (Symbol("@inbounds"), Symbol("@simd"), Symbol("@inline"), Symbol("@noinline"))

# The left side of an assignment: names get a value, `x[i]` and `s.f` are written.
function _rw_note_left!(n::_RwNotes, ex::Expr, left, kind::Int, copied::Vector{Symbol} = Symbol[])
    if left isa Symbol
        _rw_made!(n, left, kind, copied, ex.args[2])
    elseif Meta.isexpr(left, :ref)
        # A dictionary keeps its keys.
        foreach(a -> _rw_note!(n, a, _RW_HELD), @view left.args[2:end])
        left.args[1] isa Symbol || _rw_note!(n, left.args[1], _RW_NOT_HELD)
        _rw_write!(n, _rw_target(ex, left.args[1]), ex)
    elseif Meta.isexpr(left, :(::)) && left.args[1] isa Symbol
        _rw_made!(n, left.args[1], kind, copied)
        _rw_jumps(left) && (n.jumps = true)
    elseif Meta.isexpr(left, (:tuple, :parameters))
        # `(a, b) = t`: what each name gets is not read.
        foreach(a -> _rw_note_left!(n, ex, a, _RW_GIVEN), left.args)
    elseif Meta.isexpr(left, (:..., :outer))
        _rw_note_left!(n, ex, left.args[1], _RW_GIVEN)
    else
        _rw_note!(n, left, _RW_NOT_HELD)
        _rw_write!(n, nothing, ex)
    end
    # The count of a body's assignments (`_rw_count!`) reads plain names only.
    left isa Expr && foreach(name -> push!(n.patterns, (ex, name)), _rw_binds!(Symbol[], left))
    nothing
end

# `written` is the expression that the count of the writes finds the call by.
function _rw_note_call!(n::_RwNotes, ex::Expr, held::Int, result = nothing, written::Expr = ex)
    callee, arguments = ex.args[1], @view ex.args[2:end]
    if Meta.isexpr(callee, (:->, :function)) && _rw_note_inline!(n, callee, arguments, held)
        return
    end
    f = _rw_known(n, callee)
    if _rw_writer(callee) && !(callee isa Symbol && callee in n.bound)
        positional = Any[a for a in arguments if !Meta.isexpr(a, (:kw, :parameters))]
        known = f isa Function && _any_of(m -> _parentmodule(f) === m, (Base, LinearAlgebra, Random))
        after = !isempty(positional) && (_is_function_expression(first(positional)) ||
                                         _rw_known(n, first(positional)) isa Function)
        k = known && !(length(positional) > 1 && _rw_writes_two(f)) ?
            _written_argument(f, ex, length(positional), after) :
            startswith(String(_called_name(callee)::Symbol), "_") && _rw_own(callee) ? 1 : _rw_gives_back(f, ex)
        target = 1 <= k <= length(positional) ? positional[k] : nothing
        # A result is the array written, which has its second name after the write.
        base, copied = _rw_given_back(n, target), Symbol[]
        seen = false    # `f!(y, y)` holds `y` by its second argument
        for a in arguments
            written_here = !seen && a === target
            seen |= written_here
            _rw_note!(n, a, written_here && (a isa Symbol || base !== a) ? _RW_NOT_HELD : _RW_HELD)
        end
        fresh = base isa Expr && _rw_new(n, base, copied) != _RW_GIVEN
        _rw_write!(n, _rw_target(ex, base), written, fresh ? copied : nothing)
        base isa Symbol && _rw_share!(n, base, held)
        return
    end
    callee isa Expr && _rw_note!(n, callee, _RW_NOT_HELD)
    if f !== nothing && _rw_is_broadcasted(f)
        # A dotted call that is not computed yet holds its arrays.
        held == _RW_NOT_HELD || push!(n.held, ex)
        foreach(a -> _rw_note!(n, a, held == _RW_NOT_HELD ? held : _RW_HELD), arguments)
    elseif _rw_applied(n, ex) !== nothing
        _rw_note_applied!(n, ex, held, result)
    else
        most = f === nothing ? _rw_step_holds(_rw_step(n, ex)) : _rw_holds(f)
        most == _RW_ENTRY_HELD || (result = nothing)
        # The functions that compute a dotted call where it stands; others of the
        # package can hold it.
        computes = most != _RW_HELD || callee === _CACHE_APPLY_ARG || f === _lane_broadcast
        # The view reads the axes of the dotted call behind its array at once, and nothing else of it.
        gives_axes = f === _reduced_broadcast_view && length(arguments) == 2
        for (i, a) in enumerate(arguments)
            if (computes || gives_axes && i == 2) && _rw_dotted_node(n, a)
                _rw_note_applied!(n, a, min(held, _RW_ENTRY_HELD), result)
            elseif f === _lane_gathered || f === _cell_array_gather
                # A view of the array, which a dotted call around it reads at once.
                _rw_note!(n, a, held)
            elseif f === getindex && i > 1
                # `getindex(A, x)` is `A[x]`.
                _rw_note!(n, a, _RW_HELD)
            else
                _rw_note!(n, a, most == _RW_HELD ? most : min(held, most), result)
            end
        end
    end
    nothing
end

# `(function (a, b) … end)(x, b)`, which runs where it stands. A parameter given
# its own name is the same array.
function _rw_note_inline!(n::_RwNotes, f::Expr, arguments, held::Int)
    parameters = f.args[1]
    parameters = Meta.isexpr(parameters, :tuple) ? parameters.args : Any[parameters]
    length(parameters) == length(arguments) && _all_of(p -> p isa Symbol, parameters) || return false
    _rw_inside(n, false) do
        for (parameter, argument) in zip(parameters, arguments)
            parameter === argument && continue
            _rw_note!(n, argument, _RW_HELD)
            _rw_made!(n, parameter, _RW_GIVEN)
        end
        _rw_note!(n, f.args[2], held)
    end
    true
end

function _rw_defaults!(values::Vector{Any}, parameter)
    if Meta.isexpr(parameter, (:kw, :(=)), 2)
        push!(values, parameter.args[2])
    elseif Meta.isexpr(parameter, (:tuple, :parameters, :block, :where))
        foreach(a -> _rw_defaults!(values, a), parameter.args)
    end
    values
end
function _rw_note_function!(n::_RwNotes, ex::Expr)
    names = Symbol[]
    body = Any[]    # with the defaults of the parameters, which a call computes
    if _symbol_in(ex.head, (:generator, :comprehension, :typed_comprehension))
        append!(body, ex.args)
    else
        signature = _rw_signature(ex.args[1])
        if Meta.isexpr(signature, :call)
            signature.args[1] isa Symbol && push!(n.bound, signature.args[1])
            foreach(a -> (_rw_binds!(names, a); _rw_defaults!(body, a)), @view signature.args[2:end])
        else
            _rw_binds!(names, signature)
            _rw_defaults!(body, signature)
        end
        append!(body, @view ex.args[2:end])
    end
    _rw_inside(n, true, true) do
        foreach(name -> _rw_made!(n, name, _RW_GIVEN), names)
        # What a function returns may be an array of the body.
        foreach(a -> _rw_note!(n, a, _RW_HELD), body)
    end
    push!(n.functions, ex)
    nothing
end

# --- reading the notes ----------------------------------------------------------

# The last place before the write where its name got a new array on every way there.
function _rw_origin(n::_RwNotes, w::_RwWrite)
    origin = nothing
    for m in get(n.made, w.name::Symbol, _RwMade[])
        m.kind != _RW_GIVEN && m.at < w.at && _all_of(id -> id in w.path, m.path) &&
            _all_of(name -> _rw_is_array(n, name), m.copied) && (origin = m)
    end
    origin
end

# Whether what stands at `at` in `path` can run between `origin` and the write:
# it stands between them, a loop around both runs again without passing `origin`,
# or it stands in a function, which can be called there.
_rw_between(n::_RwNotes, origin::_RwMade, w::_RwWrite, at::Int, path::Vector{Int}) = origin.at < at < w.at ||
    _any_of(id -> haskey(n.starts, id) && (id in w.path ? !(id in origin.path) : id in n.closures), path)

# Where the array that a write reaches was made new, or `nothing`. An array that
# its name got later is as new.
function _rw_made_new(n::_RwNotes, w::_RwWrite)
    w.name === nothing && return nothing
    origin = _rw_origin(n, w)
    origin === nothing && return nothing
    given(m) = (m.kind == _RW_GIVEN || !_all_of(name -> _rw_is_array(n, name), m.copied)) && _rw_between(n, origin, w, m.at, m.path)
    _any_of(given, get(n.made, w.name, _RwMade[])) ||
        # The array of a function's own call; one made outside is written whenever it is called.
        _any_of(id -> id in n.closures && !(id in origin.path), w.path) ? nothing : origin
end

# Whether a second name may reach the array made at `origin` when it is written.
# An entry of an `Array`, or a part of it that is read, is no view of it.
_rw_shared(n::_RwNotes, origin::_RwMade, w::_RwWrite) = _any_of(get(n.shared, w.name, _RwShared[])) do s
    (s.held == _RW_HELD || origin.kind == _RW_NEW) && _rw_between(n, origin, w, s.at, s.path)
end

# Arithmetic broadcast over a single array and plain constants. An
# author's broadcasted can give an array back, so the array itself must
# also have a plain type when this runs. Only keep an operand whose name
# still holds what it held at the broadcast.
function _rw_array_operand(n::_RwNotes, origin::_RwMade)
    applied = _rw_applied(n, origin.value)
    applied === nothing && return nothing
    f, args, _ = applied
    length(args) == 2 && _any_of(g -> g === f, (+, -, *, /, \, ^)) || return nothing
    name = nothing
    for a in args
        a isa _RwPlainNumber && continue
        a isa Symbol && name === nothing || return nothing
        name = a
    end
    name isa Symbol || return nothing
    name in n.bare && return nothing
    made = get(n.made, name, _RwMade[])
    name in n.params && return isempty(made) ? name : nothing
    length(made) == 1 && only(made).at < origin.at && _all_of(id -> id in origin.path, only(made).path) ? name : nothing
end

# When a single read is all that might have given the array a second
# name, its actual result can settle that question. Keep only a local
# assigned once on this path, after the array was made and before the
# write, with no other binding that could shadow it.
function _rw_read_result(n::_RwNotes, origin::_RwMade, w::_RwWrite)
    origin.kind == _RW_NEW && origin.path == w.path && !(w.name in n.bare) &&
        length(n.made[w.name]) == 1 || return nothing
    result = nothing
    for s in n.shared[w.name]
        _rw_between(n, origin, w, s.at, s.path) || continue
        result === nothing && s.held == _RW_ENTRY_HELD && s.result !== nothing &&
            s.path == w.path || return nothing
        result = s.result
    end
    result === nothing && return nothing
    result in n.alone && !(result in n.params || result in n.bare) || return nothing
    made = n.made[result]
    length(made) == 1 && only(made).path == w.path && origin.at < only(made).at < w.at || return nothing
    operand = _rw_array_operand(n, origin)
    operand === nothing ? nothing : _RwRead(operand, result)
end

# Where the outermost loop or function around `path` starts, or `at` outside any.
_rw_start(n::_RwNotes, at::Int, path) = minimum(id -> get(n.starts, id, at), path; init = at)

function _rw_occurrences!(found::Dict{Symbol,Int}, ex)
    ex isa Symbol && (found[ex] = get(found, ex, 0) + 1)
    ex isa Expr && !(ex.head in (:quote, :inert, :meta)) && foreach(a -> _rw_occurrences!(found, a), ex.args)
    found
end

# The names that a function of the body assigns and does not bind itself.
function _rw_assigned_outside!(names::Set{Symbol}, n::_RwNotes, body)
    everywhere = nothing
    for f in n.functions
        inside = _rw_closure_assigned!(Dict{Symbol,Int}(), f, nothing)
        isempty(inside) && continue
        everywhere === nothing && (everywhere = _rw_occurrences!(Dict{Symbol,Int}(), body))
        own = _rw_occurrences!(Dict{Symbol,Int}(), f)
        for name in keys(inside)
            get(everywhere, name, 0) > get(own, name, 0) && push!(names, name)
        end
    end
    names
end

# Stands for every array of the body among the names that a statement writes.
const _RW_EVERY_ARRAY = Symbol("#every array#")

"""
    _rw_find_writes!(writes, body, params, recipes = ())

Puts into `writes.found`, for each expression of `body` that writes in place,
the names it writes: the name of an array that is alone, and `_RW_EVERY_ARRAY`
as well where another name may see the write. Puts into `writes.unsteady` the
names that a function of the body may assign at any time, and into
`writes.held` the dotted calls that may read their arrays after such a write.
`params` are the body's parameters, and `recipes` what it calls through its table
of callables.
"""
function _rw_find_writes!(writes, body, params::Vector{Symbol}, @nospecialize(recipes = ()))
    _rw_may_write(body) || return
    n = _RwNotes(params, body, recipes)
    union!(n.bound, params, keys(_rw_count!(Dict{Symbol,Int}(), body)))
    _rw_note!(n, body, _RW_HELD)
    put(ex, name) = (push!(get!(() -> Symbol[], writes.found, ex)::Vector{Symbol}, name); nothing)
    from = n.jumps ? 0 : typemax(Int)
    later = n.jumps || !isempty(n.unknown)
    # A jump can give any name another value.
    n.jumps && union!(writes.unsteady, n.bound)
    for w in n.writes
        if w.copied !== nothing && _all_of(name -> _rw_is_array(n, name), w.copied)
            # Nothing else reaches the array, before the write or during it.
            get!(() -> Symbol[], writes.found, w.ex)
            continue
        end
        w.name === nothing || put(w.ex, w.name)
        origin = _rw_made_new(n, w)
        shared = origin === nothing || _rw_shared(n, origin, w)
        # The lowering fills its own outputs before anything reads them.
        later |= shared || origin.kind != _RW_OUTPUT
        shared || continue
        if _any_of(id -> id in n.closures, w.path)
            from = min(from, _rw_start(n, w.at, w.path))
        elseif origin !== nothing && !n.jumps
            since = Symbol("#every array since ", origin.at, '#')
            writes.since[since] = origin.at
            read = _rw_read_result(n, origin, w)
            read === nothing || (writes.reads[w.ex] = read)
            put(w.ex, since)
            continue
        end
        put(w.ex, _RW_EVERY_ARRAY)
    end
    if !isempty(writes.since)
        foreach(name -> writes.made[name] = 0, params)
        foreach(((name, made),) -> writes.made[name] = maximum(m -> m.at, made), n.made)
    end
    for (at, path) in n.unknown
        from = min(from, _rw_start(n, at, path))
    end
    # The statement that ends after that place holds it, and all others follow.
    for (stop, st) in n.statements
        stop >= from && put(st, _RW_EVERY_ARRAY)
    end
    # A name that only one pattern binds is no definition and is read by none.
    for (ex, name) in n.patterns
        (name in params || length(get(n.made, name, _RwMade[])) > 1) && put(ex, name)
    end
    later && foreach(ex -> writes.held[ex] = nothing, n.held)
    _rw_assigned_outside!(writes.unsteady, n, body)
    nothing
end

# The names that `ex` itself writes in place, beside what stands inside it. A
# write that the notes do not know stands in an expression made since then.
function _rw_written_names(found::IdDict{Expr,Any}, ex::Expr)
    names = get(found, ex, nothing)
    names === nothing || return names::Vector{Symbol}
    place(left) = Meta.isexpr(left, (:ref, :.)) ||
        Meta.isexpr(left, (:tuple, :parameters, :(::), :...)) && _any_of(place, left.args)
    (ex.head === :(=) || _write_updating(ex.head)) && place(ex.args[1]) ||
        _symbol_in(ex.head, _RW_DOTTED_UPDATES) || ex.head === :call && _rw_writer(ex.args[1]) ?
        _RW_EVERY : _RW_NONE
end
const _RW_EVERY, _RW_NONE = [_RW_EVERY_ARRAY], Symbol[]

# The place in the body since which the definitions may read an array that is among
# the `assigned` ones: 0 for all of them, `typemax(Int)` for none.
function _rw_since(writes, assigned)
    _symbol_in(_RW_EVERY_ARRAY, assigned) && return 0
    isempty(writes.since) ? typemax(Int) : minimum(name -> get(writes.since, name, typemax(Int)), assigned; init = typemax(Int))
end
# Whether `name` got its last value before that place.
_rw_made_before(writes, name::Symbol, since::Int) = since == typemax(Int) || since > 0 && get(writes.made, name, since) < since

# Whether `ex` gives the name that a `let` around it binds another value, or
# writes its array. A `let` inside that binds the name has one of its own.
function _rw_rebinds(found::IdDict{Expr,Any}, name::Symbol, ex)
    ex isa Expr && !(ex.head in _RW_OPAQUE) || return false
    ex.head === :do && name in _rw_written_names(found, ex.args[1]) && return true
    _symbol_in(ex.head, _RW_CLOSURES) && return haskey(_rw_closure_assigned!(Dict{Symbol,Int}(), ex, nothing), name)
    if ex.head === :let && length(ex.args) == 2
        bindings = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
        _any_of(b -> _rw_rebinds(found, name, Meta.isexpr(b, :(=), 2) ? b.args[2] : b), bindings) && return true
        own = _any_of(b -> Meta.isexpr(b, :(=), 2) && _symbol_in(name, _rw_binds!(Symbol[], b.args[1])), bindings) ||
            name in _kernel_explicit_locals!(Set{Symbol}(), ex.args[2])
        return !own && _rw_rebinds(found, name, ex.args[2])
    end
    (ex.head === :(=) || _write_updating(ex.head)) && name in _rw_binds!(Symbol[], ex.args[1]) && return true
    ex.head === :try && ex.args[2] === name && return true
    name in _rw_written_names(found, ex) || haskey(_rw_mutated!(Dict{Symbol,Int}(), ex, nothing), name) ||
        _any_of(a -> _rw_rebinds(found, name, a), ex.args)
end
