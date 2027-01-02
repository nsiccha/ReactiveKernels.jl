# Terms of a `for` loop that read bound data only.
#
# A step whose source holds a loop over bound data and a live value runs whole in
# every call, so `log(y[i])` of bound observations `y` is computed again in every
# row of every call. Here each such term becomes a step of its own. It reads bound
# data only, so binding runs it once and keeps an array with one number for each
# index of the loop, and the loop reads the array instead. The loop itself stays:
# nothing is unrolled, and no program depends on the data's length.
#
# What may move is listed, and everything else stays in the loop. A term is found by what it
# reads, never by its function: bound inputs, the
# loop's index, constants of the author's module, and names whose last assignment
# before the term is such an expression (`_loop_reads_data`). It must do work: a read
# `y[i]` and cheap arithmetic on reads stay (`_loop_has_work`).
#
# A term behind a condition that also reads the data only keeps that condition as a
# guard (`_loop_nest`). The guards run first, in the order of the source, and the term
# only where all of them admit it; elsewhere the array holds a one that no step
# reads. So a term is replaced at the places whose guards made its array, and not at
# another place that writes the same expression. A term behind a condition on a live
# value inside the loop stays. A loop in the arm of such a condition is split like any
# other: the arm reads the array only where it is taken.
#
# A part that does not read the index, as `sum(y)` in `y[i] / sum(y)`, is one number with a
# step of its own, also inside a larger term. Where a condition on the index stands above it,
# the step takes the first row that gets there and computes nothing if none does.
#
# A term that throws at binding goes back into its loop, which throws where plain
# Julia does and only if it gets there: every term has a key that
# `_partial_speculative_failures` can refuse.

# The step of a term over the inputs that it reads: its value at each index of `range`,
# or one number where the term does not read the index (`range === nothing`). `term`
# gives its value in a one-tuple and `nothing` where a guard excludes it: a term whose own
# value is `nothing` is not a number and stays in its loop.
struct _LoopTerm{R,F}
    range::R
    term::F
end
# The same for a term that does not read the index, below a condition that does: its number
# in the first row that the conditions admit.
struct _LoopFirst{R,F}
    range::R
    term::F
end
(op::_LoopTerm{Nothing})(args::Vararg{Any,N}) where {N} =
    _loop_number(op.term(args...), _loop_term_type(op.term, map(typeof, args)...))
_loop_number(value, ::Type{T}) where {T} = value === nothing ? one(T) : only(value)::T
function (op::_LoopTerm)(args::Vararg{Any,N}) where {N}
    ranges = op.range(args...)
    T = _loop_term_type(op.term, Int, map(typeof, args)...)
    ranges === nothing && return T[]
    range = only(ranges)
    # The loop reads entry `i` at index `i`.
    range isa AbstractUnitRange{Int} && first(range) == 1 || throw(ArgumentError(
        "the indices $range of a loop over bound data are not the positions of an array"))
    _loop_table!(Vector{T}(undef, length(range)), op.term, args)
end
function _loop_table!(table::Vector{T}, term::F, args::Tuple) where {T,F}
    for i in eachindex(table)
        table[i] = _loop_number(term(i, args...), T)
    end
    table
end
function (op::_LoopFirst)(args::Vararg{Any,N}) where {N}
    ranges = op.range(args...)
    T = _loop_term_type(op.term, Int, map(typeof, args)...)
    ranges === nothing || for i in only(ranges)
        value = op.term(i, args...)
        value === nothing || return only(value)::T
    end
    one(T)
end
# The array has one number type, known from the code. Any other term stays in its loop.
function _loop_term_type(term, types...)
    P = Base.nonnothingtype(_promote_op(term, types...))
    T = P <: Tuple{Any} && isconcretetype(P) ? fieldtype(P, 1) : Any
    T <: _PartialPlateScalar && isconcretetype(T) || throw(ArgumentError(
        "a term of a loop over bound data has no single number type"))
    T
end
_readable_callee(::Union{_LoopTerm,_LoopFirst}) = :loop_term
_opname(::Union{_LoopTerm,_LoopFirst}) = "loop_term"

# A name stands for a number. A term that reads an array or another object that can change
# under a name of the step throws here, at binding, and stays in its loop: a call may write
# into that object without saying so.
@inline _loop_name_value(x::Number) = x
@noinline _loop_name_value(x) = throw(ArgumentError("a name of a loop over bound data holds a $(typeof(x))"))

# The loop asks once, before its first row, that its arrays have an entry for each index,
# as binding did: the caller may have changed the bound data since. A plate refuses another
# number of rows too.
@inline function _loop_check_rows(range, table::Vector)
    range isa AbstractUnitRange{Int} && first(range) == 1 && length(range) == length(table) ||
        _loop_other_rows(range, table)
    nothing
end
# The number of terms is fixed by the expression. Check each table directly to avoid
# splatting the remaining tables on every call. The number of rows stays dynamic.
@inline @generated function _loop_rows(range, tables::Vararg{Vector,N}) where {N}
    body = Expr(:block)
    for i in 1:N
        push!(body.args, :(_loop_check_rows(range, getfield(tables, $i))))
    end
    push!(body.args, :range)
    body
end
@noinline _loop_other_rows(range, table) = throw(DimensionMismatch(
    "a loop over bound data runs over $range, and it had $(length(table)) rows when the data was bound"))
@inline _loop_read(table::Vector, i::Int) = @inbounds table[i]

# What the search for terms knows of one step.
struct _LoopStep
    recipe::Recipe
    mod::Module
    names::Vector{Symbol}         # its inputs, as the source names them
    data::Set{Symbol}             # those that are bound
    outer::Dict{Symbol,Int}       # how often the source assigns a name outside its loops
    assigned::Dict{Symbol,Int}    # and in the whole source: a loop may assign it again
    written::Set{Symbol}          # the arrays of its own that it writes into
    spelled::Set{Symbol}
    refused::Any
    terms::Vector{Any}
    known::Vector{Any}            # what each term computes, and its name or `nothing` (`_loop_term!`)
    unread::Vector{Pair{Expr,Symbol}}  # statements that only name a term, and the term
end

# `p` with the terms of its loops as steps of their own, and the refusal key of each by
# its recipe id. A function of the bound port set and of `refused` alone.
function _partial_split_loops(p::Plan, bound_values::Vector{Value}, refused)
    speculative = Dict{Int,Any}()
    isempty(bound_values) && return p, speculative
    _any_of(r -> _loop_in(r.source), p.recipes) || return p, speculative
    g = p.graph
    # Which step owns a value is the split's rule: a bound step that also emits a value
    # of an earlier live one does not own it.
    _, live, owned = _partial_split(p, Set{ValueId}(canon_id(g, v.id) for v in bound_values))
    live = Set{Int}(r.id for r in live)
    recipes = Recipe[]
    copied = nothing
    next_id = minimum((r.id for r in p.recipes); init = 0) - 1
    for r in p.recipes
        split = r.id in live && _loop_in(r.source) ?
            _loop_split(r, Bool[canon_id(g, v.id) in owned for v in r.inputs], refused) : nothing
        if split === nothing
            push!(recipes, r)
            continue
        end
        copied === nothing && (copied = _graph_copy(g))
        values = _symbol_dict(Value, zip(split.names, r.inputs))
        for (i, term) in enumerate(split.terms)
            value = value!(copied, Symbol(first(r.outputs).name, :_loop_term, i), Any)
            push!(recipes, Recipe(next_id, Tuple(values[name] for name in term.inputs), (value,),
                                  term.op, r.cost, nothing, false, nothing))
            speculative[next_id] = term.key
            next_id -= 1
            values[term.name] = value
        end
        push!(recipes, Recipe(r.id, (r.inputs..., (values[name] for name in split.read)...),
                              r.outputs, split.op, r.cost, nothing, false, split.source))
    end
    copied === nothing && return p, speculative
    template = Plan(copied, p.have, p.want, p.recipes, p.producer, p.cost, p.candidates)
    _partial_subplan(template, p.have, p.want, recipes), speculative
end

function _loop_split(r::Recipe, reads::Vector{Bool}, refused)
    r.op isa _KernelSourceOp && !r.effectful && any(reads) || return nothing
    record = _source_record(getfield(r.op, :f))
    record isa _KernelSource && _source_native(record) === nothing &&
        isempty(_source_captures(record)) || return nothing
    mod = _kernel_endpoint_source_module(r.op)
    mod isa Module || return nothing
    names = _recipe_source_names(r)
    allunique(names) || return nothing
    # A step whose visible throws were taken out is no longer what its source says.
    getfield(r.op, :ignored_throws) === nothing &&
        _kernel_ignore_throw_source(r.source, mod, Set(names)) != r.source && return nothing
    outer, assigned = Dict{Symbol,Int}(), Dict{Symbol,Int}()
    spelled = Set{Symbol}(names)
    _loop_assigned!(outer, r.source, spelled; loops = false)
    _loop_assigned!(assigned, r.source, spelled)
    written = _loop_written(r.source, assigned, mod)
    written === nothing && return nothing
    data = Set{Symbol}(n for (n, bound) in zip(names, reads) if bound && !haskey(assigned, n))
    all_symbols!(spelled, r.source)
    step = _LoopStep(r, mod, names, data, outer, assigned, written::Set{Symbol}, spelled, refused,
                     Any[], Any[], Pair{Expr,Symbol}[])
    source = _loop_outside(step, _LoopItem[], r.source, Int[])
    isempty(step.terms) && return nothing
    source = _loop_asked(_loop_without(source, _loop_dropped(step, source)))
    remaining = all_symbols!(Set{Symbol}(), source)
    read = Symbol[term.name for term in step.terms if _symbol_in(term.name, remaining)]
    op = _partial_source_op(kernel_sourceop_token(r.op), :_loops, Symbol[names; read], source, mod;
                            form = kernel_sourceop_form(r.op))
    op === nothing ? nothing : (; names, step.terms, read, op, source)
end

_loop_in(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (ex.head === :for || _any_of(_loop_in, ex.args))

# `ex` with the check of its arrays at the range of each loop that reads one (`_loop_rows`).
function _loop_asked(ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
    ex.head === :for || return Expr(ex.head, Any[_loop_asked(arg) for arg in ex.args]...)
    tables = _loop_tables!(Symbol[], ex.args[2])
    isempty(tables) && return ex
    index, range = ex.args[1].args
    Expr(:for, Expr(:(=), index, Expr(:call, GlobalRef(@__MODULE__, :_loop_rows), range, tables...)), ex.args[2])
end
function _loop_tables!(tables, ex)
    ex isa Expr || return tables
    _loop_is_entry(ex) && !_symbol_in(ex.args[2], tables) && push!(tables, ex.args[2])
    foreach(arg -> _loop_tables!(tables, arg), ex.args)
    tables
end

# How often `ex` assigns each name. A name that a function, a comprehension or another
# form with a scope of its own spells counts twice: it may be another variable there.
# With `loops = false` the bodies of loops, whose names are their own, are left out.
function _loop_assigned!(counts, ex, inputs; loops::Bool = true)
    ex isa Expr || return counts
    head = ex.head
    head in (:quote, :inert) && return counts
    add!(name::Symbol, n) = (counts[name] = get(counts, name, 0) + n)
    if head === :for
        # A range can assign a name read by another loop. Its index is local to this one.
        spec = ex.args[1]
        for binding in (Meta.isexpr(spec, :block) ? spec.args : (spec,))
            Meta.isexpr(binding, :(=), 2) || continue
            _loop_assigned!(counts, loops ? binding : binding.args[2], inputs; loops)
        end
        loops && _loop_assigned!(counts, ex.args[2], inputs)
        return counts
    elseif _symbol_in(head, _LOOP_OWN_SCOPES) ||
           head === :(=) && _kernel_is_method_signature(ex.args[1])
        for name in all_symbols!(Set{Symbol}(), ex)
            _symbol_in(name, inputs) || add!(name, 2)
        end
    elseif _kernel_assignment_head(head)
        foreach(name -> add!(name, 1), _lhs_symbols!(Set{Symbol}(), ex.args[1]))
    end
    foreach(arg -> _loop_assigned!(counts, arg, inputs; loops), ex.args)
    counts
end
const _LOOP_OWN_SCOPES = (:->, :function, :do, :let, :generator, :comprehension,
                          :typed_comprehension, :flatten, :try, :while, :local, :global,
                          :macrocall)

# The names of the arrays that `ex` writes into, or `nothing` if it may write into another
# one. Every write must have a form listed here and go into an array that the step makes
# for itself under one name. Then no write reaches bound data, and what a written array
# holds is never taken for data (`_loop_followed`), under its own name or another.
function _loop_written(ex, assigned, mod)
    made, written = Set{Symbol}(), Set{Symbol}()
    _loop_made!(made, ex, assigned, mod)
    _loop_writes!(written, ex, made, mod) ? written : nothing
end
function _loop_made!(made, ex, assigned, mod)
    ex isa Expr || return
    if ex.head === :(=)
        name, value = ex.args
        if name isa Symbol && get(assigned, name, 0) == 1 && Meta.isexpr(value, :call) &&
           _gives_new(_written_callee(mod, value.args[1]), Any[Any for _ in 2:length(value.args)])
            push!(made, name)
        end
    end
    foreach(arg -> _loop_made!(made, arg, assigned, mod), ex.args)
end
function _loop_writes!(written, ex, made, mod)::Bool
    ex isa Expr || return true
    ex.head in (:quote, :inert) && return true
    into(name) = _symbol_in(name, made) && (push!(written, name); true)
    if _kernel_assignment_head(ex.head)
        target = ex.args[1]
        if startswith(String(ex.head), ".")
            into(target) || return false                          # `v .= x`
        elseif Meta.isexpr(target, :ref)
            into(target.args[1]) || return false                  # `v[i] = x`
        elseif !(target isa Symbol)
            # `(a, b) = x`, `a::T = x` and a method.
            _kernel_is_method_signature(target) || Meta.isexpr(target, (:tuple, :(::))) &&
                all(arg -> !Meta.isexpr(arg, (:ref, :., :tuple, :parameters)), target.args) || return false
        end
    elseif ex.head === :call
        # A function `f!` that is passed on may write into what the other arguments hold.
        f, rest = _written_callee(mod, ex.args[1]), ex.args[2:end]
        _any_of(_is_writing_name, rest) && return false
        if _loop_writing_callee(ex.args[1])
            # Another function than Julia's may write into each argument.
            _any_of(arg -> Meta.isexpr(arg, (:kw, :parameters)), rest) && return false
            f isa Function && (rest = rest[first(_written_positions(f, Any[Any for _ in rest]))])
            !isempty(rest) && all(arg -> arg isa Number || into(arg), rest) || return false
        end
    end
    all(arg -> _loop_writes!(written, arg, made, mod), ex.args)
end
_loop_callee_name(callee) = _called_name(Meta.isexpr(callee, :curly) ? callee.args[1] : callee)
# Whether a call may write into an argument: by its name, and always without one.
_loop_writing_callee(callee) = !(callee isa Type) && _kernel_mutating_callee(_loop_callee_name(callee))

# ---------------------------------------------------------------------------
# What an expression reads. `items` holds what the source did before it, in order. Run
# in this order, they give each name its value at that place.
struct _LoopItem
    kind::Symbol    # `:name`: `name` got the value of the data `ex`. `:lost`: it may have got
    name::Symbol    # another one. `:condition`: the data `ex` is a condition above the place,
    ex::Any         # in its first arm if `taken`.
    taken::Bool
end
_loop_named(name::Symbol, ex) = _LoopItem(:name, name, ex, true)
_loop_guard(ex, taken::Bool) = _LoopItem(:condition, Symbol(""), ex, taken)

function _loop_names(items::Vector{_LoopItem})
    names = Set{Symbol}()
    for item in items
        item.kind === :name && push!(names, item.name)
        item.kind === :lost && delete!(names, item.name)
    end
    names
end
# `items` after `ex`, whose assignments are not followed.
function _loop_lose(step::_LoopStep, items::Vector{_LoopItem}, @nospecialize(ex))
    lost = _loop_assigned!(Dict{Symbol,Int}(), ex, step.names)
    isempty(lost) ? items :
        _LoopItem[items; _LoopItem[_LoopItem(:lost, name, nothing, true) for name in keys(lost)]]
end

# The loop that a term is in: its index, its range, how often its body assigns a name and
# how often by a plain statement, the body, and what is in front of the loop. In front of
# the step's loops the index is `nothing`.
struct _LoopPlace
    index::Union{Nothing,Symbol}
    range::Any
    assigned::Dict{Symbol,Int}
    plain::Dict{Symbol,Int}
    body::Any
    front::Vector{_LoopItem}
end
_loop_front(step::_LoopStep) = _LoopPlace(nothing, nothing, step.outer, step.outer, nothing, _LoopItem[])
# How often a statement of `ex` is `name = value`, in the body itself or in an arm.
function _loop_plain!(counts::Dict{Symbol,Int}, ex)
    ex isa Expr && ex.head in (:block, :if, :elseif, :(=)) || return counts
    for arg in ex.args
        if ex.head === :block && Meta.isexpr(arg, :(=), 2)
            name = arg.args[1]
            name isa Symbol && (counts[name] = get(counts, name, 0) + 1)
        end
        _loop_plain!(counts, arg)
    end
    counts
end
# Whether `items` follows every change of `name`. Never that of an array which the step writes
# into. In front of the loops the name has one assignment in the whole step. In a loop it is
# a name of the loop's own, new in every step, and all its assignments are plain statements:
# a type at one of them would convert the values of all, and any other form is not followed.
# Then the last statement before a place, on the way to it, is what the name holds there.
function _loop_followed(step::_LoopStep, at::_LoopPlace, name::Symbol)
    name in step.written && return false
    at.index === nothing && return get(step.assigned, name, 0) == 1
    !haskey(step.outer, name) && !(name in step.names) &&
        get(at.plain, name, 0) == get(at.assigned, name, 0)
end
# Whether `name` is an input or assigned, so no constant of the module.
_loop_own(step::_LoopStep, at::_LoopPlace, name::Symbol) =
    name in step.names || haskey(step.outer, name) || name === at.index || haskey(at.assigned, name)

# Whether `ex` reads the data only and gives the same at binding as in its loop: calls
# of the module's constants, reads and lazy choices, in forms with no scope of their own.
_loop_reads_data(step::_LoopStep, items::Vector{_LoopItem}, at::_LoopPlace, @nospecialize(ex)) =
    _loop_data!(step, _loop_names(items), at, ex)
function _loop_data!(step::_LoopStep, known::Set{Symbol}, at::_LoopPlace, @nospecialize(ex))::Bool
    data(@nospecialize(arg)) = _loop_data!(step, known, at, arg)
    ex isa Symbol && return ex in known || ex in step.data ||
        !_loop_own(step, at, ex) && _loop_constant(step.mod, ex)
    ex isa Expr || return ex isa Union{Number,Nothing,QuoteNode,LineNumberNode,String,Char,Function,Type} ||
        ex isa GlobalRef && _loop_constant(ex.mod, ex.name)
    head = ex.head
    if head === :call
        return _loop_callee(step, at, ex.args[1]) && all(data, @view(ex.args[2:end]))
    elseif head === :. && length(ex.args) == 2
        ex.args[2] isa QuoteNode && return data(ex.args[1]) ||
            _loop_callee(step, at, ex)
        return Meta.isexpr(ex.args[2], :tuple) && _loop_callee(step, at, ex.args[1]) &&
            all(data, ex.args[2].args)
    elseif head === :comparison
        return all(i -> isodd(i) ? data(ex.args[i]) : _loop_callee(step, at, ex.args[i]),
                   eachindex(ex.args))
    elseif head === :ref
        return all(data, ex.args)
    elseif head in (:if, :elseif, :&&, :||, :tuple, :vect, :parameters)
        return all(data, ex.args)
    elseif head === :kw
        return data(ex.args[2])
    elseif head === :block
        before = copy(known)
        for arg in ex.args
            if Meta.isexpr(arg, :(=), 2)
                name = arg.args[1]
                name isa Symbol && _loop_followed(step, at, name) && data(arg.args[2]) || return false
                push!(known, name)
            else
                data(arg) || return false
            end
        end
        intersect!(known, before)
        return true
    end
    false
end
# A constant of the module that no one can change: a number, a function or a type.
function _loop_constant(mod, name)
    value = _kernel_global_binding(mod, name, nothing; constant = true)
    value !== nothing && (isbits(value) || value isa Union{Function,Type})
end
function _loop_callee(step::_LoopStep, at::_LoopPlace, @nospecialize(callee))
    _loop_writing_callee(callee) && return false
    callee isa Union{Function,Type} && return true
    if callee isa Symbol
        _loop_own(step, at, callee) && return false
        return _kernel_global_binding(step.mod, callee; constant = true) isa Union{Function,Type}
    end
    callee isa GlobalRef && return _kernel_global_binding(
        callee.mod, callee.name; constant = true) isa Union{Function,Type}
    Meta.isexpr(callee, :., 2) && callee.args[1] isa Symbol &&
        !_loop_own(step, at, callee.args[1]) || return false
    _kernel_constant_callable(step.mod, callee)
end

# Whether `ex` does work worth an array. `_kernel_split_worthwhile` counts every read
# `y[i]` as work, since it may gather an array; here a read at a name or a number is an
# input like any other.
_loop_has_work(ex) = _kernel_split_worthwhile(_loop_inputs(ex))
# Count a length check like length(y) for cost only. For several inputs a generated
# loop checks each additional length against the preceding count. Keep the whole
# check in the call, including eachindex and any mismatched-length error.
function _loop_row_count(ex)
    if Meta.isexpr(ex, :call, 3) && _loop_callee_name(ex.args[1]) === :common_length
        return all(a -> a isa Symbol || _loop_row_count(a), @view(ex.args[2:3]))
    end
    Meta.isexpr(ex, :call, 2) && _loop_callee_name(ex.args[1]) === :length || return false
    indices = ex.args[2]
    indices isa Symbol && return true
    Meta.isexpr(indices, :call, 2) && _loop_callee_name(indices.args[1]) === :eachindex &&
        indices.args[2] isa Symbol
end
function _loop_inputs(ex)
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    _loop_row_count(ex) && return :row_count
    inputs = Expr(ex.head, Any[_loop_inputs(arg) for arg in ex.args]...)
    _cell_index_source(inputs) || return inputs
    base, indices = ex.head === :ref ? (inputs.args[1], inputs.args[2:end]) :
        (inputs.args[2], inputs.args[3:end])
    base isa Symbol && all(i -> i isa Integer || i isa Symbol && i !== :(:), indices) ?
        base : inputs
end

# ---------------------------------------------------------------------------
# The walk. Each function returns its expression with the terms replaced. `path` is the
# place in the step's source, so a term's key does not depend on what was refused before.

# Use Int[path; i] throughout: SparseArrays extends vcat for a vector and a number.

function _loop_outside(step::_LoopStep, items::Vector{_LoopItem}, @nospecialize(ex), path::Vector{Int})
    ex isa Expr || return ex
    at = _loop_front(step)
    each(f) = Expr(ex.head, Any[f(i, arg) for (i, arg) in enumerate(ex.args)]...)
    if ex.head === :block
        items = copy(items)
        return each() do i, arg
            new = _loop_outside(step, items, arg, Int[path; i])
            # `n = length(y)` in front of the loop. What does work of its own stays apart.
            if Meta.isexpr(arg, :(=), 2) && arg.args[1] isa Symbol &&
               _loop_followed(step, at, arg.args[1]) &&
               _loop_reads_data(step, items, at, arg.args[2]) && !_loop_has_work(arg.args[2])
                push!(items, _loop_named(arg.args[1], arg.args[2]))
            end
            new
        end
    elseif ex.head in (:if, :elseif)
        condition = ex.args[1]
        data = _loop_reads_data(step, items, at, condition)
        # A guard in front of a loop can be expensive. Compute it once for the
        # ranges of all the tables and the branch that reads them. An assignment
        # in the condition must still reach the statements that follow it.
        if data && _loop_in(ex) && _loop_has_work(condition) && !_tied_to_block(condition)
            guard = _loop_term!(step, at, items, condition, Int[path; 1])
            guard === nothing || (condition = guard)
        end
        return each() do i, arg
            i == 1 && return condition
            above = data ? _LoopItem[items; _loop_guard(condition, i == 2)] : items
            _loop_outside(step, above, arg, Int[path; i])
        end
    elseif ex.head === :(=)
        return Expr(:(=), ex.args[1], _loop_outside(step, items, ex.args[2], Int[path; 2]))
    elseif ex.head === :for
        return _loop_inside(step, items, ex, path)
    end
    ex
end

const _LOOP_STAYS = (:->, :function, :do, :let, :generator, :comprehension, :typed_comprehension,
                     :flatten, :try, :while, :break, :continue, :return, :local, :global, :macrocall,
                     :symbolicgoto, :symboliclabel)
_loop_stays(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (_symbol_in(ex.head, _LOOP_STAYS) || ex.head === :(=) && _kernel_is_method_signature(ex.args[1]) ||
     _any_of(_loop_stays, ex.args))

function _loop_inside(step::_LoopStep, items::Vector{_LoopItem}, ex::Expr, path::Vector{Int})
    spec, body = ex.args
    Meta.isexpr(spec, :(=), 2) || return ex
    index, range = spec.args
    index isa Symbol || return ex
    _loop_stays(body) && return ex
    assigned = _loop_assigned!(Dict{Symbol,Int}(), body, step.names)
    (_symbol_haskey(assigned, index) || _symbol_in(index, step.names)) && return ex
    _loop_reads_data(step, items, _loop_front(step), range) || return ex
    at = _LoopPlace(index, first(_loop_canonical(step, index, _loop_nest(items, range))), assigned,
                    _loop_plain!(Dict{Symbol,Int}(), body), body, items)
    # The range asks the conditions in front of the loop, so no step asks them again. The
    # name of the index stands for itself.
    names = filter(item -> item.kind !== :condition, items)
    walked = _loop_walk(step, at, _LoopItem[_loop_lose(step, names, body); _loop_named(index, index)],
                        body, Int[path; 2])
    _loop_unread!(step, at, walked, walked, true)
    Expr(:for, spec, walked)
end

# With `once` only the parts of `ex` that do not read the index are replaced.
function _loop_walk(step::_LoopStep, at::_LoopPlace, items::Vector{_LoopItem}, @nospecialize(ex),
                    path::Vector{Int}, once::Bool = false)
    ex isa Expr || return ex
    if _loop_reads_data(step, items, at, ex) && _loop_closed(ex, at.body)
        _loop_has_work(ex) || return ex
        indexed = _loop_indexed(step, at, items, ex)
        if !((once && indexed) || _loop_refused(step, path))
            term = indexed ? _loop_walk(step, at, items, ex, path, true) : ex
            # `y[i] / n` with `n = sum(y)` computed is cheap.
            indexed && !_loop_has_work(term) && return term
            read = _loop_term!(step, at, items, term, path)
            read === nothing || return read
        end
        # Its parts may still move where it stays itself.
    end
    head = ex.head
    if head === :block
        args = Any[]
        for (i, arg) in enumerate(ex.args)
            push!(args, _loop_walk(step, at, items, arg, Int[path; i], once))
            before, items = items, _loop_lose(step, items, arg)
            if Meta.isexpr(arg, :(=), 2) && arg.args[1] isa Symbol &&
               _loop_followed(step, at, arg.args[1]) && _loop_reads_data(step, before, at, arg.args[2])
                # Its value as the loop has it now: a later term reads the array of this one.
                items = _LoopItem[items; _loop_named(arg.args[1], last(args).args[2])]
            end
        end
        return Expr(:block, args...)
    end
    # What an operand assigns may reach another operand, and what a condition assigns its arms.
    above = head in (:if, :elseif) ? _loop_lose(step, items, ex.args[1]) :
        head === :(=) ? items : _loop_lose(step, items, ex)
    walk(i::Int) = _loop_walk(step, at, above, ex.args[i], Int[path; i], once)
    arm(i::Int, condition, taken::Bool) = _loop_walk(step, at,
        _LoopItem[above; _loop_guard(condition, taken)], ex.args[i], Int[path; i], once)
    each(f) = Expr(head, Any[f(i) for i in eachindex(ex.args)]...)
    if head in (:if, :elseif)
        # The arms of a live condition stay as they are.
        condition = _loop_walk(step, at, items, ex.args[1], Int[path; 1], once)
        return Expr(head, condition, (_loop_reads_data(step, items, at, ex.args[1]) ?
            Any[arm(i, condition, i == 2) for i in 2:length(ex.args)] : ex.args[2:end])...)
    elseif head in (:&&, :||)
        condition = walk(1)
        return Expr(head, condition, _loop_reads_data(step, above, at, ex.args[1]) ?
            arm(2, condition, head === :&&) : ex.args[2])
    elseif _kernel_assignment_head(head)
        return startswith(String(head), ".") ? ex : Expr(head, ex.args[1], walk(2))
    elseif head === :call
        _loop_writing_callee(ex.args[1]) && return ex
        return each(i -> i == 1 ? ex.args[1] : walk(i))
    elseif head === :comparison
        # Only the first two values are computed whatever the comparisons give.
        return each(i -> i in (1, 3) ? walk(i) : ex.args[i])
    elseif head === :ref
        return _any_of(_kernel_reads_index_bound, ex.args) ? ex : each(walk)
    elseif head in (:tuple, :vect) && !_any_of(arg -> Meta.isexpr(arg, (:(=), :parameters, :...)), ex.args)
        return each(walk)
    elseif head === :kw || head === :parameters
        return each(i -> head === :kw && i == 1 ? ex.args[1] : walk(i))
    end
    ex
end

# Whether no name that `ex` assigns is read elsewhere in the loop's `body`: then its value
# is all that it gives. Otherwise its parts are looked at one by one.
function _loop_closed(ex, body)
    assigned = keys(_loop_assigned!(Dict{Symbol,Int}(), ex, Set{Symbol}()))
    all(name -> _loop_count(name, ex) == _loop_count(name, body), assigned)
end
_loop_count(name::Symbol, ex) = ex === name ? 1 :
    ex isa Expr ? sum(arg -> _loop_count(name, arg), ex.args; init = 0) : 0

# Notes the statements of `ex`, a part of the loop's new `body`, that only name an entry of
# an array which nothing in the loop reads any more. The last statement of an arm is its
# value and stays (`top`: the value of the body itself is not used).
function _loop_unread!(step::_LoopStep, at::_LoopPlace, body, @nospecialize(ex), top::Bool = false)
    ex isa Expr && ex.head in (:block, :if, :elseif, :(=)) || return
    for (i, arg) in enumerate(ex.args)
        _loop_unread!(step, at, body, arg)
        ex.head === :block && (top || i < length(ex.args)) && Meta.isexpr(arg, :(=), 2) || continue
        name, read = arg.args
        name isa Symbol && _loop_followed(step, at, name) && _loop_is_read(step, read) &&
            _loop_count(name, body) == at.plain[name] || continue
        push!(step.unread, arg => (read isa Symbol ? read : read.args[2]))
    end
end
# Those of them that can go: a term that is still needed reads the array, so binding
# computes it. Any other one stays, since it can throw as it is written.
function _loop_dropped(step::_LoopStep, source)
    rest = _loop_without(source, Any[first(note) for note in step.unread])
    needed = all_symbols!(Set{Symbol}(), rest)
    dropped = Any[]
    for term in Iterators.reverse(step.terms)
        for (statement, name) in step.unread
            name === term.name || continue
            name in needed ? push!(dropped, statement) : push!(needed, name)
        end
        _symbol_in(term.name, needed) && union!(needed, term.inputs)
    end
    dropped
end
_loop_without(ex, statements) = ex isa Expr ? Expr(ex.head, Any[_loop_without(arg, statements)
    for arg in ex.args if !_any_of(statement -> statement === arg, statements)]...) : ex
_loop_is_entry(ex) = Meta.isexpr(ex, :call, 3) &&
    _exact_equal(ex.args[1], GlobalRef(@__MODULE__, :_loop_read))
_loop_is_read(step::_LoopStep, ex) = _loop_is_entry(ex) ||
    ex isa Symbol && any(term -> term.name === ex, step.terms)

# The names that `ex` may read: all that it spells but the labels of keyword arguments.
function _loop_reads!(names::Set{Symbol}, ex)
    ex isa Symbol && push!(names, ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return names
    foreach(arg -> _loop_reads!(names, arg), ex.head === :kw ? ex.args[2:2] : ex.args)
    names
end

# `(ex,)` where every condition of `items` holds as it was taken, else `nothing`. The names
# that nothing reads are left out, and each value of a name that a later one replaces.
function _loop_nest(items::Vector{_LoopItem}, @nospecialize(ex))
    reads = _loop_reads!(Set{Symbol}(), ex)
    ex = Expr(:tuple, ex)
    for item in Iterators.reverse(items)
        if item.kind === :condition
            _loop_reads!(reads, item.ex)
            ex = item.taken ? Expr(:if, item.ex, ex, nothing) : Expr(:if, item.ex, nothing, ex)
        elseif item.kind === :name && item.name in reads && item.ex !== item.name
            # What stands before this statement gives the name another value, which only the
            # statement itself or a condition above it may still read.
            _loop_reads!(delete!(reads, item.name), item.ex)
            ex = Expr(:block, Expr(:(=), item.name, item.ex), ex)
        end
    end
    ex
end

_loop_refused(step::_LoopStep, path) = _untyped((step.recipe.id, :loop, Tuple(path))) in step.refused
_loop_named_only(items) = filter(item -> item.kind !== :condition, items)
_loop_body(step::_LoopStep, at::_LoopPlace, items, @nospecialize(ex)) =
    _loop_canonical(step, at.index, _loop_nest(items, ex))
_loop_reads_index((body, index)) = index in _loop_reads!(Set{Symbol}(), body)
# Whether `ex` reads the index, itself or by a name.
_loop_indexed(step::_LoopStep, at::_LoopPlace, items, @nospecialize(ex)) =
    _loop_reads_index(_loop_body(step, at, _loop_named_only(items), ex))
# The conditions of `items`, each with the names that it reads, and whether it reads the index.
function _loop_conditions(step::_LoopStep, at::_LoopPlace, items)
    conditions, indexed = Any[], false
    for (i, item) in enumerate(items)
        item.kind === :condition || continue
        body = _loop_body(step, at, _loop_named_only(items[1:(i - 1)]), item.ex)
        indexed |= _loop_reads_index(body)
        push!(conditions, (first(body), item.taken))
    end
    conditions, indexed
end
_loop_all_in(these, those) =
    all(a -> _any_of(b -> last(a) === last(b) && _exact_equal(first(a), first(b)), those), these)

# The step of the term `ex`, and the expression that reads its result in the loop:
# `nothing` if it stays, because a binding refused it.
function _loop_term!(step::_LoopStep, at::_LoopPlace, items::Vector{_LoopItem}, @nospecialize(ex),
                     path::Vector{Int})
    value = _loop_body(step, at, _loop_named_only(items), ex)
    indexed = _loop_reads_index(value)
    asked, asks_index = _loop_conditions(step, at, items)
    front, _ = _loop_conditions(step, at, at.front)
    # A number that neither reads the index nor stands below a condition that does needs no
    # range. It asks the conditions in front of the loop itself.
    range = indexed || asks_index ? at.range : nothing
    conditions = range === nothing ? Any[front; asked] : asked
    for known in step.known
        # `1` and `1.0` are two terms: a function may give another number for each.
        _exact_equal(known.value, first(value)) &&
            (known.range === nothing || _exact_equal(known.range, at.range)) || continue
        above = known.range === nothing ? Any[front; asked] : asked
        _loop_all_in(known.conditions, above) || continue
        # An array is read where all its conditions hold, also below further ones.
        known.name === nothing || return _loop_read_expr(known.name, at, indexed)
        _loop_all_in(above, known.conditions) && return nothing
    end
    body, index = _loop_body(step, at, range === nothing ? _LoopItem[at.front; items] : items, ex)
    reads = _loop_reads!(Set{Symbol}(), body)
    range === nothing || _loop_reads!(reads, range)
    earlier = Symbol[term.name for term in step.terms]
    inputs = filter(in(reads), Symbol[step.names; earlier])
    name = nothing
    # Binding runs the step, so every input of it is bound, or the array of an earlier term.
    if !isempty(inputs) && all(name -> name in step.data || name in earlier, inputs) &&
       !_loop_refused(step, path)
        token = kernel_sourceop_token(step.recipe.op)
        suffix = Symbol(:_loop_term, length(step.terms) + 1)
        ports = range === nothing ? inputs : Symbol[index; inputs]
        term = _partial_source_op(token, suffix, ports, body, step.mod)
        rows = range === nothing ? nothing :
            _partial_source_op(token, Symbol(suffix, :_range), inputs, range, step.mod)
        if term !== nothing && (rows === nothing) == (range === nothing)
            name = _kernel_fresh_local!(step.spelled, Symbol(:loop_term, length(step.terms) + 1))
            op = indexed || range === nothing ? _LoopTerm(rows, term) : _LoopFirst(rows, term)
            push!(step.terms, (; name, inputs, key = (step.recipe.id, :loop, Tuple(path)), op))
        end
    end
    push!(step.known, (; value = first(value), range, conditions, name))
    name === nothing ? nothing : _loop_read_expr(name, at, indexed)
end
_loop_read_expr(name, at, indexed) = indexed ?
    Expr(:call, GlobalRef(@__MODULE__, :_loop_read), name, at.index) : name

# `body` with the index and the names it assigns called by their order, so that the same
# term is one step in two loops that name them differently, and with each name held to a
# number (`_loop_name_value`).
function _loop_canonical(step, index::Union{Nothing,Symbol}, body)
    taken = copy(step.spelled)
    names = Dict{Symbol,Symbol}()
    index === nothing || (names[index] = _kernel_fresh_local!(taken, :loop_index))
    function collect!(ex)
        ex isa Expr || return
        if ex.head === :(=)
            name = ex.args[1]
            name isa Symbol && get!(names, name) do
                _kernel_fresh_local!(taken, Symbol(:loop_name, length(names)))
            end
        end
        foreach(collect!, ex.args)
    end
    collect!(body)
    function rename(ex)
        ex isa Symbol && return get(names, ex, ex)
        ex isa Expr || return ex
        ex.head in (:quote, :inert) && return ex
        # The label of a keyword argument is no name of the loop: `f(; a)` is `f(; a = a)`.
        ex.head === :kw && return Expr(:kw, ex.args[1], rename(ex.args[2]))
        ex.head === :(=) && return Expr(:(=), rename(ex.args[1]),
            Expr(:call, GlobalRef(@__MODULE__, :_loop_name_value), rename(ex.args[2])))
        ex.head === :parameters && return Expr(:parameters, Any[
            arg isa Symbol ? Expr(:kw, arg, rename(arg)) : rename(arg) for arg in ex.args]...)
        Expr(ex.head, Any[rename(arg) for arg in ex.args if !(arg isa LineNumberNode)]...)
    end
    rename(body), index === nothing ? nothing : names[index]
end
