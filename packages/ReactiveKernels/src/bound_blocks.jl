# Work on bound data inside a statement that is a block.
#
# `y = let r = q; for _ in 1:n; r = step(r, S); end; r end` is one recipe, and so is a
# whole method (`KernelSpec(::Procedure)`). With `S` bound, what the block computes from `S`
# alone, as `cholesky(Symmetric(S))`, is the same in every pass of the loop and at every
# call. Each such expression becomes a recipe of its own, which preparation runs once, and
# the block reads its value. Only what `_partial_split_recipes` would take out of a plain
# expression is taken out: a call that does more than cheap arithmetic. An `if` keeps the
# work of its arms, unless its condition reads bound data alone (`_take_if_parts!`). A statement
# `y = if n > 0; a = f(q); a * g(n); else … end` is a branch, whose parts are metadata, and an arm
# of several statements has none there. So it is read as a block too (`_bound_block_branch`).
#
# Four things are different from a plain expression:
# - A loop may have no pass, and a statement ahead may throw. The parts are speculative
#   (`_partial_speculate_bound`): one that throws on the bound values stays in the block,
#   which throws if it gets there.
# - The block may write into what it computes. One value now serves all passes and calls, so
#   a part that the block may write into (`_written_arguments`) stays where it is.
# - A name can be assigned again. It stands for data from its assignment to the next one,
#   if the block never writes into its value.
# - The caller may write into what the block gives, so that is no part and no view of one.
#
# A block whose scopes Julia lowers itself (`_kernel_source_native_scope`: one with a macro as
# `@inbounds`, a generator, a local function or a `try`) stays as it is.

_is_block(ex) = Meta.isexpr(ex, (:let, :block)) || _has_loop(ex)
_has_loop(ex) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (ex.head in (:for, :while) || _any_of(_has_loop, ex.args))

# Whether recipe `r` is a branch on bound data alone with an arm of several statements, as
# `gradient_kernel` writes a value and its slopes. It is asked only where the branch could not
# be divided, so beside an arm that was, one of several statements keeps its work. A branch
# with an arm whose plan a block would lose stays a branch (`_branch_plan_stays`). With
# `on_error = :ignore` the operation is not its source, and the branch stays as written
# (`_partial_recorded_branch`).
function _bound_block_branch(r::Recipe, reads::Vector{Bool})
    branch = getfield(r.op, :f)
    branch isa _KernelBranch && _is_source(r.op) || return false
    CI = typeof(branch).parameters[1]
    !isempty(CI) && _all_of(i -> reads[i], CI) && _has_block_arm(r.source) && !_branch_plan_stays(branch)
end
# Whether the plan of an arm of `branch`, at any depth, checks the arguments of a called kernel
# or holds a plate, a scan or an embedded kernel. Nearly every arm that is one expression has a
# plan, as `-q`, so that alone does not count.
Base.@nospecializeinfer function _branch_plan_stays(@nospecialize(branch))
    branch isa _KernelBranch || return false
    for field in (:then_spec, :else_spec)
        spec = getfield(branch, field)
        spec === nothing && continue
        p = _plate_arm_plan(spec)
        isempty(p.checks) && !_branch_spec_has_region(p) || return true
        _any_of(q -> _plate_branch_operation(q.op) && _branch_plan_stays(getfield(q.op, :f)), p.recipes) && return true
    end
    _branch_plan_stays(getfield(branch, :then_arm)) || _branch_plan_stays(getfield(branch, :else_arm))
end
function _has_block_arm(ex)
    ex = _kernel_branch_unwrap(ex)
    Meta.isexpr(ex, (:if, :elseif), 3) && _any_of(arm -> (arm = _kernel_branch_unwrap(arm);
        _is_block(arm) || _has_block_arm(arm)), ex.args[2:3])
end

# The names that `ex` assigns, in any scope of it. `fixed` are those with a declared type,
# which converts the value.
function _assigned_in_block!(names::Set{Symbol}, fixed::Set{Symbol}, ex)
    ex isa Expr || return names
    head, args = ex.head, ex.args
    head in (:quote, :inert) && return names
    if (head === :(=) || _write_updating(head)) && length(args) == 2
        _kernel_assignment_names!(names, args[1])
    elseif head in (:local, :global)
        foreach(a -> _kernel_assignment_names!(names, a), args)
    elseif head === :(::) && length(args) == 2 && args[1] isa Symbol
        push!(fixed, args[1])
    end
    foreach(a -> _assigned_in_block!(names, fixed, a), args)
    names
end
_assigned_names(ex) = _assigned_in_block!(Set{Symbol}(), Set{Symbol}(), ex)
# What leaves an expression, or changes a name, where it is evaluated.
_tied_to_block(ex) = ex isa Expr && (ex.head in (:return, :break, :continue, :(=), :local, :global) || _any_of(_tied_to_block, ex.args))

# The conditions on data alone above a place in the block, outermost first: the input or part
# that holds the answer of each, and whether the place is in the arm where it holds.
const _DataConditions = Vector{Pair{Symbol,Bool}}

# The parts of recipe `r`. `data` maps a name that stands for data alone to the input or part
# that holds its value, or to an expression of those that is no part by itself, as `S * 2.0`:
# it becomes one when a part reads it.
struct _BlockParts
    recipe::Recipe
    mod::Module
    captures::Any
    memo::_StoreMemo
    # The inputs, the names assigned anywhere, and those that are never followed.
    ports::Set{Symbol}
    assigned::Set{Symbol}
    fixed::Set{Symbol}
    refused::Set{Any}
    # The names of the inputs and then of the nodes; the node of each part's expression.
    names::Vector{Symbol}
    nodes::Vector{Any}
    found::Dict{_ExactSource,Vector{Symbol}}
    # Whether an `if` on data alone gives the parts of its arms, the conditions above the
    # place that is read, those above each part, and the conditions above any part that is read.
    arms::Bool
    above::_DataConditions
    conditions::Dict{Symbol,_DataConditions}
    needed::Set{Symbol}
    # By a name of its own, the value of each assignment that a name stands for and that is
    # no part, and the names that took a value. The check for writes reads the block with these
    # names in place of the values.
    values::Dict{Symbol,Any}
    taken::Dict{Symbol,Set{Symbol}}
end

# Whether `ex` computes a value from data alone, which one evaluation can give for all.
function _reads_data(x::_BlockParts, ex, data)
    Meta.isexpr(ex, (:call, :ref, :., Symbol("'"))) && _data_alone(x, ex, data)
end
function _data_alone(x::_BlockParts, ex, data)
    _tied_to_block(ex) && return false
    reads = false
    for n in _kernel_collect_symbols!(Set{Symbol}(), ex)
        n in x.ports || n in x.assigned || continue
        haskey(data, n) || return false
        reads = true
    end
    reads && !_may_store(ex, x.mod, x.captures, x.memo) &&
        !_makes_generator(ex, x.mod, ())
end
# Whether `ex` calls a function that is not Julia's own, or passes one, as `map(f, xs)` and
# `x |> f` do. What it does with its result is not known: one without allocations writes over
# it at its next call, one may give a generator.
function _calls_others(x::_BlockParts, ex)
    _calls_others(x.mod, x.captures, ex) && return true
    read = _kernel_collect_symbols!(Set{Symbol}(), ex)
    _any_of(k -> x.names[k] in read && _brings_function(x.recipe.inputs[k]), eachindex(x.recipe.inputs))
end
# The names of unknown type that `ex` hands to a function of Julia (`_asked_inputs`).
function _asked_names(x::_BlockParts, ex)
    given = _given_names(ex, x.names)
    n = length(x.recipe.inputs)
    Symbol[x.names[k] for k in eachindex(x.names)
        if x.names[k] in given && (k > n || valtype(x.recipe.inputs[k]) === Any)]
end
function _calls_others(mod::Module, captures, ex)
    ex isa Expr || return _calls_out(_source_value(mod, captures, ex))
    ex.head in (:quote, :inert) && return false
    # A field, or `Module.f`.
    Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode &&
        return _calls_out(_source_value(mod, captures, ex)) || _calls_others(mod, captures, ex.args[1])
    callee = Meta.isexpr(ex, :call) || _cell_dotted_call(ex) ? ex.args[1] : nothing
    if callee !== nothing && !(callee isa Symbol && startswith(String(callee), "."))
        f = _source_value(mod, captures, callee)
        (f === nothing || _calls_out(f)) && return true
    end
    # The name of a keyword is no value.
    _any_of(k -> _calls_others(mod, captures, ex.args[k]), (ex.head === :kw ? 2 : 1):length(ex.args))
end
_source_value(mod::Module, captures, ex) =
    ex isa Symbol && haskey(captures, ex) ? getfield(captures, ex) :
    ex isa Union{Symbol,Expr,GlobalRef,QuoteNode} ? _named_callee(mod, ex) : ex
_is_other_function(@nospecialize(f)) = _may_call_others(Core.Typeof(f))
# The same for a function in a program: those of this package, which a rewrite puts there, keep
# nothing, unless they hold another one.
_calls_out(@nospecialize(f)) = _is_other_function(f) &&
    !(f isa Function && @__MODULE__() === _module_root(_parentmodule(f)) && !_any_of(_may_call_others, fieldtypes(typeof(f))))
# Whether the value `v` may be such a function or hold one. A value of unknown type does not
# count here: that is every one that a kernel makes without a declared type, and every input of
# a cell. For those the program asks (`_asked_inputs`).
_brings_function(v::Value) = (T = valtype(v); T !== Any && _may_call_others(T))
# Any object can be a function: a program without allocations is a struct, and so may be the
# function of a package. Numbers, text, names, arrays of those and what Julia's own types
# make of them are none.
function _may_call_others(@nospecialize(T), depth::Int = 0)
    T isa Union && return _may_call_others(T.a, depth) || _may_call_others(T.b, depth)
    T === Union{} && return false
    T isa Type && depth < 8 || return true
    T <: Union{Number,AbstractString,AbstractChar,Symbol,Nothing,Missing,Type,Module} && return false
    T <: AbstractArray && return _may_call_others(eltype(T), depth + 1)
    T isa DataType && isconcretetype(T) && (_julia_function(T) || _numbers_function(T)) || return true
    _any_of(S -> _may_call_others(S, depth + 1), fieldtypes(T))
end
# The functions of these packages are of numbers, and what they give is new.
_numbers_function(@nospecialize(T)) = nameof(_module_root(_parentmodule(T))) in (:LogExpFunctions, :SpecialFunctions)
# The value to keep of such a call: a copy of its own.
_kept_value(x) = _owned_copy(_no_generator(x))
_no_generator(x) = x
_no_generator(x::Random.AbstractRNG) = throw(ArgumentError("a random generator is made where it is used"))
_no_generator(x::Union{Tuple,NamedTuple}) = (foreach(_no_generator, x); x)
struct _NoGeneratorOperation{F}
    f::F
end
@inline (op::_NoGeneratorOperation)(args::Vararg{Any,N}) where {N} = _no_generator(op.f(args...))

# `ex` in terms of inputs and parts, or `nothing` where a part that it needs is refused.
function _with_data(x::_BlockParts, ex, data)
    if ex isa Symbol
        value = get(data, ex, ex)
        return value isa Symbol ? value : _new_part!(x, value)
    end
    ex isa Expr || return ex
    ex.head in (:quote, :inert) && return ex
    args = copy(ex.args)
    # The name of a keyword stays.
    for k in (ex.head === :kw ? 2 : 1):length(args)
        value = _with_data(x, args[k], data)
        value === nothing && args[k] !== nothing && return nothing
        args[k] = value
    end
    Expr(ex.head, args...)
end
# The name of the part that computes `source`, an expression of inputs and parts, or `nothing`
# if it is refused. Where a condition excludes a part, binding keeps a placeholder for it. So
# a place reads a part that is there only if the conditions above that part are above the
# place too; another place, as the other arm, gets a part of its own. `read`: whether the block
# reads the part for certain (`_take_if_parts!`).
function _new_part!(x::_BlockParts, source, read::Bool = true)
    name = _found_or_new_part!(x, source)
    read && name !== nothing && union!(x.needed, first.(x.conditions[name]))
    name
end
function _found_or_new_part!(x::_BlockParts, source)
    exact = _ExactSource(source)
    for name in get(x.found, exact, ())
        above = x.conditions[name]
        length(above) <= length(x.above) && above == x.above[1:length(above)] && return name
    end
    key = _part_key(x, source)
    _untyped(key) in x.refused && return nothing
    read = _kernel_collect_symbols!(Set{Symbol}(), source)
    inputs = Int[i for i in eachindex(x.names) if x.names[i] in read]
    captures = NamedTuple{_tuple(n for n in keys(x.captures) if (n::Symbol) in read)}(x.captures)
    asked = _asked_names(x, source)
    body = _calls_others(x, source) ? Expr(:call, GlobalRef(@__MODULE__, :_kept_value), source) :
        isempty(asked) ? source : Expr(:call, GlobalRef(@__MODULE__, :_owned_copy_beside), source, asked...)
    op = _partial_source_op(kernel_sourceop_token(x.recipe.op), Symbol(:_block, length(x.nodes) + 1),
        x.names[inputs], body, x.mod; captures)::_KernelSourceOp
    push!(x.nodes, (; inputs, native = getfield(op, :f), source = body, key,
        guards = Any[(; inputs = [findfirst(==(n), x.names)::Int], condition = identity, taken) for (n, taken) in x.above]))
    name = _fresh_name(x, _kernel_split_placeholder, length(x.names) + 1)
    push!(x.names, name)
    x.conditions[name] = copy(x.above)
    push!(get!(Vector{Symbol}, x.found, exact), name)
    name
end
# Undo the last part, of `source`, that nothing reads.
function _drop_last_part!(x::_BlockParts, source)
    pop!(x.nodes)
    pop!(x.found[_ExactSource(source)])
    delete!(x.conditions, pop!(x.names))
end
function _fresh_name(x::_BlockParts, spelled, k)
    while spelled(k) in x.names || spelled(k) in x.assigned
        k += 1
    end
    spelled(k)
end
# The same for the same expression of the inputs below the same conditions, however the parts
# are numbered.
function _part_key(x::_BlockParts, source)
    h = zero(UInt)
    for (name, taken) in x.above
        h = hash(taken, _exact_hash(_numbered(x, name), h))
    end
    (x.recipe.id, :block, _exact_hash(_numbered(x, source), h))
end
function _numbered(x::_BlockParts, ex)
    ex isa Expr && return Expr(ex.head, Any[_numbered(x, a) for a in ex.args]...)
    k = ex isa Symbol ? something(findfirst(==(ex), x.names), 0) - length(x.recipe.inputs) : 0
    k > 0 ? last(x.nodes[k].key) : ex
end

# Another view of its operand, which costs nothing to make. It stays: a generator that reads it
# in an expression has no constant of such a type.
const _LAZY_CALLS = (:adjoint, :transpose, :Symmetric, :Hermitian, :Diagonal, :LowerTriangular, :UpperTriangular,
    :UnitLowerTriangular, :UnitUpperTriangular, :Bidiagonal, :Tridiagonal, :SymTridiagonal, :view, :reshape, :vec,
    :eachcol, :eachrow, :eachslice, :reinterpret, :PermutedDimsArray, :enumerate, :zip, :eachindex, :axes, :pairs,
    :keys, :values, :Ref, :CartesianIndices, :LinearIndices)
_is_lazy(ex) = Meta.isexpr(ex, Symbol("'")) || Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode ||
    Meta.isexpr(ex, :call) && _symbol_in(something(_kernel_split_callee_name(ex.args[1]), :none), _LAZY_CALLS)

# The name of the part that computes `ex`, or `nothing` where it is none.
function _part_name!(x::_BlockParts, ex, data)
    _reads_data(x, ex, data) && !_is_lazy(ex) && !_loop_row_count(ex) || return nothing
    _kernel_split_worthwhile(ex) || _kernel_split_matrix_work(ex) || return nothing
    source = _with_data(x, ex, data)
    source === nothing ? nothing : _new_part!(x, source)
end

# `ex` with its parts replaced by their names, in the positions that a call evaluates.
function _take_parts!(x::_BlockParts, ex, data)
    ex isa Expr || return ex
    name = _part_name!(x, ex, data)
    name === nothing || return name
    children = _kernel_split_children(ex)
    isempty(children) && return ex
    taken = IdDict{Any,Any}(a => _take_parts!(x, a, data) for a in children if a isa Expr)
    _with_children(ex, taken)
end
function _with_children(ex::Expr, taken)
    put(a) = get(taken, a, a)
    _cell_dotted_call(ex) && return Expr(:., ex.args[1], Expr(:tuple, _vector(put, Any, ex.args[2].args)...))
    Expr(ex.head, Any[Meta.isexpr(a, (:(=), :kw), 2) && !haskey(taken, a) ? Expr(a.head, a.args[1], put(a.args[2])) : put(a)
        for a in ex.args]...)
end

# The statement `ex` with its parts taken out. `data` is what the names stand for where `ex`
# starts and, after it, where it ends.
function _take_block_parts!(x::_BlockParts, ex, data)
    ex isa Expr || return ex
    head, args = ex.head, ex.args
    if head === :block
        return Expr(:block, Any[_take_statement_parts!(x, a, data, k == length(args)) for (k, a) in enumerate(args)]...)
    elseif head === :(=) && length(args) == 2 && !Meta.isexpr(args[1], (:call, :where))
        value = (_is_statement(args[2]) ? _take_inner_parts! : _take_value_parts!)(x, args[2], data)
        return Expr(:(=), args[1], _assign_data!(x, data, args[1], args[2], value))
    elseif head === :let && length(args) == 2
        inner = copy(data)
        # `let a` makes a new `a` without a value.
        _each(b -> b isa Symbol && delete!(inner, b), _body_let_bindings(ex))
        taken = Expr(:let, _take_block_parts!(x, args[1], inner), _take_block_parts!(x, args[2], inner))
        _forget!(data, ex)
        return taken
    elseif head in (:for, :while) && length(args) == 2
        # A pass starts with what the one before left.
        _forget!(data, ex)
        ranges = head === :while ? _take_inner_parts!(x, args[1], data) : _take_iterated_parts!(x, args[1], data)
        return Expr(head, ranges, _take_inner_parts!(x, args[2], data))
    elseif head in (:if, :elseif) && !isempty(args)
        return _take_if_parts!(x, ex, data, true)
    elseif head === :local
        _each(a -> a isa Symbol && delete!(data, a), args)
        return Expr(:local, Any[Meta.isexpr(a, :(=), 2) ? _take_block_parts!(x, a, data) : a for a in args]...)
    elseif (_write_updating(head) || _write_dotted(head)) && length(args) == 2
        # `x[i] += v` reads its left side first.
        _forget!(data, args[1])
        value = _take_value_parts!(x, args[2], data)
        _forget!(data, ex)
        return Expr(head, args[1], value)
    end
    _take_value_parts!(x, ex, data)
end
# The same for one expression. What a name stands for that is assigned inside it, as in
# `1 + (a = f(q); a)`, depends on the place: there it stands for nothing.
_take_value_parts!(x::_BlockParts, ex, data) = (_forget!(data, ex); _take_parts!(x, ex, data))
# A call whose value nobody takes, such as a check, stays: its part would never be read.
function _take_statement_parts!(x::_BlockParts, ex, data, last::Bool)
    !last && Meta.isexpr(ex, :if) && return _take_if_parts!(x, ex, data, false)
    (last || _is_statement(ex)) && return _take_block_parts!(x, ex, data)
    _forget!(data, ex)
    ex
end
# An `if`. An arm keeps its own work where the outermost condition reads a live value: the call
# alone knows whether it gets there. Where that condition reads data alone, it is a part itself,
# and binding computes the parts of an arm only if it admits the arm. The block reads the same
# answer, so it only takes an arm that binding admitted, and serves other data too. A condition
# further in that reads data alone joins it, and a live one changes nothing. One that threw at
# binding counts as live. If no part needs the answer, the `if` asks itself, as before. `used`:
# whether anything takes the value.
function _take_if_parts!(x::_BlockParts, ex, data, used::Bool)
    test, before = ex.args[1], copy(data)
    condition = _take_inner_parts!(x, test, data)
    source, count = x.arms ? _data_condition(x, test, condition, before) : nothing, length(x.nodes)
    known = source isa Expr ? _new_part!(x, source, false) : source
    if known === nothing && isempty(x.above)
        _forget!(data, ex)
        return Expr(ex.head, condition, ex.args[2:end]...)
    end
    arms = Any[]
    for (k, arm) in enumerate(@view ex.args[2:end])
        known === nothing || push!(x.above, known => (k == 1))
        push!(arms, _take_arm_parts!(x, arm, copy(data), used))
        known === nothing || pop!(x.above)
    end
    if source isa Expr && known isa Symbol && known in x.needed
        condition = known
        union!(x.needed, first.(x.conditions[known]))
    elseif known !== nothing && source isa Expr && length(x.nodes) > count
        # Not where the condition threw at binding: it has no part then.
        _drop_last_part!(x, source)
    end
    _forget!(data, ex)
    Expr(ex.head, condition, arms...)
end
function _take_arm_parts!(x::_BlockParts, arm, data, used::Bool)
    Meta.isexpr(arm, :elseif) && return _take_if_parts!(x, arm, data, used)
    Meta.isexpr(arm, :block) || return _take_statement_parts!(x, arm, data, used)
    Expr(:block, Any[_take_statement_parts!(x, a, data, used && k == length(arm.args))
        for (k, a) in enumerate(arm.args)]...)
end
# The condition `test` in terms of inputs and parts if it reads data alone, or `nothing`.
# `condition` is `test` with its parts taken out. What a name of the block stands for there
# takes its place, as `n - 1` for `m` in `m = n - 1; if m > 0`. One that cannot be written so
# counts as live.
function _data_condition(x::_BlockParts, test, condition, data)
    test = _kernel_branch_unwrap(test)
    alone = test isa Symbol ? haskey(data, test) :
        Meta.isexpr(test, (:call, :ref, :., Symbol("'"), :comparison, :&&, :||)) && _data_alone(x, test, data)
    alone || return nothing
    source = _expression_of(_kernel_branch_unwrap(condition), data)
    source isa Expr || _symbol_in(source, x.names) ? source : nothing
end
_is_statement(ex) = Meta.isexpr(ex, (:block, :(=), :let, :for, :while, :if, :local)) ||
    ex isa Expr && (_write_updating(ex.head) || _write_dotted(ex.head))
_forget!(data, ex) = foreach(n -> delete!(data, n), _assigned_names(ex))
function _take_inner_parts!(x::_BlockParts, ex, data)
    taken = _take_block_parts!(x, ex, copy(data))
    _forget!(data, ex)
    taken
end
function _take_iterated_parts!(x::_BlockParts, ex, data)
    Meta.isexpr(ex, :block) && return Expr(:block, Any[_take_iterated_parts!(x, a, data) for a in ex.args]...)
    Meta.isexpr(ex, :(=), 2) || return ex
    index, range = ex.args
    # A loop with a table checks the current range against the one it had at binding.
    Meta.isexpr(range, :call) && range.args[1] === GlobalRef(@__MODULE__, :_loop_rows) && return ex
    Expr(:(=), index, _take_parts!(x, range, data))
end
# Note what `lhs` stands for after `lhs = rhs`, whose parts are taken out in `value`.
function _assign_data!(x::_BlockParts, data, lhs, rhs, value)
    known = nothing
    if lhs isa Symbol && !(lhs in x.fixed)
        if value isa Symbol
            is_part = something(findfirst(==(value), x.names), 0) > length(x.recipe.inputs)
            known = is_part ? value : get(data, value, nothing)
        elseif _reads_data(x, rhs, data)
            known = _expression_of(rhs, data)
        end
        if known !== nothing
            value isa Symbol || (value = _named_value!(x, value))
            push!(get!(Set{Symbol}, x.taken, value), lhs)
        end
    end
    foreach(n -> delete!(data, n), _kernel_assignment_names!(Set{Symbol}(), lhs))
    # `x[(a = 2; a)] = v`
    _forget!(data, lhs)
    known === nothing || (data[lhs] = known)
    value
end
function _named_value!(x::_BlockParts, value)
    name = _fresh_name(x, k -> Symbol("__rk_value_", k), length(x.values) + 1)
    x.values[name] = value
    name
end
_with_values(x::_BlockParts, ex) = ex isa Symbol ? get(x.values, ex, ex) :
    ex isa Expr && !isempty(x.values) ? Expr(ex.head, Any[_with_values(x, a) for a in ex.args]...) : ex
# `ex` in terms of inputs and parts, unless it grows long.
function _expression_of(ex, data)
    put(a) = a isa Symbol ? get(data, a, a) : a isa Expr && !(a.head in (:quote, :inert)) ?
        Expr(a.head, a.args[1:(a.head === :kw)]..., _vector(put, Any, @view a.args[(a.head === :kw)+1:end])...) : a
    whole = put(ex)
    _expression_size(whole) <= 200 ? whole : nothing
end
_expression_size(ex) = ex isa Expr ? 1 + sum(_expression_size, ex.args; init = 0) : 1

# Recipe `r`, a block, with its parts that read bound data alone as nodes of their own,
# as `_partial_speculate_recipe` gives those of a branch, or `nothing`.
# With `bound_arms`, also the parts in the arms of an `if` on bound data, whose conditions
# run first.
function _partial_block_recipe(r::Recipe, reads::Vector{Bool}, refused; bound_arms::Bool = false)
    r.op isa _KernelSourceOp && any(reads) || return nothing
    record = getfield(r.op, :f)
    if bound_arms && _bound_block_branch(r, reads)
        record = _source_record(record)
    elseif !_is_block(r.source)
        return nothing
    end
    record isa _KernelSource && _source_native(record) === nothing || return nothing
    names = _recipe_source_names(r)
    length(names) == length(r.inputs) && allunique(names) || return nothing
    mod = _kernel_endpoint_source_module(r.op)
    mod isa Module || return nothing
    whole = _kernel_expand_dots(r.source, mod)
    captures, memo = _source_captures(record), _StoreMemo()
    memo.loose = _any_of(v -> _may_hide_function(valtype(v), 2), _items(r.inputs))
    fixed = Set{Symbol}()
    assigned = _assigned_in_block!(Set{Symbol}(), fixed, whole)
    # A scan can supply a Set with unknown element type. Copy it at run time so
    # additions to iterate(::KeySet) cannot invalidate the whole binding pass.
    count, refused = length(names), _runtime_call(Set{Any}, refused)::Set{Any}
    while true
        x = _BlockParts(r, mod, captures, memo, Set{Symbol}(names), assigned, fixed, refused, copy(names), Any[],
            Dict{_ExactSource,Vector{Symbol}}(), bound_arms, _DataConditions(), Dict{Symbol,_DataConditions}(), Set{Symbol}(),
            Dict{Symbol,Any}(), Dict{Symbol,Set{Symbol}}())
        data = Dict{Symbol,Any}(n => n for (n, bound) in zip(names, reads) if bound && !(n in fixed))
        source = _take_block_parts!(x, whole, data)
        isempty(x.nodes) && return nothing
        # The block writes into these: a part stays, and no name stands for the value.
        known = length(refused) + length(fixed)
        for n in _written_data(x, source)
            k = something(findfirst(==(n), x.names), 0)
            k > count ? push!(refused, _untyped(x.nodes[k-count].key)) : k > 0 && push!(fixed, n)
            union!(fixed, get(x.taken, n, ()))
        end
        length(refused) + length(fixed) > known && continue
        source = _with_values(x, source)
        # The caller may write into what the block gives. Where that may be a part or a view of
        # one, the block gives a copy of an array of numbers, and no part of anything else.
        given = Int[findfirst(==(n), x.names)::Int - count
                    for n in _shared_names(source, x.names, _part_types(r, x), mod, captures, memo)]
        filter!(>(0), given)
        # One from an arm stays there: a copy of the block's value would cost the other arm too.
        inside = filter(k -> !isempty(x.nodes[k].guards), given)
        if !isempty(inside)
            foreach(k -> push!(refused, _untyped(x.nodes[k].key)), inside)
            continue
        end
        if !isempty(given)
            if _numeric_array(_promote_op(r.op, map(valtype, r.inputs)...))
                source = _with_own_value(source)
            else
                foreach(k -> push!(refused, _untyped(x.nodes[k].key)), given)
                continue
            end
        end
        read = _kernel_collect_symbols!(Set{Symbol}(), source)
        positions = Int[i for i in eachindex(x.names) if x.names[i] in read]
        op = _partial_source_op(kernel_sourceop_token(r.op), :_blocked, x.names[positions], source, mod;
            form = kernel_sourceop_form(r.op), captures)
        op === nothing && return nothing
        # With `on_error = :ignore`, `r.op` is a twin without the throws that its source still
        # has, and has no twin itself. So the new operation is the one without them.
        getfield(r.op, :ignored_throws) === nothing && get(task_local_storage(), _INLINE_SOURCES_OFF, false) &&
            (op = getfield(op, :ignored_throws))
        return (; x.nodes, op, source, positions, guards_first = bound_arms)
    end
end
# `source` with a copy of its value.
function _with_own_value(source)
    Meta.isexpr(source, (:block, :let)) || return _owned_argument(source)
    k = something(findlast(a -> !(a isa LineNumberNode), source.args), 0)
    Expr(source.head, source.args[1:k-1]..., _with_own_value(source.args[k]))
end
# The types of the inputs and parts, by inference: an entry of an array of numbers shares
# nothing with it, where one of an unknown value may.
function _part_types(r::Recipe, x::_BlockParts)
    types = Any[valtype(v) for v in r.inputs]
    for node in x.nodes
        T = _promote_op(node.native, types[node.inputs]...)
        push!(types, T === Union{} ? Any : T)
    end
    types
end
# The inputs, parts and named values that `source` may write into.
function _written_data(x::_BlockParts, source)
    _may_store(source, x.mod, x.captures, x.memo) || x.memo.loose || return Symbol[]
    names = Symbol[x.names; sort!(collect(keys(x.values)))]
    _written_arguments(source, names, x.mod, x.captures, x.memo)
end

# --- the step of a scan ---------------------------------------------------------

# A scan's step as the recipes of the plan around it see it: `p` with what each step
# computes from bound data alone in recipes of its own ahead of the scan, which reads
# their values as shared operands. The step already has its shared work in recipes of
# their own (`_scan_split_shared`), which a call runs once; here preparation runs them,
# once for the data. They are speculative, as those of a block: a scan without a step
# evaluates none of them, so one that throws on the bound values goes back into the step.
# Their refusal keys join `speculative`. In the cell of a plate, `readable` gets the
# recipes made here, and what reads the cell's own data runs once for each cell.
function _partial_scan_recipes(p::Plan, bound::Set{ValueId}, refused, speculative, readable = nothing)
    any(r -> r.op isa _AuthoredScanOp, p.recipes) || return p
    g = p.graph
    dataonly = copy(bound)
    recipes = Recipe[]
    copied = nothing
    fresh = _FreshIds(p.recipes)
    for r in p.recipes
        if all(v -> canon_id(g, v.id) in dataonly, r.inputs)
            foreach(v -> push!(dataonly, canon_id(g, v.id)), r.outputs)
            push!(recipes, r)
            continue
        end
        step = r.op isa _AuthoredScanOp ? _partial_scan_step(g, r, dataonly, refused) : nothing
        if step === nothing
            push!(recipes, r)
            continue
        end
        copied === nothing && (copied = _graph_copy(g))
        cid(v) = canon_id(step.inner.graph, v.id)
        available = _dict_from(Dict{ValueId,Value},
            (cid(v) => input for (v, input) in zip(step.inner.have, r.inputs)))
        for q in step.selected
            output = only(q.outputs)
            value = value!(copied, Symbol(first(r.outputs).name, :_step_, output.name), Any)
            # A generator that a step makes stays there: kept, it would go on from call to call.
            part = Recipe(fresh(), Tuple(available[cid(v)] for v in q.inputs), (value,),
                          _calls_others(q) ? _NoGeneratorOperation(q.op) : q.op, q.cost, nothing, false, q.source)
            push!(recipes, part)
            readable === nothing || (readable[part.id] = part)
            speculative[part.id] = step.keys[q.id]
            available[cid(output)] = value
        end
        moved = (available[cid(v)] for v in step.frontier)
        # The `history` vector stays last.
        n = length(r.inputs) - _scan_has_history(r.op)
        scan = Recipe(r.id, (r.inputs[1:n]..., moved..., r.inputs[n+1:end]...), r.outputs,
                      step.op, r.cost, nothing, r.effectful, r.source)
        push!(recipes, scan)
        readable === nothing || (readable[scan.id] = scan)
    end
    copied === nothing && return p
    template = Plan(copied, p.have, p.want, p.recipes, p.producer, p.cost, p.candidates)
    _partial_subplan(template, p.have, p.want, recipes)
end

# Those of `values` whose storage a WANT of `p` may be or hold, through `recipes`.
function _given_values(p::Plan, values, recipes)
    cid(v) = canon_id(p.graph, v.id)
    from = _dict_from(Dict{ValueId,Set{ValueId}}, (cid(v) => Set{ValueId}((cid(v),)) for v in values))
    memo = _StoreMemo()
    for r in recipes
        any(v -> haskey(from, cid(v)), r.inputs) || continue
        found = Set{ValueId}()
        for k in _shared_positions(r, memo)
            union!(found, get(from, cid(r.inputs[k]), ()))
        end
        isempty(found) || foreach(v -> from[cid(v)] = found, r.outputs)
    end
    given = Set{ValueId}()
    foreach(v -> union!(given, get(from, cid(v), ())), p.want)
    given
end

# The entry of a called kernel, `identity` of its result (`_partial_call_marks!`), where the
# arguments are bound data too: it checks them first. The plan around a scan has no check of
# a call in the step. One that throws goes back into the step, as any part does, and the step
# checks there: a scan without a step does not throw.
struct _CheckedEntry{F}
    check::F
end
@inline (op::_CheckedEntry)(result, arguments::Vararg{Any,N}) where {N} =
    (_input_check(op.check, arguments...); result)
_calls_others(op::_CheckedEntry, source) = false
# The calls of `p` that are checked, by their entry. The declared types can prove a call,
# which then has no check.
function _checked_calls(p::Plan)
    g = p.graph
    _dict_from(Dict{ValueId,InputCheck}, (canon_id(g, c.input) => c for c in p.checks
        if c.f isa _AuthoredCallCheck && !_call_check_proven(g, InputCheck[c], 1, Dict(), (true,))))
end
# The recipes that are the entry of such a call ahead of one of its arguments.
function _early_entries(p::Plan, calls)
    isempty(calls) && return Int[]
    id(v) = canon_id(p.graph, v.id)
    last = _dict_from(Dict{ValueId,Int}, (id(v) => k for (k, q) in enumerate(p.recipes) for v in q.outputs))
    Int[q.id for (k, q) in enumerate(p.recipes) if q.op === identity && haskey(calls, id(only(q.outputs))) &&
        _any_of(a -> a isa Value && get(last, id(a), 0) > k, calls[id(only(q.outputs))].args)]
end
# The recipes `prefix` of the plan `p`, which read `data` alone, with such entries of `calls`.
function _checked_entries(p::Plan, prefix::Vector{Recipe}, data::Set{ValueId}, calls)
    isempty(calls) && return prefix
    g = p.graph
    known = copy(data)
    map(prefix) do q
        id = canon_id(g, only(q.outputs).id)
        c = q.op === identity ? get(calls, id, nothing) : nothing
        checked = c !== nothing && _check_given(g, c, known)
        push!(known, id)
        checked || return q
        Recipe(q.id, (q.inputs..., c.args...), q.outputs, _CheckedEntry(_program_check(c.f)),
               q.cost, nothing, false, _NoKernelSource())
    end
end

# The step of the scan `r` without its work on bound data: the recipes to run before it
# (`selected`) with their refusal keys, the values it reads of them (`frontier`) and the
# scan over what is left (`op`). `nothing` where a step has no such work, and for a step
# with a plate, a scan or an embedded kernel, whose lowered body would not pair with
# recipes that are taken apart.
function _partial_scan_step(g, r::Recipe, dataonly, refused)
    op = r.op
    step = op.kernel.plan::Plan
    length(step.have) == length(r.inputs) || return nothing
    any(q -> q.op isa _LoweredOnlyOp || _embedded_kernel(q.op) !== nothing, step.recipes) &&
        return nothing
    data = Set{ValueId}(canon_id(step.graph, step.have[i].id) for i in _scan_shared_parameters(op)
                        if canon_id(g, r.inputs[i].id) in dataonly)
    isempty(data) && return nothing
    # What the step returns, it computes.
    wants = Set{ValueId}(canon_id(step.graph, v.id) for v in step.want)
    kept(q) = q.effectful || length(q.outputs) != 1 || _untyped((:scan_recipe, r.id, q.id)) in refused ||
        canon_id(step.graph, only(q.outputs).id) in wants
    readable = _dict_from(Dict{Int,Any}, (q.id => source for (q, source) in
                                          _zip(step.recipes, op.kernel.lowered_recipes)))
    excluded = Set{Int}(q.id for q in step.recipes if q.effectful || length(q.outputs) != 1)
    inner = _partial_split_recipes(step, data, excluded, readable)
    nodes = _runtime_call(Set, (key[3] for key in refused
        if key isa Tuple && length(key) == 3 && key[1] === :scan_node && key[2] === r.id))::Set
    inner, speculative = _partial_speculate_recipes(inner, data, excluded, readable, nodes; blocks = true)
    union!(excluded, (q.id for q in inner.recipes if kept(q)))
    calls = _checked_calls(inner)
    union!(excluded, _early_entries(inner, calls))
    function divided()
        prefix, residual, owned = _partial_split(inner, data, excluded)
        # A call with an argument of the step's own is checked there.
        _partial_call_marks!(inner, prefix, residual, owned)
        prefix, residual, filter(v -> !(canon_id(inner.graph, v.id) in data),
                                 _partial_constants(inner, owned, residual))
    end
    prefix, residual, frontier = divided()
    # A value whose storage the step's output may hold stays in the step.
    while !isempty(frontier)
        given = _given_values(inner, frontier, residual)
        isempty(given) && break
        for q in prefix
            canon_id(inner.graph, only(q.outputs).id) in given && push!(excluded, q.id)
        end
        prefix, residual, frontier = divided()
    end
    isempty(frontier) && return nothing
    selected = _partial_frontier_prefix(inner, _checked_entries(inner, prefix, data, calls), frontier)
    n, history = length(step.have), _scan_has_history(op)
    have = vcat(inner.have[1:n-history], frontier, inner.have[n-history+1:end])
    kernel = _as_inner_program(_position_cell_kernel, _partial_subplan(inner, have, inner.want, residual), readable)
    K, A, I, H = typeof(op).parameters
    atomic = (filter(<=(n - history), A)..., (n - history .+ eachindex(frontier))...,
              (n + length(frontier) for _ in 1:history)...)
    keys = Dict{Int,Any}(q.id => haskey(speculative, q.id) ? (:scan_node, r.id, speculative[q.id]) :
                                 (:scan_recipe, r.id, q.id) for q in selected)
    (; inner, selected, frontier, keys, op = _AuthoredScanOp{typeof(kernel),atomic,I,H}(kernel))
end
