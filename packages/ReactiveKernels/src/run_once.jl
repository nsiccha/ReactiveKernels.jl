# One evaluation of a program that is not called again: an exemplar run
# (`_ad_exemplar_run!`), the footprints of a kernel's outputs, a listing of a
# model's values. Compiling such a program as one function costs far more than
# running it, and the cost grows faster than its number of steps: listing the
# 714 values of a model of 835 coordinates took 25 s, nearly all of it compile
# time (snag `programs-that-ru-023239d1`).
#
# Julia's interpreter runs the program instead. It runs the methods of a module
# with `compile=min`, and a generated function's method belongs to the module
# that caches its body, so the body is cached in this module. The operations the
# body calls are compiled as always.
#
# The interpreter takes about a microsecond per operation. That is little for
# the steps of a program, but not always for the cells of a loop. The plates are
# functions of their own (`_PlateProgram`), and each loop outside a plate becomes
# one too (`_loops_apart`): it is interpreted for few cells and compiled, as the
# kernel compiles it, for many (`_OncePlate`).
module _RunOnce
using RuntimeGeneratedFunctions: RuntimeGeneratedFunctions
Base.Experimental.@compiler_options compile=min infer=false optimize=0
RuntimeGeneratedFunctions.init(@__MODULE__)
end

const _REPEATING_HEADS = (:for, :while, :generator, :comprehension, :typed_comprehension,
                          :flatten, :->, :function, :do)
_repeats(node) = node isa Expr && node.head !== :quote &&
    (node.head in _REPEATING_HEADS || any(_repeats, node.args))

# `ast` with each loop of its body a `_PlateProgram`, where that keeps every
# name's meaning.
function _loops_apart(ast::Expr)
    _repeats(ast.args[2]) || return ast
    names = _LoopNames(_program_bound!(Set{Symbol}(), ast.args[2]),
                       _scope_names!(Dict{Symbol,Any}(), ast.args[2]), Set{Symbol}(), Set{Symbol}())
    for arg in ast.args[1].args
        name = _program_parameter(arg)
        name === nothing || (get!(names.scope, name, nothing); push!(names.assigned, name))
    end
    body = _mark_loops!(names, ast.args[2], Returns(false))
    _extract_plate_programs(Expr(ast.head, ast.args[1], body); caches = true)
end

# The names a body binds (any other is a global), those of them that belong to
# the body's own scope with their declared types (`_scope_names!`), and those
# assigned and those only declared on the way to a statement.
struct _LoopNames
    locals::Set{Symbol}
    scope::Dict{Symbol,Any}
    assigned::Set{Symbol}
    declared::Set{Symbol}
end
_on_a_branch(names::_LoopNames) =
    _LoopNames(names.locals, names.scope, copy(names.assigned), copy(names.declared))
_occurs(name::Symbol, node) = _program_symbol_counts(node; declarations = false)[name] > 0

# Heads whose arguments keep their loops: closures, and scopes and syntax that
# the walks below do not follow.
const _LOOP_OPAQUE_HEADS = (_LIFT_OPAQUE_HEADS..., :generator, :comprehension)

# The names that `node` assigns or declares in the scope it stands in: each with
# the type it is declared with, `:Any` for `local x`, or `nothing` for a name that
# is only assigned.
function _scope_names!(found::Dict{Symbol,Any}, node)
    node isa Expr || return found
    if node.head === :for || node.head === :while
        # Its header is evaluated in the scope around it.
        header = node.args[1]
        for part in (Meta.isexpr(header, :block) ? header.args : Any[header])
            _scope_names!(found, node.head === :for && Meta.isexpr(part, :(=), 2) ? part.args[2] : part)
        end
        return found
    end
    (node.head === :let || node.head in _LOOP_OPAQUE_HEADS) && return found
    node.head === :(=) && _scope_target!(found, node.args[1], nothing)
    node.head === :local && foreach(arg -> _scope_target!(found, arg, :Any), node.args)
    foreach(arg -> _scope_names!(found, arg), _program_evaluated(node))
    found
end
function _scope_target!(found::Dict{Symbol,Any}, target, type)
    if target isa Symbol
        type === nothing ? get!(found, target, nothing) : (found[target] = type)
    elseif Meta.isexpr(target, :(::), 2)
        _scope_target!(found, target.args[1], target.args[2])
    elseif Meta.isexpr(target, :tuple)
        foreach(arg -> _scope_target!(found, arg, type), target.args)
    elseif Meta.isexpr(target, :(=))
        _scope_target!(found, target.args[1], type)
    end
    nothing
end

# `node` with its loops marked as plate blocks. `later(name)` tells whether a
# statement after `node` reads or assigns `name`.
_mark_loops!(names::_LoopNames, node, later) = node
function _mark_loops!(names::_LoopNames, node::Expr, later)
    if node.head === :for || node.head === :while
        return _mark_loop(names, node, later)
    elseif node.head === :let
        statements = _repeats(node) ? _let_statements!(names, node) : nothing
        return statements === nothing ? node : _mark_loops!(names, statements, later)
    elseif node.head === :if || node.head === :elseif
        rest(name) = any(k -> _occurs(name, node.args[k]), 2:length(node.args)) || later(name)
        condition = _mark_loops!(names, node.args[1], rest)
        arms = Any[]
        reached = _LoopNames[]
        for arm in node.args[2:end]
            push!(reached, _on_a_branch(names))
            push!(arms, _mark_loops!(last(reached), arm, later))
        end
        # Without an `else`, no arm may run.
        length(arms) == 2 && union!(names.assigned, intersect(reached[1].assigned, reached[2].assigned))
        return Expr(node.head, condition, arms...)
    elseif node.head === :(=)
        value = _mark_loops!(names, node.args[2], later)
        _program_bound_target!(names.assigned, node.args[1])
        return Expr(:(=), node.args[1], value)
    elseif node.head === :local
        return Expr(:local, Any[_mark_declaration!(names, arg, later) for arg in node.args]...)
    elseif node.head === :block || _repeats(node) && !(node.head in _LOOP_OPAQUE_HEADS)
        return _mark_arguments!(names, node, later)
    end
    node
end
_mark_declaration!(names::_LoopNames, target, later) = Meta.isexpr(target, :(=)) ?
    _mark_loops!(names, target, later) : (_program_bound_target!(names.declared, target); target)
function _mark_arguments!(names::_LoopNames, node::Expr, later)
    # `end` in an index is the array's: a loop cannot take it along.
    node.head === :ref && any(_kernel_ref_has_endpoint, node.args) && return node
    args = Any[]
    for (i, arg) in enumerate(node.args)
        rest(name) = any(k -> _occurs(name, node.args[k]), i+1:length(node.args)) || later(name)
        # The second operand of `&&` and `||` may not run.
        reached = i == 2 && node.head in (:&&, :||) ? _on_a_branch(names) : names
        # A named tuple's field name is no variable.
        push!(args, node.head === :tuple && _labeled_value(arg) !== arg ?
            Expr(arg.head, arg.args[1], _mark_loops!(reached, arg.args[2], rest)) :
            _mark_loops!(reached, arg, rest))
    end
    Expr(node.head, args...)
end

# A `let` as statements of the scope around it, so that a loop in it shares names
# with these: what the `let` binds gets a new name. Every recipe's source stands
# in one, and a generator's `sum` over a range is one (`_kernel_native_fold_loop`).
# `nothing` where a name may be the `let`'s or the outer one.
function _let_statements!(names::_LoopNames, node::Expr)
    header, body = node.args
    own = Dict{Symbol,Any}()
    statements = Any[]
    known(name) = haskey(own, name) || haskey(names.scope, name)
    for binding in (Meta.isexpr(header, :block) ? header.args : Any[header])
        binding isa LineNumberNode && continue
        Meta.isexpr(binding, :(=), 2) || return nothing
        name = _program_parameter(binding.args[1])
        name === nothing && return nothing
        # The value reads the names around the binding. One that it introduces is
        # the `let`'s in most forms, but not in all.
        all(((new, type),) -> type === nothing && known(new),
            _scope_names!(Dict{Symbol,Any}(), binding.args[2])) || return nothing
        value = _rewrite_embedded(binding.args[2], own, 0)
        own[name] = gensym(name)
        push!(statements, Expr(:(=), _rewrite_embedded(binding.args[1], own, 0), value))
    end
    for (name, type) in _scope_names!(Dict{Symbol,Any}(), body)
        if known(name)
            type === nothing || return nothing
        else
            own[name] = gensym(name)
        end
    end
    block = Expr(:block, statements..., _rewrite_embedded(body, own, 0))
    _scope_names!(names.scope, block)
    _program_bound!(names.locals, block)
    block
end

# `node`, a loop or a part of one, with a new name for each variable that a `for`
# runs over, since it is the loop's own whatever else has its name, and with each
# update of a variable, such as `s += x`, as the assignment it is.
function _loop_variables(node)
    # Two statements: see "An `Expr` is rebuilt" in construction_iteration.jl.
    node isa Expr || return node
    node.head === :quote && return node
    args = Any[_loop_variables(arg) for arg in node.args]
    if node.head in _SCOPE_UPDATES && first(args) isa Symbol
        return Expr(:(=), first(args), Expr(:call, _scope_update_operator(node.head), args...))
    end
    node.head === :for || return Expr(node.head, args...)
    own = Dict{Symbol,Any}()
    header = Any[]
    for spec in (Meta.isexpr(args[1], :block) ? args[1].args : Any[args[1]])
        # What a variable runs over is read before it is bound.
        domain = _rewrite_embedded(spec.args[2], own, 0)
        for name in _program_bound_target!(Set{Symbol}(), spec.args[1])
            own[name] = gensym(name)
        end
        push!(header, Expr(:(=), _rewrite_embedded(spec.args[1], own, 0), domain))
    end
    Expr(:for, Meta.isexpr(args[1], :block) ? Expr(:block, header...) : only(header),
         _rewrite_embedded(args[2], own, 0))
end
# `for outer i` assigns a variable of the scope around the loop.
_runs_over_outer(node) = node isa Expr && node.head !== :quote &&
    (node.head === :outer || any(_runs_over_outer, node.args))

# A function receives and returns the names its loop shares with the rest of the
# body, so they have to be assigned before the loop. Any other name the loop
# binds is its own and gets a new name, since another loop or the other arm of a
# choice may use the same one: one that is not of the scope around the loop, or
# that nothing assigns before the loop and no later statement reads.
function _mark_loop(names::_LoopNames, loop::Expr, later)
    (_traceable_has_return(loop) || _runs_over_outer(loop)) && return loop
    loop = _loop_variables(loop)
    bound = _program_bound!(Set{Symbol}(), loop)
    own = Dict{Symbol,Any}()
    declarations, results = Any[], Any[]
    for name in _program_symbols!(Symbol[], Set{Symbol}(), loop)
        name in names.locals || continue
        if name in names.assigned
            type = name in bound ? get(names.scope, name, nothing) : nothing
            (type === nothing || type === :Any) && continue
            # The function's own variable has the declared type as well.
            own[name] = gensym(name)
            push!(declarations, Expr(:local, Expr(:(=), Expr(:(::), own[name], type), name)))
            push!(results, Expr(:(=), name, own[name]))
            continue
        end
        name in bound || return loop
        haskey(names.scope, name) && (name in names.declared || later(name)) && return loop
        # What the loop runs over is read outside its scope.
        _occurs(name, loop.args[1]) && return loop
        own[name] = gensym(name)
    end
    # A loop is worth `nothing`, the function's call its result.
    Expr(:block, _plate_block(Expr(:block, declarations..., _rewrite_embedded(loop, own, 0),
                                   results...)), nothing)
end

# Interpret `ast`, a function expression whose loops and closures left its body.
function _interpreted(ast::Expr)
    context = @__MODULE__
    native_context = GlobalRef(context, Symbol("@_native_context"))
    ast = _qualified_program(_compilable(ast, context, native_context), context, native_context)
    RuntimeGeneratedFunction(_RunOnce, _RunOnce, ast)
end

# A plate or loop as a program for one evaluation calls it. Compiling one takes
# some tens of milliseconds, in which the interpreter does some ten thousand
# operations. `operations`, called with the plate's operands, estimates how many
# the plate takes. It is `nothing` where the operands do not tell: then the plate
# is compiled.
struct _OncePlate
    compiled::Any
    interpreted::Any
    operations::Any
end
const _ONCE_OPERATIONS = 20_000
Base.@nospecializeinfer (plate::_OncePlate)(@nospecialize(operands...)) =
    plate.operations !== nothing &&
        _run_once(plate.operations, operands...) <= _ONCE_OPERATIONS ?
    _run_once(plate.interpreted, operands...) : plate.compiled(operands...)

function _once_plate(program::_PlateProgram)
    ast = program.ast
    compiled = _PlateCall(compile(ast))
    operations = _loop_operations(ast)
    operations === nothing && return _OncePlate(compiled, nothing, nothing)
    _OncePlate(compiled, _interpreted(ast), _interpreted(operations))
end

# A function of the operands of `ast` that counts the calls its loops make, or
# `nothing` where the operands do not tell: a loop holds another, runs over
# something `ast` computes, or runs under a condition. The count evaluates what
# a loop runs over once more, so that may only read indices (`_reads_indices`).
function _loop_operations(ast::Expr)
    loops = Expr[]
    _single_loops!(loops, ast.args[2]) || return nothing
    locals = _program_bound!(Set{Symbol}(), ast.args[2])
    counts = Any[]
    for loop in loops
        domain = loop.args[1].args[2]
        _reads_indices(domain) || return nothing
        any(in(locals), _program_symbols!(Symbol[], Set{Symbol}(), domain)) && return nothing
        push!(counts, Expr(:call, GlobalRef(Base, :*), 1 + _calls(loop.args[2]),
                           Expr(:call, GlobalRef(@__MODULE__, :_loop_length), domain)))
    end
    Expr(:function, ast.args[1], Expr(:block, Expr(:call, GlobalRef(Base, :+), 0, counts...)))
end
# Whether evaluating `node` only reads the indices of operands: it calls nothing
# of the author's, which may have an effect or take long.
const _INDEX_FUNCTIONS = Any[:, eachindex, axes, size, length, first, last, min, max, +, -,
                             Base.OneTo, CartesianIndices, LinearIndices]
_reads_indices(node) = true
_reads_indices(node::Expr) = node.head === :call ?
    _reads_indices_call(first(node.args)) && all(_reads_indices, @view node.args[2:end]) :
    node.head in (:tuple, :ref) && all(_reads_indices, node.args)
function _reads_indices_call(@nospecialize(f))
    f isa Symbol && (f = GlobalRef(@__MODULE__, f))
    if f isa GlobalRef
        isdefined(f.mod, f.name) || return false
        f = getglobal(f.mod, f.name)
    end
    _identical_in(f, _INDEX_FUNCTIONS) || f isa Function && _parentmodule(f) === @__MODULE__
end
# A `for` only asks for `iterate`. Even with HasLength or HasShape, asking for
# `length` can run user code or throw before the loop gets to its first element.
# Compile unless we can count cheaply, stopping above the interpreter's budget.
_loop_length(domain) = _ONCE_OPERATIONS + 1
_loop_length(domain::Union{Array,BitArray,Tuple,NamedTuple}) =
    min(length(domain), _ONCE_OPERATIONS + 1)
const _OnceInteger = Union{Base.BitInteger,BigInt}
function _loop_length(domain::Union{Base.OneTo{<:_OnceInteger},UnitRange{<:_OnceInteger}})
    isempty(domain) && return 0
    n = length(domain)  # Can wrap to zero or a negative number on a nonempty range.
    0 < n <= _ONCE_OPERATIONS ? Int(n) : _ONCE_OPERATIONS + 1
end
_loop_length(domain::Iterators.ProductIterator) = _loop_product_length(domain.iterators)
_loop_length(domain::Union{CartesianIndices,LinearIndices}) = _loop_product_length(domain.indices)
function _loop_product_length(factors)
    n = 1
    for factor in factors
        # Both factors are bounded before multiplying, even for a lazy product
        # whose full length would overflow.
        n *= _loop_length(factor)
        n > _ONCE_OPERATIONS && return _ONCE_OPERATIONS + 1
    end
    n
end
_calls(node) = node isa Expr && node.head !== :quote ?
    (node.head in (:call, :ref)) + sum(_calls, node.args; init = 0) : 0
# Collect the loops among the statements of `node`; `false` where it repeats
# statements another way.
function _single_loops!(loops::Vector{Expr}, node)
    Meta.isexpr(node, :block) && return all(arg -> _single_loops!(loops, arg), node.args)
    Meta.isexpr(node, :for) || return !_repeats(node)
    push!(loops, node)
    Meta.isexpr(node.args[1], :(=)) && !_repeats(node.args[2])
end

# `node` with each call of a `_PlateProgram` one of its `_OncePlate`. The program
# of a comprehension's element is no callee: it runs per element, compiled.
function _once_plates(node)
    # Two statements: see "An `Expr` is rebuilt" in construction_iteration.jl.
    node isa Expr || return node
    node.head === :quote && return node
    args = Any[_once_plates(arg) for arg in node.args]
    node.head === :call && first(args) isa _PlateProgram && (args[1] = _once_plate(first(args)))
    Expr(node.head, args...)
end

# `ast`, as `compile` takes it, as a function for one evaluation, or `nothing`
# where a loop or a closure stays in its body.
function _once_program(ast::Expr)
    ast = _loops_apart(_lift_comprehensions(ast))
    _repeats(ast.args[2]) ? nothing : _interpreted(_once_plates(ast))
end

# Whether this process compiles `f`, a compiled program, when it is first
# called. A package image holds the code of its own programs, and one that is
# being generated keeps the code its calls compile.
_compiles_here(@nospecialize(f)) = f isa RuntimeGeneratedFunction &&
    parentmodule(RuntimeGeneratedFunctions._cache_tag(f)) === (@__MODULE__)

# Enter `program` without its call method, which Julia would compile for it.
Base.@nospecializeinfer _run_once(@nospecialize(program), @nospecialize(args...)) =
    RuntimeGeneratedFunctions.generated_callfunc(program, args...)

"""
    _call_once(kernel::PreparedKernel, args...)

`kernel(args...)`, with the same value and errors, for a kernel that is not
called again: the kernel's body is interpreted, not compiled. Call a freshly
prepared kernel through `Base.invokelatest`, as for `kernel(args...)`.
"""
Base.@nospecializeinfer function _call_once(@nospecialize(kernel::PreparedKernel),
                                            @nospecialize(args...))
    f = getfield(kernel, :f)
    program = _compiles_here(f isa _ArrayFunction ? f.native : f) ?
        _once_program(getfield(kernel, :ast)) : nothing
    program === nothing && return kernel(args...)
    length(args) == length(getfield(kernel, :inputs)) || throw(MethodError(kernel, args))
    S = _exact_signature(kernel)
    S === Nothing || args isa S || _prepared_argument_types_error(kernel, S, args)
    _run_once(program, getfield(kernel, :constants), getfield(kernel, :callables), args...)
end
