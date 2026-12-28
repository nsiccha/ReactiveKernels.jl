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
    names = _LoopNames(_program_bound!(Set{Symbol}(), ast.args[2]), Set{Symbol}(), Set{Symbol}())
    for arg in ast.args[1].args
        name = _program_parameter(arg)
        name === nothing || push!(names.assigned, name)
    end
    body = _mark_loops!(names, ast.args[2], Returns(false))
    _extract_plate_programs(Expr(ast.head, ast.args[1], body); caches = true)
end

# The names a body binds (any other is a global), and those assigned and those
# only declared on the way to a statement.
struct _LoopNames
    locals::Set{Symbol}
    assigned::Set{Symbol}
    declared::Set{Symbol}
end
_occurs(name::Symbol, node) = _program_symbol_counts(node; declarations = false)[name] > 0

# `node` with its loops marked as plate blocks. `later(name)` tells whether a
# statement after `node` reads or assigns `name`.
_mark_loops!(names::_LoopNames, node, later) = node
function _mark_loops!(names::_LoopNames, node::Expr, later)
    if node.head === :for || node.head === :while
        return _mark_loop(names, node, later)
    elseif node.head === :block
        rest(i) = name -> any(k -> _occurs(name, node.args[k]), i+1:length(node.args)) || later(name)
        return Expr(:block, Any[_mark_loops!(names, arg, rest(i)) for (i, arg) in enumerate(node.args)]...)
    elseif node.head === :if || node.head === :elseif
        arms = Any[]
        reached = _LoopNames[]
        for arm in node.args[2:end]
            push!(reached, _LoopNames(names.locals, copy(names.assigned), copy(names.declared)))
            push!(arms, _mark_loops!(last(reached), arm, later))
        end
        # Without an `else`, no arm may run.
        length(arms) == 2 && union!(names.assigned, intersect(reached[1].assigned, reached[2].assigned))
        return Expr(node.head, node.args[1], arms...)
    elseif node.head === :(=)
        value = _mark_loops!(names, node.args[2], later)
        _program_bound_target!(names.assigned, node.args[1])
        return Expr(:(=), node.args[1], value)
    elseif node.head === :local
        for arg in node.args
            _program_bound_target!(Meta.isexpr(arg, :(=)) ? names.assigned : names.declared, arg)
        end
    end
    node
end

# A function receives and returns the names its loop shares with the rest of the
# body, so they have to be assigned before the loop. One that is not, and that
# no later statement reads, is the loop's own: it gets a new name, since another
# loop or the other arm of a choice may use the same one.
function _mark_loop(names::_LoopNames, loop::Expr, later)
    _traceable_has_return(loop) && return loop
    bound = _program_bound!(Set{Symbol}(), loop)
    own = Dict{Symbol,Any}()
    for name in _program_symbols!(Symbol[], Set{Symbol}(), loop)
        name in names.locals && !(name in names.assigned) || continue
        name in bound && !(name in names.declared) && !later(name) || return loop
        own[name] = gensym(name)
    end
    _plate_block(Expr(:block, _rewrite_embedded(loop, own, 0)))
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
# An iterator that does not know its length counts as a long one.
_loop_length(domain) = Base.IteratorSize(domain) isa Union{Base.HasLength,Base.HasShape} ?
    length(domain) : _ONCE_OPERATIONS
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
