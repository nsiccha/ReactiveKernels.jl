# One compiled function for plates that run the same code.
#
# A compiled program's type carries a hash of its body and the names of its
# parameters, and so does the type of each source operation a loop receives as
# an operand. A plate loop spelled with the names of its model's values was
# therefore a function of its own for every plate: four plates of one shape
# compiled four loops (snag `equal-plate-loop-7c5c7430`: six loops of a joint
# model, equal up to names, took 23.6 of its 54.7 s of compilation).
#
# The names go before the body is compiled (`_shared_names`) and before a
# source operation enters the table a loop's operands are read from
# (`_shared_operands`). What a reader sees keeps its names: `code_expr`, the
# plan and its recipes hold the original program and operations, and a
# statement's scope in profiles and stack traces (`_source_markers`,
# ad_cost.jl) keeps the name of the value it computes. Two loops whose cells
# name their own values differently are therefore still two functions.

# Program parameters other code finds by name.
const _SHARED_NAMES_KEPT = (_CONSTANTS_ARG, _CALLABLES_ARG, _CACHES_ARG, _CACHE_APPLY_ARG)

"""
    _shared_names(ast; result = nothing) -> Expr

The function expression `ast` with its parameters and locals named by position,
so that programs equal up to names compile to one function. A local whose
statement has a scope of its own keeps the scope's name, without the position
of the recipe it came from (`#op3`), and an argument bound for an embedded
kernel is numbered instead of carrying the kernel's port name.

`result` is the argument a plate loop fills. The statement that calls the loop
has a scope of that array's name (`_plate_call_label`), and a profile gives the
code of a program without a scope to the statement that calls it
(`_sample_info`). So the loop's own stores get no scope, and the name stays out
of the loop.
"""
function _shared_names(ast::Expr; result::Union{Symbol,Nothing} = nothing)
    signature, body = ast.args
    scoped = _scoped_names!(Set{Symbol}(), _insert_source_markers(body))
    names = Dict{Symbol,Any}()
    arguments = Dict{Symbol,Int}()
    # `_canonical_locals` numbers the generated names in order of occurrence.
    fresh(name, role) = gensym(name === result ? Symbol(_UNSCOPED_RESULT) :
        name in scoped ? _shared_scope_name(name, arguments) : role)
    for parameter in signature.args
        name = _program_parameter(parameter)
        name === nothing && return ast
        name in _SHARED_NAMES_KEPT || (names[name] = fresh(name, :argument))
    end
    locals = _local_symbols!(Set{Symbol}(), body)
    # In order of occurrence, which numbers the embedded arguments.
    for name in _program_symbols!(Symbol[], Set{Symbol}(), body)
        name in locals && !haskey(names, name) || continue
        names[name] = fresh(name, :local)
    end
    Expr(ast.head, _rewrite_embedded(signature, names, 0), _rewrite_embedded(body, names, 0))
end

# A plate program's function under `_shared_names`. A loop that returns nothing
# and stores into one argument fills it.
function _shared_plate_ast(program::_PlateProgram)
    signature, body = program.ast.args
    result = nothing
    if Meta.isexpr(body, :block) && !isempty(body.args) && last(body.args) === nothing
        scoped = _scoped_names!(Set{Symbol}(), _insert_source_markers(body))
        filled = Symbol[]
        for parameter in (signature::Expr).args
            name = _program_parameter(parameter)
            name isa Symbol && name in scoped && push!(filled, name)
        end
        length(filled) == 1 && _names_value(only(filled)) && (result = only(filled))
    end
    _shared_names(program.ast; result)
end
# A table or an entry of one (`_program_slot_arguments`) names no value.
_names_value(name::Symbol) =
    !(name in _SHARED_NAMES_KEPT) && !startswith(String(name), "##plate_cache#")

# The scope name of a statement that calls a compiled plate loop for what it
# stores: the name of the array the loop fills, or `nothing`.
Base.@nospecializeinfer function _plate_call_label(@nospecialize(call::_PlateCall), operands)
    program = _native_generated_function(getfield(call, :program))
    names = (typeof(program)::DataType).parameters[1]
    names isa Tuple || return nothing
    index = findfirst(name -> occursin(_UNSCOPED_RESULT, String(name)), collect(Symbol, names))
    index === nothing ? nothing : _source_marker_name(operands[index])
end

# The name of a scoped local: its scope's (`_source_marker_label`) up to what
# names the plate rather than the statement.
const _EMBEDDED_ARGUMENT = "embedded_argument_"
function _shared_scope_name(name::Symbol, arguments::Dict{Symbol,Int})
    label = _source_marker_label(name)
    label === nothing && return :local
    label = replace(label, r"#op\d+" => "")
    port = findlast(_EMBEDDED_ARGUMENT, label)
    port === nothing && return Symbol(label)
    Symbol(SubString(label, 1, last(port)), get!(() -> length(arguments) + 1, arguments, name))
end

# The names whose assignment `_insert_source_markers` gave a scope in `node`.
function _scoped_names!(found::Set{Symbol}, node)
    node isa Expr && node.head !== :quote || return found
    if node.head === :block
        for index in eachindex(node.args)
            scoped = _scoped_statement(node.args, index)
            scoped === nothing || _scoped_target!(found, first(scoped))
        end
    end
    foreach(arg -> _scoped_names!(found, arg), node.args)
    found
end
_scoped_target!(found::Set{Symbol}, statement::Expr) =
    statement.head in (:local, :global) ? _scoped_target!(found, only(statement.args)) :
    _scoped_root!(found, statement.args[1])
_scoped_root!(found::Set{Symbol}, target) = found
_scoped_root!(found::Set{Symbol}, target::Symbol) = push!(found, target)
function _scoped_root!(found::Set{Symbol}, target::Expr)
    target.head in (:(::), :ref, :.) && return _scoped_root!(found, target.args[1])
    target.head === :tuple && foreach(arg -> _scoped_root!(found, arg), target.args)
    found
end

# The positions of the callables table `ast` hands to its plate programs.
_program_operands!(found::Set{Int}, node) = found
function _program_operands!(found::Set{Int}, node::Expr)
    node.head === :quote && return found
    if node.head === :call && first(node.args) isa _PlateProgram
        for operand in @view node.args[2:end]
            slot = _callable_slot(operand)
            slot === nothing || push!(found, slot)
        end
    end
    foreach(arg -> _program_operands!(found, arg), node.args)
    found
end

"""
    _shared_operands(ast, ops::Tuple) -> Tuple

The callables table `ops` of the body `ast` with each source operation that a
plate program receives named by position (`_shared_source`).
"""
Base.@nospecializeinfer function _shared_operands(ast::Expr, @nospecialize(ops::Tuple))
    operands = _program_operands!(Set{Int}(), ast.args[2])
    isempty(operands) && return ops
    entries = Any[getfield(ops, i) for i in 1:nfields(ops)]
    for i in operands
        entries[i] = _shared_source(entries[i])
    end
    (entries...,)
end

# `f` with its arguments named by position: the same code over the same captured
# values, of a type that names none of them. A branch and a reduction keep the
# parts a body reads and drop the graphs that only lowering reads; a split
# expression is what its call runs. An operation Julia compiles itself (a
# native closure, a plain function) is returned as it is, and so is one whose
# whole call is such an operation, so a twin is recognized by its call.
Base.@nospecializeinfer _shared_source(@nospecialize(f)) = f
Base.@nospecializeinfer function _shared_source(@nospecialize(f::_KernelSource))
    companion = getfield(f, :companion)
    companion === nothing || _is_shared_source(f) && return f
    program = companion === nothing ? nothing : _native_generated_function(companion)
    program isa RuntimeGeneratedFunctions.RuntimeGeneratedFunction || return f
    ast = _program_expression(program)
    Meta.isexpr(ast, (:function, :->), 2) && Meta.isexpr(ast.args[1], :tuple) || return f
    twin = compile(_shared_names(ast))
    captures = _source_captures(f)
    _kernel_new_instance(_KernelSource{typeof(captures),typeof(twin),Nothing},
                         (captures, twin, nothing))::_KernelSource
end
Base.@nospecializeinfer function _shared_source(@nospecialize(f::_KernelSplit))
    call = _shared_source(getfield(f, :call))
    _is_shared_source(call) ? call : f
end
Base.@nospecializeinfer function _shared_source(@nospecialize(f::Union{_KernelBranch,_KernelReduction}))
    call = _shared_source(getfield(f, :call))
    _is_shared_source(call) || return f
    parts = Any[_shared_source(getfield(f, i)) for i in 2:nfields(f)]
    f isa _KernelBranch && (parts[end-1] = parts[end] = nothing)
    _shared_twin(f, Any[(typeof(f)::DataType).parameters[k] for k in 1:(f isa _KernelBranch ? 3 : 4)],
                 Any[call; parts])
end
Base.@nospecializeinfer function _shared_source(@nospecialize(f::_KernelBranchCall))
    parameters = (typeof(f)::DataType).parameters
    names = _shared_argument_names(length(parameters[4]))
    _shared_twin(f, Any[parameters[1], parameters[2], parameters[3], names],
                 Any[_shared_source(getfield(f, i)) for i in 1:nfields(f)])
end
Base.@nospecializeinfer function _shared_source(@nospecialize(f::_KernelSplitApply))
    split = getfield(f, :split)
    call = _shared_source(getfield(split, :call))
    _is_shared_source(call) || return f
    ports, root, nodes = _kernel_split_spec(split)
    each(@nospecialize(parts::Tuple)) = Tuple(Any[_shared_source(part) for part in parts])
    twin = _KernelSplit(Val((_shared_argument_names(length(ports)), root, nodes)), call,
        each(getfield(split, :wholes)), each(getfield(split, :splits)), _shared_source(getfield(split, :root)))
    _shared_twin(f, Any[(typeof(f)::DataType).parameters[1]], Any[twin])
end

# An operation of `f`'s kind over `fields`: the leading type parameters are
# data, the others the types of the fields that have one.
Base.@nospecializeinfer function _shared_twin(@nospecialize(f), leading::Vector{Any}, fields::Vector{Any})
    wrapper = (typeof(f)::DataType).name.wrapper
    typed = length((typeof(f)::DataType).parameters) - length(leading)
    T = Core.apply_type(wrapper, leading..., Any[typeof(fields[i]) for i in 1:typed]...)
    _kernel_new_instance(T, (fields...,))
end

_shared_argument_name(k::Int) = Symbol("##argument#", k)
_shared_argument_names(n::Int) = Tuple(Symbol[_shared_argument_name(k) for k in 1:n])

# Whether `f` is such a twin: its first argument is named by position (a
# record's is the captured values).
Base.@nospecializeinfer _is_shared_source(@nospecialize(f)) = false
Base.@nospecializeinfer function _is_shared_source(@nospecialize(f::_KernelSource))
    companion = getfield(f, :companion)
    companion === nothing && return false
    names = (typeof(_native_generated_function(companion))::DataType).parameters[1]
    names isa Tuple && !isempty(names) && first(names) === _shared_argument_name(1)
end
Base.@nospecializeinfer _is_shared_source(@nospecialize(f::Union{_KernelBranch,_KernelReduction})) =
    _is_shared_source(getfield(f, :call))
Base.@nospecializeinfer _is_shared_source(@nospecialize(f::_KernelSplitApply)) =
    _is_shared_source(getfield(getfield(f, :split), :call))
Base.@nospecializeinfer _is_shared_source(@nospecialize(f::_KernelBranchCall)) =
    (names = (typeof(f)::DataType).parameters[4]; !isempty(names) && first(names) === _shared_argument_name(1))

# An entry of a kernel's callables table as its recipe holds it: a reader that
# pairs an operation with the recipe's source needs the authored names, which an
# operation named by position lacks.
Base.@nospecializeinfer _authored_entry(@nospecialize(op), @nospecialize(recipe)) =
    _is_shared_source(op) ? _recipe_table_entry(recipe) : op
