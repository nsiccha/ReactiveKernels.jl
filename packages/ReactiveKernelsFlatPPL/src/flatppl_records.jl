# Inputs with fields. A FlatPPL function takes a record whole, but no FlatPPL
# array holds records, so a generated function for a cell, a step or a term
# takes the fields that it reads, each as an argument of its own.

# A named tuple or an immutable struct. The Julia type is that of the original
# value: it selects methods and meets declared types. The fields are those of
# the value's exported form.
struct Record
    fields::NamedTuple
    julia_type::Type
end
# A vector of such values. The target reads an entry at a literal index only.
struct RecordVector
    entries::Tuple
    julia_type::Type
end
const Group = Union{Record,RecordVector}
# A field that has no FlatPPL form. Only a kernel that reads it is refused.
struct Unreadable
    reason::String
end

"""
    ReactiveKernelsFlatPPL.translate_input(x) = x

The form in which a FlatPPL program reads the input `x`. A package adds a
method for a type it owns whose fields are not what the program should read,
and returns for example a `NamedTuple` of plain arrays:

    ReactiveKernelsFlatPPL.translate_input(g::Neighbours) = padded_tables(g)

`flatppl_source` calls it on every input and on every field below one. Code
that writes the program's data must write the returned value too. The kernel
reads the returned fields by name, so each must equal the property of that
name wherever the original has it. The original value still selects methods
and meets declared types and input checks. Julia, JAX and C++ do not call it.
"""
_flatppl_input(x) = x

is_structured(x) = !is_constant(x) && (x isa NamedTuple || RK._record_struct(typeof(x)))
is_group(x) = x isa Group || is_converted(x)
# A number or array that a package gives for a value of another kind. Julia's
# functions of numbers and arrays have no meaning for the original.
is_converted(x::Term) = isconcretetype(x.julia_type) &&
    (x.n === nothing ? !(x.julia_type <: AbstractArray || x.julia_type === x.element) :
                       !(x.julia_type <: AbstractArray))
is_converted(x::Union{MatrixTerm,DiscreteMatrix}) = isconcretetype(x.julia_type) && !(x.julia_type <: AbstractArray)
is_converted(x) = false
# FlatPPL reserves these four words. Its other names are free as fields.
has_field_name(name) = occursin(r"^[A-Za-z_][A-Za-z0-9_]*\z", String(name)) &&
    !(name in (:in, :true, :false, :all))

function or_unreadable(f)
    try
        f()
    catch e
        e isa ArgumentError && startswith(e.msg, REFUSAL) || rethrow()
        Unreadable(chopprefix(e.msg, REFUSAL))
    end
end

# The parts that a program reads of an input, each as `name => value`: the
# fields of a named tuple or an immutable struct, and `v1`, `v2` and so on for
# the entries of a tuple or of a vector of structs. `nothing` for a value that
# has no parts: a number, an array of them, or a constant. `y` is the exported
# form of the input; the values of its parts are not exported yet.
function input_parts(y)
    is_structured(y) && return Pair{Symbol,Any}[n => getfield(y, n) for n in fieldnames(typeof(y))]
    y isa Tuple && !is_constant(y) ||
        y isa Vector && !isempty(y) && !(eltype(y) <: Union{Real,AbstractArray,Tuple}) &&
            all(z -> is_structured(_flatppl_input(z)), y) || return nothing
    Pair{Symbol,Any}[Symbol(:v, j) => z for (j, z) in enumerate(y)]
end

# Bind an input and what this binding shows about its numbers. `y` is the
# exported form of `x`.
function bind_input!(ctx, code, x, y=_flatppl_input(x); fixed=false)
    is_structured(y) && return Record(bind_fields!(ctx, code, y; fixed), typeof(x))
    parts = input_parts(y)
    if parts !== nothing
        entries = Tuple(bind_input!(ctx, "$code.$name", z; fixed) for (name, z) in parts)
        return x isa Tuple && y isa Tuple ? entries : RecordVector(entries, typeof(x))
    end
    # Cells and steps select methods by the entries, so those must be the same.
    x === y || !(x isa AbstractArray) || y isa AbstractArray && eltype(x) === eltype(y) && size(x) == size(y) ||
        unsupported("ReactiveKernelsFlatPPL.translate_input returned a $(typeof(y)) for a $(typeof(x)) with other entries")
    param = typed(input(code, y), typeof(x))
    y isa Vector{Int} && (ctx.indices[param] = y)
    y isa Matrix{Int} && (ctx.indices[param.values] = vec(y))
    y isa Union{Bool,Vector{Bool},BitVector} && know!(ctx, param, y)
    y isa Vector{Vector{Float64}} && (ctx.lengths[param] = length.(y))
    # Record fields have their own names. Reading a record's integer
    # need not read a trial value held elsewhere in the same record.
    if !fixed && y isa Union{Float64,VecOrMat{Float64},Vector{Vector{Float64}}}
        push!(ctx.trial_ports, code)
    end
    fixed && y isa Union{Float64,Vector{Float64}} && know!(ctx, param, y)
    param
end
function bind_fields!(ctx, code, y; fixed)
    names = fieldnames(typeof(y))
    # Code reads properties. A type can compute them from its fields.
    own = y isa NamedTuple ? nothing : RK._record_method(getproperty, Any[typeof(y), Symbol])
    NamedTuple{names}(map(names) do name
        own === nothing || own.library || return Unreadable(
            "its type defines getproperty. Return its properties from ReactiveKernelsFlatPPL.translate_input")
        has_field_name(name) || return Unreadable("FlatPPL cannot spell this name. " *
            "Return another one from ReactiveKernelsFlatPPL.translate_input")
        or_unreadable(() -> bind_input!(ctx, "$code.$name", getfield(y, name); fixed))
    end)
end
# The type of the original value also selects methods inside a generated function.
typed(x::Term, T) = Term(x.code, x.element, x.n, x.bounds, x.mapped, T)
typed(x::MatrixTerm, T) = MatrixTerm(x.code, x.rows, x.cols, T, x.packed)
typed(x::DiscreteMatrix, T) = DiscreteMatrix(x.code, x.rows, x.cols, T, x.values)
typed(x, T) = x

holds_integer(x::Term) = x.element === Int && x.n === nothing
holds_integer(x::Record) = any(holds_integer, values(x.fields))
holds_integer(x::RecordVector) = any(holds_integer, x.entries)
holds_integer(x::Tuple) = any(holds_integer, x)
holds_integer(x) = false

function read_field(x::NamedTuple, name)
    haskey(x, name) || unsupported("unknown record field $name")
    x[name]
end
function read_field(x::Record, name)
    haskey(x.fields, name) || unsupported("no field $name in the FlatPPL form of a $(x.julia_type)")
    y = x.fields[name]
    y isa Unreadable && unsupported("field $name of a $(x.julia_type): $(y.reason)")
    y
end
# The fields of a value that its type fixes are fixed too, such as functions.
function read_field(x::Constant, name)
    hasproperty(x.value, name) || unsupported("unknown record field $name")
    y = getproperty(x.value, name)
    y isa Union{Function,Type} ? y : is_constant(y) ? Constant(y) : unsupported("field $name of $(x.value)")
end
read_field(x, name) = unsupported(is_converted(x) ?
    "field $name of a $(x.julia_type), whose FlatPPL form has no fields" : "field $name of an operand without fields")

# The value of a name, of a field of one, or of an entry of a vector of structs.
# Reading it computes nothing, so an arm can do it too. Returns `nothing` for
# any other expression, and for a name that has no value yet.
function named_value(ex, env)
    ex isa Symbol && return get(env, ex, nothing)
    if Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode
        object, name = ex.args[1], ex.args[2].value
    elseif Meta.isexpr(ex, :call, 3) && ex.args[1] in (GlobalRef(Base, :getproperty), QuoteNode(getproperty), getproperty) &&
           ex.args[3] isa QuoteNode
        object, name = ex.args[2], ex.args[3].value
    elseif Meta.isexpr(ex, :ref, 2) && ex.args[2] isa Int
        x = named_value(ex.args[1], env)
        return x isa RecordVector ? gather(x.entries, literal_index(ex.args[2])) : nothing
    else
        return nothing
    end
    x = named_value(object, env)
    x isa Union{Record,NamedTuple,Constant} && name isa Symbol ? read_field(x, name) : nothing
end
# Whether `ex` computes a value or names one of `env`, unlike a global such as Base.pi.
holds_value(ex, env) = ex isa Symbol ? haskey(env, ex) :
    Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode ? holds_value(ex.args[1], env) : ex isa Expr
literal_index(i) = Term(string(i), Int, nothing, (i, i))

argument_type(x::Group) = x.julia_type
contract_type(x::Group) = x.julia_type
has_contract_type(::Group) = true

# A call with a record operand. Its method reads the fields in place.
function group_call!(ctx, f, args, broadcast)
    broadcast && return group_broadcast!(ctx, f, args)
    # A kernel calls these two of Julia's functions through forms of its own.
    f === RK._native_mul && (f = *)
    f === RK._readonly_gather && (f = getindex)
    x = first(args)
    f === Ref && length(args) == 1 && return x
    f === tuple && return fields(args)
    f isa RK._KernelRecord && return NamedTuple{RK._record_names(f)}(Tuple(args))
    if x isa RecordVector
        n = length(x.entries)
        f === getindex && length(args) == 2 && return gather(x.entries, args[2])
        if length(args) == 1
            (f === first || f === only && n == 1) && return first(x.entries)
            f === last && return last(x.entries)
            f === length && return literal_index(n)
        end
    end
    takes_values(f) || record_method(f, map(argument_type, args)) ||
        unsupported("$f of a $(first(filter(is_group, collect(Any, args))).julia_type)")
    helper!(ctx, f, args)
end
# Whether a program or package wrote the method that Julia selects, as it can
# for its own types also in a function of Julia such as * or getindex.
function record_method(f, types)
    selected = RK._record_method(f, collect(Any, types))
    selected !== nothing && !selected.library
end
# f.(Ref(x), ys) has one call per entry of ys, as a plate has one cell.
function group_broadcast!(ctx, f, args)
    all(x -> is_group(x) || x isa Static || x isa Term && !x.mapped && x.element !== Vector{Float64}, args) &&
        takes_values(f) || unsupported("broadcast of $f with a record beside these operands")
    n = axis(x for x in args if x isa Term)
    y = helper!(ctx, f, map(x -> x isa Term ? mapped(x, true) : x, args))
    y isa Term || unsupported("broadcast of $f, which does not return a number")
    # A field that no entry changes is one number here, or one vector, and not one for each entry.
    n === nothing || y.mapped || unsupported("broadcast of $f, whose value is the same for all entries")
    mapped(y, false)
end
read_index(ctx, x::Group, i) = call!(ctx, getindex, (x, i))
guarded_read(ctx, x::Group, i, active) = call!(ctx, getindex, (x, i))
guarded_read(ctx, x::Group, i, j, active) = unsupported("lazy branch: entry of a $(x.julia_type)")

# The same record with each number or array replaced by `f` of it. A field that
# `f` refuses is unreadable there.
map_fields(f, x::Record) = Record(map(y -> or_unreadable(() -> map_fields(f, y)), x.fields), x.julia_type)
map_fields(f, x::RecordVector) = RecordVector(map_fields(f, x.entries), x.julia_type)
map_fields(f, x::Tuple) = map(y -> map_fields(f, y), x)
map_fields(f, x::Union{Static,Unreadable}) = x
map_fields(f, x) = f(x)

# Name the fields of a record in the data record `data` of a generated function,
# and note each name with the operand it stands for.
function pass_fields!(ctx, inner, passed, x, data, name)
    map_fields(x) do y
        field = "$(name)_$(length(passed) + 1)"
        formal = formal_field(ctx, inner, y, "$data.$field")
        push!(passed, field => y)
        formal
    end
end
formal_field(ctx, inner, x::MatrixTerm, name) = MatrixTerm(name, x.rows, x.cols, x.julia_type, nothing)
function formal_field(ctx, inner, x::Term, name)
    (x.mapped || x.element === Vector{Float64}) && unsupported("a vector of vectors in a scan or sum")
    formal_arg(ctx, inner, x, name)
end
formal_field(ctx, inner, x, name) = unsupported("this kind of array in a scan or sum")
# The fields that a generated function reads, itself or in the definitions that
# it added.
reads(texts, name) = any(text -> occursin(Regex("\\b\\Q$name\\E\\b"), text), texts)
read_fields(passed, data, texts) = filter(p -> reads(texts, "$data.$(first(p))"), passed)
