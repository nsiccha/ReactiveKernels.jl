# A procedure as ordinary Julia: one function over `(callees, inputs...)` with
# plain locals, loops and branches. Arrays are allocated where a step makes a
# value; only `ReplaceSlice(…; in_place = true)` writes existing storage.

mutable struct _JuliaPrinter
    const procedure::Procedure
    const names::Dict{Symbol,Symbol}
    const positions::IdDict{Callee,Int}
    const callees::Symbol
    temporaries::Int
end

_base(name::Symbol) = GlobalRef(Base, name)
_call(f::Symbol, args...) = Expr(:call, _base(f), args...)
_fail(site::ErrorSite) = _call(:throw, Expr(:call, GlobalRef(Base, nameof(ERROR_KINDS[site.kind])), site.message))
_unless(condition, site::ErrorSite) = Expr(:||, condition, _fail(site))

const _JULIA_KEYWORDS = Set(Symbol.(("baremodule", "begin", "break", "catch", "const", "continue", "do",
    "else", "elseif", "end", "export", "false", "finally", "for", "function", "global", "if", "import",
    "let", "local", "macro", "module", "quote", "return", "struct", "true", "try", "using", "while")))
# A name's spelling as a Julia local: its own where that is a plain
# identifier, else its word characters behind a marker.
function _julia_spelling(name::Symbol)
    text = String(name)
    occursin(r"^[A-Za-z][A-Za-z0-9_]*$", text) && !(name in _JULIA_KEYWORDS) && return name
    Symbol("v_", replace(text, r"[^A-Za-z0-9_]" => "_"))
end
function _julia_names(p::Procedure, reserved)
    names, used = Dict{Symbol,Symbol}(), Set{Symbol}(reserved)
    for v in p.variables
        base = _julia_spelling(v.name)
        candidate, k = base, 1
        while candidate in used
            k += 1
            candidate = Symbol(base, "_", k)
        end
        push!(used, candidate)
        names[v.name] = candidate
    end
    names
end

_name(j::_JuliaPrinter, name::Symbol) = j.names[name]
_temporary!(j::_JuliaPrinter) = Symbol("_t", j.temporaries += 1)
_callee(j::_JuliaPrinter, c::Callee) = Expr(:ref, j.callees, j.positions[c])

# The expression of a value of type `T` with storage of its own.
function _copy_expr(x, @nospecialize(T))
    isbitstype(T) && return x
    T <: AbstractArray && return _call(:copy, x)
    T <: Tuple && return Expr(:tuple, (_copy_expr(Expr(:ref, x, i), fieldtype(T, i)) for i in 1:fieldcount(T))...)
    T <: NamedTuple && return Expr(:tuple, Expr(:parameters, (Expr(:kw, n, _copy_expr(
        Expr(:., x, QuoteNode(n)), fieldtype(T, n))) for n in fieldnames(T))...))
    throw(ProcedureError("cannot copy a value of type ", T))
end

# A value of type `T` to be written before it is read: zero numbers and empty arrays.
function _reserve_expr(@nospecialize(T))
    T <: Union{Bool,Integer,AbstractFloat} && return zero(T)
    T <: Array && return _call(:zeros, eltype(T), (0 for _ in 1:ndims(T))...)
    T <: Tuple && return Expr(:tuple, (_reserve_expr(fieldtype(T, i)) for i in 1:fieldcount(T))...)
    T <: NamedTuple && return Expr(:tuple, Expr(:parameters,
        (Expr(:kw, n, _reserve_expr(fieldtype(T, n))) for n in fieldnames(T))...))
    throw(ProcedureError("cannot reserve a value of type ", T))
end

function _julia_block(j::_JuliaPrinter, block::Block)
    out = Expr(:block)
    for step in block
        _julia!(out.args, j, step)
    end
    out
end

function _julia!(out, j::_JuliaPrinter, s::Call)
    call = Expr(:call, _callee(j, s.callee), (_name(j, n) for n in s.inputs)...)
    target = length(s.outputs) == 1 ? _name(j, only(s.outputs)) :
        Expr(:tuple, (_name(j, n) for n in s.outputs)...)
    push!(out, Expr(:(=), target, call))
end

function _julia!(out, j::_JuliaPrinter, s::Assign)
    if length(s.destinations) == 1
        push!(out, Expr(:(=), _name(j, only(s.destinations)), _name(j, only(s.sources))))
    else
        # Julia evaluates the right-hand tuple before it assigns.
        push!(out, Expr(:(=), Expr(:tuple, (_name(j, n) for n in s.destinations)...),
            Expr(:tuple, (_name(j, n) for n in s.sources)...)))
    end
end

_julia!(out, j::_JuliaPrinter, s::Copy) = push!(out, Expr(:(=), _name(j, s.destination),
    _copy_expr(_name(j, s.source), type_of(j.procedure, s.source))))
_julia!(out, j::_JuliaPrinter, s::Literal) = push!(out, Expr(:(=), _name(j, s.destination),
    convert(type_of(j.procedure, s.destination), s.value)))
_julia!(out, j::_JuliaPrinter, s::Reserve) = push!(out, Expr(:(=), _name(j, s.destination),
    _reserve_expr(type_of(j.procedure, s.destination))))

# The checked position of a slice: the index itself when it counts from one,
# else a temporary.
function _julia_position!(out, j::_JuliaPrinter, s)
    a, position = _name(j, s.array), _name(j, s.index)
    if s.origin != 1
        shifted = s.origin < 1 ? _call(:+, position, 1 - s.origin) : _call(:-, position, s.origin - 1)
        position = _temporary!(j)
        push!(out, Expr(:(=), position, shifted))
    end
    extent = ndims(type_of(j.procedure, s.array)) == 1 ? _call(:length, a) : _call(:size, a, s.dimension)
    push!(out, _unless(Expr(:&&, _call(:<=, 1, position), _call(:<=, position, extent)), SLICE_RANGE))
    position
end
# `a[…, position, …]` with every other axis whole.
_julia_slice(a, position, dimension, rank) =
    Expr(:ref, a, (d == dimension ? position : _base(:(:)) for d in 1:rank)...)

function _julia!(out, j::_JuliaPrinter, s::ReadSlice)
    position = _julia_position!(out, j, s)
    rank = ndims(type_of(j.procedure, s.array))
    push!(out, Expr(:(=), _name(j, s.destination), _julia_slice(_name(j, s.array), position, s.dimension, rank)))
end

function _julia!(out, j::_JuliaPrinter, s::ReplaceSlice)
    position = _julia_position!(out, j, s)
    a, value, d = _name(j, s.array), _name(j, s.value), _name(j, s.destination)
    rank = ndims(type_of(j.procedure, s.array))
    if rank > 1
        fits = rank == 2 ? _call(:(==), _call(:length, value), _call(:size, a, 3 - s.dimension)) :
            Expr(:call, GlobalRef(@__MODULE__, :slice_fits), a, value, Val(s.dimension))
        push!(out, _unless(fits, SLICE_AXES))
    end
    s.in_place || push!(out, Expr(:(=), d, _call(:copy, a)))
    push!(out, Expr(:(=), _julia_slice(d, position, s.dimension, rank), value))
end

function _julia_count!(out, j::_JuliaPrinter, count::Symbol)
    captured = _temporary!(j)
    push!(out, Expr(:(=), captured, _name(j, count)))
    push!(out, _unless(_call(:>=, captured, 0), REPEAT_COUNT))
    captured
end

function _julia!(out, j::_JuliaPrinter, s::Positive)
    captured = _julia_count!(out, j, s.count)
    push!(out, Expr(:(=), _name(j, s.destination), _call(:>, captured, 0)))
end

_julia!(out, j::_JuliaPrinter, s::Check) = push!(out, _unless(_name(j, s.condition), s.site))

function _julia!(out, j::_JuliaPrinter, s::If)
    yes = _julia_block(j, s.yes)
    push!(out, isempty(s.no) ? Expr(:if, _name(j, s.condition), yes) :
        Expr(:if, _name(j, s.condition), yes, _julia_block(j, s.no)))
end

function _julia!(out, j::_JuliaPrinter, s::Repeat)
    captured, pass = _julia_count!(out, j, s.count), _temporary!(j)
    body = _julia_block(j, s.body)
    s.index === nothing || pushfirst!(body.args, Expr(:(=), _name(j, s.index), pass))
    first = convert(type_of(j.procedure, s.count), s.first)
    push!(out, Expr(:for, Expr(:(=), pass, _call(:(:), first, captured)), body))
end

function _julia!(out, j::_JuliaPrinter, s::While)
    body = _julia_block(j, s.test)
    push!(body.args, Expr(:||, _name(j, s.condition), Expr(:break)))
    append!(body.args, _julia_block(j, s.body).args)
    push!(out, Expr(:while, true, body))
end

"""
    julia_function(procedure) -> Expr

The procedure as an anonymous Julia function `(callees, inputs...) -> result`
in ordinary array code. `callees` is the tuple [`callables`](@ref) gives. A
failing check throws the exception of its [`ErrorSite`](@ref).

A name keeps its spelling where that is a Julia identifier. Functions of
`Base` are referenced as such, so a name like `size` shadows nothing.
"""
function julia_function(p::Procedure)
    reserved = (:callees,)
    j = _JuliaPrinter(p, _julia_names(p, reserved),
        IdDict{Callee,Int}(c => i for (i, c) in enumerate(callees(p))), :callees, 0)
    body = _julia_block(j, p.body)
    locals = [_name(j, v.name) for v in p.variables if !(v.name in p.inputs)]
    isempty(locals) || pushfirst!(body.args, Expr(:local, locals...))
    result = length(p.outputs) == 1 ? _name(j, only(p.outputs)) :
        Expr(:tuple, Expr(:parameters, (Expr(:kw, f, _name(j, n)) for (f, n) in zip(p.output_names, p.outputs))...))
    push!(body.args, Expr(:return, result))
    arguments = (Expr(:(::), _name(j, n), type_of(p, n)) for n in p.inputs)
    Expr(:function, Expr(:tuple, j.callees, arguments...), body)
end
