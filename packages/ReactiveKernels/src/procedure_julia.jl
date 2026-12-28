# A procedure as ordinary Julia: one function over `(callees, inputs...)` with
# plain locals, loops and branches. Arrays are allocated where a step makes a
# value; only `ReplaceSlice(…; in_place = true)` writes existing storage.
# The walk is the shared one (`procedure_statements.jl`); this file is syntax.

"""
    JuliaStatements

The targets that print Julia. They share the fragments of this file, and have
the fields of [`JuliaTarget`](@ref) that these read.
"""
abstract type JuliaStatements <: StatementTarget end

# `callee` gives the expression that names callee number `k`; `reserved` holds
# the identifiers those expressions use. `fail` gives the expression that
# leaves the function at a failure, from its site and number.
struct JuliaTarget{F,G} <: JuliaStatements
    callee::F
    reserved::Vector{Symbol}
    fail::G
end
JuliaTarget(callee = k -> Expr(:ref, :callees, k), reserved = [:callees]; fail = _throw) =
    JuliaTarget(callee, reserved, fail)

_base(name::Symbol) = GlobalRef(Base, name)
_call(f::Symbol, args...) = Expr(:call, _base(f), args...)
_throw(site::ErrorSite, number) = _call(:throw, Expr(:call, GlobalRef(Base, nameof(ERROR_KINDS[site.kind])), site.message))

const _JULIA_KEYWORDS = Set(Symbol.(("baremodule", "begin", "break", "catch", "const", "continue", "do",
    "else", "elseif", "end", "export", "false", "finally", "for", "function", "global", "if", "import",
    "let", "local", "macro", "module", "quote", "return", "struct", "true", "try", "using", "while")))
# A name's own spelling where that is a plain identifier, else its word
# characters behind a marker. Functions of `Base` are referenced as such, so
# a name like `size` shadows nothing.
function spelling(::JuliaStatements, name::Symbol)
    text = String(name)
    occursin(r"^[A-Za-z][A-Za-z0-9_]*$", text) && !(name in _JULIA_KEYWORDS) && return name
    Symbol("v_", replace(text, r"[^A-Za-z0-9_]" => "_"))
end
reserved_names(t::JuliaStatements) = t.reserved

variable(::JuliaStatements, identifier::Symbol, @nospecialize(T)) = identifier
temporary(::JuliaStatements, k::Int, @nospecialize(T)) = Symbol("_t", k)
literal(::JuliaStatements, value) = value
shifted(::JuliaStatements, x, offset::Int) = offset < 0 ? _call(:-, x, -offset) : _call(:+, x, offset)
extent(::JuliaStatements, array, @nospecialize(T), dimension::Int) =
    ndims(T) == 1 ? _call(:length, array) : _call(:size, array, dimension)
within(::JuliaStatements, position, extent) = Expr(:&&, _call(:<=, 1, position), _call(:<=, position, extent))
at_least(::JuliaStatements, x, bound) = _call(:>=, x, bound)
more_than(::JuliaStatements, x, bound) = _call(:>, x, bound)
at_most(::JuliaStatements, x, y) = _call(:<=, x, y)
negated(::JuliaStatements, x) = _call(:!, x)
successor(::JuliaStatements, x, @nospecialize(T)) = _call(:+, x, one(T))
function fits(::JuliaStatements, array, @nospecialize(T), value, dimension::Int)
    ndims(T) == 2 && return _call(:(==), _call(:length, value), _call(:size, array, 3 - dimension))
    tests = Any[_call(:(==), _call(:size, value, d), _call(:size, array, d < dimension ? d : d + 1)) for d in 1:ndims(T)-1]
    # A loop, not `foldr`: FillArrays extends the reduction behind it.
    all_fit = pop!(tests)
    while !isempty(tests)
        all_fit = Expr(:&&, pop!(tests), all_fit)
    end
    all_fit
end
call_of(t::JuliaStatements, position::Int, ::Callee, arguments, number) = Expr(:call, t.callee(position), arguments...)
# `array[…, position, …]` with every other axis whole.
_julia_slice(array, position, dimension, rank) =
    Expr(:ref, array, (d == dimension ? position : _base(:(:)) for d in 1:rank)...)
slice_of(::JuliaStatements, array, @nospecialize(T), dimension::Int, position) =
    _julia_slice(array, position, dimension, ndims(T))

copied(target::JuliaStatements, x, @nospecialize(T)) = copy_code(target, x, T)
copied_array(::JuliaStatements, x) = _call(:copy, x)
function copy_code(target::JuliaStatements, x, @nospecialize(T))
    isbitstype(T) && return x
    T <: AbstractArray && return copied_array(target, x)
    T <: Tuple && return Expr(:tuple, (copy_code(target, Expr(:ref, x, i), fieldtype(T, i)) for i in 1:fieldcount(T))...)
    T <: NamedTuple && return Expr(:tuple, Expr(:parameters, (Expr(:kw, n, copy_code(target,
        Expr(:., x, QuoteNode(n)), fieldtype(T, n))) for n in fieldnames(T))...))
    throw(ProcedureError("cannot copy a value of type ", T))
end

# A value to be written before it is read: zero numbers and empty arrays.
function placeholder(target::JuliaStatements, @nospecialize(T))
    T <: Union{Bool,Integer,AbstractFloat} && return zero(T)
    T <: Array && return eltype(T) <: Union{Bool,Integer,AbstractFloat} ?
        _call(:zeros, eltype(T), (0 for _ in 1:ndims(T))...) :
        Expr(:call, T, _base(:undef), (0 for _ in 1:ndims(T))...)
    T <: Tuple && return Expr(:tuple, (placeholder(target, fieldtype(T, i)) for i in 1:fieldcount(T))...)
    T <: NamedTuple && return Expr(:tuple, Expr(:parameters,
        (Expr(:kw, n, placeholder(target, fieldtype(T, n))) for n in fieldnames(T))...))
    throw(ProcedureError("cannot reserve a value of type ", T))
end

block(::JuliaStatements) = Any[]
assign!(::JuliaStatements, out, destination, value, @nospecialize(T)) = push!(out, Expr(:(=), destination, value))
assign_all!(::JuliaStatements, out, destinations, call, types) =
    push!(out, Expr(:(=), Expr(:tuple, destinations...), call))
check!(t::JuliaStatements, out, condition, site::ErrorSite, number) =
    push!(out, Expr(:||, condition, t.fail(site, number)))
store!(::JuliaStatements, out, array, @nospecialize(T), dimension::Int, position, value, add::Bool) =
    push!(out, Expr(!add ? :(=) : ndims(T) == 1 ? :(+=) : :(.+=), _julia_slice(array, position, dimension, ndims(T)), value))
branch!(::JuliaStatements, out, condition, yes, no) = push!(out, no === nothing ?
    Expr(:if, condition, Expr(:block, yes...)) : Expr(:if, condition, Expr(:block, yes...), Expr(:block, no...)))
marked(::JuliaStatements, condition, mark::Symbol) = Expr(:call, GlobalRef(parentmodule(@__MODULE__), mark), condition)
counted!(::JuliaStatements, out, pass, first, last, @nospecialize(T), body) =
    push!(out, Expr(:for, Expr(:(=), pass, _call(:(:), first, last)), Expr(:block, body...)))
# The test stands at the end of a pass. After a `for` Julia would have to ask
# whether a name that only the body assigns has a value, and no device can fail so.
function counted_once!(t::JuliaStatements, out, pass, first, last, @nospecialize(T), body)
    assign!(t, out, pass, first, T)
    leave_unless!(t, body, more_than(t, last, pass))
    assign!(t, body, pass, successor(t, pass, T), T)
    forever!(t, out, body)
end
forever!(::JuliaStatements, out, body) = push!(out, Expr(:while, true, Expr(:block, body...)))
leave_unless!(::JuliaStatements, body, condition) = push!(body, Expr(:||, condition, Expr(:break)))
function choose!(t::JuliaStatements, out, selector, cases, site::ErrorSite, number)
    chain = t.fail(site, number)
    for k in length(cases):-1:1
        chain = Expr(k == 1 ? :if : :elseif, _call(:(==), selector, k), Expr(:block, cases[k]...), chain)
    end
    push!(out, chain)
end

"""
    julia_function(procedure) -> Expr

The procedure as an anonymous Julia function `(callees, inputs...) -> result`
in ordinary array code. `callees` is the tuple [`callables`](@ref) gives. A
failing check throws the exception of its [`ErrorSite`](@ref).
"""
function julia_function(p::Procedure)
    arguments, body, result = julia_parts(JuliaTarget(), p)
    push!(body, Expr(:return, result))
    Expr(:function, Expr(:tuple, :callees, arguments...), Expr(:block, body...))
end

# The typed arguments, the statements and the result expression.
function julia_parts(target::JuliaStatements, p::Procedure)
    w = statements(target, p)
    locals = [w.names[v.name] for v in p.variables if !(v.name in p.inputs)]
    body = Any[w.body...]
    isempty(locals) || pushfirst!(body, Expr(:local, locals...))
    result = length(p.outputs) == 1 ? w.names[only(p.outputs)] :
        Expr(:tuple, Expr(:parameters, (Expr(:kw, f, w.names[n]) for (f, n) in zip(p.output_names, p.outputs))...))
    Any[Expr(:(::), w.names[n], type_of(p, n)) for n in p.inputs], body, result
end
