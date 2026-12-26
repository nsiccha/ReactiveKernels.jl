# Functions that a helper builds, and dotted calls that give every call the same
# value. FlatPPL has neither, so both are resolved before any text is written.

# A closure, as its method and the operands it captured. RK reads the method as
# a function of those operands and then its arguments.
struct Closure
    method::RK._LoweredClosure
    captured::Tuple
end
Base.print(io::IO, x::Closure) = print(io, called(x.method))
closure_type(::RK._LoweredClosure{T}) where {T} = T
# The name of a function in a message.
called(f) = f
called(f::RK._LoweredClosure) = "the closure $(closure_type(f))"

# `Ref(x)`. Only a dotted call takes one, and gives each of its calls the same x.
struct Shared
    value::Any
end
Base.print(io::IO, x::Shared) = print(io, "Ref(", x.value isa Constant ? x.value.value : x.value, ")")

# A function with some operands fixed: `Some` value, or `nothing` for one that
# the call supplies. So pick.(Ref(Val(:exp)), x) is a dotted call over x alone.
struct Applied
    f::Any
    fixed::Vector{Any}
end
Base.print(io::IO, f::Applied) = print(io, called(f.f))
function supplied(f::Applied, args)
    rest = collect(Any, args)
    Any[x === nothing ? popfirst!(rest) : something(x) for x in f.fixed]
end
helper!(ctx, f::Applied, args) = call!(ctx, f.f, supplied(f, args))

operands(f::Closure, args) = Any[f.captured..., args...]
# Julia calls one closure for every entry, so its captured values are shared.
dotted_operands(f::Closure, args) = Any[map(Shared, f.captured)..., args...]

# A fold over the arguments of a call, whose number the source fixes, and a Ref.
# Returns nothing for any other call. `call` translates the calls of the fold.
function fold_or_share(call, f, args)
    f === Base.afoldl && length(args) > 1 && return foldl((a, b) -> call(first(args), (a, b)), args[2:end])
    f === Ref && length(args) == 1 && !is_group(only(args)) && return Shared(only(args))
    nothing
end
refuse_shared(f, args) = foreach(args) do x
    x isa Shared && unsupported("$x as an argument of $f. Only a dotted call takes a Ref")
end

# What each call of a dotted call gets for an operand. A value that Julia knows
# stays `Shared`, since the operands of a FlatPPL function are numbers.
shared_operand(f, x) = x
function shared_operand(f, x::Shared)
    v = x.value
    v isa Union{Static,Symbol} && return x
    v isa Term && (v.n === nothing || v.mapped) && v.element in (Float64, Int, Bool) ||
        unsupported("a dotted call of $(called(f)) that shares $x. Only a number or a constant can be shared")
    v
end
function shared_call!(ctx, f, args)
    args = Any[shared_operand(f, x) for x in args]
    fixed = Any[x isa Shared ? Some(x.value) : nothing for x in args]
    all(isnothing, fixed) && return call!(ctx, f, args; broadcast=true)
    # Without another operand, Julia makes one call.
    any(isnothing, fixed) || return call!(ctx, f, something.(fixed))
    call!(ctx, Applied(f, fixed), filter(x -> !(x isa Shared), args); broadcast=true)
end

# The closure that `Expr(:new, T, captured...)` in lowered code builds. `read`
# translates one operand.
function closure(ex, read)
    T = closure_type(first(ex.args), read)
    captured = Tuple(read(x) for x in ex.args[2:end])
    T isa DataType && T <: Function && fieldcount(T) == length(captured) ||
        unsupported("a helper that builds a $T field by field")
    isempty(captured) ? T.instance : Closure(RK._LoweredClosure{T}(), captured)
end
# Its type depends on the types it captures and on the parameters of the helper.
function closure_type(ex, read)
    Meta.isexpr(ex, :call) && first(ex.args) === Core.apply_type || return ex
    Core.apply_type(map(p -> closure_parameter(p, read), ex.args[2:end])...)
end
closure_parameter(p, read) = p
closure_parameter(p::QuoteNode, read) = p.value
closure_parameter(p::Union{Symbol,Expr}, read) =
    Meta.isexpr(p, :call, 2) && RK._cell_typeof_builtin(first(p.args)) ? argument_type(read(last(p.args))) :
    unsupported("a closure whose type depends on $p")

argument_type(::Symbol) = Symbol
argument_type(x::Closure) = closure_type(x.method)
argument_type(x::Shared) = unsupported("the type of $x. Only a dotted call takes a Ref")
contract_type(x::Union{Symbol,Closure,Shared}) = argument_type(x)

# Julia's size(x) has one length for each axis.
function axis_lengths(ctx, x)
    x isa Union{MatrixTerm,DiscreteMatrix} &&
        return map(d -> call!(ctx, size, (x, literal_index(d))), (1, 2))
    branch_scalar(x) && x.element !== Vector{Float64} && return ()
    (call!(ctx, length, (x,)),)
end
# Tuples of numbers are equal if they have one length and equal entries.
function equal_tuples(ctx, a, b)
    all(x -> branch_scalar(x) && x.element in (Int, Float64), (a..., b...)) ||
        unsupported("a comparison of tuples that hold more than numbers")
    length(a) == length(b) && !isempty(a) || return constant_term(ctx, length(a) == length(b))
    foldl((x, y) -> mapped(predicate!(ctx, &, (x, y)), true),
          [mapped(predicate!(ctx, ==, (x, y)), true) for (x, y) in zip(a, b)])
end
