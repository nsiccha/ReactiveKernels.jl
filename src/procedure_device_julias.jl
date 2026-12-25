# A kernel whose own code asks for the type of an array, as `x isa Vector` or
# `typeof(x) == typeof(y)`, runs with Julia's own arrays (`ProceduresDevice.OnJulias`): one
# of the arena is an `AbstractVector` and no `Vector`. What only takes a copy of an array,
# such as a `Vector{Vector{Float64}}`, is found where that happens (`_needs_julias`). A
# function that the kernel calls is not read.

# A type that takes an `Array` and no array of the arena, also `DenseVector`, or that holds
# one, as a tuple. What a broadcast of tests gives is a `BitArray` in Julia.
_has_julias(@nospecialize(T)) = T isa TypeVar ? _has_julias(T.ub) : Base.isvarargtype(T) ? _has_julias(Base.unwrapva(T)) :
    T isa Type && T !== Union{} && any(Base.uniontypes(Base.unwrap_unionall(T))) do U
        U = Base.unwrap_unionall(U)
        U isa DataType && (U <: Union{DenseArray,BitArray} || any(P -> (P isa Union{Type,TypeVar} || Base.isvarargtype(P)) && _has_julias(P), U.parameters))
    end

# What a name in a kernel's code stands for, as its module `mod` has it, or `nothing`.
_value_named(@nospecialize(x), mod) = x isa Union{Function,Type} ? x : nothing
_value_named(x::GlobalRef, mod) = isdefined(x.mod, x.name) ? getglobal(x.mod, x.name) : nothing
_value_named(x::Symbol, mod) = mod === nothing ? nothing : _value_named(GlobalRef(mod, x), mod)
function _value_named(x::Expr, mod)
    Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol || return nothing
    within = _module_named(x.args[1], mod)
    within === nothing ? nothing : _value_named(GlobalRef(within, x.args[2].value), mod)
end

# The first question of a kernel's code for the type of an array, or `nothing`.
function _asks_for_a_type(k::PreparedKernel)
    for (f, r) in zip(k.callables, k.lowered_recipes)
        asks = f isa PreparedKernel ? _asks_for_a_type(f) : nothing
        if asks === nothing && hasproperty(r.op, :mod) && r.op.mod isa Module
            record, own = _source_record(f), Set{Symbol}(v.name for v in r.inputs)
            asks = _asks_for_a_type(r.source, r.op.mod, record isa _KernelSource ? own ∪ keys(_source_captures(record)) : own)
        end
        asks === nothing || return asks
    end
    nothing
end
const _TYPE_TESTS = (isa, ==, ===, !=, !==, <:, >:)
# Only one whose answer differs for an array of the arena: it names a type of Julia's
# arrays, also within another as in `Tuple{Vector{Float64},Int}`, or compares the types of
# two values, as `typeof(x) == typeof(y)`. `own` are the names of variables, which name
# nothing in the module.
function _asks_for_a_type(ex, mod, own)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return nothing
    own = union(own, _bound_by(ex), _locals(ex, true))
    value(a) = a isa Symbol && a in own ? nothing : _value_named(a, mod)
    names_julias(a) = (T = value(a); T isa Type ? _has_julias(T) : a isa Expr && a.head in (:curly, :where, :<:) && any(names_julias, a.args))
    type_of_a_name(a) = Meta.isexpr(a, :call, 2) && a.args[2] isa Symbol && value(a.args[1]) === typeof
    dotted = Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)
    test = ex.head === :call || dotted ? value(ex.args[1]) : nothing
    if ex.head in (:comparison, :<:, :>:) || any(f -> f === test, _TYPE_TESTS)
        parts = dotted ? ex.args[2].args : test === nothing ? ex.args : ex.args[2:end]
        any(names_julias, parts) && return ex
        count(type_of_a_name, parts) + (test === isa && first(parts) isa Symbol) > 1 && return ex
    end
    for a in ex.args
        asks = _asks_for_a_type(a, mod, own)
        asks === nothing || return asks
    end
    nothing
end

# A kernel as a callee: its code in the arena, or itself where that asks.
function _in_arena_or_julia(k::PreparedKernel, in_arena)
    asks = _asks_for_a_type(k)
    asks === nothing ? in_arena() : ProceduresDevice.OnJulias(k, string("`", _without_lines(asks), "`"))
end
_without_lines(ex) = ex isa Expr ? Expr(ex.head, Any[_without_lines(a) for a in ex.args if ex.head === :macrocall || !(a isa LineNumberNode)]...) : ex isa LineNumberNode ? nothing : ex
ProceduresDevice.on_julias(k::KernelCallee) = ProceduresDevice.on_julias(k.prepared)
ProceduresDevice.on_julias(k::KernelSpec) = ProceduresDevice.on_julias(KernelCallee(k))
