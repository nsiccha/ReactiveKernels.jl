# Construction code fills a table with a loop, not with `Dict(itr)`,
# `append!(out, itr)`, `collect(T, itr)` or `Set(itr)`, when `itr` is a
# generator, `zip`, `enumerate` or `Iterators.flatten` over a value inference
# cannot type. Those calls size their result with `IteratorSize(itr)`, which
# then reaches Base's `IteratorSize(::Type)` fallback, so any package that
# defines `IteratorSize` for its own iterator (LibGit2's `GitBranchIter`,
# loaded with Pkg or Enzyme) invalidates the caller, and a fresh process
# recompiles lowering and `build_kernel` from RK's and RKPPL's images (snag
# downstream-workl-75f8cba4). A loop asks no `IteratorSize`. Over concretely
# typed collections the Base calls are fine.

"""`D(itr)` for a dictionary type `D`: the pairs of `itr` in order, a later
key replacing an earlier one."""
function _dict_from(::Type{D}, itr) where {D<:AbstractDict}
    d = D()
    for (k, v) in itr
        d[k] = v
    end
    return d
end

"""`append!(out, itr)`, one `push!` per element (also `union!` of a set)."""
function _push_each!(out, itr)
    for x in itr
        push!(out, x)
    end
    return out
end

# A kernel keeps its recipes, names and operations in tuples, whose types name
# their length. `Dict(zip(names, values))`, `append!(recipes, kernel_recipes)`
# and `Iterators.product(choices...)` compile Base's own code again for every
# length a model has. The helpers below are compiled once and read the tuple
# field by field.

"""The elements of a tuple or another collection as a `Vector{Any}`."""
_items(xs::Vector{Any}) = xs
Base.@nospecializeinfer function _items(@nospecialize(xs))
    out = Any[]
    if xs isa Tuple
        for k in 1:nfields(xs)
            push!(out, getfield(xs, k))
        end
    else
        for x in xs
            push!(out, x)
        end
    end
    return out
end

"""`Dict{Symbol,Any}(zip(names, values))`."""
Base.@nospecializeinfer function _named_values(@nospecialize(names), @nospecialize(values))
    d = Dict{Symbol,Any}()
    keys, items = _items(names), _items(values)
    for k in 1:min(length(keys), length(items))
        d[keys[k]::Symbol] = items[k]
    end
    return d
end

"""`append!(out, xs)` for elements of `out`'s element type."""
_append_items!(out::Vector, xs) = _push_each!(out, xs)
Base.@nospecializeinfer function _append_items!(out::Vector{T}, @nospecialize(xs::Tuple)) where {T}
    for k in 1:nfields(xs)
        push!(out, getfield(xs, k)::T)
    end
    return out
end

"""One element from each of `lists`, in the order of `Iterators.product(lists...)`."""
function _combinations(lists)
    found = Vector{Any}[Any[]]
    for list in lists
        longer = Vector{Any}[]
        for x in list, chosen in found
            push!(longer, push!(copy(chosen), x))
        end
        found = longer
    end
    return found
end

# Construction code also asks `in`, `haskey` and `get` of a collection of
# Symbols (a `Set{Symbol}`, a `Dict{Symbol,V}`, a tuple or vector of Symbols)
# only once the key is known to be a Symbol, and compares an untyped value
# with a Symbol by `===`. Given a key inference cannot type, Base's lookup
# calls `isequal(::Any, ::Symbol)`, which then reaches Base's `==(x, y)`
# fallback, so any package that defines `==` or `isequal` between its own
# type and `Symbol` (NLopt's `Result`, loaded with NLMEEstimation) invalidates
# the caller, and a fresh process recompiles lowering and `build_kernel` from
# RK's and RKPPL's images (snag construction-inv-d4b01a5e). A Symbol-keyed
# collection holds only Symbols, so a key of another type is simply absent.

const _SymbolCollection = Union{AbstractSet{Symbol},AbstractVector{Symbol},Tuple{Vararg{Symbol}}}

"""`x in names` for a collection of Symbols, asked only once `x` is a Symbol."""
_symbol_in(x, names::_SymbolCollection) = x isa Symbol && x in names

"""`haskey(d, k)` for a dictionary keyed by Symbols, asked only once `k` is a Symbol."""
_symbol_haskey(d::AbstractDict{Symbol}, k) = k isa Symbol && haskey(d, k)

"""`get(d, k, default)` for a dictionary keyed by Symbols: `default` for a key
that is not a Symbol."""
_symbol_get(d::AbstractDict{Symbol}, k, default) = k isa Symbol ? get(d, k, default) : default

"""`a == b` for two pieces of source of unknown type: by `===` where either is a
Symbol, which is equal to nothing else."""
_same_source(a, b) = a isa Symbol || b isa Symbol ? a === b : a == b

"""The Symbols of `names` in a new set, filled at run time where inference knows
only that `names` is a collection: DataStructures extends `iterate` of a set
whose element type is unknown."""
_symbol_set(names) = Base.inferencebarrier(_push_each!)(Set{Symbol}(), names)::Set{Symbol}

"""`Dict{Symbol,V}(pairs)` for pairs whose keys inference cannot type: a loop
that asserts each key a Symbol. `Dict`'s own constructor converts such a key
and then compares it with the original by `isequal(::Symbol, ::Any)`."""
function _symbol_dict(::Type{V}, pairs) where {V}
    d = Dict{Symbol,V}()
    for (k, v) in pairs
        d[k::Symbol] = v
    end
    return d
end

"""`x` with its type hidden from inference, as a Symbol key into a table whose
keys have several types (an `Expr` or a Symbol). Given a Symbol key, Base
compares the stored keys with `isequal(::Symbol, ::Any)`; given a key inference
cannot type, it dispatches that comparison at run time, which no other
package's `==` method invalidates. Never use it against a collection of
Symbols: there an untyped key is the edge `_symbol_in` removes."""
_untyped(@nospecialize(x)) = Base.inferencebarrier(x)

# A table keyed by values of several types, such as `:layout` beside
# `(:helper, name)`. `Dict{Any,V}` compares the key asked for, whose type the
# caller knows, with a stored one of unknown type: `isequal(::Tuple{Symbol,String},
# ::Any)`, which CategoricalArrays' `==` methods invalidate, and with it the
# caller. Here both keys are of unknown type to the compiler, which records no
# method then, and the lookup is compiled once for every type of key.
struct _AnyKey
    value::Any
end
Base.hash(k::_AnyKey, h::UInt) = Base.inferencebarrier(hash)(k.value, h)::UInt
Base.isequal(a::_AnyKey, b::_AnyKey) = Base.inferencebarrier(isequal)(a.value, b.value)::Bool
Base.:(==)(a::_AnyKey, b::_AnyKey) = isequal(a, b)

"""A dictionary whose keys have several types, looked up at run time."""
struct _AnyTable <: AbstractDict{Any,Any}
    entries::Dict{_AnyKey,Any}
end
_AnyTable() = _AnyTable(Dict{_AnyKey,Any}())
Base.length(t::_AnyTable) = length(t.entries)
Base.copy(t::_AnyTable) = _AnyTable(copy(t.entries))
function Base.iterate(t::_AnyTable, state...)
    next = iterate(t.entries, state...)
    next === nothing && return nothing
    entry, state = next
    return Pair{Any,Any}(entry.first.value, entry.second), state
end
Base.haskey(t::_AnyTable, @nospecialize(key)) = haskey(t.entries, _AnyKey(key))
Base.get(t::_AnyTable, @nospecialize(key), @nospecialize(default)) = get(t.entries, _AnyKey(key), default)
Base.getindex(t::_AnyTable, @nospecialize(key)) = t.entries[_AnyKey(key)]
Base.setindex!(t::_AnyTable, @nospecialize(value), @nospecialize(key)) = (t.entries[_AnyKey(key)] = value; t)
Base.get!(t::_AnyTable, @nospecialize(key), @nospecialize(default)) = get!(t.entries, _AnyKey(key), default)
Base.get!(f::Function, t::_AnyTable, @nospecialize(key)) = get!(f, t.entries, _AnyKey(key))
Base.delete!(t::_AnyTable, @nospecialize(key)) = (delete!(t.entries, _AnyKey(key)); t)

"""The type of each input of `p` by canonical id, `types` in `p.have` order."""
function _have_types(p::Plan, types)
    known = Dict{ValueId,Any}()
    for (v, T) in zip(p.have, types)
        known[canon_id(p.graph, v.id)] = T
    end
    return known
end

# The same holds for `any`, `all`, `zip`, `Tuple(itr)` and `ntuple` on values
# inference cannot type (snag rkbrmi-small-mod-28bf1629). `any(f, x)` and
# `all(f, x)` of an `AbstractArray` reach Base's `_any`/`_all(f, A, ::Colon)`,
# which SparseArrays (loaded with Enzyme) extends; `zip(a, b)` of untyped
# values reaches `zip(a...)`, which DataStructures (loaded with Distributions)
# extends; and `Tuple(itr)`, `ntuple(f, n)` and `map`/`collect` over elements
# of unknown type widen their result with `similar(dest, T)`, which
# CategoricalArrays extends for its own element type. Each such method
# invalidates the caller, so a process with these packages recompiles
# lowering, `build_kernel` and gradient preparation from RK's image, about
# 80 s for a first small model. The helpers below and `_zip` in core.jl ask
# none of those methods.

"""`any(f, itr)` as a loop: true once `f(x)` is true for an element `x`."""
function _any_of(f, itr)
    for x in itr
        f(x) && return true
    end
    return false
end

"""`all(f, itr)` as a loop: false once `f(x)` is false for an element `x`."""
function _all_of(f, itr)
    for x in itr
        f(x) || return false
    end
    return true
end

"""`foreach(f, itr)` as a loop. JSON extends `foreach` for its lazy values."""
function _each(f, itr)
    for x in itr
        f(x)
    end
    return nothing
end

# An `Expr` is rebuilt from a head inference knows to be a Symbol, for a package
# may give `Expr` a constructor of its own (REPL does). After
# `x isa Expr && x.head !== :quote || return x` Julia has forgotten that `x` is
# an `Expr`; two statements, `x isa Expr || return x` first, keep it known.

# SparseArrays also extends `count`, `findall`, `map!` and `copy!`, and Julia
# 1.13 checks every such call when it loads the image.

"""`count(f, itr)` as a loop."""
function _count_of(f, itr)
    n = 0
    for x in itr
        f(x) && (n += 1)
    end
    return n
end

"""`findall(f, itr)` as a loop, for a vector or tuple `itr`: the positions of
the elements `x` for which `f(x)` is true, counted from 1."""
function _positions_of(f, itr)
    found, at = Int[], 0
    for x in itr
        at += 1
        f(x) && push!(found, at)
    end
    return found
end

# DataStructures also extends `iterate` of a dictionary's keys and `IteratorSize`
# of a set. Base's `unique(itr)` over elements of unknown type iterates a set
# whose element type only the run knows, and so does `==`, `copy` or `convert`
# of a set that inference knows as a `Set` alone.

"""`unique(itr)` as a loop, for elements inference cannot type."""
function _unique(itr)
    found, seen = Any[], Set{_AnyKey}()
    for x in itr
        key = _AnyKey(x)
        key in seen && continue
        push!(seen, key)
        push!(found, x)
    end
    return found
end

"""`unique!(f, list)` as a loop, for keys inference cannot type."""
function _unique!(f, list::Vector)
    kept, seen = 0, Set{_AnyKey}()
    for k in eachindex(list)
        key = _AnyKey(f(list[k]))
        key in seen && continue
        push!(seen, key)
        list[kept += 1] = list[k]
    end
    return resize!(list, kept)
end

"""`sum(f, itr; init = 0)` as a loop."""
function _sum_of(f, itr)
    total = 0
    for x in itr
        total += f(x)
    end
    return total
end

"""`foldl(f, itr)` as a loop. FillArrays extends the reduction behind it."""
function _fold_left(f, itr)
    folded, started = nothing, false
    for x in itr
        folded, started = started ? f(folded, x) : x, true
    end
    started || throw(ArgumentError("reducing over an empty collection is not allowed"))
    return folded
end

"""`Tuple(itr)`, collected into a `Vector{Any}` first so that no element type
is widened."""
function _tuple(itr)
    v = Any[]
    for x in itr
        push!(v, x)
    end
    return Tuple(v)
end

"""`ntuple(f, n)` for a count only known at run time."""
_ntuple(f, n::Integer) = _tuple(f(i) for i in 1:n)

"""`T[f(x) for x in itr]`, or `T[x for x in itr]`. A comprehension or a `map`
whose element type inference does not know widens its result as it goes, with the
`similar` that CategoricalArrays extends, and a typed comprehension calls
`convert(T, ::Any)`, which it extends for strings and numbers. Here an element
that is not a `T` yet, such as a `SubString` for a `String`, is converted at run
time (`_field`)."""
function _vector(f, ::Type{T}, itr) where {T}
    out = T[]
    for x in itr
        push!(out, _field(T, f(x)))
    end
    return out
end
_vector(::Type{T}, itr) where {T} = _vector(identity, T, itr)

"""`t[idx]` for a tuple `t` whose element types inference cannot know, `idx` a
vector of indices or a mask. Base's `getindex(::Tuple, ::AbstractVector)`
first collects into a vector of `eltype(t)`. Any other `x` is indexed as
usual."""
function _slice(t::Tuple, idx::AbstractVector{Bool})
    length(idx) == length(t) || throw(BoundsError(t, idx))
    return _tuple(t[i] for i in eachindex(idx) if idx[i])
end
_slice(t::Tuple, idx::AbstractVector) = _tuple(t[i] for i in idx)
_slice(x, idx) = x[idx]

# Where the collected or mapped elements' type matters to the caller, the call
# itself is dispatched at run time instead: the caller then records no
# dependency on Base's widening `collect`, so a package that extends `similar`
# recompiles at most that one `map` or `collect`, not the construction code
# around it. Both are compiled for the run-time argument types.

"""`f(args...)`, dispatched at run time."""
_runtime_call(f, args...) = Base.inferencebarrier(f)(args...)

# Julia prints an expression, a tuple of names or a list of lines through
# functions that widen a list with `similar`, which CategoricalArrays extends.
# A message that shows one would take its caller's compiled code with it, and the
# caller is often the lowering itself. So such text is built at run time.

"""`string(parts...)`, dispatched at run time."""
_text_of(@nospecialize(parts...)) = Base.inferencebarrier(string)(parts...)::String

"""`repr(x)`, dispatched at run time."""
_repr_of(@nospecialize(x)) = Base.inferencebarrier(repr)(x)::String

"""`join(parts, delim)`, dispatched at run time."""
_join_text(@nospecialize(parts), delim::String) = Base.inferencebarrier(join)(parts, delim)::String

"""`eachindex(a, b)` of two vectors. Julia's own prints a list of lengths where they differ."""
function _shared_indices(a::AbstractVector, b::AbstractVector)
    at = eachindex(a)
    at == eachindex(b) || throw(DimensionMismatch(_text_of(
        "two vectors must have the same indices, got ", at, " and ", eachindex(b))))
    return at
end

"""`which(f, types)`, dispatched at run time: without a method it prints an
error, and that printing calls functions that many packages extend."""
_method_of(@nospecialize(f), @nospecialize(types)) = Base.inferencebarrier(which)(f, types)::Method

"""`Base.code_typed_by_type`, dispatched at run time: it strips line numbers
with a `resize!` that SparseArrays extends."""
_code_typed_by_type(@nospecialize(signature); kwargs...) =
    Base.inferencebarrier(Base.code_typed_by_type)(signature; kwargs...)::Vector{Any}

"""The LLVM code of `f` for arguments of the types in the tuple type `types`,
without debug information, as `code_llvm` prints it."""
function _llvm_code end
@static if v"1.12-" <= VERSION < v"1.14-"
    # `code_llvm` of Julia 1.12 and 1.13 infers `f` by a direct call of Julia's
    # inference, which compiles that whole inference again
    # (`_in_compiler_world`): 9.8 s for the first call of a process that loaded
    # SLEEFPirates, 0.2 s this way. Julia 1.14 does it as here.
    function _llvm_code(@nospecialize(f), @nospecialize(types))
        world = Base.get_world_counter()
        method = Base.specialize_method(Base._which(Base.signature_type(f, types); world))
        code = _in_compiler_world(Core.Compiler.typeinf_code,
            Core.Compiler.NativeInterpreter(world), method, true)::Core.CodeInfo
        parameters = Base.CodegenParams(; debug_info_kind = Cint(0),
            debug_info_level = Cint(2), safepoint_on_entry = false, gcstack_arg = false)
        return InteractiveUtils._dump_function_llvm(method, code, false, true, false,
            true, :none, parameters)::String
    end
else
    function _llvm_code(@nospecialize(f), @nospecialize(types))
        io = IOBuffer()
        Base.inferencebarrier(InteractiveUtils.code_llvm)(io, f, types; debuginfo = :none)
        return String(take!(io))
    end
end

"""`x` as a struct field of type `T`, converted at run time and only when it
has another type. A default constructor called with values inference cannot
type calls `convert(T, ::Any)`, which other packages extend for their types."""
_field(::Type{T}, x) where {T} = x isa T ? x : _runtime_call(convert, T, x)::T

"""`map(f, xs...)`, dispatched at run time."""
_runtime_map(f, xs...) = Base.inferencebarrier(map)(f, xs...)
_runtime_map(f, xs::Union{Array,AbstractRange,Base.Iterators.Zip,Base.Iterators.Enumerate}) =
    Base.inferencebarrier(map)(f, xs)::Array

"""`collect(itr)`, dispatched at run time."""
_runtime_collect(itr) = Base.inferencebarrier(collect)(itr)::Array

"""`broadcast(f, xs)`, that is `f.(xs)`, dispatched at run time."""
_runtime_broadcast(f, xs) = Base.inferencebarrier(broadcast)(f, xs)
_runtime_broadcast(f, xs::Array) = Base.inferencebarrier(broadcast)(f, xs)::Array

# Whether a callable or a type is one of a few known ones is asked by identity.
# `x in (axes, size)` and a hashed set compare with `==` and `hash` instead,
# which Julia compiles for the candidate's own type: one version per operation
# type of a model, and for a callable that holds a program a hash of all of it,
# which then also runs. Generic functions and types are identical when equal.
# An author's callable may also have a `==` or a `hash` by which it equals a
# function of Julia's and does something else: `f in (*, /)` took it for that one.
Base.@nospecializeinfer function _identical_in(@nospecialize(x), items::Vector{Any})
    for item in items
        item === x && return true
    end
    false
end
Base.@nospecializeinfer function _identical_in(@nospecialize(x), @nospecialize(items::Tuple))
    for i in 1:nfields(items)
        getfield(items, i) === x && return true
    end
    false
end

# A package may give its own callable type a name and a module:
# BayesianRegressionModels defines `nameof` and `parentmodule` for its
# components, which are `Function`s. A caller that asks `nameof(::Function)`
# or `parentmodule(::Function)` of a function inference cannot type is then
# invalidated, so these ask at run time, honouring such methods.

"""`nameof(x)`, dispatched at run time."""
_nameof(@nospecialize(x)) = Base.inferencebarrier(nameof)(x)::Symbol

"""
`parentmodule(x)`, dispatched at run time. Julia has no answer for a union of
types, which is a callee too (`Union{Int,Float64}.(x)`): that is the module of its
first part that is not Julia's own (`_julia_function`), and else of its last.
"""
function _parentmodule(@nospecialize(x))
    T = x isa UnionAll ? Base.unwrap_unionall(x) : x
    T isa TypeVar && return _parentmodule(T.ub)
    T isa Union || return Base.inferencebarrier(parentmodule)(x)::Module
    _parentmodule(_julia_function(T.a) ? T.b : T.a)
end

"""`hasproperty(x, name)`, dispatched at run time. StructUtils extends `hasproperty`."""
_hasproperty(@nospecialize(x), name::Symbol) = Base.inferencebarrier(hasproperty)(x, name)::Bool
