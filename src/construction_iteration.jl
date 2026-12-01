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

"""The type of each input of `p` by canonical id, `types` in `p.have` order."""
function _have_types(p::Plan, types)
    known = Dict{ValueId,Any}()
    for (v, T) in zip(p.have, types)
        known[canon_id(p.graph, v.id)] = T
    end
    return known
end
