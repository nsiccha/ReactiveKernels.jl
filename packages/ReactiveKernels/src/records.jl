# The immutable structs a program or a package defines, as `jax_source` and
# `cpp_source` translate them: a value of one is the tuple of its fields, as
# a named tuple's is, and a call on one is the method the author wrote for it.
# An `AbstractArray` among them is such a record too, not stored entries: its
# `*`, `getindex` or `size` read its fields (a lazily applied design matrix
# holds a transform's plan, not its entries), so the translations must not
# take it for dense storage. `js_source` has the same rule (`packages/ReactiveKernelsJS/src/js_records.jl`).

# Whether Julia or one of its standard libraries owns `m`: their methods reach
# internals that no source records.
function _record_julia_module(m::Module)
    root = _module_root(m)
    root === Main && return false
    (root === Base || root === Core || root === LinearAlgebra || root === Random) && return true
    path = pathof(root)
    path !== nothing && startswith(path, Sys.STDLIB)
end
# Their structs, and this package's own, keep the translations they have.
_record_library_module(m::Module) =
    _module_root(m) === (@__MODULE__) || _record_julia_module(m)

# An array type that fixes its own size (`StaticArrays.SVector{3,Float64}`)
# is its entries: the translations hold one as a dense array.
_record_sized_array(@nospecialize(T)) = T <: AbstractArray && hasmethod(size, Tuple{Type{T}})

# An element of a categorical array is its label: the exported modules take and
# hold it as that text or number, as they do any other label, never as the pool
# and the code that CategoricalArrays stores. The package is known by its
# identity, so ReactiveKernels neither depends on it nor compiles again when it
# loads.
const _CATEGORICAL_ARRAYS =
    Base.PkgId(Base.UUID("324d7699-5711-5eae-9e2f-1d82baa6b597"), "CategoricalArrays")
_label_struct(T::DataType) = nameof(T) === :CategoricalValue &&
    Base.PkgId(parentmodule(T)) == _CATEGORICAL_ARRAYS
# Whether a value of type `T` is such a label or holds one.
_holds_label(@nospecialize(T)) = T isa Union ? any(_holds_label, Base.uniontypes(T)) :
    T isa DataType && (_label_struct(T) || T <: AbstractArray && _holds_label(eltype(T)) ||
                       T <: Union{Tuple,NamedTuple} && isconcretetype(T) && any(_holds_label, fieldtypes(T)))
# The text or number type of a label's type `CategoricalValue{T,R}`.
_label_level(T::DataType) = T.parameters[1]

# A label equals another as its text or number does, but it orders by its
# array's levels, which neither an exported module nor a C++ entry holds:
# Python and C++ would order the text or the number. So a call that orders
# labels, or that takes an ordering to apply to them, is refused
# (`jax_records.jl`, `cpp_labels.jl`).
const _LABEL_ORDERINGS = Base.IdSet{Any}(map(typeof, Any[<, <=, >, >=, isless, Base.isgreater, cmp,
    min, max, minmax, clamp, minimum, maximum, extrema, argmin, argmax, findmin, findmax,
    sort, sort!, sortperm, sortperm!, issorted, searchsorted, searchsortedfirst, searchsortedlast,
    partialsort, partialsort!, partialsortperm]))

function _record_struct(@nospecialize(T))
    T isa DataType && isconcretetype(T) && isstructtype(T) && !ismutabletype(T) || return false
    T <: Union{Function,Exception,Type,Number,AbstractString,AbstractChar,AbstractRange,
               Tuple,NamedTuple} && return false
    # A type without fields is a singleton, which its type alone represents.
    fieldcount(T) > 0 || return false
    !_record_library_module(parentmodule(T)) && !_record_sized_array(T) && !_label_struct(T)
end
_record_array(@nospecialize(T)) = T isa DataType && T <: AbstractArray && !(T <: Array) &&
    _record_struct(T)
# An unassigned local can have type Union{}. It is a subtype of every
# array type, but has no storage or element type.
_stored_array(@nospecialize(T)) = T isa Type && T !== Union{} && T <: AbstractArray && !_record_array(T)

# The method a call on a record selects, and whether Julia or this package
# wrote it: `nothing` when no one method applies.
function _record_method(f, types)
    all(T -> T isa Type, types) || return nothing
    method = try
        which(f, Tuple{types...})
    catch
        nothing
    end
    method === nothing ? nothing : (; method, library = _record_library_module(method.module))
end
# A function or type of Julia or a standard library: the translations know it
# by name and must first ask which method a record selects. Any other function
# already translates from its own source.
_record_library_callee(f) = !(f isa Core.Builtin) &&
    (f isa Function && Base.issingletontype(typeof(f)) ? _record_julia_module(_runtime_call(parentmodule, f)::Module) :
     f isa Type && Base.unwrap_unionall(f) isa DataType &&
        _record_julia_module(parentmodule(Base.unwrap_unionall(f))))
# Julia's generic methods that read nothing of a record but its type, or only
# hold it: their ordinary translations serve.
const _RECORD_TRANSPARENT = Base.IdSet{Any}(Any[identity, isnothing, eltype, Ref, Base.broadcasted,
    Base.materialize, Base.broadcastable, broadcast, something])

# Julia's generic array code reads an array through `size` and `getindex`
# alone. A library method of a record array (`sum(A)`, `A .* 2`, `Matrix(A)`,
# a product the author did not define) therefore runs on these entries.
@_record_source function _record_entries_vector(A)
    [A[i] for i in 1:size(A, 1)]
end
@_record_source function _record_entries_matrix(A)
    [A[i, j] for i in 1:size(A, 1), j in 1:size(A, 2)]
end
# The helper that reads the entries of a `T`, or why none can.
function _record_entries(@nospecialize(T))
    N = ndims(T)
    N in (1, 2) || return "`$T` has $N dimensions; the entries of a vector or a matrix are translated"
    for (f, types, shown) in ((size, Any[T], "size(A)"),
                              (getindex, Any[T, ntuple(_ -> Int, N)...],
                               N == 1 ? "getindex(A, i::Int)" : "getindex(A, i::Int, j::Int)"))
        selected = _record_method(f, types)
        selected === nothing || selected.library || continue
        return "`$T` defines no method of its own for `$shown`"
    end
    N == 1 ? _record_entries_vector : _record_entries_matrix
end

# A field of a named tuple literal, its name and its value: `a = x`, and the
# shorthands `a` and `x.a` for `a = a` and `a = x.a`. `nothing` for anything
# else in the literal, such as a splat.
_literal_field(x) = x isa Symbol ? (x, x) :
    Meta.isexpr(x, (:(=), :kw), 2) && x.args[1] isa Symbol ? (x.args[1], x.args[2]) :
    Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol ? (x.args[2].value, x) : nothing
