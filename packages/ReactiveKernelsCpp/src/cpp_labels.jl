# Categorical columns in C++. An element of a CategoricalArrays array is its
# label (`_label_struct`, records.jl): a C++ entry takes and holds it as the
# number or text it is, never as the pool and the code CategoricalArrays
# stores, and takes a column as the vector of its labels, as an exported JAX
# module takes them. A column of numbers therefore crosses the C ABI as a
# vector of numbers, and one of text as `Vector{String}` does
# (`_cpp_abi_wire_type`). The value keeps its categorical Julia type, so an
# authored argument check passes and a call on it dispatches as natively; only
# its C++ storage is its labels' (`_cpp_label_storage`).
#
# What a label means without its pool is translated: `==`, `!=` and `isequal`
# (also curried, `isequal(label)`) compare the text or number, as Julia does
# whichever pools the operands come from, and `unwrap` and `String` give it.
# The column is measured, indexed, iterated and reduced with a function
# (`sum(isequal(x), column)`) as any vector, each call reading a label, and a
# function a program or package wrote runs on it from its own source. The rest
# is refused:
# - an order, which is the column's level order (`_LABEL_ORDERINGS`), as
#   `jax_source` refuses it;
# - a call reading the pool (`levels`, `levelcode`, `CategoricalArrays.pool`);
# - another call of Julia's own on a label, or arithmetic on a column, where
#   the stored number would stand in for the label.

_cpp_label(T) = T isa DataType && _label_struct(T)
# A dense vector of labels: a categorical column without missing labels, or a
# `Vector` of labels.
_cpp_label_column(T) = T isa DataType && T <: AbstractVector && _cpp_label(eltype(T)) &&
    (T <: Vector || _categorical_array(T))
_categorical_array(T::DataType) = nameof(T) === :CategoricalArray &&
    Base.PkgId(parentmodule(T)) == _CATEGORICAL_ARRAYS
# A label's level type when C++ represents it: a numerical scalar or text.
function _cpp_label_level(T)
    L = _label_level(T)
    L in _CPP_SCALAR_TYPES || L === String || throw(CppEmissionError(
        "a categorical label of `$L` has no C++ representation; labels of " *
        join(string.(_CPP_SCALAR_TYPES), ", ") * " or String are translated"))
    L
end
# The type whose C++ storage represents `T`: a label's level type, a column's
# vector of them, and `T` itself for any other value.
_cpp_label_storage(T) = _cpp_label(T) ? _cpp_label_level(T) :
    _cpp_label_column(T) ? Vector{_cpp_label_level(eltype(T))} : T
# A categorical column the C ABI cannot carry, and why.
function _cpp_label_refusal(T)
    T isa DataType && T <: AbstractArray && _holds_label(T) || return nothing
    E = eltype(T)
    E isa Union && Missing <: E && return "a categorical column with missing labels has no C++ " *
        "representation; a column of labels without missing ones is translated"
    _cpp_label(E) || return nothing
    T <: AbstractVector || return "a categorical array of $(ndims(T)) dimensions is not translated; " *
        "a categorical vector is"
    _cpp_label_column(T) || return "`$T` is not translated; a CategoricalArrays vector or a " *
        "`Vector` of its labels is"
    nothing
end

# The operands of `_cpp_call` that hold a label, as `_holds_label` reads them.
_cpp_label_type(a) = a isa _CppValue ? a.T : a isa _CppBroadcastScalar ? _cpp_label_type(a.value) : nothing
_cpp_labelled(a) = (T = _cpp_label_type(a); T isa Type && _holds_label(T))
_cpp_unlabelled(a) = a isa _CppValue && (_cpp_label(a.T) || _cpp_label_column(a.T)) ?
    _CppValue(a.code, _cpp_label_storage(a.T), a.owned, a.literal) : a

const _DATA_API = Base.PkgId(Base.UUID("9a962f9c-6df0-11e9-0e5d-c546b8b5ee8a"), "DataAPI")
# Whether CategoricalArrays or DataAPI defines `f` (`levels`, `levelcode`,
# `unwrap`, ...): their methods read the pool a C++ entry does not hold.
function _cpp_label_package_function(f)
    f isa Function && Base.issingletontype(typeof(f)) || return false
    m = parentmodule(f)
    m isa Module || return false
    Base.PkgId(Base.moduleroot(m)) in (_CATEGORICAL_ARRAYS, _DATA_API)
end
_cpp_label_unwrap(f) = _cpp_label_package_function(f) && nameof(f) === :unwrap

# DataAPI's fallback for a plain vector sorts its distinct nonmissing
# entries. These element types cannot contain missing. Check dispatch too:
# a specialized levels method can include values absent from the vector.
function _cpp_default_levels(f, x)
    f isa Function && Base.issingletontype(typeof(f)) && nameof(f) === :levels &&
        Base.PkgId(parentmodule(f)) == _DATA_API && x isa _CppValue && x.T <: Vector &&
        _cpp_orderable(x) && which(f, Tuple{x.T}) === which(f, Tuple{Any})
end

# Julia's own functions that read a label only as a value to compare, hold or
# test the type of, and so run on its stored number or text. Each of them,
# and every function a program or package wrote, is translated as for any
# value; any other function of Julia's own is refused on a label.
const _CPP_LABEL_ELEMENT_CALLS = Base.IdSet{Any}(Any[==, !=, isequal, identity, typeof, eltype, ismissing, isnothing,
    Ref, Base.broadcastable, Base.broadcasted, Base.materialize, broadcast, Base.vect, vcat, push!,
    in, ∉, Base.Fix1, Base.Fix2, Pair, something, string, String])
# Julia's functions of a column that compute with its stored numbers rather
# than calling a function on each label.
const _CPP_LABEL_COLUMN_ARITHMETIC = Base.IdSet{Any}(Any[sum, prod, cumsum, cumprod, Base.add_sum,
    Base.mul_prod, +, -, *, /, \, ^, float, LinearAlgebra.dot])

# `sum(g, column)` and its kind call `g` on each label, as translated for one.
_cpp_label_mapped(f, j) = j > 1 && (f === sum || f === prod || f === cumsum || f === cumprod)

function _cpp_label_call(ctx, f, args)
    k = findfirst(_cpp_labelled, args)
    k === nothing && return nothing
    T = _cpp_label_type(args[k])
    if typeof(f) in _LABEL_ORDERINGS || any(a -> Core.Typeof(a) in _LABEL_ORDERINGS, args)
        _cpp_error(ctx, "`", f, "` of a `", T, "` orders categorical labels by their array's levels, ",
                   "which the C++ entry does not hold; compare their positions among the levels instead")
    end
    # One argument is the function comparing with it (`isequal(label)`).
    if (f === (==) || f === (!=) || f === isequal) && length(args) in (1, 2)
        return _cpp_call(ctx, f, Any[_cpp_unlabelled(a) for a in args])
    elseif f === (===) || f === (!==)
        _cpp_error(ctx, "`", f, "` of a `", T, "` compares a categorical label's pool and code, which ",
                   "the C++ entry does not hold; compare labels with `==` or `isequal`")
    elseif (_cpp_label_unwrap(f) || f === String) && length(args) == 1 && _cpp_label(T)
        return _cpp_unlabelled(only(args))
    elseif f === string && length(args) == 1 && _cpp_label(T)
        return _cpp_call(ctx, string, Any[_cpp_unlabelled(only(args))])
    elseif _cpp_label_package_function(f)
        _cpp_error(ctx, "`", f, "` of a `", T, "` reads the categorical pool (its levels and codes), ",
                   "which the C++ entry does not hold: the entry takes a categorical column as its labels; ",
                   "pass the levels or the codes as inputs of their own")
    end
    _record_library_callee(f) || return nothing
    for (j, a) in enumerate(args)
        _cpp_labelled(a) || continue
        S = _cpp_label_type(a)
        # A label stored into an array or a table is held, not read.
        held = f === setindex! && j == 2
        if _cpp_label(S) && !held && !(f in _CPP_LABEL_ELEMENT_CALLS)
            _cpp_error(ctx, "`", f, "` of a `", S, "` is not translated: a C++ entry holds a categorical ",
                       "label as its number or text, and translates its `==`, `!=`, `isequal`, `unwrap` and ",
                       "`String`; `unwrap` it to compute with the number")
        elseif _cpp_label_column(S) && f in _CPP_LABEL_COLUMN_ARITHMETIC && !_cpp_label_mapped(f, j)
            _cpp_error(ctx, "`", f, "` of a `", S, "` is not translated: a C++ entry holds a categorical ",
                       "column as its labels, which Julia does not compute with; `unwrap` each label first")
        end
    end
    nothing
end
