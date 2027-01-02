# What Julia's own functions do with their arguments: which of them a function writes into,
# and what its result has of them. Whoever asks one of these questions asks it here. The
# answers are those of Julia's own methods for Julia's own arrays.

# Whether `f` is Julia's own: of Base, Core or a standard library.
function _julia_function(@nospecialize(f))
    mod = _module_root(_parentmodule(f))
    mod === Base || mod === Core || nameof(mod) in
        (:LinearAlgebra, :Random, :Statistics, :SparseArrays, :SuiteSparse)
end
# The name of a function, or of what a call names as one: `f!` for `f!`, `M.f!` and a GlobalRef.
_called_name(f) = f isa GlobalRef ? f.name : f isa Function ? _nameof(f) :
    Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode ? f.args[2].value : f
# Whether a function of this name says that it writes into an argument.
function _is_writing_name(callee)
    name = _called_name(callee)
    name isa Symbol && !(name in (:!, :.!)) && endswith(String(name), "!")
end

# --- what a function writes into ----------------------------------------------

# Most write into the first argument that is no function. These into the last one,
const _WRITE_LAST = (:axpy!, :axpby!, :lmul!, :unique!, :read!, :reflectorApply!, :randn!, :randexp!,
                     :shuffle!, :randperm!, :randcycle!, :fkeep!)
# into the one before it, as `sum!(r, A)` and `sum!(f, r, A)`,
const _WRITE_BEFORE_LAST = (:sum!, :prod!, :any!, :all!, :count!, :maximum!, :minimum!, :extrema!, :mapreducedim!, :reducedim!)
# into the second one,
const _WRITE_SECOND = (:map!, :broadcast!, :accumulate!, :filter!, :asyncmap!, :mergewith!, :readbytes!)
# and into both a result and what it is computed from, or a matrix pair.
const _WRITE_BOTH = (:rotate!, :reflect!, :eigen!, :eigvals!, :svd!, :svdvals!, :schur!, :permute!!, :invpermute!!,
                     :findmax!, :findmin!, :lowrankupdate!, :lowrankdowndate!)
# The positions that a function `f!` writes into, and whether that is known. Where it is not, for
# the types `types` of the positional arguments, they are all that it may write into.
function _written_positions(@nospecialize(f), types::Vector{Any})
    n, name = length(types), _nameof(f)
    n == 0 && return Int[], true
    k = findfirst(T -> !(T isa Type && T <: Function), types)
    k === nothing && return Int[], true
    at(positions...) = (unique!(Int[clamp(p, 1, n) for p in positions]), true)
    among(names) = _symbol_in(name, names)
    within = nameof(_parentmodule(f))
    # With more arguments than this they take lengths and strides too.
    short = name === :scal! ? 2 : name === :axpy! ? 3 : name === :axpby! ? 4 : among((:blascopy!, :rot!)) ? 0 : n
    if !_julia_function(f) || n > short || name === :sparse! || _symbol_in(within, (:LAPACK, :CHOLMOD, :UMFPACK))
        return collect(1:n), n == 1
    elseif within === :BLAS || among(_WRITE_LAST) || name === :ldiv! && n == 2
        return at(n)
    elseif among(_WRITE_BEFORE_LAST)
        return at(max(n - 1, k))    # both may be in one splat after the function
    elseif among(_WRITE_SECOND)
        return at(2)
    elseif among(_WRITE_BOTH) || name === :quantile! && n == 3    # `quantile!(q, v, p)` sorts `v`
        return at(1, 2)
    elseif name === :permute! && n > 4    # the sparse one works in the last of `permute!(X, A, p, q, C)`
        return at(1, 5:n...)
    elseif name === :randsubseq!    # `(S, A, p)`, after a generator that may be left out
        return at(n - 2)
    elseif name === :rand! && n != 2
        return at(n - 1)
    elseif name === :rand!    # `(rng, a)` or `(a, values)`
        types[1] isa Type && types[1] <: AbstractArray && return at(1)
        may = Int[p for p in 1:2 if !(types[p] isa Type) || typeintersect(types[p], AbstractArray) !== Union{}]
        return may, length(may) == 1
    elseif types[1] === Any && (name === :get! || name === :replace! && n == 2 && !(types[2] isa Type && types[2] <: Pair))
        return Int[1:min(n, 2);], n == 1    # `get!(f, d, k)` or `get!(d, k, v)`
    end
    at(k)
end

# --- what a result has of the arguments -----------------------------------------

const _RESULTS = IdDict{Any,Symbol}()
for (kind, functions) in (
        # Nothing.
        :new => (similar, deepcopy, zeros, ones, falses, trues, zero, one, randn, length, size, axes, eachindex, ndims,
            eltype, typeof, isempty, any, all, count, CartesianIndices, LinearAlgebra.dot, LinearAlgebra.norm,
            +, -, *, /, \, ^, Base.literal_pow, muladd, fma, div, rem, mod, hypot, <, <=, >, >=, ==, !=, inv, sqrt, cbrt,
            exp, exp2, exp10, expm1, log, log2, log10, log1p, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh,
            asinh, acosh, atanh, abs, abs2, sign, round, floor, ceil, trunc, isnan, isfinite),
        # It is an array of its own with entries of theirs,
        :copies => (copy, collect, sort, reverse, permutedims, repeat, filter, unique, cumsum, cumprod, circshift,
            LinearAlgebra.triu, LinearAlgebra.tril),
        # or holds them or what a function passed to it gives.
        :gathers => (map, broadcast, fill, vcat, hcat, cat, stack, tuple, Base.vect),
        # It may be one of their entries,
        :entry => (sum, prod, maximum, minimum, first, last, getindex),
        # it is the argument,
        :same => (identity, parent),
        # the argument or the same in another type,
        :converts => (convert, oftype, float, real, conj, complex, values),
        # an array over the memory of the argument, whose entries are parts of it for the first three,
        :parts => (eachcol, eachrow, eachslice),
        :view => (view, reshape, vec, transpose, adjoint, selectdim, PermutedDimsArray, reinterpret, dropdims, LinearAlgebra.Transpose, LinearAlgebra.Adjoint, LinearAlgebra.Symmetric,
            LinearAlgebra.Hermitian, LinearAlgebra.Diagonal, LinearAlgebra.LowerTriangular, LinearAlgebra.UpperTriangular,
            LinearAlgebra.UnitLowerTriangular, LinearAlgebra.UnitUpperTriangular),
        # or any of this, also where the argument is an array of numbers and the result another.
        :any => (ifelse, something, coalesce, get, max, min, merge, reduce, foldl, foldr, mapreduce, mapfoldl, mapfoldr,
            Core.invoke, Base.invokelatest, |>, Base.inferencebarrier, Base.compilerbarrier, Base.unalias,
            Base.broadcastable, Base.materialize, Base.maybeview, unsafe_wrap, Base.to_index)),
        f in functions
    _RESULTS[f] = kind
end
# What the result of `f` has of positional arguments of the types `types`, as above, or
# `:unknown` for a function that is not listed.
function _result_kind(@nospecialize(f), types::Vector{Any})
    n = length(types)
    kind = get(_RESULTS, f, :unknown)::Symbol
    if n < 2
        # `+x` and `repeat(x)` can be `x`, and `==(x)` holds it.
        f === (*) && return :same
        (f === (+) || f === repeat) && return :converts
        _any_of(g -> g === f, (<, <=, >, >=, ==, !=)) && return :gathers
    end
    if f === permutedims
        # That of a vector is a view of it in the shape of a row, and that of a `Diagonal` is itself.
        T = n == 0 ? Any : types[1]
        return T isa Type && T <: (n == 1 ? Matrix : Array) ? kind : :converts
    end
    # Over numbers alone `map` gives the result itself, and so does `broadcast` over numbers and `Ref`s.
    f === map && _all_of(T -> T isa Type && T <: Number, types[2:end]) && return :any
    f === broadcast && !_any_of(_spreads, types) ? :any : kind
end
# Whether the result is a new array or tuple, or a number.
_gives_new(@nospecialize(f), types::Vector{Any}) = _symbol_in(_result_kind(f, types), (:new, :copies, :gathers)) &&
    (f !== map || _any_of(_spreads, types[2:end]))

# Those that give an `Array` back as it is where its entries are of this type, and `permutedims`.
const _GIVE_BACK = (float = AbstractFloat, real = Real, conj = Real, complex = Complex, values = Any,
                    broadcastable = Any, materialize = Any)
_may_give_back(@nospecialize(f)) = f isa Function && (f === permutedims || haskey(_GIVE_BACK, _nameof(f)) && _julia_function(f))
_shares_declared_array(name::Symbol, @nospecialize(T)) =
    name === :permutedims ? T <: Vector : haskey(_GIVE_BACK, name) && T <: Array{<:_GIVE_BACK[name]}
