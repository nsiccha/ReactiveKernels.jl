# Whether a called function writes into an array it is handed. The steps of a gradient
# say what each value is, not when, so such a write would be lost or come too late.

# Functions of Julia's that write only into the first of their operands, see `written_by`.
const WRITES_FIRST = identity_table(Any[setindex!, setproperty!, Core.setfield!, copyto!, fill!, push!, pushfirst!, append!, prepend!,
    insert!, resize!, sizehint!, empty!, pop!, popfirst!, deleteat!, splice!, get!, delete!, merge!, union!, sort!, reverse!,
    Base.materialize!, Base.unsafe_store!, Base.unsafe_copyto!, LinearAlgebra.mul!, sum!, prod!, cumsum!, cumprod!])
"""
Which of its operands `f`, one of `WRITES_FIRST`, may write into. Four of them may be
handed a function before it, as in `sum!(abs, r, A)`. Where the type leaves open whether
the first operand is one, or which, each may be written into.
"""
function written_by(f, types)
    if f in (copyto!, Base.materialize!)
        # A style may stand before the array.
        styles = Union{IndexStyle,Base.Broadcast.BroadcastStyle}
        return types[2] <: styles ? (3:3) : typeintersect(types[2], styles) === Union{} ? (2:2) : 2:length(types)
    end
    f in (sum!, prod!, get!, merge!) && length(types) > 2 || return 2:2
    types[2] <: Union{Function,Type} && isconcretetype(types[2]) ? (3:3) :
        typeintersect(types[2], Union{Function,Type}) === Union{} ? (2:2) : 2:length(types)
end
# Functions of Julia's whose result is a new array. What it holds is not new.
const MAKES_NEW = identity_table(Any[copy, deepcopy, collect, similar, zeros, ones, fill, trues, falses, map, filter,
    +, -, /, \, vcat, hcat, cat, sort, sortperm, unique, reverse, Base.findall, cumsum, cumprod, diff, inv,
    accumulate, mapslices, Base.vect, Base.collect_similar, Base.copymutable])
"Whether a call of Julia's function `f` gives, as its result of type `T`, an array that shares nothing with an operand."
is_new(f, types, T) = T <: Array && only_numbers_in(T) && (f in MAKES_NEW || f isa Type ||
    # With one operand these hand it back, and `repeat` may with keywords.
    is_one_of(f, (*, repeat)) && length(types) > 2 && !(types[end] <: NamedTuple) ||
    # Of a vector alone this is a `reshape`, the same memory.
    f === permutedims && (length(types) > 2 || typeintersect(types[2], AbstractVector) === Union{}) ||
    # This computes a dot, and hands back a plain array.
    f === Base.materialize && types[2] <: Base.Broadcast.Broadcasted || f === getindex && only_numbers_in(types[2]))
# These give text or a number, also where the compiler does not say so, as 1.11 does for a message.
const HOLDS_NOTHING = identity_table(Any[string, repr, summary, join, length, ndims, isempty, hash, nameof])
only_numbers_in(T) = T <: AbstractArray && isbitstype(eltype(T))
# These call a function they are handed with the entries of an array, not with the array.
const CALLS_WITH_ENTRIES = identity_table(Any[map, foreach, sum, prod, reduce, foldl, foldr, mapreduce, mapfoldl, mapfoldr, filter, Base.any, Base.all,
    count, Base.findall, findfirst, findlast, maximum, minimum, extrema, argmax, argmin, accumulate, broadcast, Base.broadcasted, Base.Generator])
# With these Julia makes a closure, from 1.12 on, where it was `typeof` before.
const TYPE_OF_CAPTURED = known_names(Core, (:_typeof_captured_variable, :Typeof))
# These call nothing that they are handed.
const NEVER_CALLS = union(ONLY_PICKS, ONLY_LOOKS, Any[+, -, *, /, \, ^, ==, !=, <, <=, >, >=, isless, isequal, max, min, muladd, copy,
    deepcopy, collect, similar, zeros, ones, fill, trues, falses, vcat, hcat, cat, repeat, Base.vect, Base.materialize, iterate,
    Base.indexed_iterate, first, last, zero, one, oneunit, eltype, isempty, in, dot, convert, oftype, promote, vec, reshape, view, readonly_gather,
    adjoint, transpose, zip, enumerate, haskey, string, throw, Base.structdiff], TYPE_OF_CAPTURED)
# All of Julia's functions that write into nothing they are handed. A function that they
# are handed may, and is asked by itself. Julia proves many of these too, but not on every
# version, and nothing that makes an array.
const ONLY_READS = union(NEVER_CALLS, CALLS_WITH_ENTRIES, MAKES_NEW,
    # Arrays, lists and what runs over them.
    known_names(Base, (:length, :size, :axes, :eachindex, :firstindex, :lastindex, :ndims, :keys, :values, :pairs, :get, :only, :hash,
        :permutedims, :circshift, :replace, :stack, :hvcat, :typed_vcat, :typed_hcat, :typed_hvcat, :selectdim, :dropdims, :eachcol, :eachrow,
        :eachslice, :issorted, :allunique, :issubset, :union, :intersect, :setdiff, :merge, :mergewith, :findmax, :findmin, :searchsorted,
        :searchsortedfirst, :searchsortedlast, :partialsort, :partialsortperm, :isapprox, :skipmissing, :checkbounds, :isassigned, :maybeview,
        :dotview, :tail, :front, :setindex, :range, :(:), :(=>), :rest, :split_rest, :to_index, :rot180, :rotl90, :rotr90, :symdiff, :isdisjoint,
        :issetequal, :indexin, :invperm, :isperm, :promote_shape, :hvncat, :≉, :⊇, :⊈, :⊉, :⊊, :⊋, :objectid)),
    known_names(Base.Broadcast, (:broadcastable, :combine_axes, :broadcast_axes, :broadcast_shape, :instantiate)),
    known_names(Base.Iterators, (:map, :filter, :product, :flatten, :partition, :take, :drop, :reverse)),
    # Internal ones that packages call with an array.
    known_names(Base, (:mightalias, :dataids, :unalias, :unaliascopy, :reducedim_init, :reduced_indices, :unsafe_indices, :_cat, :_collect,
        :to_indices, :to_index, :summarysize, :print_to_string)),
    known_names(Base.Broadcast, (:broadcast_unalias, :preprocess)),
    known_names(LinearAlgebra, (:norm2, :normInf, :generic_norm1, :generic_norm2, :generic_normInf, :chkstride1, :copy_oftype,
        :copymutable_oftype, :copy_similar, :promote_leaf_eltypes, :choltype, :wrap)),
    known_names(LinearAlgebra.BLAS, (:dot, :nrm2, :asum)), known_names(LinearAlgebra.LAPACK, (:chkfinite,)),
    # These call what they are handed, or hand it back.
    known_names(Base, (:|>, :ntuple, :invokelatest, :afoldl, :identity, :ifelse, :something, :coalesce)),
    # Numbers. Some take a matrix, and give a new one.
    known_names(Base, (:abs, :abs2, :sign, :signbit, :copysign, :flipsign, :exp, :exp2, :exp10, :expm1, :log, :log2, :log10, :log1p, :sqrt,
        :cbrt, :hypot, :sin, :cos, :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh, :asinh, :acosh, :atanh, :sincos, :sinpi, :cospi, :sec, :csc,
        :cot, :float, :real, :imag, :conj, :floor, :ceil, :round, :trunc, :mod, :rem, :div, :fld, :cld, :mod1, :divrem, :fldmod, :clamp, :minmax,
        :cmp, :isnan, :isfinite, :isinf, :isone, :iszero, :isodd, :iseven, :isreal, :isinteger, :ismissing, :isnothing, :!, :&, :|, :xor, :~, :<<,
        :>>, :>>>, :gcd, :lcm, :factorial, :binomial, :widen, :ldexp, :significand, :exponent, :frexp, :modf, :deg2rad, :rad2deg, :literal_pow,
        :typemax, :typemin, :eps, :floatmin, :floatmax, :signed, :unsigned, :complex, :reim, :cis, :evalpoly, :csch, :sech, :coth, :acsc, :asec,
        :acot, :acsch, :asech, :acoth, :sind, :cosd, :tand, :sincosd, :secd, :cscd, :cotd, :asind, :acosd, :atand, :asecd, :acscd, :acotd)),
    # Text, for a message.
    known_names(Base, (:print, :println, :printstyled, :show, :repr, :sprint, :summary, :join, :lpad, :rpad, :error, :nameof, :supertype)),
    known_names(LinearAlgebra, (:norm, :opnorm, :normalize, :cross, :kron, :tr, :det, :logdet, :logabsdet, :rank, :cond, :condskeel, :nullspace,
        :pinv, :diag, :diagm, :triu, :tril, :issymmetric, :ishermitian, :isposdef, :isdiag, :istriu, :istril, :isbanded, :issuccess, :factorize,
        :cholesky, :lu, :qr, :lq, :ldlt, :bunchkaufman, :svd, :svdvals, :eigen, :eigvals, :eigvecs, :eigmin, :eigmax, :schur, :hessenberg,
        :lyap, :sylvester, :checksquare, :diagind, :hermitianpart, :symmetric, :hermitian, :diagview)))
# `Statistics` is not loaded for this. These are its functions that only read.
const READS_FOR_STATISTICS = (:mean, :median, :quantile, :var, :varm, :std, :stdm, :cov, :cor, :middle, :_mean, :_var, :centralize_sumabs2)
# What a constructor of Julia's makes without writing into what it is handed.
const MADE_WITHOUT_WRITING = Union{Number,AbstractArray,Tuple,NamedTuple,AbstractDict,AbstractSet,Ref,Pair,AbstractString,AbstractChar,Symbol,Expr,
    Exception,Base.Generator,Base.Iterators.Zip,Base.Iterators.Enumerate,Base.Broadcast.Broadcasted,LinearAlgebra.Factorization,Some,Nothing,
    Base.SkipMissing,(getglobal(Base.Iterators, name) for name in (:Reverse, :Filter, :Flatten, :Take, :Drop, :TakeWhile, :DropWhile, :Cycle, :Rest,
        :Repeated, :Accumulate, :PartitionIterator, :Count))...,
    # Types that are called to ask about the type of an operand.
    Base.IteratorSize,Base.IteratorEltype,IndexStyle,Base.Broadcast.BroadcastStyle,Base.OrderStyle,Base.ArithmeticStyle,Base.RangeStepStyle}
# Reading from one of these, or writing text into it, changes it.
const CHANGED_BY_READING = Union{IO,Base.Iterators.Stateful,AbstractChannel}
# Values that call the functions they hold.
const HOLDS_WHAT_IT_CALLS = Union{ComposedFunction,Base.Fix1,Base.Fix2,Base.Splat}
"""
Whether Julia's function `f`, called with a signature of these types, writes into none of
its operands itself. Julia is asked first: it proves that for some calls. What a function
does that `f` is handed is not part of the answer.
"""
only_reads(f, types) = f isa Type ? f <: MADE_WITHOUT_WRITING : is_listed(f) || types[1] <: HOLDS_WHAT_IT_CALLS || is_proven(f, types)
is_listed(f) = f in ONLY_READS || f in WRITES_FIRST || is_harmless(f) ||
    f isa Function && is_statistics(Base.moduleroot(parentmodule(f))) && nameof(f) in READS_FOR_STATISTICS
# With a type of the author's the proof can be wrong on 1.10, so it does not count.
is_proven(f, types) = f isa Function && !any(T -> !isempty(held_in(T)), types) &&
    Core.Compiler.is_effect_free(Base.infer_effects(f, Tuple{types[2:end]...}))
"""
The types of the author's among which `T` is or which it names, where Julia's code may
call the author's methods for them. A function of the author's is only called, and what
it holds is reached by its own code, which is read. So is an object under a dot, `f.(x)`.
An array type without memory, such as an `SVector`, does not count, only what it names.
"""
function own_data_in(T, found = Any[])
    T isa Union && return (own_data_in(T.a, found); own_data_in(T.b, found))
    T isa TypeVar && return own_data_in(T.ub, found)
    T isa Core.TypeofVararg && return own_data_in(isdefined(T, :T) ? T.T : Any, found)
    T isa Type && !(T <: Type) || return found
    named = Base.unwrap_unionall(T)
    of_the_author(T) && !by_convention(home_of(T)) && !is_without_memory(T) && return T <: Function || is_among(T, found) ? found : push!(found, T)
    # `Union{A{T},B{T}} where T`: each part with its own `where`.
    named isa Union && return (own_data_in(Base.rewrap_unionall(named.a, T), found); own_data_in(Base.rewrap_unionall(named.b, T), found))
    named isa DataType || return found
    called = named <: Base.Broadcast.Broadcasted && length(named.parameters) == 4 && is_called(named.parameters[3]) ? 3 : 0
    foreach(k -> k == called || own_data_in(named.parameters[k], found), eachindex(named.parameters))
    found
end
# Nothing can be written into such an array or through it, and Julia's code hands it alone to
# the methods that read it.
is_without_memory(T) = T <: AbstractArray && !can_be_written(T)
"Whether a value of type `T` is an object of the author's that can be called."
is_called(T::Union) = all(is_called, Base.uniontypes(T))
is_called(T) = T isa Type && !(T <: Function) && of_the_author(T) && !isempty(Base._methods_by_ftype(Tuple{T,Vararg{Any}}, -1, Base.get_world_counter()))
"""
Whether the type `T` leaves open what stands there, or in what it names, so that it may be
an object of the author's. An open type of the author's shows whose it is. A function is
asked by `may_be_unknown`. With `asked`, an abstract type is open only where the author has
a type that holds something and can stand there.
"""
function leaves_open(T, asked=nothing)
    inside(U) = leaves_open(U, asked)
    T isa Union && return inside(T.a) || inside(T.b)
    T isa TypeVar && return inside(T.ub)
    T isa Core.TypeofVararg && return !isdefined(T, :T) || inside(T.T)
    T isa Type && T !== Union{} && !(T <: Union{Type,Function}) && !of_the_author(T) || return false
    named = Base.unwrap_unionall(T)
    named isa DataType || return inside(named)
    isabstracttype(named) && (asked === nothing || may_be_own(T, asked)) || any(inside, named.parameters)
end
# One of Julia's arrays can hold an array or a number of the author's, as a view does, and
# one of its other types anything.
function may_be_own(T, asked)
    met!(asked)
    held = T <: Number ? Number : T <: AbstractArray ? Union{AbstractArray,Number} : Any
    any(N -> N <: held, own_types(asked))
end
# These look at what stands there, and call no method of the author's for it.
const LOOKS_ONLY = union(ONLY_LOOKS, Any[tuple, identity, ifelse], TYPE_OF_CAPTURED)
# The last ones take keywords apart.
const LOOKS_INTO_JULIAS = identity_table(Any[getindex, iterate, Base.indexed_iterate, length, size, axes, eachindex, firstindex, lastindex, first, last,
    keys, values, pairs, isempty, haskey, Base.structdiff])
# A list, a tuple or a `Ref` holds what it is given, unless that has to be converted first,
# which an author's method for `convert` may do.
function puts_as_is(f, types)
    f isa Type && f <: Exception && return true
    fits(E) = all(T -> T <: E, types)
    f === Base.vect && return length(types) < 2 || all(isconcretetype, types) && fits(promote_type(types...))
    f isa Type && f <: Union{Tuple,NamedTuple,Base.RefValue} || return false
    f isa DataType || return f <: Base.RefValue || fits(Union{Tuple,NamedTuple})
    fits(f <: Base.RefValue ? eltype(f) : f <: NamedTuple ? Union{f,f.parameters[2]} : f)
end
calls_nothing_own(f, types, veiled) = f in LOOKS_ONLY && !(f === getproperty && veiled[2]) || is_harmless(f) || puts_as_is(f, types[2:end]) ||
    f in LOOKS_INTO_JULIAS && types[2] <: Union{Array,Tuple,NamedTuple} && all(T -> isempty(own_data_in(T)), types[3:end]) && !any(veiled[3:end])
# These call it with one entry of the operand behind it, and with nothing else.
const CALLS_WITH_ONE = union(setdiff(CALLS_WITH_ENTRIES, Any[reduce, foldl, foldr, mapreduce, mapfoldl, mapfoldr, accumulate]),
    Any[Base.Iterators.filter, Base.Iterators.Filter])
# These hand on the entries of what they are given one by one, and the whole of it to nobody.
const HANDS_ENTRIES = union(CALLS_WITH_ONE, Any[Base.materialize, zip, enumerate, iterate])
# What the function gives, these only put away. `sum` hands it to `+`.
const KEEPS_RESULTS = identity_table(Any[map, foreach, filter, Base.Generator, Base.Iterators.filter, Base.Iterators.Filter])
"""
The type of the entries that Julia's code takes out of a value of type `T`, one by one, or
`Any` if that is not known. A lazy one, such as a generator, gives what its function gives.
"""
function entry_type(T)
    T isa DataType && isconcretetype(T) || return Any
    E = T <: Base.Iterators.Zip || T <: Base.Iterators.ProductIterator ? Tuple{map(entry_type, fieldtypes(T.parameters[1]))...} :
        T <: Base.Iterators.Enumerate ? Tuple{Int,entry_type(T.parameters[1])} :
        T <: Base.Iterators.Filter ? entry_type(T.parameters[2]) :
        T <: Base.Generator ? given_by(T.parameters[2], entry_type(T.parameters[1])) :
        T <: Base.Broadcast.Broadcasted ? (isempty(own_data_in(Tuple{T.parameters[1],T.parameters[2]})) ?
            given_by(T.parameters[3], map(entry_type, fieldtypes(T.parameters[4]))...) : Any) :
        T <: Union{Array,Base.RefValue,Tuple,Number} || T <: Union{AbstractArray,Base.Iterators.Reverse,Base.Iterators.Take,Base.Iterators.Drop,Base.SkipMissing} &&
            isempty(own_data_in(T)) ? eltype(T) : Any
    E === Union{} ? Any : E
end
# Not so one of the standard library, which `of_the_author` counts as the author's.
is_read(F) = of_the_author(F) && !by_convention(home_of(F))
# What a function gives. One of the author's is read where it is handed over. One of Julia's
# is not, and may mean a method of the author's: that must not get an array either.
given_by(F, entries...) = F isa Type && (is_read(F) || !any(can_be_written, (F, entries...))) ? Core.Compiler.return_type(Tuple{F,entries...}) : Any
"""
Whether all that a method can meet in this call of Julia's are entries into which nothing
can be written, such as numbers. A law `Normal(mu, sigma)` of the author's may then stand
beside the array, as in `logpdf.(Ref(d), x)`: a method for it gets no array.
"""
function meets_entries(f, types, given)
    meets(T) = !can_be_written(T) || !can_be_written(entry_type(T))
    f === Base.materialize! && return length(types) == 3 && types[2] <: Array && meets(types[3])
    # Julia's code takes the entries out of each operand by the operand's own methods.
    asked(ks) = all(k -> meets(types[k]) || !given[k] && isempty(own_data_in(types[k])), ks)
    if is_one_of(f, (broadcast, Base.broadcasted))
        # An object without a `Ref` can bring its own way to run the dots, which gets all of it.
        made = Core.Compiler.return_type(Tuple{typeof(Base.broadcasted),types[2:end]...})
        return made isa DataType && made <: Base.Broadcast.Broadcasted && meets(made) && asked((length(types) > 2 && is_read(types[2]) ? 3 : 2):length(types))
    end
    f in HANDS_ENTRIES && length(types) > 1 || return false
    calls = length(types) > 2 && f in CALLS_WITH_ONE && is_read(types[2])
    asked((calls ? 3 : 2):length(types)) &&
        (!calls || !given[2] || f in KEEPS_RESULTS || !can_be_written(given_by(types[2], entry_type(types[3]))))
end
"""
With what type of entry Julia's `f` calls the function `F` that its operand `k` is or
holds, or `Any` where it may call it with something else too. The function of a
generator and the one of a filter are called with the entries of what they run over.
"""
function called_with(F, f, types, k)
    # In `w .* g.(x)` the outer dots hold `g`. It sees the entries of `x`, even when
    # the result of `g` has another type. An explicit style shifts the callable
    # to the next argument. Only infer the operand for the ordinary signature.
    T = types[k]
    if f === Base.broadcasted && k > 2 && typeintersect(types[2], Base.Broadcast.BroadcastStyle) === Union{} &&
            isconcretetype(T) &&
            T <: Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle,Nothing,F,<:Tuple{Any}}
        args = T.parameters[4]
        isconcretetype(args) && !(F in held_in(args)) && return entry_type(fieldtype(args, 1))
    end
    F === types[k] || return (found = Any[]; entries_for!(found, F, types[k]); length(found) == 1 ? only(found) : Any)
    f === ntuple && k == 2 && return Int
    # Keywords stand behind, but `map(f, xs, ys)` takes a named tuple as `ys`.
    f in CALLS_WITH_ONE && k == 2 && (length(types) == 3 || length(types) == 4 && types[4] <: NamedTuple && !is_one_of(f, (map, foreach, broadcast, Base.broadcasted))) ?
        entry_type(types[3]) : Any
end
# One for each place in `T` where `F` stands.
function entries_for!(found, F, T)
    T === F && return push!(found, Any)
    has_parameters(T) || return T isa Type && is_among(F, named_in(T)) ? push!(found, Any) : found
    over, own = T <: Base.Generator && length(T.parameters) == 2 ? T.parameters : T <: Base.Iterators.Filter && length(T.parameters) == 2 ? reverse(collect(T.parameters)) : (nothing, nothing)
    own === F && over isa Type && return entries_for!(push!(found, entry_type(over)), F, over)
    foreach(X -> entries_for!(found, F, X), parameters_of(T))
    found
end
# These call a function that they find among their operands, or in a list that is one.
const CALLS_THE_REST = union(CALLS_WITH_ENTRIES, Any[|>, Base.invokelatest, ntuple])
# Keywords stand in a named tuple, as in `sort(xs; by = f)`.
may_be_a_function(T) = T <: NamedTuple || !isconcretetype(T) && typeintersect(T, Function) !== Union{}
calls_the_rest(T) = any(N -> N <: Base.Splat || N isa DataType && isdefined(N, :instance) && N.instance in CALLS_THE_REST, named_in(T))
# Whether Julia's `G` has a method that takes one of the types `Xs`. `abs` takes no array.
takes_one(G, Xs) = any(Base._methods_by_ftype(Tuple{Core.Typeof(G),Vararg{Any}}, -1, Base.get_world_counter())) do m
    any(Base.unwrap_unionall(m.method.sig).parameters[2:end]) do P
        P = Base.rewrap_unionall(P isa Core.TypeofVararg ? (isdefined(P, :T) ? P.T : Any) : P, m.method.sig)
        any(X -> typeintersect(P, X) !== Union{}, Xs)
    end
end
"Whether Julia's function `f` hands what an operand of type `T` holds to a function so that it could be written into."
hands_on(f, T) = !((f isa Type && f <: Base.Generator || f in CALLS_WITH_ENTRIES) && only_numbers_in(T))
# By its name, or as one of the compiler's own.
writes_by_name(f) = f in STORES || f isa Function && (name = String(nameof(f)); endswith(name, '!') && name != "!")
"Whether a value of type `T` is or holds a function of Julia's that writes, as `Base.Fix2(fill!, 0)` does."
holds_a_writer(T) = any(N -> N isa DataType && isdefined(N, :instance) && writes_by_name(N.instance), named_in(T))
"Whether a value of type `T` may be a function that is not known here, or hold one, as a `Vector{Function}` does."
may_be_unknown(T) = !only_numbers_in(T) && any(U -> U <: Core.OpaqueClosure || !isconcretetype(U) && !(U <: Type) && typeintersect(U, Function) !== Union{}, named_in(T))
# Asked for the module of each method, and the path of a package takes a while to find.
by_convention(m::Module) = (root = Base.moduleroot(m); get!(() -> by_convention(root, nothing), get!(IdDict{Module,Bool}, task_local_storage(), :by_convention)::IdDict{Module,Bool}, root))
# From Julia 1.12 on the compiler is a top module of its own.
by_convention(root, _) = root in (Base, Core, Base.moduleroot(Core.Compiler)) || is_statistics(root) || (path = pathof(root)) !== nothing && startswith(path, Sys.STDLIB)
# From Julia 1.11 on it can also come from the registry, and lies in another folder then.
is_statistics(root) = Base.PkgId(root).uuid === Base.UUID("10745b16-79ce-11e8-11f9-7d13ad32a3b2")
# Julia has no module for a union, and a loaded package can have a method for `Type{Union{Missing,Theirs{T}}}`, as CategoricalArrays has.
# These are the modules of all its parts, in the order that Julia chooses.
homes_of(F) = F isa TypeVar ? homes_of(F.ub) : F isa UnionAll ? homes_of(Base.unwrap_unionall(F)) :
    F isa Union ? [homes_of(F.a); homes_of(F.b)] : Base.isType(F) ? homes_of(named_type(F)) : Module[parentmodule(F)]
"The module of `F`. For a union that of its first part that is not Julia's or its standard library's, and else of its last."
home_of(F) = (homes = homes_of(F); homes[something(findfirst(!by_convention, homes), end)])
# What can be written into through a value of type `T`, or what it holds.
can_be_written(T) = !(T <: Union{AbstractString,Symbol,Type,Module,Nothing}) && (!isbitstype(T) || holds_an_address(T))
# A type without references of Julia's can still hold the address of an array.
holds_an_address(T) = T <: Ptr || any(holds_an_address, fieldtypes(T))
# What an array can be put into, to be taken out again.
can_hold(T) = can_be_written(T) && !(T <: Union{AbstractArray,Ref,AbstractDict,AbstractSet} && isbitstype(eltype(T)))

"""
Whether the call with the signature `sig` writes into one of its operands or into what
one holds. A function of the author's is read, with all that it calls, before functions
are inlined. One of Julia's own, or of its standard library, is not read. It writes if its
name ends in `!`. It only reads if Julia proves that, see `is_proven`, or if it is on the
list `ONLY_READS`. Any other counts as writing. So does what is not known: a function out
of a list, the address of an array, and an operand whose type is or names one of the
author's, for which Julia's code may call the author's own methods, such as `iterate`.

One of Julia's functions that gets an array beside an array type of the author's without
memory counts as writing too, see `why_beside_memory`.

The same holds for an operand that holds something from outside and of which the compiler
does not know that it is of the author's type, as for an object in a field
`data::AbstractVector` or in a field without a type.

Where the type of an operand is open, the author's methods that the call may mean are
read too, as an own method of `dot` for `dot(x, KEPT[])` with `KEPT::Ref{Any}`.

Not found is a write by such a method into an array that Julia's code hands to it, where
the author's object holds nothing from outside and its type is not known, as in
`in(x, KEPT[])` with an own method of `==` for what is in that list. Nor are an own type
and its methods found where a type is open and they are in the module of another package
than the function's: to count every package that is loaded would refuse too much.

Of the usual functions that compute with whole arrays none is refused for an array of
numbers: `kron`, `det`, `inv`, `lu`, `qr`, `eigen`, `accumulate`, `findall`, `unique`,
`circshift` and `quantile` are on the list.
"""
writes_into_operands(sig) = why_it_writes(sig) !== nothing
"""
What a refusal says about a call that `writes_into_operands`, or `nothing`. The call stands
in code of the modules `around.modules`, whose types may be what an open type hides. Where the
gradient is called, `standing` has for each open place the type of the field and the type of what
then stands there, Julia's too: an operand of the field's type has that one. While the gradient
is written, `meets` is told whether the answer can depend on what will stand there.
"""
function why_it_writes(sig, around = NOWHERE, standing = (), meets = nothing)
    types = Any[sig.parameters...]
    # What an object of the author's keeps for itself is not what the call is given.
    given = Bool[!of_the_author(types[1]) && can_be_written(types[1]), map(can_be_written, types[2:end])...]
    any(given) || return nothing
    asked = WriteAnswers(Dict{Any,NTuple{4,Bool}}(), "", Dict{Module,Union{Nothing,Vector{Any}}}(), false, around.kernel, collect(Any, standing), meets)
    writes = try
        foreach(m -> is_from(asked, m), around.modules)
        foreach(T -> foreach(N -> foreach(m -> is_from(asked, m), homes_of(N)), held_in(T)), types)
        stands_there!(asked, standing)
        # What follows calls itself in a circle. Julia infers it once from here, and not again
        # and again for each caller that does not know `sig`, which took minutes.
        first(Base.inferencebarrier(call_writes)(signature_function(sig), types, given, [leaves_open(T, asked) for T in types], Any, asked))::Bool
    catch e
        e isa InterruptException && rethrow()
        first(not_known(asked, " may write into an array it is given, and its code could not be read (", first(split(sprint(showerror, e), '\n')), ")"))
    end
    !writes ? nothing : isempty(asked.why) ? SURELY_WRITES : asked.why
end
const SURELY_WRITES = " writes into an array it is given"
# Of a package that is in `asked` for no other reason only these types count.
function stands_there!(asked, standing)
    own = unique!(reduce(vcat, (own_data_in(S) for (_, S) in standing); init = Any[]))
    new = Set{Module}()
    for N in own, m in (home_of(N), Base.moduleroot(home_of(N)))
        haskey(asked.from, m) || (push!(new, m); asked.from[m] = Any[])
        m in new && push!(asked.from[m], N)
    end
end
"""
The types `open` of the fields that a check would look into, and whether the code of the call
`found` a value whose type leaves open what it is. If it met none, `why_it_writes` says the same
for all that can stand in these fields: it uses that only in `stand_in`, `may_be_own` and `own_methods`.
"""
mutable struct MeetsOpen
    const open::Vector{Any}
    found::Bool
end
MeetsOpen(open) = MeetsOpen(open, false)
met!(asked) = asked.meets === nothing || (asked.meets.found = true)
can_come_from(T, P) = !(T isa Type) || !isconcretetype(T) && !(T <: Type) && typeintersect(T, P) !== Union{}
# The answers so far, what is not known about a call, where that is why one is a yes, and
# the modules of the author's code read so far, with their top modules. Each has the types
# in it that hold something, once they were asked for.
mutable struct WriteAnswers
    known::Dict{Any,NTuple{4,Bool}}
    why::String
    from::Dict{Module,Union{Nothing,Vector{Any}}}
    # Whether code with a `try` was read. A call that throws need not end the gradient then.
    tries::Bool
    # The top modules that the kernel's own can be.
    kernel::Vector{Module}
    # Pairs of a field's open type and the type that stands there when the gradient is called, or none while it is written.
    standing::Vector{Any}
    meets::Union{Nothing,MeetsOpen}
end
is_from(asked, m::Module) = by_convention(m) || foreach(M -> get!(asked.from, M, nothing), (m, Base.moduleroot(m)))
function own_types(asked)
    for (m, types) in asked.from
        types === nothing && (asked.from[m] = types_in(m))
    end
    Iterators.flatten(values(asked.from))
end
function types_in(m::Module, found = Any[])
    for name in names(m; all = true)
        isdefined(m, name) && !Base.isdeprecated(m, name) || continue
        x = getglobal(m, name)
        x isa Module ? x !== m && parentmodule(x) === m && !by_convention(x) && types_in(x, found) :
            x isa Type && !(x <: Function) && !isempty(own_data_in(x)) && push!(found, x)
    end
    found
end
# The author's methods that a call may mean, since a type in it is open.
function own_methods(callee, asked)
    any(leaves_open, callee.parameters[2:end]) || return ()
    met!(asked)
    found = Base._methods_by_ftype(callee, -1, Base.get_world_counter())
    found === nothing ? () : [m for m in found if haskey(asked.from, Base.moduleroot(m.method.module))]
end
function not_known(asked, what...)
    isempty(asked.why) && (asked.why = sprint(print, what...))
    true, true, true, true
end

# Whether the author has a method that this call may run.
function has_own_method(callee)
    found = Base._methods_by_ftype(callee, -1, Base.get_world_counter())
    found isa Vector && any(m -> !by_convention(m.method.module), found)
end
"""
The type of the author's whose methods Julia's code calls to read a value of type `T`, or
`nothing`: `T` itself, or what one of Julia's arrays computes its entries from, as a view of
an own array does, and a range or an adjoint of own numbers. Numbers that hold no array have
nothing to write into there, and neither has an array without memory. For what a `Ref`, an `Array` or a dictionary holds Julia calls none,
unless the author has one for that `Array` or `Ref` itself, which is not looked for here.
"""
function read_by_own_methods(T)
    T isa Type && !(T <: Union{Function,Type}) || return nothing
    is_read(T) && !is_without_memory(T) && return T
    T <: Union{Array,Base.RefValue,AbstractDict,Tuple,NamedTuple} && return nothing
    own = own_data_in(T)
    T <: AbstractArray && filter!(O -> O <: AbstractArray || holds_what_can_be_written(O), own)
    isempty(own) ? nothing : first(own)
end
# A name in an object, as in `Key(:a)`, is no array, though Julia stores it by its address.
holds_what_can_be_written(T) = T <: Ptr || can_be_written(T) && !(isconcretetype(T) && !ismutabletype(T) && !any(holds_what_can_be_written, fieldtypes(T)))
# Which methods Julia calls for it differs from version to version, so none is looked into.
by_own_methods(O) = string(" reads a `", nameof(Base.unwrap_unionall(O)), "` with Julia's code, which may call any method of that type")
is_own_array(N, kernel) = N <: AbstractArray && is_read(N) && is_without_memory(N) && Base.moduleroot(home_of(N)) in kernel
"""
What a refusal says where one of Julia's functions gets an array with memory beside an array
type of the author's, without memory and under one of the top modules `kernel`, or `nothing`.
Julia's method can hand both on to a method of the author's that nothing asks: `p' * x` runs
`dot(p, x)`, which may write into `x` or give another slope than the rule. `given` marks the
operands that may be written into. Under a dot the type gets no other operand, unless
`why_its_dots_write` finds a way.
"""
function why_beside_memory(f, types, given, kernel)
    (isempty(kernel) || f in LOOKS_ONLY || is_harmless(f) || puts_as_is(f, types)) && return nothing
    for (k, T) in enumerate(types)
        why = given[k] ? why_held_beside(T, kernel) : nothing
        why === nothing || return why
        is_one_of(f, (broadcast, Base.broadcasted)) && continue
        any(j -> j != k && given[j] && !(types[j] <: Function), eachindex(types)) || continue
        for N in named_in(T)
            is_own_array(N, kernel) && return string(" gets an array beside a `", name_of_type(N), "`, and Julia's code may hand both to another method of yours. Write the call with dots, or give it `Array(…)` of the `", name_of_type(N), "`")
        end
    end
end
name_of_type(T) = nameof(Base.unwrap_unionall(T))
"""
The same for one operand of type `T` that is, or has in it, an object of Julia's that holds both
arrays, such as the `zip` of the two. That alone writes into nothing, so it is refused only if the
author has a method for it, such as `iterate(::Zip{Tuple{Mine,Vector{Float64}}})`.
"""
function why_held_beside(T, kernel)
    for M in named_in(T)
        # What a list or a `Ref` holds stands in `named_in` on its own, and dots are asked elsewhere.
        can_be_written(M) && !is_read(M) && !(M <: Union{Array,Base.RefValue,Base.Broadcast.Broadcasted,Function}) || continue
        k = findfirst(N -> is_own_array(N, kernel), named_in(M))
        m = k === nothing ? nothing : own_method_for(M, kernel)
        m === nothing || return string(" reads a `", name_of_type(M), "` that holds an array beside a `", name_of_type(named_in(M)[k]), "`, and your method of `", m.name, "` for it may write into that array")
    end
end
"""
A method of the author's, out of the top modules `kernel`, by which one of Julia's functions takes an
object of Julia's type `M`, or `nothing`. All functions of Julia and of its standard library are
asked, once for a type and a state of the session. A method for `Any` is for no type. One for a
tuple, a dictionary or an array has to name a type of the author's: `similar(a::Mine, n::Tuple)`
and `x::AbstractVector + p::Mine` name none there.
"""
function own_method_for(M, kernel)
    world = Base.get_world_counter()
    known = get!(() -> Dict{Any,Any}(), task_local_storage(), :own_methods_for)
    get!(known, (M, kernel, world)) do
        named = M <: Union{Tuple,NamedTuple,AbstractDict,AbstractArray}
        for m in unique([filter(by_convention, Base.loaded_modules_array()); Base.Broadcast; Base.Iterators]), name in names(m; all = true)
            f = isdefined(m, name) && !Base.isdeprecated(m, name) ? getfield(m, name) : nothing
            f isa Function || continue
            for k in 1:4, x in something(Base._methods_by_ftype(Tuple{Core.Typeof(f),ntuple(_ -> Any, k - 1)...,M,Vararg{Any}}, -1, world), ())
                Base.moduleroot(x.method.module) in kernel || continue
                given = Base.unwrap_unionall(x.method.sig).parameters
                P = given[min(k + 1, end)]
                P isa Core.TypeofVararg && (P = isdefined(P, :T) ? P.T : Any)
                P isa TypeVar && (P = P.ub)
                P !== Any && (!named || any(is_read, named_in(P))) && return x.method
            end
        end
        nothing
    end
end
# What Julia's dots run over for an operand of type `T`, such as a `Ref` of an object.
under_a_dot(T) = Core.Compiler.return_type(Tuple{typeof(Base.broadcastable),T})
# The style by which Julia runs the dots over what stands in `over`, or `Union{}` if it throws.
style_over(over) = Union{} in over ? Union{} : Core.Compiler.return_type(Tuple{typeof(Base.Broadcast.combine_styles),over...})
# How `broadcasted(f, xs...)` calls itself again, with the style in front, or `nothing` if it
# throws before. The author can have a method for that which names their `f` alone.
function with_a_style(F, types)
    over = Any[under_a_dot(T) for T in types]
    style = style_over(over)
    style === Union{} ? nothing : Tuple{typeof(Base.broadcasted),style,F,over...}
end
is_static_arrays(root) = Base.PkgId(root).uuid in (Base.UUID("90137ffa-7385-5640-81b9-e52037218182"), Base.UUID("1e83bf80-4336-4d27-bf5d-d5a4f845583c"))
"""
What a refusal says where a style that is not Julia's runs the dots over operands of the types
`types`, or `nothing`. Its methods get all the operands, so that one may write into another. An
`SVector` beside a `Vector` leaves the dots to Julia's style.

The dots of `StaticArrays` alone, told by the type of the style, are taken to go entry by entry
and to write into nothing they are given. So its style runs them over arrays without memory, and over those that the kernel's
own dots have `made`. Any other is refused there too in a statement of the kernel (`apart`),
which the gradient takes entry by entry: the dots of two `ArrayPartition`s of
`RecursiveArrayTools` go part by part, and gave a wrong slope. So did `sum(abs2, x)` over data
with a style of the author's, since the gradient writes it with dots.
"""
function why_not_by_its_style(types; made = falses(length(types)), apart = false)
    written = map(can_be_written, types)
    any(written) || apart || return nothing
    over = Any[under_a_dot(T) for T in types]
    style = style_over(over)
    own = filter(is_read, named_in(style))
    isempty(own) && !isconcretetype(style) && style !== Union{} &&
        (own = filter(T -> has_own_method(Tuple{Type{Base.Broadcast.BroadcastStyle},Type{T}}), over))
    isempty(own) && return nothing
    trusted = style isa DataType && all(N -> is_static_arrays(Base.moduleroot(home_of(N))), Any[style, own...])
    by = string(" is run by the methods for `", nameof(Base.unwrap_unionall(first(own))), "`, which ")
    any(k -> written[k] && !(trusted && made[k]), eachindex(types)) && return by * "may write into an array it is given"
    apart && !trusted ? by * "need not go entry by entry" : nothing
end
# By the name of the type: `Broadcasted{<:Any,<:Any,typeof(f)}` says more than the bounds of `Broadcasted` allow, and is no subtype of it.
names_the_dots(P) = P isa TypeVar ? names_the_dots(P.ub) : P isa Union ? any(names_the_dots, Base.uniontypes(P)) :
    (T = Base.unwrap_unionall(P)) isa DataType && T.name === Base.unwrap_unionall(Base.Broadcast.Broadcasted).name || P isa Type && P !== Union{} && P <: Base.Broadcast.Broadcasted
"""
The methods for Julia's `Broadcasted` that are not Julia's own, such as `copyto!(::AbstractArray,
::Broadcasted{Mine})`. Any function of `Base` can have one, so all are asked, once for a state
of the session: that takes 30 ms.
"""
function methods_for_the_dots()
    world = Base.get_world_counter()
    known = get(task_local_storage(), :methods_for_the_dots, nothing)
    known !== nothing && first(known) == world && return last(known)
    found = Method[]
    for m in (Base, Base.Broadcast), name in names(m; all = true)
        f = isdefined(m, name) ? getfield(m, name) : nothing
        f isa Function || continue
        for first_two in ((Base.Broadcast.Broadcasted,), (Any, Base.Broadcast.Broadcasted))
            methods = Base._methods_by_ftype(Tuple{Core.Typeof(f),first_two...,Vararg{Any}}, -1, world)
            for x in something(methods, ())
                by_convention(x.method.module) || !any(names_the_dots, Base.unwrap_unionall(x.method.sig).parameters) || push!(found, x.method)
            end
        end
    end
    last(task_local_storage(:methods_for_the_dots, (world, unique(found))))
end
"""
What a refusal says where a method of the author's for Julia's `Broadcasted` gets the operands
of `f.(xs...)`, or `nothing`. A package's methods for a style that is not Julia's are not asked
about, since `why_not_by_its_style` has judged that style. Those from the modules `around` are.

Not found is a method that gets the operands without a `Broadcasted`, such as
`Base.Broadcast.combine_eltypes(::typeof(f), ::Tuple)`.
"""
function why_not_by_a_method_for_the_dots(F, types, around = NOWHERE)
    methods = methods_for_the_dots()
    isempty(methods) && return nothing
    over, own = Any[under_a_dot(T) for T in types], own_roots(around)
    style = style_over(over)
    style === Union{} && return nothing
    # `copyto!` gets the dots with `Nothing` for the style.
    style = Union{style,Nothing}
    # An operand can be dots itself, as in `f.(x) .* y`.
    operands = Tuple{(Union{T,Base.Broadcast.Broadcasted} for T in over)...}
    # Compared one by one: `typeintersect` of two `Broadcasted` that have nothing in common need
    # not be empty.
    function meets(P, sig)
        P isa TypeVar && return meets(P.ub, sig)
        P isa Union && return any(Q -> meets(Q, sig), Base.uniontypes(P))
        its(k) = (X = Base.unwrap_unionall(P).parameters[k]; Base.rewrap_unionall(Base.rewrap_unionall(X isa TypeVar ? X.ub : X, P), sig))
        names_the_dots(P) && all(((k, X),) -> typeintersect(its(k), X) !== Union{}, ((1, style), (3, F), (4, operands)))
    end
    for m in methods
        given = Base.unwrap_unionall(m.sig).parameters
        of_a_style(P) = P isa DataType && !(Base.moduleroot(m.module) in own) && any(is_read, named_in(P.parameters[1]))
        any(k -> k < length(given) && names_the_dots(given[k+1]) && !of_a_style(Base.unwrap_unionall(given[k+1])) &&
                 meets(given[k+1], m.sig) &&
                 typeintersect(m.sig, Tuple{Any,(k == 1 ? (Any,) : (Union{Array,BitArray}, Any))...,Vararg{Any}}) !== Union{}, 1:2) || continue
        return string(" is run by the method of `", m.module, "` for `", m.name, "` of a `Broadcasted`, which need not go entry by entry")
    end
end
"""
What a refusal says about an operand of type `T` under a dot, or `nothing`. A method of the
author's for an `Array` of their numbers is not found, such as `getindex(::Vector{Num}, ::Int)`.
It gets that array alone. If it writes into it after it has read, the slope is wrong where
Julia's own `*` or the like takes the numbers, which the gradient reads a second time.
"""
function why_not_under_a_dot(T, around)
    why = why_held_beside(T, around.kernel)
    why === nothing || return why
    O, callee, given = read_by_own_methods(T), Tuple{typeof(Base.broadcastable),T}, under_a_dot(T)
    own = has_own_method(callee)
    # A number that holds no array can hand none on.
    own || !(O === nothing || O <: Number && !holds_what_can_be_written(O)) || return nothing
    own && !(T <: AbstractArray) && isconcretetype(given) && read_by_own_methods(given) === nothing && return why_it_writes(callee, around)
    by_own_methods(something(O, get(own_data_in(T), 1, T)))
end
# Whether the kernel's own dots have made the array `a`, as `q .- s` does. Its memory is new
# then and holds numbers alone, whatever its type: with an `SVector` it is a `SizedVector`.
function is_made_by_dots(b::Builder, a)
    a isa Symbol || return false
    s = get(b.definitions, a, nothing)
    s isa Statement && s.dotted && (T = atom_type(b, a)) <: AbstractArray && isconcretetype(T) && !can_be_written(eltype(T))
end
"""
The same for the way in which Julia runs the dots of `f.(xs...)`, for operands of the types
`types`. Those that the kernel's own dots have made are marked in `made`.
"""
function why_its_dots_write(f, types, made, around)
    for (T, by_dots) in zip(types, made)
        why = by_dots ? nothing : why_not_under_a_dot(T, around)
        why === nothing || return why
    end
    why_not_by_julias_dots(f, types, made, around)
end
"The same for methods that are not Julia's and run the dots, or a part of them, in place of Julia's own."
function why_not_by_julias_dots(f, types, made, around; F = Core.Typeof(f))
    why = why_not_by_its_style(types; made, apart = true)
    why === nothing || return why
    # The author can have a method for the dots themselves. The gradient goes entry by entry.
    styled, of_julia = with_a_style(F, types), " is run by a method for `broadcasted` that is not Julia's, which need not go entry by entry"
    for callee in (Tuple{typeof(Base.broadcasted),F,types...}, styled)
        callee !== nothing && has_own_method(callee) && return something(why_it_writes(callee, around), of_julia)
    end
    # An operand that is dots itself, as in `f.(x) .* y`, gets there as a `Broadcasted`, also where those give a number. The
    # steps do not say of each operand whether it is, so a method for one refuses `f.(x, y)` without dots inside as well.
    or_dots(over) = (Union{T,Base.Broadcast.Broadcasted} for T in over)
    (has_own_method(Tuple{typeof(Base.broadcasted),F,or_dots(types)...}) ||
        styled !== nothing && has_own_method(Tuple{styled.parameters[1:3]...,or_dots(styled.parameters[4:end])...})) && return of_julia
    why_not_by_a_method_for_the_dots(F, types, around)
end
function why_its_dots_write(b::Builder, f, args)
    types = Any[atom_type(b, a) for a in args]
    something(why_its_dots_write(f, types, Bool[is_made_by_dots(b, a) for a in args], code_around(b)), why_its_dots_are_own(b, f, types), Some(nothing))
end
"What a refusal says where the author has a method for one of the steps in which Julia runs the dots of `f.(xs...)`."
function why_its_dots_are_own(b::Builder, f, types)
    way = own_way(b, broadcast, Core.Typeof(f), types; inner = true)
    way === nothing ? nothing : string(" may come to a method of yours for `", name_of(way), "`, which the gradient does not take")
end
# A dot hands on the entries, and what a `Ref` holds.
entries_under_a_dot(T) = T <: Union{AbstractArray,Ref,Tuple} && T !== Tuple{} ? eltype(T) : T
"What a refusal says about the call `f(args...)` in a kernel's statement if it writes into one of its operands."
function why_it_writes(b::Builder, f, args, dotted::Bool)
    types, around = Any[atom_type(b, a) for a in args], code_around(b)
    # An operand that always throws: the call never runs. No tuple type can name it.
    Union{} in types && return nothing
    made = Bool[is_made_by_dots(b, a) for a in args]
    if dotted
        why = why_its_dots_write(b, f, args)
        why === nothing || return why
    elseif (why = why_beside_memory(b, f, args, types)) !== nothing
        return why
    elseif any(made) && !has_own_method(Tuple{Core.Typeof(f),types...})
        types = Any[by_dots ? Array{eltype(T),ndims(T)} : T for (T, by_dots) in zip(types, made)]
    end
    dotted && (types = map(entries_under_a_dot, types))
    Union{} in types && return nothing
    callee = Tuple{Core.Typeof(f),types...}
    # One without a method is refused further on, with its types.
    Base._methods_by_ftype(callee, -1, Base.get_world_counter()) == [] ? nothing : why_it_writes(callee, around)
end
# Asked where the gradient knows what Julia's method does. Any other function's code is read, or
# taken apart, and each call in it is asked on its own.
function why_beside_memory(b::Builder, f, args, types)
    F = Core.Typeof(f)
    Base.moduleroot(home_of(F)) === Base.moduleroot(b.mod) && return nothing
    why = why_beside_memory(f, types, map(can_be_written, types), code_around(b).kernel)
    why !== nothing && (by_convention(home_of(F)) || has_reverse(b, f, args, types, false)) && !runs_an_own_method(b, f, types) ? why : nothing
end
"""
Whether the call `f(xs...)` with operands of the types `types` runs a method that the kernel's
author has written for a function of Julia's or of a package's, such as a `-` for a type of
theirs, or may run one where the types leave that open. The rules know what the methods compute
that come with the function. Those of another package are taken to do the same, unless a line of
the kernel is a bare call, whose module is not known: that package may be the author's then. Where
code of a package has been taken apart, its methods count as the author's from there on. The `owner` is the
function that the call is for, where `f` is `kwcall`.
"""
function runs_an_own_method(b::Builder, f, types, owner = f)
    # An operand that always throws: the call never runs.
    Union{} in types && return false
    # The rule for a function knows the methods that come with it. One of the author's for their own is no
    # other method either.
    own = setdiff(own_roots(code_around(b)), [Base.moduleroot(home_of(Core.Typeof(owner)))])
    callee = Tuple{Core.Typeof(f),types...}
    found = Base.isdispatchtuple(callee) ? [Base._which(callee; raise = false)] : Base._methods_by_ftype(callee, -1, Base.get_world_counter())
    found isa Vector && any(m -> m !== nothing && !by_convention(m.method.module) && Base.moduleroot(m.method.module) in own, found)
end
# The method of a law, as in `d.logpdf`, is no value with a type here.
"Whether Julia runs a method of the author's for `f(args...)`."
runs_an_own_call(b::Builder, f, args) = !any(a -> any(x -> x isa LawMethod, leaves(a)), args) &&
    runs_an_own_method(b, f, Any[atom_type(b, a) for a in args])
# What Julia's `sum`, `maximum` and `minimum` hand to `mapreduce`.
reduces_with(f) = f === sum ? Base.add_sum : f === maximum ? max : min
"""
`f(g, x)` for a `sum`, a `maximum` or a `minimum` where Julia runs a method of the author's: one
for `f` itself, or for the `mapreduce` that Julia's own `f` calls. `nothing` where it runs none.
`given()` is how the call names `g`.
"""
function of_an_own_reduction!(given, b::Builder, f, ref, g, x)
    G, T = Core.Typeof(g), atom_type(b, x)
    runs_an_own_method(b, f, Any[G, T]) && return apply!(b, f, ref, Any[given(), x], false)
    way = own_way(b, f, G, Any[T]; inner = true)
    if way !== nothing
        # Of data Julia's own call stays, which runs what the author wrote.
        is_active(b, x) || return apply!(b, f, ref, Any[given(), x], false)
        refuse_a_way(f, way)
    end
    op = reduces_with(f)
    if !is_active(b, x)
        # For an array type without an index of its own, Julia's `mapreduce` goes on to `mapfoldl`.
        own = any(h -> runs_an_own_method(b, h, Any[G, typeof(op), T]), (mapreduce, mapfoldl))
        return own ? apply!(b, f, ref, Any[given(), x], false) : nothing
    end
    # The gradient runs a `mapreduce` of the author's, and takes no `mapfoldl` of theirs.
    own_fold(b, f, G, x) === mapfoldl && refuse_an_own_fold(b, f, G, x)
    runs_an_own_method(b, mapreduce, Any[G, typeof(op), T]) || return nothing
    apply!(b, mapreduce, reference!(b, mapreduce), Any[given(), reference!(b, op), x], false)
end
"""
The one of Julia's `mapreduce` and `mapfoldl` for which a method of the author's runs in a `sum`, a `maximum` or a `minimum` of `g.(x)`,
for a `g` of the type `G`, or `nothing`. The `mapreduce` of Julia's goes on to `mapfoldl` for a tuple, and for an array without an
index of its own: a block view, a `Diagonal`, a triangle. The `sum(x)` of a tuple comes to `sum(identity, x)` first.
"""
own_fold(b::Builder, f, G, x) = own_fold(b, f, G, atom_type(b, x), x isa Parts)
function own_fold(b::Builder, f, G, T, is_tuple::Bool)
    T <: AbstractArray || is_tuple || return nothing
    types = Any[G, typeof(reduces_with(f)), T]
    is_tuple && f === sum && runs_an_own_method(b, sum, Any[G, T]) && return sum
    runs_an_own_method(b, mapreduce, types) && return mapreduce
    (is_tuple || IndexStyle(T) !== IndexLinear()) && runs_an_own_method(b, mapfoldl, types) ? mapfoldl : nothing
end
function refuse_an_own_fold(b::Builder, f, G, x)
    h = own_fold(b, f, G, x)
    h === nothing || refuse("`", nameof(f), "` of a ", x isa Parts ? "tuple" : name_of_type(atom_type(b, x)), " runs a method of yours for `", nameof(h), "`, which the gradient does not take")
end
"""
Refuse a call that the gradient writes as `f(xs...)`, with operands of the types `types`, where
the author has a method for that. Julia runs what the author wrote, which need not come to it.
"""
function refuse_an_own_method(b::Builder, f, types)
    runs_an_own_method(b, f, types) || return
    refuse("the gradient writes this as a call of `", nameof(f), "`, for which you have a method. Julia need not run that here")
end
"""
Refuse a gradient that makes an array of the type `T` for itself, `made_for` something, where the author has a method for one of
`calls`, which it runs on that array. The kernel has no such array, or does not make that call.
"""
refuse_own_calls(b::Builder, T, calls, made_for) = for (f, types) in calls
    runs_an_own_method(b, f, Any[T, types...]) || continue
    refuse("you have a method for `", nameof(f), "` of a `", T, "`. The gradient makes such an array for itself, ", made_for, ", and would run your method, which the kernel does not do there")
end
"The same for what reads, writes and counts the single entries of such an array."
function refuse_own_entries(b::Builder, T, made_for)
    E, n = eltype(T), ndims(T)
    refuse_own_calls(b, T, ((getindex, Any[Int]), (setindex!, Any[E, Int]), (length, Any[]), (size, Any[]), (size, Any[Int]), (axes, Any[])), made_for)
    n == 1 || refuse_own_calls(b, T, ((getindex, Any[Int for _ in 1:n]), (setindex!, Any[E, (Int for _ in 1:n)...])), made_for)
    # `add_at!` writes into a view of one of the matrices.
    n == 3 && refuse_own_entries(b, Base.promote_op(view, T, Colon, Colon, Int), made_for)
end
const FOR_SLOPES = "for the slopes of the entries that are read"
# With these the package works out what it writes, and its functions what they give: `0.5` would stand as `0` with an `isinteger` that is always true.
const OF_THE_WRITER = Any[abs, inv, one, oneunit, zero, float, isnan, isinf, isfinite, isinteger, iszero, isone, max, min, ==, !=, <, <=, >, >=, ifelse, +, -, *, /]
# Julia's functions of numbers call these, some of the above and each other (`functions_with_rules`): `cosh` runs `exp`, `sech` runs `cosh`, and
# `x^-1` in the text `inv`. Which one calls which differs between the versions of Julia.
const INSIDE_JULIAS = Any[conj, signbit, copysign, flipsign, round, trunc, muladd, fma, ldexp]
# These come to none of them. A product of two arrays can.
const COMES_TO_NONE = union(ONLY_PICKS, ONLY_LOOKS, Any[+, -, *, sum, stored_sum, identity, copy, similar, view, readonly_gather, reshape, vec, transpose])
const JULIAS_NUMBERS = Base.uniontypes(Union{Base.IEEEFloat,Base.BitInteger,Bool})
"With which operands Julia calls the function `f` of these two lists for a number of the type `T`."
operands_inside(f, T) = f in (copysign, flipsign, max, min, ==, !=, <, <=, >, >=, +, *, /) ? ((T, T),) : f === (-) ? ((T,), (T, T)) : f in (muladd, fma) ? ((T, T, T),) :
    f === ifelse ? ((Bool, T, T),) : f === ldexp ? ((T, Int),) : f in (round, trunc) ? ((T,), (Type{Int}, T), (T, RoundingMode{:Nearest})) : ((T,),)
"""
The functions of these lists, and those with a rule, that have a method for Julia's numbers that did not come with them, each with the top module of that method.
Looked for once, and again when a method has been added.
"""
function replaced_in_julia()
    world = Base.get_world_counter()
    known = get(task_local_storage(), :replaced_in_julia, nothing)
    known !== nothing && first(known) === world && return last(known)::Vector{Tuple{Any,Module}}
    found, ruled = Tuple{Any,Module}[], functions_with_rules()
    function look(f, types)
        m = Base._which(Tuple{Core.Typeof(f),types...}; raise = false)
        # A function of a package comes with methods of that package.
        m === nothing || by_convention(m.method.module) || Base.moduleroot(m.method.module) === Base.moduleroot(home_of(Core.Typeof(f))) ||
            push!(found, (f, Base.moduleroot(m.method.module)))
    end
    for T in JULIAS_NUMBERS
        foreach(f -> foreach(types -> look(f, types), operands_inside(f, T)), Iterators.flatten((OF_THE_WRITER, INSIDE_JULIAS)))
        foreach(((f, n),) -> look(f, ntuple(_ -> T, n)), ruled)
    end
    task_local_storage(:replaced_in_julia, (world, unique!(found)))
    found
end
"""
The one of these functions that has a method of the author's, if the step `f` for operands of the types `types` cannot be written beside it, or
`nothing`. `moves` says whether a slope goes through the step. Without one it runs what Julia runs.
"""
function own_inside(b::Builder, f, types, dotted::Bool, moves::Bool)
    found = replaced_in_julia()
    isempty(found) && return nothing
    own = own_roots(code_around(b))
    asked = moves && (!(f in COMES_TO_NONE) || f === (*) && !dotted && count(is_array, types) > 1)
    k = findfirst(((g, root),) -> root in own && (asked || g in OF_THE_WRITER), found)
    k === nothing ? nothing : first(found[k])
end
function refuse_an_own_inside(b::Builder, f, types, dotted::Bool, moves::Bool)
    g = own_inside(b, f, types, dotted, moves)
    g === nothing && return
    g in OF_THE_WRITER && refuse("you have a method for `", nameof(g), "` of Julia's own numbers, and what writes the gradient would run it")
    refuse("`", nameof(f), "` can call `", nameof(g), "`, for which you have a method. The gradient knows the slope of Julia's own `", nameof(f), "` alone")
end
# The kernel's lines do not name what the reverse calls by itself, so nobody has asked for it yet. An array type of the
# author's has its own `getindex` and `length`, which the reverse is to run.
function refuse_for_the_reverse(b::Builder, f, args, types, dotted::Bool)
    (f in ONLY_PICKS || f in ONLY_LOOKS) && return
    has_a_derivative(f, length(args)) && refuse_an_own_inside(b, f, types, dotted, true)
    f, types = by_julia(f, args, types)
    refuse_an_own_method(b, f, dotted ? map(entries_under_a_dot, types) : types)
end
# Julia calls `literal_pow(^, x, Val(p))` for `x^p` with a `p` that stands in the text.
is_literal(f, args) = f === (^) && length(args) == 2 && args[2] isa Int
by_julia(f, args, types) = is_literal(f, args) ? (Base.literal_pow, Any[typeof(^), types[1], Val{args[2]}]) : (f, types)
"Whether the author has a method for the dots in `f.(xs...)`, with operands of the types `types`."
function has_own_dots(b::Builder, f, types)
    # An operand that is dots itself gets there as a `Broadcasted`.
    or_dots(over) = (Union{T,Base.Broadcast.Broadcasted} for T in over)
    F = Core.Typeof(f)
    styled = with_a_style(F, types)
    runs_an_own_method(b, Base.broadcasted, Any[F, or_dots(types)...]) ||
        styled !== nothing && runs_an_own_method(b, Base.broadcasted, Any[styled.parameters[2:3]..., or_dots(styled.parameters[4:end])...])
end
"""
Whether Julia may run a method of the author's in the step `s` for operands of the types `types`: one for the call, for its dots,
which a step with numbers alone does not show, for the `mapreduce` that a `sum` comes to, or for what Julia's `f` calls.
"""
function may_run_an_own_method(b::Builder, s::Statement, types)
    f, over = by_julia(s.f, s.args, types)
    entry(T) = s.dotted && T <: AbstractArray ? eltype(T) : T
    runs_an_own_method(b, f, map(entry, over)) || has_own_dots(b, f, over) || own_inside(b, s.f, types, s.dotted, true) !== nothing ||
        is_one_of(f, (sum, maximum, minimum)) && length(over) == 1 && own_fold(b, f, typeof(identity), only(over), false) !== nothing ||
        !s.dotted && f in ADDING_UP && has_an_own_way(b, f, typeof(identity), over) || s.dotted && own_way(b, broadcast, Core.Typeof(f), over; inner = true) !== nothing
end
"""
Refuse `f.(xs...)` that the gradient writes, with operands of the types `types`, where the author has a method for these dots.
The kernel need not have them: it may call `f` for one entry after the other, or not at all where the reverse does.
"""
function refuse_dots_of_the_authors(b::Builder, f, types)
    any(is_array, types) && !(Union{} in types) || return
    # These stand in the text as other calls.
    f === raised && return foreach(((g, k),) -> refuse_dots_of_the_authors(b, g, types[k]), ((max, [1, 2]), (+, [1, 3])))
    f === unless_zero && return foreach(((g, over),) -> refuse_dots_of_the_authors(b, g, over), ((==, Any[types[2], eltype(types[2])]), (ifelse, Any[types[2], eltype(types[1]), types[1]])))
    f === (/) && !b.forward && refuse_dots_of_the_authors(b, *, types)
    why = why_its_dots_are_own(b, f, types)
    why === nothing || refuse("the dots of `", f, ".`", why)
    has_own_dots(b, f, types) || return
    refuse("the gradient writes this with the dots of `", f, ".`, for which you have a method. Julia need not run that here")
end
# A call that is written as it stands, once it is known that it writes into nothing.
function write_asked!(b::Builder, f, args...)
    why = why_it_writes(b, f, Any[args...], false)
    why === nothing || refuse("`", nameof(f), "`", why)
    write!(b, f, args...)
end
# The same for a call that stands in place of another one, which the author wrote.
function write_instead!(b::Builder, f, args...)
    any(a -> never(b, a), args) && refuse("an operand of `", nameof(f), "` always throws")
    refuse_an_own_method(b, f, Any[atom_type(b, a) for a in args])
    # `call!` takes a `sum` of data for one that the author wrote.
    is_one_of(f, (sum, maximum, minimum)) && length(args) == 1 && refuse_an_own_fold(b, f, typeof(identity), only(args))
    f in ADDING_UP && length(args) == 1 && refuse_an_own_way(b, f, typeof(identity), Any[atom_type(b, only(args))]; scalar_sum = is_scalar_sum(b, f, only(args)))
    write_asked!(b, f, args...)
end
"""
What a refusal says where Julia's code hands the array `x` of `x[index...]` to a method of the
author's that reads the index and writes into the array, or `nothing`. An index such as an
`SVector` is only asked for its entries otherwise. Asked are the methods of `to_indices`,
`checkbounds` and `to_index`, and not those of Julia's inner functions, such as `_getindex`.
"""
function why_what_reads_it_writes(types, around)
    x, index = types[1], types[2:end]
    any(K -> is_read(K) && is_without_memory(K), index) || return nothing
    each = Tuple{index...}
    for callee in (Tuple{typeof(Base.to_indices),x,each}, Tuple{typeof(Base.to_indices),x,Core.Compiler.return_type(axes, Tuple{x}),each}, Tuple{typeof(checkbounds),x,index...},
            Tuple{typeof(checkbounds),Type{Bool},x,index...}, (Tuple{typeof(Base.to_index),x,K} for K in index)...)
        why = has_own_method(callee) ? why_it_writes(callee, around) : nothing
        why === nothing || return why
    end
end
"The same for `x[index...]` with operands of the types `types`."
function why_an_index_writes(b::Builder, args)
    types, around = Any[atom_type(b, a) for a in args], code_around(b)
    # An operand that always throws, as above.
    Union{} in types && return nothing
    callee = Tuple{typeof(getindex),types...}
    # The author's own method for these operands is read.
    has_own_method(callee) && return why_it_writes(callee, around)
    # `T[a, b]` converts what it is given.
    why = types[1] <: Type || !(types[1] <: AbstractDict) && leaves_open(types[1]) ? why_it_writes(callee, around) : nothing
    why === nothing || return why
    why = why_beside_memory(getindex, types, map(can_be_written, types), around.kernel)
    why === nothing || return why
    why = why_what_reads_it_writes(types, around)
    why === nothing || return why
    for T in types
        O = read_by_own_methods(T)
        # The key of a dictionary is all that the methods for it are given.
        O === nothing || types[1] <: AbstractDict && !holds_what_can_be_written(O) || return by_own_methods(O)
    end
    nothing
end

# For a call whose operands `given` come from outside: whether it writes into one of
# them, whether its result, of type `T`, may be one of them or hold one, and whether it
# may put one into something else. An operand that is `veiled` may be an object of the
# author's that its type does not show, as one out of a field without a type. The last
# answer is whether the result, or what is put into something else, may be such an object.
function call_writes(f, types, given, veiled, T, asked)
    asked.meets === nothing || any(X -> any(P -> can_come_from(X, P), asked.meets.open), types) && met!(asked)
    veiled = Bool[v && leaves_open(X, asked) for (v, X) in zip(veiled, types)]
    any(given) || return false, false, false, leaves_open(T, asked) && makes_veiled(types, given, veiled, asked)
    # In a kernel's own code the core computes the dots, and asks for the same array.
    f === native_materialize && return call_writes(Base.materialize, Any[typeof(Base.materialize), types[2:end]...], given, veiled, T, asked)
    types[1] <: Core.OpaqueClosure && return not_known(asked, " hands an array it is given to a function that is not known")
    # With the real types Julia picks the methods that run, such as one that a package has for its own array.
    k = isempty(asked.standing) ? nothing : findfirst(k -> k > 1 && (given[k] || !veiled[k]) && stand_in(types[k], asked) != [], eachindex(types))
    if k !== nothing
        put(list, x) = Any[list[1:k-1]..., x, list[k+1:end]...]
        return any_of(Any[call_writes(f, put(types, S), Bool[put(given, can_be_written(S))...], veiled, result_with(put(types, S), T), asked) for S in stand_in(types[k], asked)])
    end
    shares = can_be_written(T)
    if f === Core._apply_iterate
        # `f(xs...)`. Of what stands in `xs` the types are known for a tuple only.
        rest, held, behind = Any[], Bool[], Bool[]
        for (X, g, v) in zip(types[4:end], given[4:end], veiled[4:end])
            X <: Union{Array,Tuple,NamedTuple} && continue
            v && g && return not_known(asked, " takes apart what is only known to be ", a_type(X), ", whose `iterate` may write into an array it is given")
            for N in own_data_in(X)
                return not_known(asked, " takes a `", nameof(Base.unwrap_unionall(N)), "` apart, whose `iterate` may write into an array it is given")
            end
        end
        for (X, g, v) in zip(types[4:end], given[4:end], veiled[4:end])
            inside = X <: Tuple && isconcretetype(X) ? collect(Any, fieldtypes(X)) : Any[Any]
            append!(rest, inside); append!(held, Bool[g && can_be_written(I) for I in inside])
            append!(behind, Bool[v || !isempty(own_data_in(X)) for _ in inside])
        end
        F = types[3]
        return call_writes(isdefined(F, :instance) ? F.instance : nothing, Any[F, rest...], Bool[given[3], held...], Bool[veiled[3], behind...], T, asked)
    end
    if f === Core.invoke && length(types) > 2 && Base.isType(types[3]) && types[3] <: Type{<:Tuple} && named_type(types[3]) isa DataType
        # `invoke(f, T, xs...)` is `f(xs...)` with the method that `T` picks.
        F, picked = types[2], Tuple{types[2],named_type(types[3]).parameters...}
        method = Base._which(picked; raise = false)
        kept = Int[2, 4:length(types)...]
        method === nothing || return by_convention(method.method.module) ?
            julias_writes(signature_function(picked), types[kept], given[kept], veiled[kept], T, asked) :
            code_writes(method.method, picked, given[kept], veiled[kept], asked)
    end
    callee = Tuple{types...}
    method = Base._which(callee; raise = false)
    if method !== nothing ? by_convention(method.method.module) : f isa Function && by_convention(parentmodule(f))
        own = f isa Core.Builtin ? () : own_methods(callee, asked)
        if !isempty(own)
            answers = any_of(map(own) do m
                answer = code_writes(m.method, m.spec_types, given, veiled, asked)
                first(answer) ? not_known(asked, " calls `", name_of(f, types), "` for a value whose type is not known, and that may mean the method at ",
                    basename(string(m.method.file)), ":", m.method.line, ", which writes into an array it is given") : answer
            end)
            return first(answers) ? answers : answers .| julias_writes(f, types, given, veiled, T, asked)
        end
        # A function with keywords is called through `kwcall`, which has another name.
        f === Core.kwcall && types[3] === typeof(Base.broadcasted_kwsyntax) && return dots_with_keywords(types, given, veiled, T, asked)
        f === Core.kwcall && isdefined(types[3], :instance) &&
            return julias_writes(types[3].instance, Any[types[3:end]..., types[2]], Bool[given[3:end]..., given[2]], Bool[veiled[3:end]..., veiled[2]], T, asked)
        return julias_writes(f, types, given, veiled, T, asked)
    end
    method === nothing || return code_writes(method.method, callee, given, veiled, asked)
    f === nothing && !of_the_author(types[1]) && return true, shares, true, true
    # Types that are not known here: every method that may be meant.
    found = Base._methods_by_ftype(callee, -1, Base.get_world_counter())
    found === nothing || isempty(found) ? (true, shares, true, true) : any_of(code_writes(m.method, m.spec_types, given, veiled, asked) for m in found)
end
# What the call gives with these types. It was inferred as `T` for open ones, which hides that it is a number.
function result_with(types, T)
    R = Core.Compiler.return_type(Tuple{types...}, Base.get_world_counter())
    R isa DataType && R <: Number && isbitstype(R) && by_convention(home_of(R)) && R <: T ? R : T
end
# What an operand of the type `T` can be of all that stands in open places. A wider `T`, such as `Any` for
# the result of a call, need not come from one of them and is left as open as it is.
stand_in(T, asked) = isconcretetype(T) || T isa Type && T <: Type ? Any[] :
    unique!(Any[S for (P, S) in asked.standing if S <: T && (T <: P || T isa Union && P <: T)])
any_of(answers) = reduce((a, b) -> a .| b, answers; init = (false, false, false, false))
# The same for a call that is handed nothing from outside: only what it gives matters.
function makes_veiled(types, given, veiled, asked)
    (any(veiled) || any(T -> !isempty(own_data_in(T)), types)) && return true
    method = Base._which(Tuple{types...}; raise = false)
    method === nothing || by_convention(method.method.module) ? any(T -> any(F -> !by_convention(home_of(F)), held_in(T)), types) :
        last(code_writes(method.method, Tuple{types...}, given, veiled, asked))
end

"""
The types to which Julia's code may convert what it is given where an operand has the type `T`: for
`Type{Vector{Mine}}` that one and `Mine`, for `Type{Union{Nothing,Mine}}` also each part. So
`Mine[x]`, `collect(Mine, xs)`, `Some{Mine}(x)` and `convert(Tuple{Mine}, (x,))` come to the author's
`convert(Mine, x)`. `Type` stands for one that is not known.
"""
function types_to_make(T)
    found = Any[]
    function add!(N)
        N isa TypeVar && return add!(N.ub)
        N isa Core.TypeofVararg && return isdefined(N, :T) && add!(N.T)
        N isa Type && N !== Union{} && N !== Any && !any(X -> X == N, found) || return
        push!(found, N)
        named = Base.unwrap_unionall(N)
        inside = named isa Union ? Any[named.a, named.b] : named isa DataType && !(named <: Type) ? collect(Any, named.parameters) : ()
        foreach(P -> add!(P isa Type ? Base.rewrap_unionall(P, N) : P), inside)
    end
    for M in named_in(T)
        named = Base.unwrap_unionall(M)
        # From Julia 1.14 on `Type{Mine}` is no `DataType`. `DataType` itself names no type.
        made = Base.isType(named) ? named_type(named) : named isa DataType && named <: Type ? Any : continue
        made isa TypeVar && (made = made.ub)
        made === Any ? push!(found, Type) : add!(made isa Type ? Base.rewrap_unionall(made, M) : made)
    end
    found
end
"""
The type among the `types_to_make` of `T` to which the author's own method converts one of the
operands `given`, or what one holds, and writes into it, or `nothing`. Julia's `convert` to an array
or to a number calls the constructor, so one of the author's for that is asked too. A conversion
that only wraps the array is no reason to refuse the call.
"""
function converts_by_writing(T, types, given, asked)
    makes = types_to_make(T)
    isempty(makes) && return nothing
    handed = unique!(Any[X for (Y, g) in zip(types, given) if g for X in named_in(Y) if can_be_written(X) && !(X <: Function)])
    found(sig) = something(Base._methods_by_ftype(sig, -1, Base.get_world_counter()), ())
    # An operand whose type is open may be an array of any package that is loaded. Where the type to make is one of Julia's, or not known, only the
    # methods in the author's modules count. Reading another one would also add its package to these.
    own(m, N) = !by_convention(m.method.module) && (haskey(asked.from, Base.moduleroot(m.method.module)) || any(is_read, named_in(N)))
    writes(m, n) = first(code_writes(m.method, m.spec_types, Bool[falses(n - 1)..., true], falses(n), asked))
    for N in makes, X in handed
        of = N === Type ? Type : Type{N}
        ways = found(Tuple{typeof(convert),of,X})
        any(m -> own(m, N) && writes(m, 3), ways) && return N
        N !== Type && !(X <: N) && any(m -> by_convention(m.method.module), ways) || continue
        any(m -> own(m, N) && writes(m, 2), found(Tuple{of,X})) && return N
    end
end

a_type(T) = string(first(string(T)) in "AEIOU" ? "an `" : "a `", T, "`")
name_of(f, types) = f === nothing ? types[1] : f isa Function ? nameof(f) : f
function julias_writes(f, types, given, veiled, T, asked)
    shares = can_be_written(T) && !is_new(f, types, T) && !(f in HOLDS_NOTHING)
    writes_by_name(f) && any(f in WRITES_FIRST ? given[written_by(f, types)] : given) && return true, shares, true, true
    # The one that `map(f, x)` calls is read, and is not what Julia's code looks at.
    looked_at = Int[k for k in 1:length(types)::Int if !(k == 2 && f in CALLS_WITH_ENTRIES && is_called(types[k]))]
    # What is taken out of the author's own may be an object of the author's too.
    hides = any(k -> veiled[k] && given[k] || !isempty(own_data_in(types[k])), looked_at) || f in ONLY_LOOKS && length(types) > 1 && of_the_author(types[2])
    if !(f in LOOKS_ONLY)
        for (X, g) in zip(types, given), N in (g ? named_in(X) : ())
            N <: CHANGED_BY_READING && return not_known(asked, " hands `", name_of(f, types), "` a `", nameof(Base.unwrap_unionall(N)), "` it is given, which that may change")
        end
    end
    # The address of an array can be written to after it was made a whole number.
    T !== Union{} && T <: Ptr && return not_known(asked, " takes the address of an array it is given, with `", name_of(f, types), "`")
    f === nothing && Base.isType(types[1]) && (f = named_type(types[1]))
    if f === Base.broadcasted && length(types) > 2 && (styled = with_a_style(types[2], types[3:end])) !== nothing && has_own_method(styled)
        method = Base._which(styled; raise = false)
        method === nothing && return true, shares, true, true
        answer = code_writes(method.method, styled, Bool[false, false, given[2:end]...], Bool[false, false, veiled[2:end]...], asked)
        first(answer) && return answer
    end
    if is_one_of(f, (Base.broadcasted, broadcast)) && length(types) > 2
        why = why_not_by_a_method_for_the_dots(types[2], types[3:end])
        why === nothing || return not_known(asked, why)
    end
    if any(X -> is_read(X) && is_without_memory(X), types)
        why = f === getindex || is_a_view(f) ? why_what_reads_it_writes(types[2:end], NOWHERE) :
            why_not_by_its_style(f === Base.broadcasted ? types[3:end] : filter(X -> X <: AbstractArray, types))
        why === nothing || return not_known(asked, why)
    end
    why = why_beside_memory(f, types[2:end], given[2:end], asked.kernel)
    why === nothing || return not_known(asked, " calls `", name_of(f, types), "`, which", why)
    # Julia's code would call the author's methods for such an operand.
    # One that holds nothing from outside is not asked about here: its type is not known,
    # and data that a helper reads from a constant often stands in such a place.
    if !calls_nothing_own(f, types, veiled .& given) && !meets_entries(f, types, given)
        for k in looked_at
            N = converts_by_writing(types[k], types, given, asked)
            N === nothing || return not_known(asked, " hands `", name_of(f, types), "` an array it is given beside the type `", N, "`, and your conversion to it may write into that array")
            for N in own_data_in(types[k])
                return not_known(asked, " hands `", name_of(f, types), "` an array it is given beside a `", nameof(Base.unwrap_unionall(N)),
                    "`, whose methods may write into it")
            end
            veiled[k] && given[k] && return not_known(asked, " hands `", name_of(f, types), "` an array it is given beside what is only known to be ", a_type(types[k]),
                ", whose methods may write into it")
        end
    end
    # From Julia 1.11 on an array can be given the memory of another one so.
    f === Core.setfield! && types[2] <: Array && any(given) && return not_known(asked, " gives an array the memory of one it is given")
    # What stands in a variable that a closure changes is not followed.
    f === Core.setfield! && types[2] <: Core.Box && hides && return not_known(asked, " puts an object of an own type into a variable that a closure changes")
    # A dot is looked at where it is put together, in `broadcasted`.
    # `a^2` is `literal_pow(^, a, Val(2))`, which calls `^`, and any other function it is handed.
    (f in NEVER_CALLS || f === Base.literal_pow && types[2] === typeof(^)) && return false, shares, false, hides
    # What Julia calls and does not know itself, such as one that a list of functions held.
    f === nothing && !isconcretetype(types[1]) && return not_known(asked, " hands an array it is given to a function that is not known")
    only_reads(f, types) || return not_known(asked, " hands an array it is given to `", name_of(f, types), "`, and it is not known that this only reads it")
    beside(k) = any(j -> j != k && given[j] && hands_on(f, types[j]), eachindex(types))
    keeps = false
    for k in (writes_by_name(f) ? 2 : 1):length(types)
        holds_a_writer(types[k]) && return true, shares, true, true
        !(f isa Type && !(f <: Base.Generator)) && may_be_unknown(types[k]) &&
            (beside(k) || given[k] && (any(calls_the_rest, types[2:end]) || k > 1 && length(types) > 2 && may_be_a_function(types[k]))) &&
            return not_known(asked, " hands an array it is given to a function that is not known")
        # One of Julia's that it is handed, called with types that are not known here.
        writable = Any[X for j in eachindex(types) if given[j] for X in named_in(types[j]) if can_be_written(X) && !(X <: Function)]
        for N in named_in(types[k])
            (N === types[1] || !(beside(k) || N !== types[k] && given[k])) && continue
            G = N isa DataType && isdefined(N, :instance) ? N.instance : Base.isType(N) ? named_type(N) : nothing
            G isa Union{Function,Type} && !of_the_author(N) && !(G isa Type ? G <: MADE_WITHOUT_WRITING : is_listed(G) || G isa HOLDS_WHAT_IT_CALLS) &&
                takes_one(G, writable) && return not_known(asked, " hands an array it is given to `", G, "`, and it is not known that this only reads it")
        end
        # Julia's function calls the ones it is handed, with what else it is handed. One that
        # another holds, as `Base.Fix1(put, x)` does, is called with what stands beside it.
        for F in held_in(types[k])
            by_convention(home_of(F)) && continue
            entry = called_with(F, f, types, k)
            handed = (beside(k) || F !== types[k] && given[k]) && can_be_written(entry)
            handed || given[k] || continue
            for m in Base._methods_by_ftype(entry === Any ? Tuple{F,Vararg{Any}} : Tuple{F,entry}, -1, Base.get_world_counter())
                n = length(Base.unwrap_unionall(m.spec_types).parameters)
                inside = Bool[given[k], fill(handed, n - 1)...]
                writes, _, kept, hidden = code_writes(m.method, m.spec_types, inside, falses(n), asked)
                # What it gives, Julia may hand to it again, as `foldl` does.
                hidden && !writes && ((writes, _, kept, _) = code_writes(m.method, m.spec_types, inside, trues(n), asked))
                writes && return true, shares, true, true
                keeps |= kept
                hides |= hidden
            end
        end
    end
    false, shares, keeps, hides
end

# `f.(xs; by = s)`: the function is called with an entry and all of the keywords.
function dots_with_keywords(types, given, veiled, T, asked)
    entries = map(entry_type, types[5:end])
    writes = first(call_writes(Core.kwcall, Any[types[1], types[2], types[4], entries...], [given[1], given[2], given[4], (g && can_be_written(E) for (g, E) in zip(given[5:end], entries))...],
        [veiled[1], veiled[2], veiled[4], trues(length(entries))...], Any, asked))
    writes ? (true, true, true, true) : julias_writes(Base.broadcasted, Any[typeof(Base.broadcasted), types[4:end]...], Bool[false, given[4:end]...], Bool[false, veiled[4:end]...], T, asked) .| (false, given[2], false, veiled[2])
end

function code_writes(method::Method, sig, given, veiled, asked)
    is_from(asked, method.module)
    # All of `xs...` stands in the last variable.
    n = Int(method.nargs)
    method.isva && ((given, veiled) = (Bool[marks[1:n-1]..., any(marks[n:end])] for marks in (given, veiled)))
    key = (sig, given, veiled, asked.tries)
    haskey(asked.known, key) && return asked.known[key]
    # One that comes back to itself: its writes are found where they stand.
    asked.known[key] = (false, true, true, true)
    found = typed_code(sig, false)
    asked.known[key] = isempty(found) || !all(c -> first(c) isa Core.CodeInfo, found) ? (true, true, true, true) :
        any_of(body_writes(first(c), given, veiled, asked) for c in found)
end

# One function's code, followed from step to step with the variables that hold something
# given. A variable can be given first and hold a copy later, as after `x = copy(x)`.
function body_writes(code::Core.CodeInfo, given, veiled, asked)
    code.ssavaluetypes isa Vector || return !is_constant(code), true, true, true
    type_of, value_of = types_and_values(code)
    begins = BitSet(k for k in eachindex(given) if given[k])
    held = falses(length(code.code))
    before = Vector{Union{Nothing,BitSet}}(nothing, length(code.code))
    before[1] = begins
    stored = false
    hands_back = false
    # The same for what may be an object of the author's that its type does not show. Here a
    # variable stays marked, and so does all that comes out of a list once one was put there.
    behind = falses(length(code.code))
    variables = BitSet(k for k in eachindex(veiled) if veiled[k])
    put_away = false
    hides = false
    is_veiled(x) = x isa Core.SSAValue ? behind[x.id] : x isa Core.SlotNumber || is_typed_slot(x) ? x.id in variables :
        x isa Core.Argument ? x.n in variables : x isa GlobalRef
    is_own(x) = is_veiled(x) || !isempty(own_data_in(type_of(x)))
    of_a_module(x) = x isa GlobalRef || x isa Core.SSAValue && code.code[x.id] isa GlobalRef
    # An error in any step of a `try` leads to its `catch`.
    tries = [(i, last(steps_after(s, i))) for (i, s) in enumerate(code.code)
        if !(s isa Union{Core.GotoIfNot,Core.GotoNode}) && last(steps_after(s, i)) > i + 1]
    asked.tries |= !isempty(tries)
    todo = [1]
    while !isempty(todo)
        i = pop!(todo)
        now, s = copy(before[i]), code.code[i]
        is_given(x) = x isa Core.SSAValue ? held[x.id] : x isa Core.SlotNumber || is_typed_slot(x) ? x.id in now :
            x isa Core.Argument && x.n in now
        target = Meta.isexpr(s, :(=)) ? s.args[1] : nothing
        target === nothing || (s = s.args[2])
        from_outside = is_given(s)
        T = type_of(Core.SSAValue(i))
        own = s isa Union{Core.SSAValue,Core.SlotNumber,Core.Argument,GlobalRef} || is_typed_slot(s) ? is_veiled(s) : s isa Expr
        marked = put_away, stored
        if Meta.isexpr(s, :call)
            args = is_input_check(value_of(s.args[1])) ? s.args[2:end] : s.args
            types, marks = Any[type_of(a) for a in args], Bool[is_given(a) for a in args]
            f = value_of(args[1])
            # A call that always throws, such as one that says which sizes do not fit, ends the
            # gradient, unless a `try` around it goes on.
            T === Union{} && !asked.tries && continue
            writes, from_outside, keeps, own = call_writes(f, types, marks, Bool[is_veiled(a) for a in args], T, asked)
            writes && return true, true, true, true
            keepers = Any[a for (a, is_one, X) in zip(args, marks, types) if !is_one && can_hold(X)]
            # One that writes into an operand of its own may put a given one there.
            keeps |= f in WRITES_FIRST && any(marks[setdiff(2:end, written_by(f, types))])
            if keeps && !isempty(keepers)
                # What a module keeps can be written into by any function.
                any(of_a_module, keepers) && return true, true, true, true
                stored = true
                put_away |= own
            end
            own |= put_away
            # What was put into an array or an object can be taken out again.
            from_outside |= stored && can_be_written(T) && !is_new(f, types, T)
        elseif Meta.isexpr(s, (:new, :splatnew, :new_opaque_closure))
            from_outside = any(is_given, s.args)
            own = any(is_own, s.args)
        elseif Meta.isexpr(s, :foreigncall)
            any(is_given, s.args) && return true, true, true, true
        elseif s isa Core.ReturnNode
            hands_back |= isdefined(s, :val) && is_given(s.val)
            hides |= isdefined(s, :val) && is_own(s.val)
            continue
        end
        from_outside && target isa GlobalRef && return true, true, true, true
        own = own && leaves_open(T, asked)
        # The variable's type can be wider than that of what is put there.
        hidden = target isa Core.SlotNumber && !(target.id in variables) && (own || !isempty(own_data_in(T)))
        hidden && push!(variables, target.id)
        if from_outside && !held[i] || own && !behind[i] || hidden || marked != (put_away, stored)
            held[i] |= from_outside
            behind[i] |= own
            append!(todo, k for k in eachindex(before) if before[k] !== nothing)
        end
        target isa Core.SlotNumber && (from_outside ? push!(now, target.id) : delete!(now, target.id))
        for next in (steps_after(s, i)..., (to for (from, to) in tries if from < i < to)...)
            next <= length(before) || continue
            there = before[next]
            if there === nothing
                before[next] = copy(now)
            else
                issubset(now, there) && continue
                union!(there, now)
            end
            push!(todo, next)
        end
    end
    false, hands_back, stored, hides || put_away
end
steps_after(s, i) = s isa Core.GotoNode ? (s.label,) : s isa Core.GotoIfNot ? (i + 1, s.dest) :
    Meta.isexpr(s, :enter) ? (i + 1, s.args[1]::Int) :
    isdefined(Core, :EnterNode) && s isa Core.EnterNode ? (i + 1, s.catch_dest == 0 ? i + 1 : s.catch_dest) : (i + 1,)
