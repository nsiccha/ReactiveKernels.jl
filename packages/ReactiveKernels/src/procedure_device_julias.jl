# Code that tells an `Array` from the arrays of an item's storage, each of which is an
# `AbstractVector` and no `Vector`. A kernel whose own code does that, as `x isa Vector`, runs
# with Julia's own arrays (`ProceduresDevice.OnJulias`), which only a processor has. What only
# takes a copy of an array, such as a `Vector{Vector{Float64}}`, is found where that happens
# (`_needs_julias`). Of the functions that a kernel calls only the `@traceable` ones are read.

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
_value_named(x::QuoteNode, mod) = x.value isa Union{Function,Type} ? x.value : nothing
function _value_named(x::Expr, mod)
    Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol || return nothing
    within = _module_named(x.args[1], mod)
    within === nothing ? nothing : _value_named(GlobalRef(within, x.args[2].value), mod)
end

# --- the search -------------------------------------------------------------------------

# The first place in the code of `x`, and of what that holds or calls, of which `asks(ex, value)`
# is true, or `nothing`. `value(a)` is what a name in it stands for. `x` is a kernel, or what a
# kernel's code holds as a value and calls with `n` arguments: in a branch, a loop or a
# function a child is an operation, whose code has names of its own, or a kernel prepared for
# that place, where it holds a plate or has several results.
_found_at(asks, @nospecialize(x), n = nothing) = x isa Function && asks(x, identity) ? x : nothing
_found_at(asks, x::Union{Tuple,NamedTuple}, n = nothing) = _first_found(y -> _found_at(asks, y), x)
_found_at(asks, child::_KernelPreparedChild, n = nothing) = _found_at(asks, child.kernel)
_found_at(asks, child::_KernelSignatureCallable, n = nothing) = _found_at(asks, child.target, _parameter_count(child.signature))
# Each kernel has a type of its own, and compiling this for every one takes far longer than it runs.
function _found_at(asks, @nospecialize(k::PreparedKernel), n = nothing)
    callables, recipes = getfield(k, :callables), getfield(k, :lowered_recipes)
    _first_found(i -> _found_in_step(asks, getfield(callables, i), getfield(recipes, i)), 1:nfields(callables))
end
function _first_found(f, values)
    for x in values
        found = f(x)
        found === nothing || return found
    end
    nothing
end
_parameter_count(signature) = nothing
_parameter_count(::_KernelCallSignature{P,K}) where {P,K} = length(P) + length(K)
function _found_at(asks, op::_KernelSourceOp, n = nothing)
    record, captures = _source_record(op.f), _captured(op.f)
    if op.source isa Expr && op.mod isa Module
        params = record === nothing || n === nothing ? nothing : _source_params(record, n)
        found = _found_in_code(asks, op.source, op.mod, Set{Symbol}(something(params, ())), captures)
        found === nothing || return found
    end
    _found_at(asks, captures)
end
function _found_in_step(asks, @nospecialize(f), @nospecialize(r))
    op = _called_on_copies(r)
    op === nothing || return _found_at(asks, op)
    found = _found_at(asks, f)
    found === nothing && f === nothing && r.op isa Function && (found = _found_at(asks, r.op))
    found === nothing && hasproperty(r.op, :mod) && r.op.mod isa Module || return found
    # A branch has no callable of its own: its operation holds what it reads.
    captures = merge(_captured(f), hasproperty(r.op, :f) ? _captured(r.op.f) : (;))
    found = _found_in_code(asks, r.source, r.op.mod, Set{Symbol}(_recipe_source_names(r)), captures)
    found === nothing ? _found_at(asks, captures) : found
end
# The values that a kernel's code reads from where the kernel was defined, by their names.
_captured(@nospecialize(f)) = (record = _source_record(f); record === nothing ? (;) : _source_captures(record))
function _found_in_code(asks, @nospecialize(ex), mod, own, captures = (;))
    value(@nospecialize(a)) = !(a isa Symbol) ? _value_named(a, mod) : a in own ? nothing :
        haskey(captures, a) ? (c = captures[a]; c isa Union{Function,Type} ? c : nothing) : _value_named(a, mod)
    if !(ex isa Expr)
        asks(ex, value) && return ex
        held = ex isa QuoteNode ? ex.value : ex isa Symbol ? nothing : ex
        return held isa Union{Symbol,Function,Nothing} ? nothing : _found_at(asks, held)
    end
    ex.head in (:quote, :inert) && return nothing
    if !(ex.head === :call && !any(a -> a isa Expr, ex.args))
        mine = append!(append!(_bound_by(ex), _locals(ex, true)), _own_functions(ex))
        isempty(mine) || (own = union(own, mine))
    end
    asks(ex, value) && return ex
    called = ex.head === :call && first(ex.args) isa QuoteNode && !(first(ex.args).value isa Function)
    for (k, a) in pairs(ex.args)
        # The name of a field or of a keyword is no value.
        ex.head === :kw && k == 1 && continue
        ex.head in (:tuple, :parameters) && Meta.isexpr(a, :(=), 2) && (a = a.args[2])
        found = called && k == 1 ? _found_at(asks, a.value, length(ex.args) - 1) : _found_in_code(asks, a, mod, own, captures)
        found === nothing || return found
    end
    nothing
end

const _TYPE_TESTS = (isa, ==, ===, !=, !==, <:, >:)
# Whether this compares the type of an array: it names a type of Julia's arrays, also within
# another as in `Tuple{Vector{Float64},Int}`, or compares the types of two values, as
# `typeof(x) == typeof(y)`.
function _compares_types(ex, value)
    ex isa Expr || return false
    type_of_a_name(a) = Meta.isexpr(a, :call, 2) && a.args[2] isa Symbol && value(a.args[1]) === typeof
    dotted = Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)
    test = ex.head === :call || dotted ? value(ex.args[1]) : nothing
    ex.head in (:comparison, :<:, :>:) || any(f -> f === test, _TYPE_TESTS) || return false
    parts = dotted ? ex.args[2].args : test === nothing ? ex.args : ex.args[2:end]
    any(a -> _names_julias(a, value), parts) || count(type_of_a_name, parts) + (test === isa && first(parts) isa Symbol) > 1
end
# A function within the code that is for an `Array`: Julia calls it by the type of its argument.
_is_for_julias(ex, value) = (Meta.isexpr(ex, :->, 2) || _defines(ex)) && _declares_julias(ex.args[1], value)
_declares_julias(a, value) = a isa Expr && (a.head === :where ? _declares_julias(a.args[1], value) || any(T -> Meta.isexpr(T, :<:, 2) && _names_julias(T.args[2], value), a.args[2:end]) :
    a.head === :(::) ? _names_julias(a.args[end], value) || _declares_julias(a.args[1], value) : a.head in (:kw, :...) ? _declares_julias(a.args[1], value) :
    a.head in (:call, :tuple, :parameters) && any(b -> _declares_julias(b, value), a.args))
# Whether `ex` defines a function by its name, as `f(x) = …` and `f(x)::T = …`, and `y::T = …` does not.
_defines(ex) = Meta.isexpr(ex, (:function, :(=)), 2) && _is_signature(ex.args[1])
_is_signature(a) = Meta.isexpr(a, (:(::), :where)) ? _is_signature(a.args[1]) : Meta.isexpr(a, :call)
# The names of the functions that the code defines, beside those of `_locals`; or those that a
# function has for itself and its arguments.
_own_functions(ex, names = Symbol[]) = _defines(ex) ? append!(names, _parameters(ex.args[1])) : _defined_in!(names, ex)
function _defined_in!(names, ex)
    ex isa Expr && !(ex.head in (:quote, :inert, :let, :->, :generator, :for, :while, :try)) || return names
    for a in ex.args
        _defines(a) ? push!(names, first(_parameters(a.args[1]))) : _defined_in!(names, a)
    end
    names
end
_names_julias(a, value) = (T = value(a); T isa Type ? _has_julias(T) : a isa Expr && a.head in (:curly, :where, :<:) && any(b -> _names_julias(b, value), a.args))
# Whether code does in a slot what it does not in Julia: it compares a type with that of an `Array`,
# has a function for one, or has a `catch`, which gets no error of an item's array.
_tells_arrays(ex, value) = _compares_types(ex, value) || _is_for_julias(ex, value) || Meta.isexpr(ex, :try) && ex.args[3] !== false
_compares(@nospecialize(x)) = _found_at(_tells_arrays, x)

# --- the functions that keep state ------------------------------------------------------

# The names in one method, and `setglobal!` where it writes to one.
function _lowered_names(m::Method)
    named = Any[]
    (Base.hasgenerator(m) || !isdefined(m, :source) || m.source === nothing) && return named
    code = Base.uncompressed_ir(m).code
    function look(x)
        # What another statement gives is looked at there.
        x isa Core.SSAValue && return
        # Later versions of Julia call `setglobal!` here.
        Meta.isexpr(x, :(=), 2) && x.args[1] isa GlobalRef && push!(named, setglobal!)
        # A name can also be qualified, as in `Other.counter`.
        value = x isa Union{GlobalRef,Expr} ? _lowered_value(x, code) : _value_named(x, nothing)
        value === nothing || push!(named, value)
        x isa Expr ? foreach(look, x.args) : x isa Core.GotoIfNot ? look(x.cond) : x isa Core.ReturnNode && isdefined(x, :val) && look(x.val)
        nothing
    end
    foreach(look, code)
    named
end
# A function outside Julia and this package.
_user_function(@nospecialize(f)) = f isa Function && !(f isa _Fill) && !_ours_or_julias(_module_of(f))
# A write to a global or a captured value is visible even if the slot
# abandons its own arrays. In particular a counter can be a Ref in a closure.
# A second start would also draw other random numbers.
_writes_state(named, T) = any(_always_state, named) || any(x -> x === setindex! || x === setproperty! || x === setfield!, named) &&
    (!Base.issingletontype(T) || any(x -> x isa Union{Ref,AbstractArray} || ismutable(x), named))
_always_state(@nospecialize(x)) = x === setglobal! || _any_of(draw -> draw === x, _DRAWS)
_fixed_global(x) = x isa GlobalRef && _global_isconst(x.mod, x.name) ? _value_named(x, nothing) : nothing
# DataType itself is mutable. A result declaration or the type of a
# comprehension's closure can therefore look like state. Check every
# write against Julia's lowered code before allowing retry.
function _only_local_writes(named, method)
    any(x -> _always_state(x) || _user_function(x) ||
        !(x isa Type) && (x isa Union{Ref,AbstractArray} || ismutable(x)), named) && return false
    code, remaining = Base.uncompressed_ir(method).code, count(_writes_first, named)
    for st in code
        Meta.isexpr(st, :call) && length(st.args) >= 2 || continue
        f = _value_named(st.args[1] isa Core.SSAValue ? code[st.args[1].id] : st.args[1], nothing)
        _writes_first(f) || continue
        _made_here(st.args[2], code, method.nargs) || return false
        _writes_first_only(f, length(st.args) - 1) ||
            all(a -> a isa Number || _made_here(a, code, method.nargs), @view st.args[3:end]) || return false
        remaining -= 1
    end
    remaining == 0
end
# By Julia's convention a function that writes into its first argument has a name that ends in `!`.
_writes_first(@nospecialize(f)) = f isa Function && f !== (!) && endswith(String(nameof(f)), "!")
# Whether a call of such a function with `n` arguments writes to no other one. What Base and Core
# export keeps to that. Of LinearAlgebra, `lmul!(A, b)`, `ldiv!(A, b)` and `rotate!(x, y, c, s)`
# write to `b` and `y`.
_writes_first_only(@nospecialize(f), n) = Base.moduleroot(parentmodule(f)) in (Base, Core) ||
    _any_of(g -> f === g, _LINEAR_FIRST) || f === LinearAlgebra.ldiv! && n > 2
const _LINEAR_FIRST = (LinearAlgebra.mul!, LinearAlgebra.kron!, LinearAlgebra.rmul!, LinearAlgebra.rdiv!,
    LinearAlgebra.transpose!, LinearAlgebra.adjoint!, LinearAlgebra.triu!, LinearAlgebra.tril!)
# Each call of these gives a new array. Writing into it changes none of the arguments.
const _MAKE_ARRAYS = (zeros, ones, fill, similar, copy)
# The two calls of a dotted expression, as Julia lowers it and as `@traceable` writes it. Without
# the inner one, `materialize` can give back an array as it is.
const _MATERIALIZE = (Base.materialize, _native_broadcast_materialize)
const _BROADCASTED = (Base.broadcasted, _native_broadcasted)
# Whether every way to `x` in lowered code is an array that the method makes itself: by one of these,
# a dotted expression (`_dots_make`), `Vector{T}(undef, n)`, a comprehension or `stack` of one, also
# where a declaration as a `Vector{T}` converts it or where `reshape` or `vec` gives its entries
# another shape. The conversion to another declared type could return a borrowed array. A variable
# that a closure takes can be in a `Core.Box`.
function _made_here(x, code, nargs, seen = Int[])
    x isa Core.SSAValue && return _made_here(code[x.id], code, nargs, seen)
    if x isa Core.SlotNumber
        x.id > nargs || return false
        x.id in seen && return true
        push!(seen, x.id)
        given = [st.args[2] for st in code if Meta.isexpr(st, :(=), 2) && st.args[1] == x]
        return !isempty(given) && all(v -> _made_here(v, code, nargs, seen), given)
    end
    called(y) = (y isa Core.SSAValue && (y = code[y.id]); Meta.isexpr(y, :call) ? _fixed(y.args[1], code) : nothing)
    f = called(x)
    among(g, fs) = _any_of(h -> h === g, fs)
    among(f, _MAKE_ARRAYS) || among(f, _MATERIALIZE) && length(x.args) == 2 && _dots_make(x.args[2], code) ||
        f === Core.Box && length(x.args) == 1 ||
        Meta.isexpr(x, :call) && length(x.args) > 2 && _fixed(x.args[2], code) === undef && _is_array_type(x.args[1], code) ||
        (f === collect || f === stack) && length(x.args) == 2 && called(x.args[2]) === Base.Generator ||
        (f === reshape || f === vec) && length(x.args) > 1 && _made_here(x.args[2], code, nargs, seen) ||
        f === Core.typeassert && _made_here(x.args[2], code, nargs, seen) ||
        f === convert && length(x.args) == 3 && _is_array_type(x.args[2], code) && _made_here(x.args[3], code, nargs, seen)
end
# Whether the dotted expression `x` gives a new array for any arguments. Where they all are a `Ref`
# or a number, its value is that of the function: `getindex.(Ref(rows), 1)`, `identity.(Ref(a))`,
# `max.(Ref(a), Ref(b))` and `(*).(Ref(a))` give back an array as it is. These functions never do.
const _DOTTED_PAIRS = (+, -, *, /, \, ^, Base.literal_pow, muladd, fma, div, rem, mod, hypot, atan, log, <, <=, >, >=, ==, !=)
# These do not either where the code gives them a number, which Julia cannot compare with an array.
# `clamp` has to get it as the upper bound: since Julia 1.12 it looks at the lower one only later.
const _DOTTED_BESIDE_A_NUMBER = (max, min)
const _DOTTED_ALONE = (-, !, inv, sqrt, cbrt, exp, exp2, exp10, expm1, log, log2, log10, log1p, sin, cos, tan, asin,
    acos, atan, sinh, cosh, tanh, asinh, acosh, atanh, abs, abs2, sign, round, floor, ceil, trunc, isnan, isfinite)
function _dots_make(x, code)
    x isa Core.SSAValue && (x = code[x.id])
    Meta.isexpr(x, :call) && length(x.args) > 2 || return false
    among(g, fs) = _any_of(h -> h === g, fs)
    f = _fixed(x.args[2], code)
    among(_fixed(x.args[1], code), _BROADCASTED) || return false
    f === clamp && return last(x.args) isa Number
    among(f, _DOTTED_ALONE) || length(x.args) > 3 && among(f, _DOTTED_PAIRS) ||
        among(f, _DOTTED_BESIDE_A_NUMBER) && any(a -> a isa Number, x.args)
end
# Julia 1.12 reads a global in a statement of its own.
_fixed(x, code) = _fixed_global(x isa Core.SSAValue ? code[x.id] : x)
function _is_array_type(x, code)
    x isa Core.SSAValue && (x = code[x.id])
    Meta.isexpr(x, :call) && _fixed(x.args[1], code) === Core.apply_type && (x = x.args[2])
    T = _fixed(x, code)
    T isa Type && T <: Array
end
# The type of a closure, as a comprehension makes one for its entries.
function _closure_type(@nospecialize(T))
    U = T isa Type ? Base.unwrap_unionall(T) : nothing
    U isa DataType && U <: Function && !_ours_or_julias(parentmodule(U))
end
# Whether a function of the type `F` writes to state, or one that it calls.
function _may_write(@nospecialize(F), known)
    answers = get!(() -> IdDict{Any,Bool}(), known, _may_write)
    get!(answers, F) do
        # `inside` has the closures of a function that writes only to its own arrays, and theirs.
        seen, open, inside = Base.IdSet{Any}(), Any[F], Base.IdSet{Any}()
        while !isempty(open)
            T = pop!(open)
            T in seen && continue
            push!(seen, T)
            get(answers, T, false) && return true
            haskey(answers, T) && continue
            # A procedure input can name a closure's type without an instance.
            for match in something(Base._methods_by_ftype(Tuple{T,Vararg{Any}}, -1, Base.get_world_counter()), ())
                named = _lowered_names(match.method)
                found = _writes_state(named, T)
                found && !_only_local_writes(named, match.method) && return true
                for x in named
                    _user_function(x) && push!(open, typeof(x))
                    # A closure can still write to something outside.
                    (found || T in inside) && _closure_type(x) && (push!(inside, x); push!(open, x))
                end
            end
        end
        foreach(T -> answers[T] = false, seen)
        false
    end
end

# --- a kernel that tells them ------------------------------------------------------------

# A kernel as a callee: its code in the arena, or where that tells an `Array` from the arrays
# there, `itself` as Julia runs it.
function _in_arena_or_julia(@nospecialize(k::PreparedKernel), @nospecialize(in_arena), @nospecialize(itself = k))
    found = _compares(k)
    found === nothing ? in_arena() : ProceduresDevice.OnJulias(itself, string("`", _without_lines(found), "`"))
end
_without_lines(ex) = ex isa Expr ? Expr(ex.head, Any[_without_lines(a) for a in ex.args if ex.head === :macrocall || !(a isa LineNumberNode)]...) : ex isa LineNumberNode ? nothing : ex
ProceduresDevice.on_julias(k::KernelCallee) = ProceduresDevice.on_julias(k.prepared)
ProceduresDevice.on_julias(k::KernelSpec) = ProceduresDevice.on_julias(KernelCallee(k))

# --- where the code of a slot does not reach -----------------------------------------------

# The type of an array of the arena is among the parameters of what holds one.
_in_storage(@nospecialize(T)) = ProceduresDevice._names_ours(T)
# A keyword takes what stands for its declared type (`_takes_device`) where another argument is
# of the arena too. Every other call is checked as in Julia, so that the type of a value that
# only a run shows is known after it.
@inline _takes_keyword(args::Tuple, ::Type{T}, value) where {T} = _keyword_in_storage(typeof(args), T) && _stands_for_one(T, value)
@generated _keyword_in_storage(::Type{A}, ::Type{T}) where {A<:Tuple,T} = any(_in_storage, fieldtypes(A)) && _has_julias(T)
@inline _stands_for_one(::Type, value) = false
@inline _stands_for_one(::Type{T}, value::Union{_HasDevice,Array}) where {T} = _takes_device(T, typeof(value))
@noinline _refuses_keyword(::Type{T}, name, value) where {T} = _stands_for_one(T, value) || _in_storage(typeof(value)) && _has_julias(T) ?
    ProceduresDevice._needs_julias(string("a kernel takes a `", T, "` for `", name, "`")) : throw(TypeError(:keyword, name, T, value))
