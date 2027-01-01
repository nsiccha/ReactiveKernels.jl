# Whole numbers made from the bits of a floating-point number. They look as if they
# had no derivative, but the number can be put together from them again.

# These read the bits of a number.
const READS_BITS = identity_table(Any[reinterpret, Core.bitcast, Base.significand, Base.exponent, Base.frexp])
# Julia's own code differs between versions. It is read only on those on which the cases
# in `test/calls.jl` have passed: 1.10 in every run of the tests, the others by hand on
# this file alone, last on 1.11.9, 1.12.7 and 1.13.5. Run them there after a change.
# Elsewhere every answer but that for a shape is that bits may be handed out.
const CHECKED_VERSIONS = ((1, 10), (1, 11), (1, 12), (1, 13))
const CAN_READ_CODE = (VERSION.major, VERSION.minor) in CHECKED_VERSIONS && isempty(VERSION.prerelease)
known_names(mod, names) = identity_table(getglobal(mod, n) for n in names if isdefined(mod, n))
# These read only the shape of Julia's own arrays, by their definition and on every version.
const SHAPES = identity_table(Any[length, size, axes, eachindex, firstindex, lastindex, ndims])
# These hand on the bits of a number, or a way to them, where a function writes them.
const WAYS_TO_BITS = union(READS_BITS, Any[Base.decompose, hash, objectid, bitstring, unsafe_load, unsafe_wrap,
    unsafe_copyto!, pointer, pointer_from_objref, Base.unsafe_convert, Base.llvmcall])
# What is of such a type is no floating-point number and holds none. A function can hold
# one, but its own code is read where it is handed on.
const WHOLE = Union{Nothing,Symbol,AbstractString,AbstractChar,Type,Function,Integer,AbstractArray{<:Integer},
    Tuple{Vararg{Union{Type,Function,Integer,Symbol}}}}
# These give what is there already.
const ONLY_PICKS = union(SHAPES, Any[getindex, getfield, tuple])
# These look at a value, or at what it holds, and do not call it.
const ONLY_LOOKS = identity_table(Any[getproperty, getfield, typeof, typeassert, isa, ===, isdefined, nfields, fieldtype, Core.apply_type])
# These write into something that can be read later.
const STORES = known_names(Core, (:arrayset, :setfield!, :memoryrefset!))
union!(STORES, known_names(Core.Intrinsics, (:pointerset,)))
# These compute their result from their operands and do nothing else.
const ONLY_COMPUTES = known_names(Core, (:(===), :isa, :(<:), :typeof, :typeassert, :getfield, :isdefined, :fieldtype,
    :nfields, :sizeof, :tuple, :ifelse, :arrayref, :const_arrayref, :arraysize, :svec, :apply_type, :throw, :applicable,
    :getglobal, :compilerbarrier, :donotdelete, :_typevar, :memoryref, :memoryrefnew, :memoryrefget, :memoryrefoffset,
    :memoryref_isassigned, :memorynew, :_svec_ref, :_svec_len))
# All that the compiler has for numbers, without what reads and writes memory in other ways.
const NOT_ARITHMETIC = known_names(Core.Intrinsics, (:llvmcall, :cglobal, :pointerset, :atomic_fence, :atomic_pointerref,
    :atomic_pointerset, :atomic_pointerswap, :atomic_pointermodify, :atomic_pointerreplace))
is_harmless(f) = f isa Core.IntrinsicFunction ? !(f in NOT_ARITHMETIC) : f isa Core.Builtin && f in ONLY_COMPUTES
# These make arrays and change their length.
const MAKES_ARRAYS = Set{Symbol}((:jl_alloc_array_1d, :jl_alloc_array_2d, :jl_alloc_array_3d, :jl_new_array, :jl_array_copy,
    :jl_reshape_array, :jl_array_ptr, :jl_array_grow_end, :jl_array_grow_beg, :jl_array_grow_at, :jl_array_del_end,
    :jl_array_del_beg, :jl_array_del_at, :jl_array_sizehint, :jl_alloc_genericmemory, :jl_alloc_genericmemory_unchecked,
    :jl_genericmemory_copy_slice, :jl_genericmemory_copyto, :jl_genericmemory_owner))
# Steps of these kinds give no value that is computed, or one that is made of their operands.
const KNOWN_STEPS = Set{Symbol}((:new, :splatnew, :boundscheck, :gc_preserve_begin, :gc_preserve_end, :meta, :loopinfo,
    :static_parameter, :enter, :leave, :pop_exception, :the_exception, :inbounds, :code_coverage_effect, :isdefined,
    :throw_undef_if_not, :undefcheck))

only_an_error(T) = T <: Exception
# A `MemoryRef` of floating-point numbers, which Julia has from 1.11 on.
holds_floats(T) = T isa DataType && T.name.name === :GenericMemoryRef && T.parameters[2] <: AbstractFloat
# A comparison of bits is not the bits, and a floating-point number is not a whole one.
holds_bits(T) = !(T <: Union{Bool,AbstractFloat,Nothing,Type,Array{<:AbstractFloat},Array{Bool}})

"""
Whether a call with the signature `sig` hands out the bits of a floating-point
number, itself or in what it calls: in its result, or in something it writes into.
Whatever is not known here counts as handing them out, also an error while the code is read.

The trail ends in a floating-point number that is made from the bits, as every `log`
makes one, though all 32 bits of a `Float32` fit into a `Float64`. A function outside
of Julia itself that asks for the bits is therefore refused whatever it does with them.
`author_reads_bits` says which functions that does not reach.
"""
function takes_bits(sig)
    f = signature_function(sig)
    f in SHAPES && all(T -> T <: Union{Array,AbstractRange,Tuple,Integer}, sig.parameters[2:end]) && return false
    is_input_check(f) && return takes_bits(Tuple{sig.parameters[2:end]...})
    CAN_READ_CODE || return true
    # Again until a function that comes back to itself has the same answer twice.
    known = Dict{Tuple{Any,Bool},Symbol}()
    try
        author_reads_bits(sig) && return true
        while true
            before = copy(known)
            answer = where_bits_go(sig, known, Set{Any}())
            known == before && return answer !== :nowhere
        end
    catch e
        e isa InterruptException && rethrow()
        return true
    end
end
"""
Whether a function outside of Julia itself, the called one or one that it calls or
hands on, applies a reader of bits to a floating-point value or is given bits by a
function of Julia's. What it does with them then does not matter. The code is read
before functions are inlined, where a step still shows whose source it is from.

Julia's own code is read on only along calls that carry a type or a function of the author's: there it
calls what the author has written for such a type, as `Base.Float64(x::Mine)` in `sum(Float64, xs)`.
A function is enough: in `sum(Float64, (Mine(v) for v in x))` it makes the object, and no type names that.
A call whose types Julia does not work out there ends the way, and the answer is `false` all the same.

`here` is `false` for a function that is handed on, such as the body of a
comprehension. Julia calls it later, and the types of its arguments are not known here.
"""
function author_reads_bits(sig, seen = Set{Any}(), here::Bool = true)
    (sig, here) in seen && return false
    push!(seen, (sig, here))
    called = Base._which(sig; raise = false)
    called === nothing && return false
    julias = of_julia(called.method.module)
    julias && !(here && any(of_the_author_inside, sig.parameters)) && return false
    # It is asked for the type of a result, and runs nothing of the author's.
    signature_function(sig) === Core.Compiler.return_type && return false
    found = Base.code_typed_by_type(sig; optimize = false)
    julias && return any(c -> first(c) isa Core.CodeInfo && calls_a_reader(first(c), seen), found)
    # Several methods where the types are not known.
    isempty(found) || any(c -> !(first(c) isa Core.CodeInfo), found) || any(c -> asks_for_bits(first(c), seen, here), found)
end
"Whether Julia's `code` calls a function of the author's that asks for bits, itself or further inside. A step that throws does not count."
function calls_a_reader(code::Core.CodeInfo, seen)
    code.ssavaluetypes isa Vector || return false
    type_of, value_of = types_and_values(code)
    any(enumerate(code.code)) do (i, s)
        Meta.isexpr(s, :(=)) && (s = s.args[2])
        Meta.isexpr(s, :call) && type_of(Core.SSAValue(i)) !== Union{} || return false
        head, types, values = operands_of(s, code, type_of, value_of)
        !(values[1] isa Core.Builtin) && any(F -> may_call_a_reader(F, types, seen), Base.uniontypes(head))
    end
end
function may_call_a_reader(head, types, seen)
    any(of_the_author_inside, Any[head; types]) || return false
    Base._which(Tuple{head,types...}; raise = false) === nothing || return author_reads_bits(Tuple{head,types...}, seen)
    # It is known only that a type is called, or not with what: each method that it can be and that is declared for a
    # type of the author's. One that would not be called counts too.
    head === DataType && (head = Type)
    head <: Type || isconcretetype(head) || return false
    found = Base._methods_by_ftype(Tuple{head,types...}, -1, Base.get_world_counter())
    declared(m) = any(of_the_author_inside, Base.unwrap_unionall(m.method.sig).parameters[2:end])
    any(m -> declared(m) && author_reads_bits(m.spec_types, seen, false), found)
end
"The type of the function that the call `s` calls, the types of its operands, and the values of all of them where they are known, the function first."
function operands_of(s, code, type_of, value_of)
    values = Any[value_of(a) for a in s.args]
    head, types = type_of(s.args[1]), Any[type_of(a) for a in s.args[2:end]]
    if values[1] === Core._apply_iterate && all(((a, T),) -> knows_entries(code, a, T), zip(s.args[4:end], types[3:end]))
        # `f(xs...)`, where it is known what stands in `xs`.
        head, types = types[2], Any[T for (a, each) in zip(s.args[4:end], types[3:end]) for T in entry_types(code, a, each)]
        values = Any[values[3]; Any[T isa DataType && isdefined(T, :instance) ? T.instance : nothing for T in types]]
    end
    head, types, values
end
"""
Whether it is known what stands in the operand `x` of type `T`: in a tuple, and in a `SimpleVector` that the compiler
has as a constant, as it can have `T.parameters` in `tuple(T.parameters...)`. StaticArrays reads the size of an array that way.
"""
knows_entries(code, x, T) = T <: Tuple && isconcretetype(T) ||
    T === Core.SimpleVector && x isa Core.SSAValue && code.ssavaluetypes[x.id] isa Core.Const
"The types of the entries of `x` of type `T`, a tuple or a known `SimpleVector`. That one says `DataType` where `Float64` stands in it, and Julia keeps `Type{Float64}` beside it."
function entry_types(code, x, T)
    known = x isa Core.SSAValue ? code.ssavaluetypes[x.id] : nothing
    known isa Core.Const && return Any[Core.Typeof(value) for value in known.val]
    known isa Core.PartialStruct && length(known.fields) == fieldcount(T) || return fieldtypes(T)
    Any[F === Vararg || F isa Core.TypeofVararg ? D : Core.Compiler.widenconst(F) for (F, D) in zip(known.fields, fieldtypes(T))]
end
function asks_for_bits(code::Core.CodeInfo, seen, here)
    code.ssavaluetypes isa Vector || return !is_constant(code)
    type_of, value_of = types_and_values(code)
    for (i, s) in enumerate(code.code)
        Meta.isexpr(s, :(=)) && (s = s.args[2])
        Meta.isexpr(s, (:foreigncall, :cfunction)) && return true
        # What an object or a closure holds can be called later.
        Meta.isexpr(s, (:new, :splatnew)) && any(a -> handed_on_reads_bits(type_of(a), seen), s.args[2:end]) && return true
        Meta.isexpr(s, :call) || continue
        head, types, values = operands_of(s, code, type_of, value_of)
        is_input_check(values[1]) && ((head, types, values) = (types[1], types[2:end], values[2:end]))
        # One of two is called in `(c ? f : g)(x)`. Each is looked at by itself.
        heads = Base.uniontypes(head)
        for F in heads
            length(heads) > 1 && (values[1] = F isa DataType && isdefined(F, :instance) ? F.instance : nothing)
            call_asks_for_bits(F, types, values, type_of(Core.SSAValue(i)), seen, here) && return true
        end
    end
    false
end
"The same for one call in that code, of a function of type `head` with operands of these types. `values` has the function first."
function call_asks_for_bits(head, types, values, result, seen, here)
    moves = !all(T -> T <: WHOLE, types)
    # As the called function, or handed to `map` or to a dot.
    moves && any(v -> v !== nothing && v in WAYS_TO_BITS, values) && return true
    callee = Tuple{head,types...}
    method = Base._which(callee; raise = false)
    # Read with the types it is called with, and so is a function among its arguments.
    method !== nothing && !of_julia(method.method.module) && return author_reads_bits(callee, seen, here)
    # Julia's code calls the author's methods for a type of theirs, with the types that are known there.
    method !== nothing && !(values[1] isa Core.Builtin) && author_reads_bits(callee, seen, here) && return true
    # Julia's code calls what it is given, and what it is itself made of, as a `ComposedFunction` is.
    values[1] in ONLY_LOOKS || !any(T -> handed_on_reads_bits(T, seen), of_the_author(head) ? types : Any[head; types]) ||
        return true
    # What the compiler has built in has no code to read.
    values[1] isa Core.Builtin && is_harmless(values[1]) && return false
    if method === nothing
        # One of the author's with declared types, called with types that are not known here.
        # Of any other call the bits' way does not know the method either.
        of_the_author(head) || return false
        found = Base._methods_by_ftype(callee, -1, Base.get_world_counter())
        # Without a method there is nothing to read, and nothing is known.
        return isempty(found) || any(m -> author_reads_bits(m.spec_types, seen, false), found)
    end
    here && moves && !(values[1] in ONLY_PICKS) || return false
    if result === Any
        # On the way to an error Julia 1.10 and 1.11 do not work out the types here.
        found = Base.code_typed_by_type(callee; optimize = false)
        isempty(found) || (result = reduce(Base.typejoin, Any[Core.Compiler.widenconst(last(c)) for c in found]))
    end
    # A text or an error is left to the bits' way, which leaves out what stands before an error.
    !(result <: Union{Bool,AbstractFloat,Nothing,AbstractString,Exception,Array{<:AbstractFloat}}) && takes_bits(callee)
end
# Julia 1.10 writes a variable this way where it knows more about it than elsewhere.
is_typed_slot(x) = isdefined(Core.Compiler, :TypedSlot) && x isa Core.Compiler.TypedSlot
"The value of a type parameter that stands in the code as a value, as `N` of `Val{N}`; `nothing` where it is not known."
function parameter_of(code, x::Expr)
    Meta.isexpr(x, :static_parameter) && isdefined(code, :parent) && code.parent isa Core.MethodInstance || return nothing
    value = code.parent.sparam_vals[x.args[1]]
    value isa TypeVar ? nothing : value
end
"What an operand in the code of one function, read before others are inlined, has as its type and, where it is known, its value."
function types_and_values(code::Core.CodeInfo)
    wide(T) = Core.Compiler.widenconst(T)
    type_of(x) = is_typed_slot(x) ? wide(x.typ) : x isa Core.SSAValue ? wide(code.ssavaluetypes[x.id]) : x isa Core.SlotNumber ? wide(code.slottypes[x.id]) :
        x isa Core.Argument ? wide(code.slottypes[x.n]) : x isa QuoteNode ? Core.Typeof(x.value) :
        x isa GlobalRef ? (isdefined(x.mod, x.name) && isconst(x.mod, x.name) ? Core.Typeof(getglobal(x.mod, x.name)) : Any) :
        x isa Expr ? (value = parameter_of(code, x); value === nothing ? Any : Core.Typeof(value)) : Core.Typeof(x)
    function value_of(x)
        x isa GlobalRef && return isdefined(x.mod, x.name) ? getglobal(x.mod, x.name) : nothing
        x isa QuoteNode && return x.value
        x isa Expr && return parameter_of(code, x)
        T = x isa Core.SSAValue ? code.ssavaluetypes[x.id] : is_typed_slot(x) ? x.typ : nothing
        T isa Core.Const && return T.val
        T = type_of(x)
        T isa DataType && isdefined(T, :instance) ? T.instance : nothing
    end
    type_of, value_of
end
"""
Whether a function of the author's asks for bits that a value of type `T` is or holds,
where the value is handed to one of Julia's functions or stored: the function is called
later, with types not known here.
"""
handed_on_reads_bits(T, seen) = any(held_in(T)) do F
    any(m -> author_reads_bits(m.spec_types, seen, false), Base._methods_by_ftype(Tuple{F,Vararg{Any}}, -1, Base.get_world_counter()))
end
"""
The types in `T`, itself among them, whose values can be functions that are not Julia's own:
those that `T` names, and those of the fields of the author's own types.
"""
held_in(T) = filter(of_the_author, named_in(T, Any[], true))
"""
Whether `T` names a type of the author's, also inside of a type that is itself the value, as
`Tuple{Mine}` is in `convert(Tuple{Mine}, xs)`: Julia's code makes a `Mine` there.
"""
of_the_author_inside(T) = any(named_in(T, Any[], true)) do N
    of_the_author(N) || Base.isType(N) && of_the_author_inside(named_type(N))
end
"""
Whether `T` is one of `types`. On Julia 1.14.0-rc2 `T in types` fails for a type that leaves a parameter open
and is no `DataType`, such as `Type{A{W}}`, `Union{A{W},Int}` or the `A{W}` of an `A{W,T}`.
"""
is_among(T, types) = any(X -> X == T, types)
"""
Every type that `T` names, itself among them. A tuple, an array, a `ComposedFunction` or
a closure names in its type what it holds.
"""
function named_in(T, found = Any[], fields = false)
    T isa Union && return (named_in(T.a, found, fields); named_in(T.b, found, fields))
    # Where the type leaves open what it holds: the widest that may be.
    T isa TypeVar && return named_in(T.ub, found, fields)
    T isa Core.TypeofVararg && return named_in(isdefined(T, :T) ? T.T : Any, found, fields)
    # No value has the type `Union{}`, which stands in the type of empty keywords, and it is below
    # every other type: asked whether it may be a function, it would say yes.
    T isa Type && T !== Union{} && !is_among(T, found) || return found
    push!(found, T)
    named = Base.unwrap_unionall(T)
    # `Union{A{T},B{T}} where T`
    named isa Union && return named_in(named, found, fields)
    named isa DataType && !(named <: Type) && foreach(P -> named_in(P, found, fields), named.parameters)
    # A field's type can be one that leaves its own parameters open.
    fields && named isa DataType && !isabstracttype(named) && of_the_author(T) && foreach(P -> named_in(P, found, fields), fieldtypes(named))
    found
end
"Whether `f(check, args...)` is the core's way to call `check(args...)`. It is read as that call."
is_input_check(f) = false
# From Julia 1.12 on the compiler is a top module of its own.
const THE_COMPILER = Base.moduleroot(Core.Compiler)
of_julia(m::Module) = Base.moduleroot(m) in (Base, Core, THE_COMPILER)
"Whether nothing is left of a function but a value that the compiler has found, as Julia writes it from 1.11 on."
is_constant(code::Core.CodeInfo) = length(code.code) == 1 && only(code.code) isa Core.ReturnNode &&
    !(isdefined(only(code.code), :val) && only(code.code).val isa Union{Core.SSAValue,Core.Argument,Core.SlotNumber})
"""
Whether `T` has parameters of its own, which a `Union`, a `UnionAll` and a `TypeVar` do not. Up to Julia 1.13 that is every `DataType`. From 1.14 on
the types of types are none: `Type{Int}` is a `TypeEq`, and `Core.Typeof(Int)` a `Core.TypeEgal`. `Base.isType` is true for both.
"""
has_parameters(T) = T isa DataType || Base.isType(T)
"The type that the type `T` of a type names, as `Int` of `Type{Int}`. The `parameters` of such a type are deprecated from Julia 1.14 on."
named_type(T) = isdefined(Base, :type_parameter) ? Base.type_parameter(T) : only(T.parameters)
"The parameters of a type that `has_parameters`."
parameters_of(T) = Base.isType(T) ? Core.svec(named_type(T)) : T.parameters
"Whether a value of type `T` can be a function, or a type, that is not Julia's own."
function of_the_author(T)
    Base.isType(T) && (T = named_type(T))
    # One of two, as in `(c ? f : g)(x)`: the compiler takes such a call apart, so the bits' way does not stop at it.
    T isa Union && return any(of_the_author, Base.uniontypes(T))
    T = Base.unwrap_unionall(T)
    T isa DataType && !of_julia(parentmodule(T))
end
"The function that a call with the signature `sig` calls, or `nothing` if it holds data."
signature_function(sig) = sig isa DataType && !isempty(sig.parameters) && isdefined(sig.parameters[1], :instance) ?
    sig.parameters[1].instance : nothing
"`:nowhere`, `:result`, or `:memory` where the call may write bits into something."
function where_bits_go(sig, known, seen, handed::Bool = false)
    # A function that is handed bits is read again, with its whole numbers taken for them.
    key = (sig, handed)
    before = get(known, key, :nowhere)
    (key in seen || before === :memory) && return before
    push!(seen, key)
    now = bits_leave(sig, known, seen, handed)
    known[key] = now === :nowhere ? before : now
end

# The steps after which nothing but an error can come. Julia does not infer their types.
function before_an_error(code)
    blocks = Core.Compiler.compute_basic_blocks(code).blocks
    ends = falses(length(blocks))
    changed = true
    while changed
        changed = false
        for k in reverse(eachindex(blocks))
            ends[k] && continue
            step = code[blocks[k].stmts.stop]
            ends[k] = step isa Core.ReturnNode ? !isdefined(step, :val) :
                !isempty(blocks[k].succs) && all(j -> ends[j], blocks[k].succs)
            changed |= ends[k]
        end
    end
    BitSet(i for k in eachindex(blocks) if ends[k] for i in blocks[k].stmts.start:blocks[k].stmts.stop)
end

function bits_leave(sig, known, seen, handed)
    # Sorting compares numbers by their bits, and gives only an order.
    called = Base._which(sig; raise = false)
    called !== nothing && called.method.module === Base.Sort && return :nowhere
    # `reinterpret` to a tuple copies the bits through memory, where no step shows them.
    signature_function(sig) in READS_BITS && any(T -> T <: Union{AbstractFloat,AbstractArray{<:AbstractFloat}}, sig.parameters[2:end]) &&
        return :result
    found = Base.code_typed_by_type(sig; optimize = true)
    length(found) == 1 && first(only(found)) isa Core.CodeInfo || return :memory
    code, result = only(found)
    code.ssavaluetypes isa Vector || return is_constant(code) ? :nowhere : :memory
    only_an_error(Core.Compiler.widenconst(result)) && return :nowhere
    types = Any[Core.Compiler.widenconst(T) for T in code.ssavaluetypes]
    any(T -> T !== Union{} && T <: Base.ReinterpretArray, types) && return :memory
    type_of(x) = x isa Core.SSAValue ? types[x.id] : x isa Core.Argument ? Core.Compiler.widenconst(code.slottypes[x.n]) :
        x isa QuoteNode ? Core.Typeof(x.value) : x isa GlobalRef ? Any : Core.Typeof(x)
    value_of(x) = x isa GlobalRef && isdefined(x.mod, x.name) ? getglobal(x.mod, x.name) : x isa QuoteNode ? x.value : x
    # Whether the memory that the pointer `x` points to is known to hold floating-point numbers.
    function of_floats(x)
        while true
            type_of(x) <: Ptr{<:AbstractFloat} && return true
            s = x isa Core.SSAValue ? code.code[x.id] : nothing
            Meta.isexpr(s, :call) || return false
            f = value_of(s.args[1])
            # From Julia 1.11 on an array has a field with the pointer to its entries.
            f === Core.getfield && value_of(s.args[3]) === :ptr_or_offset && return holds_floats(type_of(s.args[2]))
            x = f === Core.bitcast ? s.args[3] : is_one_of(f, (Core.Intrinsics.add_ptr, Core.Intrinsics.sub_ptr)) ? s.args[2] : return false
        end
    end
    # The steps whose value is made of bits.
    made = falses(length(types))
    bits(x) = x isa Core.SSAValue ? made[x.id] : handed && x isa Core.Argument && x.n > 1 && holds_bits(type_of(x))
    # Where the bits go that the step `s` of type `T` has or takes.
    function goes(s, T)
        s isa Core.PiNode && return bits(s.val) ? :result : :nowhere
        s isa Union{Core.PhiNode,Core.PhiCNode} &&
            return any(k -> isassigned(s.values, k) && bits(s.values[k]), eachindex(s.values)) ? :result : :nowhere
        s isa Core.UpsilonNode && return isdefined(s, :val) && bits(s.val) ? :result : :nowhere
        s isa Core.SSAValue && return bits(s) ? :result : :nowhere
        # What is returned is looked at in the end.
        s isa Expr || return s isa Union{Core.ReturnNode,Core.GotoNode,Core.GotoIfNot,Core.Argument,GlobalRef,QuoteNode,
            Type,AbstractString,Symbol} || isbits(s) ? :nowhere : :memory
        given = any(bits, s.args)
        if s.head === :invoke
            only_an_error(T) && return :nowhere
            given && !all(a -> isbitstype(type_of(a)), s.args[3:end]) && return :memory
            # `invoke` can call another method than the one these types select.
            instance = s.args[1]
            # From Julia 1.12 on it is the compiled code of one.
            instance isa Core.MethodInstance || (instance = instance.def)
            instance isa Core.MethodInstance || return :memory
            called = Base._which(instance.specTypes; raise = false)
            called !== nothing && called.method === instance.def || return :memory
            inside = where_bits_go(instance.specTypes, known, seen, given)
            return inside === :nowhere && given ? :result : inside
        elseif s.head === :foreigncall
            # From Julia 1.13 on the name stands in a tuple.
            name = s.args[1]
            name = value_of(Meta.isexpr(name, :tuple, 1) ? only(name.args) : name)
            given && return :memory
            name in MAKES_ARRAYS && return :nowhere
            # Which array it is, not what is in it. For a number it is made from the bits.
            name === :jl_object_id && ismutabletype(type_of(s.args[6])) && return :nowhere
            return name in (:memcpy, :memmove) && of_floats(s.args[6]) && of_floats(s.args[7]) ? :nowhere : :memory
        elseif s.head === :call
            f = value_of(s.args[1])
            f in STORES && return given ? :memory : :nowhere
            is_harmless(f) || return only_an_error(T) ? :nowhere : :memory
            if f === Core.bitcast
                from = type_of(s.args[3])
                given |= from <: AbstractFloat || T <: Ptr && T !== Ptr{Nothing} && !(T <: Ptr{<:AbstractFloat}) &&
                    !(from <: Union{Integer,Ptr{<:Integer}})
            end
        elseif !(s.head in KNOWN_STEPS)
            return :memory
        end
        given ? :result : :nowhere
    end
    steps = setdiff(eachindex(types), before_an_error(code.code))
    changed = true
    while changed
        changed = false
        for i in steps
            made[i] && continue
            target = goes(code.code[i], types[i])
            target === :memory && return :memory
            target === :result && holds_bits(types[i]) && (made[i] = changed = true)
        end
    end
    any(i -> (s = code.code[i]; s isa Core.ReturnNode && bits(s.val)), steps) ? :result : :nowhere
end
