# Whole numbers made from the bits of a floating-point number. They look as if they
# had no derivative, but the number can be put together from them again.

# These read the bits of a number.
const READS_BITS = Set{Any}(Any[reinterpret, Core.bitcast, Base.significand, Base.exponent, Base.frexp])
# Julia's own code differs between versions. It is read only where the tests of this
# file have run; elsewhere every answer is that bits may be handed out.
const CAN_READ_CODE = v"1.10" <= VERSION < v"1.11-"
known_names(mod, names) = Set{Any}(getglobal(mod, n) for n in names if isdefined(mod, n))
# What these give for Julia's own arrays is a size or a place, by their definition and
# on every version.
const SIZES_AND_PLACES = Set{Any}(Any[length, size, axes, eachindex, firstindex, lastindex, ndims, argmax, argmin, sortperm])
# These write into something that can be read later.
const STORES = known_names(Core, (:arrayset, :setfield!))
union!(STORES, known_names(Core.Intrinsics, (:pointerset,)))
# These compute their result from their operands and do nothing else.
const ONLY_COMPUTES = known_names(Core, (:(===), :isa, :(<:), :typeof, :typeassert, :getfield, :isdefined, :fieldtype,
    :nfields, :sizeof, :tuple, :ifelse, :arrayref, :const_arrayref, :arraysize, :svec, :apply_type, :throw, :applicable,
    :getglobal, :compilerbarrier, :donotdelete, :_typevar))
# All that the compiler has for numbers, without what reads and writes memory in other ways.
const NOT_ARITHMETIC = known_names(Core.Intrinsics, (:llvmcall, :cglobal, :pointerset, :atomic_fence, :atomic_pointerref,
    :atomic_pointerset, :atomic_pointerswap, :atomic_pointermodify, :atomic_pointerreplace))
only_computes(f) = f isa Core.IntrinsicFunction ? !(f in NOT_ARITHMETIC) : f isa Core.Builtin && f in ONLY_COMPUTES
# These make arrays and change their length.
const MAKES_ARRAYS = Set{Symbol}((:jl_alloc_array_1d, :jl_alloc_array_2d, :jl_alloc_array_3d, :jl_new_array, :jl_array_copy,
    :jl_reshape_array, :jl_array_ptr, :jl_array_grow_end, :jl_array_grow_beg, :jl_array_grow_at, :jl_array_del_end,
    :jl_array_del_beg, :jl_array_del_at, :jl_array_sizehint))
# Steps of these kinds give no value that is computed, or one that is made of their operands.
const KNOWN_STEPS = Set{Symbol}((:new, :splatnew, :boundscheck, :gc_preserve_begin, :gc_preserve_end, :meta, :loopinfo,
    :static_parameter, :enter, :leave, :pop_exception, :the_exception, :inbounds, :code_coverage_effect, :isdefined,
    :throw_undef_if_not, :undefcheck))

# An error and its message: nothing is computed with them.
only_an_error(T) = T <: Union{Exception,AbstractString}
# A comparison of bits is not the bits, and a floating-point number is not a whole one.
holds_bits(T) = !(T <: Union{Bool,AbstractFloat,Nothing,Type,Array{<:AbstractFloat},Array{Bool}})

"""
Whether a call with the signature `sig` hands out the bits of a floating-point
number, itself or in what it calls: in its result, or in something it writes into.
Whatever is not known here counts as handing them out, also an error while the code is read.

The trail ends in two places, and the answer is no although the bits go on:
- in a floating-point number made from them, as every `log` makes one. All 32 bits of
  a `Float32` fit into a `Float64`.
- in a text. It is taken for the message of an error, also where `parse` reads it.
"""
function takes_bits(sig)
    f = called_function(sig)
    f in SIZES_AND_PLACES && all(T -> T <: Union{Array,Integer}, sig.parameters[2:end]) && return false
    CAN_READ_CODE || return true
    # Again until a function that comes back to itself has the same answer twice.
    known = Dict{Tuple{Any,Bool},Symbol}()
    try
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
"The function that a call with the signature `sig` calls, or `nothing` if it holds data."
called_function(sig) = sig isa DataType && !isempty(sig.parameters) && isdefined(sig.parameters[1], :instance) ?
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
    called_function(sig) in READS_BITS && any(T -> T <: Union{AbstractFloat,AbstractArray{<:AbstractFloat}}, sig.parameters[2:end]) &&
        return :result
    found = Base.code_typed_by_type(sig; optimize = true)
    length(found) == 1 && first(only(found)) isa Core.CodeInfo || return :memory
    code, result = only(found)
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
            x = f === Core.bitcast ? s.args[3] : f in (Core.Intrinsics.add_ptr, Core.Intrinsics.sub_ptr) ? s.args[2] : return false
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
            instance = s.args[1]::Core.MethodInstance
            called = Base._which(instance.specTypes; raise = false)
            called !== nothing && called.method === instance.def || return :memory
            inside = where_bits_go(instance.specTypes, known, seen, given)
            return inside === :nowhere && given ? :result : inside
        elseif s.head === :foreigncall
            name = value_of(s.args[1])
            given && return :memory
            name in MAKES_ARRAYS && return :nowhere
            # Which array it is, not what is in it. For a number it is made from the bits.
            name === :jl_object_id && ismutabletype(type_of(s.args[6])) && return :nowhere
            return name in (:memcpy, :memmove) && of_floats(s.args[6]) && of_floats(s.args[7]) ? :nowhere : :memory
        elseif s.head === :call
            f = value_of(s.args[1])
            f in STORES && return given ? :memory : :nowhere
            only_computes(f) || return only_an_error(T) ? :nowhere : :memory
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
