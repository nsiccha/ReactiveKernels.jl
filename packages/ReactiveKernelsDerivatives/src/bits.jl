# Whole numbers made from the bits of a floating-point number. They look as if they
# had no derivative, but the number can be put together from them again.

# These read the bits of a number.
const READS_BITS = Set{Any}(Any[reinterpret, Core.bitcast, Base.significand, Base.exponent, Base.frexp])
# These write into something that can be read later.
const STORES = Set{Any}(Any[Core.arrayset, setfield!, Core.Intrinsics.pointerset, Core.Intrinsics.atomic_pointerset,
    swapfield!, modifyfield!, replacefield!, setglobal!])
# These call a function that is only known when they run.
const CALLS_LATER = Set{Any}(Any[Core._apply_iterate, Core.invoke, Core._call_latest, Core._call_in_world, Core.finalizer])

# An error and its message: nothing is computed with them.
only_an_error(T) = T <: Union{Exception,AbstractString}
# A comparison of bits is not the bits, and a floating-point number is not a whole one.
holds_bits(T) = !(T <: Union{Bool,AbstractFloat,Nothing,Type,Array{<:AbstractFloat},Array{Bool}})

"""
Whether a call with the signature `sig` hands out the bits of a floating-point
number, itself or in what it calls: in its result, or in something it writes into.
Where the called code cannot be told, the answer is yes.
"""
function takes_bits(sig)
    # Again until a function that comes back to itself has the same answer twice.
    known = Dict{Any,Symbol}()
    while true
        before = copy(known)
        answer = where_bits_go(sig, known, Set{Any}())
        known == before && return answer !== :nowhere
    end
end
"`:nowhere`, `:result`, or `:memory` where the call may write bits into something."
function where_bits_go(sig, known, seen)
    before = get(known, sig, :nowhere)
    (sig in seen || before === :memory) && return before
    push!(seen, sig)
    now = bits_leave(sig, known, seen)
    known[sig] = now === :nowhere ? before : now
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

function bits_leave(sig, known, seen)
    # Sorting compares numbers by their bits, and gives only an order.
    called = Base._which(sig; raise = false)
    called !== nothing && called.method.module === Base.Sort && return :nowhere
    found = Base.code_typed_by_type(sig; optimize = true)
    length(found) == 1 && first(only(found)) isa Core.CodeInfo || return :memory
    code, result = only(found)
    only_an_error(Core.Compiler.widenconst(result)) && return :nowhere
    types = Any[Core.Compiler.widenconst(T) for T in code.ssavaluetypes]
    any(T -> T !== Union{} && T <: Base.ReinterpretArray, types) && return :memory
    type_of(x) = x isa Core.SSAValue ? types[x.id] : x isa Core.Argument ? Core.Compiler.widenconst(code.slottypes[x.n]) :
        x isa QuoteNode ? Core.Typeof(x.value) : x isa GlobalRef ? Any : Core.Typeof(x)
    value_of(x) = x isa GlobalRef && isdefined(x.mod, x.name) ? getglobal(x.mod, x.name) : x isa QuoteNode ? x.value : x
    # The steps whose value is made of bits.
    made = falses(length(types))
    bits(x) = x isa Core.SSAValue && made[x.id]
    # Where the bits go that the step `s` of type `T` has or takes.
    function goes(s, T)
        s isa Core.PiNode && return bits(s.val) ? :result : :nowhere
        s isa Union{Core.PhiNode,Core.PhiCNode} &&
            return any(k -> isassigned(s.values, k) && bits(s.values[k]), eachindex(s.values)) ? :result : :nowhere
        s isa Core.UpsilonNode && return isdefined(s, :val) && bits(s.val) ? :result : :nowhere
        s isa Expr || return :nowhere
        given = any(bits, s.args)
        if s.head === :invoke
            only_an_error(T) && return :nowhere
            given && !all(a -> isbitstype(type_of(a)), s.args[3:end]) && return :memory
            # `invoke` can call another method than the one these types select.
            instance = s.args[1]::Core.MethodInstance
            called = Base._which(instance.specTypes; raise = false)
            called !== nothing && called.method === instance.def || return :memory
            inside = where_bits_go(instance.specTypes, known, seen)
            return inside === :nowhere && given ? :result : inside
        elseif s.head === :foreigncall
            given && return :memory
            return !(T <: Union{Ptr,Array}) && any(a -> type_of(a) <: Union{AbstractFloat,Ptr,Array}, s.args[6:end]) ? :result : :nowhere
        elseif s.head === :call
            f = value_of(s.args[1])
            f isa Union{Core.Builtin,Core.IntrinsicFunction} && !(f in CALLS_LATER) || return only_an_error(T) ? :nowhere : :memory
            f in STORES && return given ? :memory : :nowhere
            if f === Core.bitcast
                from = type_of(s.args[3])
                given |= from <: AbstractFloat || T <: Ptr{<:Integer} && !(from <: Union{Integer,Ptr{<:Integer}})
            end
        elseif s.head === :(=)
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
