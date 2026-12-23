# Julia's typed code of one item as blocks of assignments to scalar variables.
#
# A tuple or a record is the list of its numbers (`Parts`), so no aggregate is
# left. A phi node is a variable that each way into its block assigns. An
# expression is a variable, a literal, or `Expr(:call, op, operands...)` with an
# operator of WGSL; `print.jl` spells them.

"""
    WGSLEmissionError(message)

The code of one item has something WGSL has no form for. The message names it.
"""
struct WGSLEmissionError <: Exception
    message::String
end
Base.showerror(io::IO, e::WGSLEmissionError) = print(io, "WGSLEmissionError: ", e.message)
_refuse(parts...) = throw(WGSLEmissionError(string(parts...)))

# WGSL has 32-bit numbers: `Float64` and `Int` are printed as those.
_scalar(@nospecialize(T)) = T === Bool ? :bool : T <: Union{Float64,Float32} ? :f32 :
    T <: Union{Int64,Int32,Int16,Int8} ? :i32 : T <: Union{UInt64,UInt32,UInt16,UInt8,Char} ? :u32 : nothing
_is_scalar(@nospecialize(T)) = T isa DataType && _scalar(T) !== nothing

struct Parts
    T::Any
    parts::Vector{Any}
end
# A value without numbers: a function, a type, `nothing`.
struct Known
    value::Any
end
_parts_type(@nospecialize(T)) = T isa DataType && isconcretetype(T) && isbitstype(T) && !_is_scalar(T)

struct Assign
    target::Union{Symbol,Nothing}  # `nothing`: a store, for its effect
    value::Any
end
struct Goto
    to::Int
end
struct Branch
    condition::Any
    yes::Int
    no::Int
end
struct Finish
    value::Any
end
mutable struct Block
    code::Vector{Assign}
    last::Union{Goto,Branch,Finish}
end

mutable struct Item
    blocks::Vector{Block}
    types::Dict{Symbol,Symbol}
    next::Int
end
_op(name, operands...) = Expr(:call, name, operands...)
function _fresh!(item::Item, hint, type::Symbol)
    name = Symbol(hint, "_", item.next += 1)
    item.types[name] = type
    name
end

# A Julia value known in the typed code.
function _known(@nospecialize(x))
    T = typeof(x)
    # LinearAlgebra names a transposed matrix by a letter.
    x isa Char && return reinterpret(UInt32, x)
    _is_scalar(T) && return x
    _parts_type(T) && fieldcount(T) > 0 || return Known(x)
    Parts(T, Any[_known(getfield(x, k)) for k in 1:fieldcount(T)])
end
# A value of type `T` whose numbers `f` makes, in order.
function _shaped(f, @nospecialize(T), what)
    _is_scalar(T) && return f(_scalar(T))
    T isa DataType && Base.issingletontype(T) && return Known(T.instance)
    T isa DataType && T.name === Type.body.name && return Known(T.parameters[1])
    _parts_type(T) || _refuse("a value of the type `", T, "` in ", what,
        ": the code of one item has to hold numbers, tuples and records of them, and arrays in its storage")
    Parts(T, Any[_shaped(f, fieldtype(T, k), what) for k in 1:fieldcount(T)])
end
_numbers!(out, x) = push!(out, x)
_numbers!(out, x::Known) = out
_numbers!(out, x::Parts) = (foreach(p -> _numbers!(out, p), x.parts); out)
_numbers(x) = _numbers!(Any[], x)

"""
    item_blocks(f, argument_types, arguments, types) -> Item

The blocks of `f`'s optimized code. `arguments` are the values as the shader has
them: names of its inputs, whose types `types` gives, in the shape of the argument types.
"""
function item_blocks(@nospecialize(f), argument_types::Vector{Any}, arguments::Vector{Any}, types::Dict{Symbol,Symbol})
    results = Base.code_typed_by_type(Tuple{typeof(f),argument_types...}; optimize = true, interp = GPUInference())
    length(results) == 1 || _refuse("`", f, "` has ", length(results), " methods for these arguments")
    code = first(only(results))
    code isa Core.CodeInfo || _refuse("`", f, "` has no Julia code")
    cfg = CC.compute_basic_blocks(code.code)
    n = length(cfg.blocks)
    item = Item([Block(Assign[], Finish(0)) for _ in 1:n], copy(types), 0)
    values = Vector{Any}(undef, length(code.code))
    all_arguments = Any[Known(f), arguments...]
    type_of_value(i) = CC.widenconst(code.ssavaluetypes[i])
    block_of(statement) = CC.block_for_inst(cfg, statement)
    failing = _failing_blocks(code.code, cfg, type_of_value)
    # The variables of the phi nodes first: a loop reads one before its block ends.
    for (i, st) in enumerate(code.code)
        st isa Core.PhiNode && !failing[block_of(i)] || continue
        T = type_of_value(i)
        values[i] = T === Union{} ? Known(nothing) : _shaped(t -> _fresh!(item, :p, t), T, "a branch or a loop")
    end
    read(x) = _read_value(x, values, all_arguments)
    for b in 1:n
        block, range = item.blocks[b], cfg.blocks[b].stmts
        failing[b] && (block.last = Finish(THREW); continue)
        ended = false
        for i in first(range):last(range)
            st = code.code[i]
            if st isa Core.PhiNode || st === nothing || st isa LineNumberNode
                st isa Core.PhiNode || (values[i] = Known(nothing))
            elseif st isa Core.GotoNode
                block.last, ended = Goto(block_of(st.label)), true
            elseif st isa Core.GotoIfNot
                block.last, ended = Branch(read(st.cond), b + 1, block_of(st.dest)), true
            elseif st isa Core.ReturnNode
                block.last, ended = Finish(only(_numbers(read(st.val)))), true
            else
                values[i] = _statement!(item, block, st, type_of_value(i), read)
            end
            ended && break
        end
        ended || (block.last = Goto(b + 1))
    end
    # Each way into a block with phi nodes assigns their variables, all at once.
    for b in 1:n
        phis = [i for i in cfg.blocks[b].stmts if code.code[i] isa Core.PhiNode]
        (isempty(phis) || failing[b]) && continue
        for from in unique(cfg.blocks[b].preds)
            from == 0 && continue
            copies = Pair{Symbol,Any}[]
            for i in phis
                st = code.code[i]
                k = findfirst(e -> e == 0 ? from == 1 : block_of(Int(e)) == from, st.edges)
                k !== nothing && isassigned(st.values, k) || continue
                targets, sources = _numbers(values[i]), _numbers(read(st.values[k]))
                append!(copies, Pair{Symbol,Any}[t => s for (t, s) in zip(targets, sources)])
            end
            _enter_by!(item, from, b, copies)
        end
    end
    item
end

# The blocks after which Julia throws whatever follows. What they do before that,
# such as making the message, has no place in a shader.
function _failing_blocks(code, cfg, type_of_value)
    failing = map(cfg.blocks) do block
        any(block.stmts) do i
            st = code[i]
            st isa Core.ReturnNode ? !isdefined(st, :val) :
                !(st === nothing || st isa Union{Core.PhiNode,Core.GotoNode,Core.GotoIfNot,LineNumberNode}) &&
                type_of_value(i) === Union{}
        end
    end
    while true
        more = [b for b in eachindex(failing) if !failing[b] && !isempty(cfg.blocks[b].succs) &&
                all(s -> failing[s], cfg.blocks[b].succs)]
        isempty(more) && return failing
        failing[more] .= true
    end
end

function _read_value(@nospecialize(x), values, arguments)
    x isa Core.SSAValue && return values[x.id]
    x isa Core.Argument && return arguments[x.n]
    x isa Core.SlotNumber && return arguments[x.id]
    x isa QuoteNode && return _known(x.value)
    x isa GlobalRef && return _known(getglobal(x.mod, x.name))
    x isa Expr && x.head === :boundscheck && return true
    x isa Expr && _refuse("the operand `", x, "`")
    _known(x)
end

# The copies on the way from block `from` to block `to`, in a block of their own
# where `from` has another way out.
function _enter_by!(item::Item, from::Int, to::Int, copies)
    filter!(((t, s),) -> t !== s, copies)
    isempty(copies) && return
    code = Assign[]
    # A target that a later copy reads is saved first.
    targets = Set(first.(copies))
    saved = Dict{Any,Symbol}()
    for (k, (t, s)) in enumerate(copies)
        s isa Symbol && s in targets && any(first(copies[j]) === s for j in 1:k-1) || continue
        haskey(saved, s) && continue
        saved[s] = _fresh!(item, :old, item.types[s])
        push!(code, Assign(saved[s], s))
    end
    append!(code, Assign(t, get(saved, s, s)) for (t, s) in copies)
    block = item.blocks[from]
    if block.last isa Goto
        append!(block.code, code)
    elseif block.last isa Branch
        push!(item.blocks, Block(code, Goto(to)))
        new, last = length(item.blocks), block.last
        # Both ways may lead to one block; the copies are then the same.
        block.last = Branch(last.condition, last.yes == to ? new : last.yes, last.no == to ? new : last.no)
    end
    nothing
end

function _statement!(item::Item, block::Block, @nospecialize(st), @nospecialize(T), read)
    function assign!(value, type)
        name = _fresh!(item, :v, type isa Symbol ? type : _type_among(item, type))
        push!(block.code, Assign(name, value))
        name
    end
    if st isa Core.PiNode
        return read(st.val)
    elseif !(st isa Expr)
        return read(st)
    elseif st.head in (:meta, :inbounds, :loopinfo, :aliasscope, :popaliasscope, :gc_preserve_begin, :gc_preserve_end, :code_coverage_effect)
        return Known(nothing)
    elseif st.head === :boundscheck
        return true
    elseif st.head === :new
        return _fields(T, Any[read(a) for a in st.args[2:end]])
    elseif st.head === :invoke
        return _invoke!(item, block, st, T, read, assign!)
    elseif st.head === :call
        f = read(st.args[1])
        f isa Known || _refuse("a call of a function that is not known")
        return _call!(f.value, Any[read(a) for a in st.args[2:end]], T, assign!)
    end
    _refuse("the statement `", st, "`")
end
# The type of a choice between two values: a literal has its own.
_type_among(item, (x, y)) = x isa Symbol ? item.types[x] : y isa Symbol ? item.types[y] : _scalar(typeof(x))
_fields(@nospecialize(T), values) = _is_scalar(T) ? only(values) :
    Base.issingletontype(T) ? Known(T.instance) : Parts(T, values)

function _invoke!(item, block, st, @nospecialize(T), read, assign!)
    info = st.args[1]
    signature = (info isa Core.MethodInstance ? info : info.def).specTypes
    f = signature.parameters[1]
    arguments = Any[read(a) for a in st.args[3:end]]
    if f === typeof(entry)
        a, i = arguments
        return assign!(_op(:load, _region(a.T), _address(a, i)), _scalar(T))
    elseif f === typeof(store_entry!)
        a, value, i = arguments
        push!(block.code, Assign(nothing, _op(:store, _region(a.T), _address(a, i), value)))
        return Known(nothing)
    elseif f === typeof(counter)
        return assign!(_op(:counter, arguments[1]), :i32)
    elseif f === typeof(set_counter!)
        push!(block.code, Assign(nothing, _op(:set_counter, arguments[1], arguments[2])))
        return Known(nothing)
    elseif f === typeof(is_infinite)
        return assign!(_op(:is_inf, arguments[1]), :bool)
    elseif f <: Builtin
        return assign!(_op(f.parameters[1], arguments...), _scalar(T))
    end
    _refuse("the function `", f.instance, "` stays a call for arguments of the types ",
        join(signature.parameters[2:end], ", "), ", and WGSL has none of that name here. A function marked ",
        "`@noinline`, one that calls itself, and one that calls C cannot be part of a shader")
end
# The buffer of an array and its class of numbers; a `Bool` is stored as a number.
_region(@nospecialize(A)) = (T = _scalar(eltype(A)); (A.parameters[3], T === :bool ? :i32 : T, T === :bool))
_address(a::Parts, i) = _sum(_sum(a.parts[1], i), -1)
_sum(a, b) = a isa Int && b isa Int ? a + b : a === 0 ? b : b === 0 ? a :
    b isa Int && b < 0 ? _op(:-, a, -b) : _op(:+, a, b)

const INFIX = Dict{Symbol,Symbol}(:add_int => :+, :sub_int => :-, :mul_int => :*, :sdiv_int => :/, :checked_sdiv_int => :/,
    :udiv_int => :/, :checked_udiv_int => :/, :srem_int => :%, :checked_srem_int => :%, :urem_int => :%, :checked_urem_int => :%,
    :slt_int => :<, :sle_int => :<=, :eq_int => :(==), :ne_int => :!=, :xor_int => :^,
    :add_float => :+, :sub_float => :-, :mul_float => :*, :div_float => :/, :eq_float => :(==), :ne_float => :!=,
    :lt_float => :<, :le_float => :<=, :add_float_fast => :+, :sub_float_fast => :-, :mul_float_fast => :*, :div_float_fast => :/,
    :eq_float_fast => :(==), :ne_float_fast => :!=, :lt_float_fast => :<, :le_float_fast => :<=, :fpiseq => :(==))
const PREFIX = Dict{Symbol,Symbol}(:abs_float => :abs, :sqrt_llvm => :sqrt, :sqrt_llvm_fast => :sqrt, :floor_llvm => :floor,
    :ceil_llvm => :ceil, :trunc_llvm => :trunc, :rint_llvm => :round, :neg_float => :neg, :neg_float_fast => :neg, :neg_int => :neg)
const CONVERT = Dict{Symbol,Symbol}(:sitofp => :to, :uitofp => :to, :fptosi => :to, :fptoui => :to, :fpext => :to, :fptrunc => :to,
    :trunc_int => :to, :sext_int => :to, :zext_int => :to, :bitcast => :bits)

function _call!(@nospecialize(f), a::Vector{Any}, @nospecialize(T), assign!)
    if f === getfield
        return _field(a[1], a[2], assign!)
    elseif f === Core.tuple
        return _fields(T, a)
    elseif f === Core.ifelse
        a[1] isa Bool && return a[1] ? a[2] : a[3]
        return _chosen(a[1], a[2], a[3], assign!)
    elseif f === (===)
        return _same(a[1], a[2], assign!)
    elseif f === typeassert || f === Core.kwfunc
        return a[1]
    elseif f === isa
        return _known_type(a[1]) <: a[2].value
    elseif f === nfields
        return length(a[1].parts)
    end
    f isa Core.IntrinsicFunction || _refuse("the function `", f, "` stays a call whose method Julia looks up while it runs")
    name = Symbol(string(f))
    any(x -> x isa Parts, a) && _refuse("Julia's intrinsic function `", name, "` of a `", first(x.T for x in a if x isa Parts), "`")
    result = _is_scalar(T) ? _scalar(T) : nothing
    if haskey(INFIX, name) && length(a) == 2 && a[1] === a[2] && a[1] isa Symbol && name in (:ne_float, :eq_float, :ne_float_fast, :eq_float_fast)
        # Julia asks so whether a number is NaN.
        nan = assign!(_op(:is_nan, a[1]), :bool)
        return INFIX[name] === :!= ? nan : assign!(_op(:!, nan), :bool)
    elseif haskey(INFIX, name)
        return assign!(_op(INFIX[name], a...), result)
    elseif haskey(PREFIX, name)
        return assign!(_op(PREFIX[name], a...), result)
    elseif haskey(CONVERT, name)
        x = a[2]
        return assign!(_op(CONVERT[name], result, x), result)
    elseif name in (:and_int, :or_int)
        return assign!(_op(result === :bool ? (name === :and_int ? :&& : :||) : (name === :and_int ? :& : :|), a...), result)
    elseif name === :not_int
        return assign!(_op(result === :bool ? :! : :~, a...), result)
    elseif name in (:ult_int, :ule_int)
        return assign!(_op(name === :ult_int ? :< : :<=, _op(:to, :u32, a[1]), _op(:to, :u32, a[2])), :bool)
    elseif name in (:shl_int, :lshr_int, :ashr_int)
        return assign!(_op(name, a...), result)
    elseif name in (:muladd_float, :fma_float)
        return assign!(name === :fma_float ? _op(:fma, a...) : _op(:+, _op(:*, a[1], a[2]), a[3]), result)
    elseif name === :copysign_float
        size = assign!(_op(:abs, a[1]), result)
        return assign!(_op(:select, size, _op(:neg, size), _op(:<, _op(:bits, :i32, a[2]), 0)), result)
    elseif name in (:checked_sadd_int, :checked_ssub_int, :checked_smul_int, :checked_uadd_int, :checked_usub_int, :checked_umul_int)
        # Sizes: an overflow of 32 bits does not come before the storage runs out.
        op = occursin("add", string(name)) ? :+ : occursin("sub", string(name)) ? :- : :*
        return Parts(T, Any[assign!(_op(op, a...), _scalar(fieldtype(T, 1))), false])
    elseif name === :have_fma
        return false
    end
    _refuse("Julia's intrinsic function `", name, "`")
end
_known_type(x) = x isa Parts ? x.T : x isa Known ? typeof(x.value) : _refuse("a question for the type of a number")
function _field(x, k, assign!)
    # Which of several functions or types, at a position only the item knows,
    # is a question that inference has answered: no number depends on it.
    x isa Known && k isa Union{Symbol,Expr} && return Known(nothing)
    x isa Known && return _known(getfield(x.value, k isa Known ? k.value : k))
    k isa Known && return x.parts[Base.fieldindex(x.T, k.value)]
    k isa Integer && return x.parts[k]
    # An entry of a tuple at a position worked out while the item runs.
    foldl(2:length(x.parts); init = x.parts[1]) do value, j
        _chosen(assign!(_op(:(==), k, j), :bool), x.parts[j], value, assign!)
    end
end
function _chosen(condition, yes, no, assign!)
    yes isa Known && return yes
    yes isa Parts && return Parts(yes.T, Any[_chosen(condition, a, b, assign!) for (a, b) in zip(yes.parts, no.parts)])
    yes === no ? yes : assign!(_op(:select, no, yes, condition), (yes, no))
end
function _same(x, y, assign!)
    x isa Known || y isa Known ? (return x isa Known && y isa Known && x.value === y.value) : nothing
    if x isa Parts
        same = Any[_same(a, b, assign!) for (a, b) in zip(x.parts, y.parts)]
        any(s -> s === false, same) && return false
        filter!(s -> s !== true, same)
        return isempty(same) ? true : foldl((a, b) -> assign!(_op(:&&, a, b), :bool), same)
    end
    x isa Symbol || y isa Symbol ? assign!(_op(:(==), x, y), :bool) : x === y
end
