# Julia's typed code of one item as blocks of assignments to scalar variables.
#
# A tuple or a record is the list of its numbers (`Parts`), so no aggregate is
# left. A phi node is a variable that each way into its block assigns. An
# expression is a variable, a literal, or `Expr(:call, op, operands...)` with an
# operator of WGSL; `print.jl` spells them.

_refuse(parts...) = throw(WGSLEmissionError(string(parts...)))
# The same with the functions through which the kernel comes to statement `i` of `code`, so
# that an author sees the call that stands in the kernel. Those of ReactiveKernels are left
# out, and Julia's own where others are among them, such as the one that `map` is given.
function _refuse_at(code::Core.CodeInfo, i::Int, e::WGSLEmissionError)
    frames = [f for f in reverse(ReactiveKernels._code_frames(code, i)) if !(f.file in (:none, Symbol(""))) &&
        !_is_ours(string(f.file)) && !startswith(string(f.name), r"macro expansion|#")]
    authors = [f for f in frames if _is_authors(string(f.file))]
    names = unique(f.name for f in (isempty(authors) ? frames : authors))
    isempty(names) && throw(e)
    _refuse("in `", join(names, "`, which calls `"), "`: ", e.message)
end

# WGSL has 32-bit numbers: `Float64` and `Int` are printed as those. Smaller ones
# would have to wrap where Julia's do, and are refused.
_scalar(@nospecialize(T)) = T === Bool ? :bool : T <: Union{Float64,Float32} ? :f32 :
    T <: Union{Int64,Int32} ? :i32 : T <: Union{UInt64,UInt32,Char} ? :u32 : nothing
_other_number(@nospecialize(T)) = T isa DataType && isprimitivetype(T) && !_is_scalar(T)
_is_scalar(@nospecialize(T)) = T isa DataType && _scalar(T) !== nothing

struct Parts
    T::Any
    parts::Vector{Any}
end
# A whole number that fills 64 bits, as its two 32-bit words: a key.
struct Wide
    T::Any
    high::Any
    low::Any
end
# A value without numbers: a function, a type, `nothing`.
struct Known
    value::Any
end
# Which of several functions or types, by a position that only the item knows. It
# may stand unread in the code; an answer that depends on it is refused.
struct Undecided end
const UNDECIDED = Known(Undecided())
_decided(x) = x isa Known && x.value isa Undecided ?
    _refuse("a function, a type or an array chosen from several of different types by a number that only the item knows") : x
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
    # Variables that some way into their block leaves as they were. In a loop such
    # a one holds a value of an earlier pass.
    open::Set{Symbol}
    # The typed code, and the statement of it that each variable comes from.
    code::Core.CodeInfo
    from::Dict{Symbol,Int}
    here::Int
    # What a value was before it became one of pairs (`pairs.jl`).
    was::IdDict{Any,Any}
    # Whether its numbers become pairs, and those that do not: Julia has a `Float32` there.
    pairs::Bool
    narrow::Set{Symbol}
end
_op(name, operands...) = Expr(:call, name, operands...)
function _fresh!(item::Item, hint, type::Symbol)
    name = Symbol(hint, "_", item.next += 1)
    item.types[name] = type
    item.from[name] = item.here
    name
end
# Notes which numbers of `x`, a value of the type `T`, are `Float32` in Julia.
_note_narrow!(item::Item, @nospecialize(T), x) = nothing
_note_narrow!(item::Item, @nospecialize(T), x::Symbol) = (T === Float32 && push!(item.narrow, x); nothing)
_note_narrow!(item::Item, @nospecialize(T), x::Parts) =
    foreach(k -> _note_narrow!(item, fieldtype(x.T, k), x.parts[k]), eachindex(x.parts))
_narrow(item::Item, x) = x isa Float32 || x isa Symbol && x in item.narrow

# A Julia value known in the typed code.
function _known(@nospecialize(x))
    T = typeof(x)
    # LinearAlgebra names a transposed matrix by a letter.
    x isa Char && return reinterpret(UInt32, x)
    _is_scalar(T) && return x
    _parts_type(T) && fieldcount(T) > 0 || return Known(x)
    Parts(T, Any[_known(getfield(x, k)) for k in 1:fieldcount(T)])
end
# A value of type `T` whose numbers `f` makes, in order. `wide` says which of them
# have two words (`_wide_values`).
function _shaped(f, @nospecialize(T), what, wide = false)
    _is_scalar(T) && return wide === true ? Wide(T, f(:u32), f(:u32)) : f(_scalar(T))
    T isa DataType && Base.issingletontype(T) && return Known(T.instance)
    T isa DataType && T.name === Type.body.name && return Known(T.parameters[1])
    _other_number(T) && _refuse_number(T)
    _parts_type(T) || _refuse("a value of the type `", T, "` in ", what,
        ": the code of one item has to hold numbers, tuples and records of them, and arrays in its storage")
    Parts(T, Any[_shaped(f, fieldtype(T, k), what, _wide_field(wide, k)) for k in 1:fieldcount(T)])
end
_refuse_number(@nospecialize(T)) = _refuse("a number of the type `", T, "`: the whole numbers of WGSL have 32 bits, as `Int32` and `UInt32` have")
_numbers!(out, x) = push!(out, x)
_numbers!(out, x::Known) = (_decided(x); out)
_numbers!(out, x::Wide) = push!(out, x.high, x.low)
_numbers!(out, x::Parts) = (foreach(p -> _numbers!(out, p), x.parts); out)
_numbers(x) = _numbers!(Any[], x)

"""
    item_blocks(f, argument_types, arguments, types, before) -> Item

The blocks of `f`'s optimized code. `arguments` are the values as the shader has
them: names of its inputs, whose types `types` gives, in the shape of the argument
types. The assignments `before` run first.
"""
function item_blocks(@nospecialize(f), argument_types::Vector{Any}, arguments::Vector{Any}, types::Dict{Symbol,Symbol}, before = Assign[];
                     methods = METHODS)
    results = Base.code_typed_by_type(Tuple{typeof(f),argument_types...}; optimize = true, interp = GPUInference(methods), debuginfo = :source)
    length(results) == 1 || _refuse("`", f, "` has ", length(results), " methods for these arguments")
    code = first(only(results))
    code isa Core.CodeInfo || _refuse("`", f, "` has no Julia code")
    cfg = CC.compute_basic_blocks(code.code)
    n = length(cfg.blocks)
    item = Item([Block(Assign[], Finish(0)) for _ in 1:n], copy(types), 0, Set{Symbol}(), code, Dict{Symbol,Int}(), 0, IdDict{Any,Any}(), methods === PAIR_METHODS, Set{Symbol}())
    foreach((T, x) -> _note_narrow!(item, T, x), argument_types, arguments)
    append!(item.blocks[1].code, before)
    values = Vector{Any}(undef, length(code.code))
    all_arguments = Any[Known(f), arguments...]
    type_of_value(i) = CC.widenconst(code.ssavaluetypes[i])
    block_of(statement) = CC.block_for_inst(cfg, statement)
    failing = _failing_blocks(code.code, cfg, type_of_value)
    wide = _wide_values(code.code, type_of_value)
    # The variables of the phi nodes first: a loop reads one before its block ends.
    for (i, st) in enumerate(code.code)
        st isa Core.PhiNode && !failing[block_of(i)] || continue
        T, item.here = type_of_value(i), i
        values[i] = T === Union{} ? Known(nothing) : _shaped(t -> _fresh!(item, :p, t), T, "a branch or a loop", wide === nothing ? false : wide[i])
        _note_narrow!(item, T, values[i])
    end
    read(x) = _read_value(x, values, all_arguments)
    # The block that a block of Julia's ends in: a check in the middle starts another one.
    last_part = collect(1:n)
    for b in 1:n
        block, range = item.blocks[b], cfg.blocks[b].stmts
        if failing[b]
            block.last = Finish(THREW)
            continue
        end
        ended = false
        for i in first(range):last(range)
            st, item.here = code.code[i], i
            if st isa Core.PhiNode || st === nothing || st isa LineNumberNode
                st isa Core.PhiNode || (values[i] = Known(nothing))
            elseif st isa Core.GotoNode
                block.last, ended = Goto(block_of(st.label)), true
            elseif st isa Core.GotoIfNot
                block.last, ended = Branch(read(st.cond), b + 1, block_of(st.dest)), true
            elseif st isa Core.ReturnNode
                block.last, ended = Finish(_returned(_numbers(read(st.val)))), true
            elseif Meta.isexpr(st, :throw_undef_if_not)
                # A variable that only some ways give a value: Julia throws on the others.
                values[i], defined = Known(nothing), read(st.args[2])
                defined === true && continue
                push!(item.blocks, Block(Assign[], Finish(THREW)), Block(Assign[], Finish(0)))
                last_part[b] = length(item.blocks)
                block.last = Branch(defined, last_part[b], last_part[b] - 1)
                block = item.blocks[last_part[b]]
            else
                values[i] = try
                    _statement!(item, block, st, type_of_value(i), read)
                catch e
                    e isa WGSLEmissionError ? _refuse_at(code, i, e) : rethrow()
                end
            end
            ended && break
        end
        ended || (block.last = Goto(b + 1))
    end
    # A return can give just a failure status. Use result stores to choose
    # the diagnostic for an item. The arithmetic helpers for pairs return
    # their value directly and have no result buffers.
    if any(failing)
        writes = any(b -> any(_stores_result, b.code), item.blocks)
        checked = Set{Type}()
        for b in 1:n
            failing[b] || continue
            indices = cfg.blocks[b].stmts
            if f === ReactiveKernelsWGSL.item
                _refuse_hidden(code, methods; indices, branch = writes, checked)
            else
                _refuse_needed(view(code.code, indices))
            end
        end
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
                targets = _numbers(values[i])
                sources = k !== nothing && isassigned(st.values, k) ?
                    _alike!(Any[], item, item.blocks[last_part[from]], values[i], read(st.values[k])) : Any[]
                union!(item.open, targets[length(sources)+1:end])
                append!(copies, Pair{Symbol,Any}[t => s for (t, s) in zip(targets, sources)])
            end
            _enter_by!(item, last_part[from], b, copies)
        end
    end
    item
end

# The item gives one number, and a function of pairs both parts of one.
_returned(numbers) = length(numbers) == 2 ? _op(_PAIR, numbers...) : only(numbers)

# A shader cannot see changes to a Julia global after it was printed.
_changing_global() = _refuse("a global whose value is not constant. Pass its value as an input")
_operand(@nospecialize(x)) = x
_operand(x::QuoteNode) = x.value
_operand(x::GlobalRef) = isconst(x.mod, x.name) ? getglobal(x.mod, x.name) : _changing_global()
# Julia 1.14 can give the binding as it was when the item was inferred.
# Read the constant there, including a constant whose value is `nothing`.
@static if isdefined(CC, :partition_rt)
    function _operand(x::Core.BindingPartition)
        value = CC.partition_rt(x)
        value isa Core.Const || _changing_global()
        value.val
    end
end

# Which values have two words: those made of `joined_words`, by way of branches,
# loops, tuples and choices. `true` for such a number, and for a tuple or a record
# the list of its parts' answers. `nothing` where there is none at all.
function _wide_values(code, type_of_value)
    any(st -> _invoked(st) === typeof(joined_words), code) || return nothing
    wide = Any[false for _ in code]
    of(x) = x isa Core.SSAValue ? wide[x.id] : false
    changed = true
    while changed
        changed = false
        for (i, st) in enumerate(code)
            now = _either(wide[i], _wide_statement(st, of, type_of_value))
            now == wide[i] || (wide[i] = now; changed = true)
        end
    end
    wide
end
_instance(st) = (info = st.args[1]; info isa Core.MethodInstance ? info : info.def)
_invoked(@nospecialize(st)) = Meta.isexpr(st, :invoke) ? _instance(st).specTypes.parameters[1] : nothing
_either(a, b) = a === true || b === true ? true : a === false ? b : b === false ? a : Any[_either(x, y) for (x, y) in zip(a, b)]
_wide_field(wide, k) = wide isa Vector ? wide[k] : false
_wide_parts(parts) = any(p -> p !== false, parts) ? parts : false
function _wide_statement(@nospecialize(st), of, type_of_value)
    if st isa Core.PhiNode
        return foldl(_either, (of(st.values[k]) for k in eachindex(st.values) if isassigned(st.values, k)); init = false)
    elseif st isa Core.PiNode
        return of(st.val)
    elseif Meta.isexpr(st, :invoke)
        return _invoked(st) === typeof(joined_words)
    elseif Meta.isexpr(st, :new)
        return _wide_parts(Any[of(a) for a in st.args[2:end]])
    elseif Meta.isexpr(st, :call)
        f, a = _operand(st.args[1]), st.args[2:end]
        f === Core.tuple && return _wide_parts(Any[of(x) for x in a])
        f === Core.ifelse && return _either(of(a[2]), of(a[3]))
        f in (typeassert, Core.Intrinsics.bitcast) && return of(a[f === typeassert ? 1 : 2])
        if f === getfield
            from, k = of(a[1]), _operand(a[2])
            from isa Vector || return false
            k isa Symbol && (k = Base.fieldindex(type_of_value(a[1].id), k))
            # At a position that only the item knows, it is any of them.
            return k isa Integer ? from[k] : foldl(_either, from; init = false)
        end
    end
    false
end
# An item that needs Julia's own arrays on some way could only fail there. The message says why.
function _refuse_needed(statements)
    for st in statements
        f = _invoked(st)
        if f === typeof(ProceduresDevice._needs_julias)
            why = _operand(st.args[3])
        elseif f === typeof(convert)
            # Julia keeps a call that always throws as it is.
            _, A, X = _instance(st).specTypes.parameters
            why = A.parameters[1]
            X <: ProceduresDevice._AsArray && (Array{eltype(X),ndims(X)} <: why || why <: BitArray) || continue
        else
            continue
        end
        _or_refuse(() -> ProceduresDevice._needs_julias(why isa Union{String,Type} ? why : "a step of it"))
    end
end
# The function and the types of the arguments of a call for which it has no method: Julia 1.10
# leaves such a call `f(x)` as it is, and 1.12 writes `Core.throw_methoderror(f, x)` in its
# place. `nothing` for any other statement.
function _without_method(code::Core.CodeInfo, i::Int)
    st = code.code[i]
    Meta.isexpr(st, :call) && CC.widenconst(code.ssavaluetypes[i]) === Union{} || return nothing
    f, arguments = _operand(st.args[1]), st.args[2:end]
    isdefined(Core, :throw_methoderror) && f === Core.throw_methoderror && ((f, arguments) = (_operand(arguments[1]), arguments[2:end]))
    f isa Union{Core.Builtin,Core.SSAValue,Core.Argument,Core.SlotNumber,Expr} && return nothing
    types = Any[_type_of(code, x) for x in arguments]
    hasmethod(f, Tuple{types...}) ? nothing : (f, types)
end
function _type_of(code::Core.CodeInfo, @nospecialize(x))
    x isa Core.SlotNumber && return CC.widenconst(code.slottypes[x.id])
    ReactiveKernels._code_argument_type(code, x)
end
# The types of the arguments as Julia's own arrays, and whether the function has a method for
# them. Tests of a broadcast are a `BitArray` there: that is said where only it has a method.
function _as_julias_types(@nospecialize(f), types)
    own(bits) = Any[(J = _julia_type(T); bits && J <: Array{Bool} ? BitArray{ndims(J)} : J) for T in types]
    for bits in (false, true)
        julias = own(bits)
        julias != types && hasmethod(f, Tuple{julias...}) && return julias, true
    end
    own(false), false
end
# With keyword arguments, the function comes second.
_name_of_callee(@nospecialize(f), types) = f === Core.kwcall ? _callable_name(types[2]) : f isa Function ? nameof(f) : f
# What to say of a call without a method: whether the function takes the same arguments with
# Julia's own arrays, or not those either.
function _why_no_method(@nospecialize(f), types; branch = false)
    julias, takes = _as_julias_types(f, types)
    branch && !takes && return nothing
    name = string("`", _name_of_callee(f, types), "`")
    given = join(f === Core.kwcall ? julias[3:end] : julias, ", ")
    branch && return _why_not_julias(string("the branch that calls ", name, " with arguments of the types ", given))
    takes ? _why_not_julias(string(name, " takes no others, and is called with arguments of the types ", given)) :
        string(name, " has no method for arguments of the types ", given)
end
# Follow only nonreturning calls that carry an item's array. Several blocks
# may reach the same call, including through a chain of uninlined functions.
function _refuse_hidden(code::Core.CodeInfo, methods;
                        indices = eachindex(code.code), branch = false, checked = Set{Type}())
    pending = Type[]
    _check_failures!(pending, checked, code, indices, branch)
    while !isempty(pending)
        called = pop!(pending)
        for (inner, T) in Base.code_typed_by_type(called; optimize = true, interp = GPUInference(methods), debuginfo = :source)
            T === Union{} && inner isa Core.CodeInfo || continue
            _check_failures!(pending, checked, inner, eachindex(inner.code), branch)
        end
    end
end
function _check_failures!(pending, checked, code, indices, branch)
    _refuse_needed(view(code.code, indices))
    for i in indices
        lacking = _without_method(code, i)
        if lacking !== nothing
            why = _why_no_method(lacking...; branch)
            why === nothing || _refuse_at(code, i, WGSLEmissionError(why))
        end
        st = code.code[i]
        _invoked(st) === nothing && continue
        CC.widenconst(code.ssavaluetypes[i]) === Union{} || continue
        called = _instance(st).specTypes
        any(T -> T isa Type && (T <: ProceduresDevice._AsArray || ProceduresDevice._has_arena(T)), called.parameters) || continue
        called in checked && continue
        push!(checked, called)
        push!(pending, called)
    end
end
# The two words of a number, which may be one of 32 bits with its sign.
_words_of(@nospecialize(T), x::Wide) = (x.high, x.low)
_words_of(@nospecialize(T), x::Integer) = (((x % Int64) >> 32) % UInt32, x % UInt32)
function _words_of(@nospecialize(T), x)
    T === Int64 || _refuse("a key of the type `", T, "`: the shader has 32 of its 64 bits, and `x % UInt64` of a number below 0 has more. ",
        "Give the key of a draw as an `Int`")
    (_op(:bits, :u32, _op(:ashr_int, x, UInt32(31))), _op(:bits, :u32, x))
end
function _two_words!(item, block, @nospecialize(T), x)
    word(w) = w isa Expr ? (name = _fresh!(item, :w, :u32); push!(block.code, Assign(name, w)); name) : w
    Wide(T, map(word, _words_of(T, x))...)
end
# The numbers of `x`, as many as `like` has for the same type.
function _alike!(out, item, block, like, x)
    like isa Wide && !(x isa Known) && return _numbers!(out, _two_words!(item, block, like.T, x))
    like isa Parts && x isa Parts && length(like.parts) == length(x.parts) || return _numbers!(out, x)
    foreach((l, p) -> _alike!(out, item, block, l, p), like.parts, x.parts)
    out
end

# The blocks from which no way leads to a return: Julia throws there, whatever
# follows. What they do before that, such as making the message in a loop, has no
# place in a shader.
function _failing_blocks(code, cfg, type_of_value)
    throws = map(cfg.blocks) do block
        any(block.stmts) do i
            st = code[i]
            st isa Core.ReturnNode ? !isdefined(st, :val) :
                !(st === nothing || st isa Union{Core.PhiNode,Core.GotoNode,Core.GotoIfNot,LineNumberNode}) &&
                type_of_value(i) === Union{}
        end
    end
    returns = [!throws[b] && code[last(cfg.blocks[b].stmts)] isa Core.ReturnNode for b in eachindex(throws)]
    queue = findall(returns)
    while !isempty(queue)
        for from in cfg.blocks[pop!(queue)].preds
            from == 0 || throws[from] || returns[from] || (returns[from] = true; push!(queue, from))
        end
    end
    map(!, returns)
end

function _read_value(@nospecialize(x), values, arguments)
    x isa Core.SSAValue && return values[x.id]
    x isa Core.Argument && return arguments[x.n]
    x isa Core.SlotNumber && return arguments[x.id]
    x isa Expr && x.head === :boundscheck && return true
    x isa Expr && _refuse("the operand `", x, "`")
    _known(_operand(x))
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
        s in item.narrow && push!(item.narrow, saved[s])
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
        # A choice within a tuple or record has the type of what it chooses from.
        (_is_scalar(T) || type isa Symbol ? T === Float32 && item.types[name] === :f32 : any(x -> _narrow(item, x), type)) && push!(item.narrow, name)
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
        _decided(f) isa Known || _refuse("a call of a function that is not known")
        return _call!(item, f.value, Any[read(a) for a in st.args[2:end]], T, assign!)
    end
    if st.head === :foreigncall
        _refuse_new_array(T)
        _refuse("a call of the C function `", st.args[1] isa QuoteNode ? st.args[1].value : st.args[1], "`")
    end
    _refuse("the statement `", st, "`")
end
# An array that Julia allocates: a call of C, and from Julia 1.12 on the function `memorynew`.
_refuse_new_array(@nospecialize(T)) = T isa DataType && ProceduresDevice._on_heap(T) && _refuse("a new array of `", eltype(T),
    "` that Julia allocates: an item's storage holds arrays of numbers and of records of them, whose size is known before they are filled. ",
    "If a function of your own makes it, mark that function `@traceable`, without keyword arguments, defaults, arrays that grow or calls of itself, and call it by its name")
# The type of a choice between two values: a literal has its own.
_type_among(item, (x, y)) = x isa Symbol ? item.types[x] : y isa Symbol ? item.types[y] : _scalar(typeof(x))
_fields(@nospecialize(T), values) = _is_scalar(T) ? only(values) :
    Base.issingletontype(T) ? Known(T.instance) : Parts(T, values)

function _invoke!(item, block, st, @nospecialize(T), read, assign!)
    info = st.args[1]
    signature = (info isa Core.MethodInstance ? info : info.def).specTypes
    f = signature.parameters[1]
    arguments = Any[_decided(read(a)) for a in st.args[3:end]]
    if f === typeof(joined_words)
        return Wide(Int64, arguments...)
    elseif f === typeof(upper_word)
        return _two_words!(item, block, signature.parameters[2], only(arguments)).high
    end
    any(_has_wide, arguments) && _refuse_wide(f <: Builtin ? f.parameters[1] : f === typeof(store_entry!) ? "an array or a result" : f.instance)
    if f === typeof(entry)
        a, i = arguments
        x = _op(:load, _region(a.T), _address(a, i))
        return assign!(item.pairs && T === Float32 ? _op(:single, x) : x, _scalar(T))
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
    _refuse("the function `", _callable_name(f), "` stays a call for arguments of the types ",
        join(map(_julia_type, signature.parameters[2:end]), ", "), ", and WGSL has none of that name here. A function marked ",
        "`@noinline`, one that calls itself, and one that calls C cannot be part of a shader")
end
_callable_name(@nospecialize(f)) = Base.issingletontype(f) && f <: Function ? f.instance : f
# A type of the device form as the author of a kernel knows it.
_julia_type(@nospecialize(T)) = T isa Type && ProceduresDevice._has_arena(T) ? _own_type(T, Base.promote_op(ProceduresDevice._as_julias, T)) : T
_own_type(@nospecialize(T), @nospecialize(J)) = isconcretetype(J) ? J : T
_julia_type(::Type{<:ProceduresDevice.DeviceArray{T,N}}) where {T,N} = Array{T,N}
_julia_type(::Type{<:ProceduresDevice.ArrayList{V}}) where {V} = Vector{_julia_type(V)}
function _julia_type(::Type{S}) where {S<:Union{Tuple,NamedTuple}}
    isconcretetype(S) || return S
    parts = Tuple{map(_julia_type, fieldtypes(S))...}
    S <: Tuple ? parts : NamedTuple{fieldnames(S),parts}
end
_has_wide(x) = x isa Wide || x isa Parts && any(_has_wide, x.parts)
_refuse_wide(where) = _refuse("a key of 64 bits, which `random_fold` gives, in ", where isa String ? where : string("`", where, "`"),
    ": a whole number of WGSL has 32. Such a key can only be the key of a draw or of another `random_fold`, chosen by a branch, or kept by a loop")
# The buffer of an array and its class of numbers; a `Bool` is stored as a number.
_region(@nospecialize(A)) = (T = _scalar(eltype(A)); (A.parameters[3], T === :bool ? :i32 : T, T === :bool))
_address(a::Parts, i) = _sum(_sum(a.parts[1], i), -1)
_sum(a, b) = a isa Int && b isa Int ? a + b : a === 0 ? b : b === 0 ? a :
    b isa Int && b < 0 ? _op(:-, a, -b) : _op(:+, a, b)

# Julia's own division of whole numbers checks the divisor; `storage.jl` has one
# whose check is ordinary code, over these.
const INFIX = Dict{Symbol,Symbol}(:add_int => :+, :sub_int => :-, :mul_int => :*, :sdiv_int => :/,
    :udiv_int => :/, :srem_int => :%, :urem_int => :%,
    :slt_int => :<, :sle_int => :<=, :eq_int => :(==), :ne_int => :!=, :xor_int => :^,
    :add_float => :+, :sub_float => :-, :mul_float => :*, :div_float => :/, :eq_float => :(==), :ne_float => :!=,
    :lt_float => :<, :le_float => :<=, :add_float_fast => :+, :sub_float_fast => :-, :mul_float_fast => :*, :div_float_fast => :/,
    :eq_float_fast => :(==), :ne_float_fast => :!=, :lt_float_fast => :<, :le_float_fast => :<=)
const PREFIX = Dict{Symbol,Symbol}(:abs_float => :abs, :sqrt_llvm => :sqrt, :sqrt_llvm_fast => :sqrt, :floor_llvm => :floor,
    :ceil_llvm => :ceil, :trunc_llvm => :trunc, :rint_llvm => :round, :neg_float => :neg, :neg_float_fast => :neg, :neg_int => :neg)
const CONVERT = Dict{Symbol,Symbol}(:sitofp => :to, :uitofp => :to, :fptosi => :to, :fptoui => :to, :fpext => :to, :fptrunc => :to,
    :trunc_int => :to, :sext_int => :to, :zext_int => :to, :bitcast => :bits)

# The end of the range of `Int`, as Julia compares a number with it before it makes
# a whole number of it: here that of 32 bits.
_range_end(x) = x isa AbstractFloat && abs(x) == 2.0^63 ? copysign(2.0^31, x) : x isa AbstractFloat && x == 2.0^64 ? 2.0^32 : x
# Beside zeros and NaN, equal numbers have equal bits.
_ordinary(x) = x isa AbstractFloat && isfinite(x) && x != 0
_equal_bits(x, y) = _ordinary(x) || _ordinary(y) ? _op(:(==), x, y) :
    x isa AbstractFloat && isnan(x) ? _op(:is_nan, y) : y isa AbstractFloat && isnan(y) ? _op(:is_nan, x) :
    _op(:(==), _op(:bits, :u32, x), _op(:bits, :u32, y))
# Whether a sum, difference or product of whole numbers leaves the 32 bits.
function _leaves_range(op, a, b, result, type)
    if a isa Integer && b isa Integer
        range = type === :u32 ? (0:Int(typemax(UInt32))) : (Int(typemin(Int32)):Int(typemax(Int32)))
        return !(getglobal(Base, op)(big(a), big(b)) in range)
    elseif op === :*
        # A product that the range just holds counts as outside: it is compared rounded.
        size = _op(:abs, _op(:*, _op(:to, :f32, a), _op(:to, :f32, b)))
        return _op(:<=, type === :u32 ? 4.294966e9 : 2.147483e9, size)
    elseif type === :u32
        return op === :+ ? _op(:<, result, a) : _op(:<, a, b)
    end
    other = op === :+ ? result : b
    _op(:<, _op(:&, _op(:^, a, other), _op(:^, op === :+ ? b : a, result)), 0)
end

function _call!(item::Item, @nospecialize(f), a::Vector{Any}, @nospecialize(T), assign!)
    if f === getfield
        return _field(_decided(a[1]), a[2], assign!, length(a) < 3 || a[end] !== false)
    elseif f === Core.tuple
        return _fields(T, a)
    elseif f === Core.ifelse
        a[1] isa Bool && return a[1] ? a[2] : a[3]
        return _chosen(a[1], a[2], a[3], assign!)
    elseif f === (===)
        return _same(a[1], a[2], item, assign!)
    elseif f === typeassert || f === Core.kwfunc
        return a[1]
    elseif f === isa
        return _known_type(_decided(a[1])) <: _decided(a[2]).value
    elseif f === nfields
        return length(a[1].parts)
    end
    f isa Core.IntrinsicFunction || (_refuse_new_array(T); _refuse("the function `", f, "` stays a call whose method Julia looks up while it runs"))
    name = Symbol(string(f))
    if any(x -> x isa Wide, a)
        name === :bitcast && T <: Union{Int64,UInt64} && return Wide(T, a[2].high, a[2].low)
        name === :trunc_int && T <: Union{Int32,UInt32} && return T === UInt32 ? a[2].low : assign!(_op(:bits, :i32, a[2].low), :i32)
        name in (:eq_int, :ne_int) || _refuse_wide(name)
        same = _same(a[1], a[2], item, assign!)
        return name === :eq_int ? same : assign!(_op(:!, same), :bool)
    end
    any(x -> x isa Parts, a) && _refuse("Julia's intrinsic function `", name, "` of a `", first(x.T for x in a if x isa Parts), "`")
    foreach(_decided, a)
    _other_number(T) && _refuse_number(T)
    # Julia writes the number of places as `0x01`.
    name in (:shl_int, :lshr_int, :ashr_int) && a[2] isa Known && a[2].value isa Unsigned && (a = Any[a[1], UInt32(a[2].value)])
    for x in a
        x isa Known && !(x.value isa Type) && _refuse("Julia's intrinsic function `", name, "` of `", x.value, "`")
    end
    result = _is_scalar(T) ? _scalar(T) : nothing
    if name in (:lt_float, :le_float, :lt_float_fast, :le_float_fast)
        a = map(_range_end, a)
    end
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
        if item.pairs && name === :fpext && x isa Symbol
            # As it was rounded: a compiler may add the numbers it is made of to others.
            x = assign!(_op(:kept, x), :f32)
            push!(item.narrow, x)
        end
        item.pairs && name in (:fptrunc, :fpext) && return assign!(_op(name === :fptrunc ? :single : :paired, x), result)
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
    elseif name === :flipsign_int
        back = assign!(_op(:neg, a[1]), result)
        return assign!(_op(:select, a[1], back, _op(:<, a[2], 0)), result)
    elseif name === :fpiseq
        same = assign!(_equal_bits(a...), :bool)
        any(_ordinary, a) && return same
        return assign!(_op(:||, same, _op(:&&, _op(:is_nan, a[1]), _op(:is_nan, a[2]))), :bool)
    elseif name in (:checked_sadd_int, :checked_ssub_int, :checked_smul_int, :checked_uadd_int, :checked_usub_int, :checked_umul_int)
        op = occursin("add", string(name)) ? :+ : occursin("sub", string(name)) ? :- : :*
        type = _scalar(fieldtype(T, 1))
        value = assign!(_op(op, a...), type)
        outside = _leaves_range(op, a..., value, type)
        return Parts(T, Any[value, outside isa Bool ? outside : assign!(outside, :bool)])
    elseif name === :ctlz_int
        zeros = _op(:countLeadingZeros, a[1])
        sizeof(T) == 4 && return assign!(zeros, result)
        # The upper word that Julia's number has is zero, or all ones below 0.
        return assign!(T === UInt64 ? _op(:+, 32, zeros) : _op(:select, _op(:+, 32, zeros), 0, _op(:<, a[1], 0)), result)
    elseif name === :cttz_int
        # Julia counts 64 zeros in 0 and the shader 32.
        return assign!(_op(:countTrailingZeros, a[1]), result)
    elseif name === :have_fma
        return false
    end
    _refuse("Julia's intrinsic function `", name, "`")
end
_known_type(x) = x isa Parts ? x.T : x isa Known ? typeof(x.value) : _refuse("a question for the type of a number")
function _field(x, k, assign!, checked)
    if x isa Known && k isa Union{Symbol,Expr}
        T = typeof(x.value)
        fieldcount(T) > 0 && all(j -> getfield(x.value, j) === getfield(x.value, 1), 1:fieldcount(T)) || return UNDECIDED
        return _known(getfield(x.value, 1))
    end
    x isa Known && return _known(getfield(x.value, k isa Known ? k.value : k))
    k isa Known && return x.parts[Base.fieldindex(x.T, k.value)]
    k isa Integer && return x.parts[k]
    checked && _refuse("`getfield` at a position that only the item knows, checked while it runs; write `t[k]`")
    # An entry of a tuple at a position worked out while the item runs.
    foldl(2:length(x.parts); init = x.parts[1]) do value, j
        _chosen(assign!(_op(:(==), k, j), :bool), x.parts[j], value, assign!)
    end
end
function _chosen(condition, yes, no, assign!)
    yes isa Known && no isa Known && yes.value === no.value && return yes
    # Entries of different types have no numbers in common.
    (yes isa Known || no isa Known || (yes isa Parts ? !(no isa Parts && yes.T === no.T) : no isa Parts)) && return UNDECIDED
    if yes isa Wide || no isa Wide
        T = (yes isa Wide ? yes : no).T
        return Wide(T, map((a, b) -> a === b ? a : assign!(_op(:select, b, a, condition), :u32), _words_of(T, yes), _words_of(T, no))...)
    end
    yes isa Parts && return Parts(yes.T, Any[_chosen(condition, a, b, assign!) for (a, b) in zip(yes.parts, no.parts)])
    yes === no ? yes : assign!(_op(:select, no, yes, condition), (yes, no))
end
function _same(x, y, item::Item, assign!)
    _decided(x) isa Known || _decided(y) isa Known ? (return x isa Known && y isa Known && x.value === y.value) : nothing
    if x isa Wide || y isa Wide
        T = (x isa Wide ? x : y).T
        same = map((a, b) -> assign!(_op(:(==), a, b), :bool), _words_of(T, x), _words_of(T, y))
        return assign!(_op(:&&, same...), :bool)
    end
    if x isa Parts
        same = Any[_same(a, b, item, assign!) for (a, b) in zip(x.parts, y.parts)]
        any(s -> s === false, same) && return false
        filter!(s -> s !== true, same)
        return isempty(same) ? true : foldl((a, b) -> assign!(_op(:&&, a, b), :bool), same)
    end
    x isa Symbol || y isa Symbol || return x === y
    assign!(_type_among(item, (x, y)) === :f32 ? _equal_bits(x, y) : _op(:(==), x, y), :bool)
end
