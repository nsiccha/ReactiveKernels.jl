# The device form of a method made of kernels. `ProceduresDevice` runs any array
# code; this file is the part that knows a kernel.

# A declared `Array` input takes the device's array of the same entries and rank.
(::_AuthoredInputCheck{Array{T,N}})(::ProceduresDevice.DeviceArray{T,N}) where {T,N} = nothing
# So do the entries of a declared tuple or named tuple.
@inline (check::_AuthoredInputCheck{T})(value::Tuple) where {T<:Tuple} = _tuple_check(check, T, value)
@inline (check::_AuthoredInputCheck{T})(value::NamedTuple) where {T<:NamedTuple} = _tuple_check(check, T, value)
@inline _tuple_check(check, ::Type{T}, value) where {T} =
    value isa T || _device_tuple(T, typeof(value)) ? nothing : throw(MethodError(check, (value,)))
_on_device(@nospecialize(T), @nospecialize(D)) = D <: T || T <: Array && D <: ProceduresDevice.DeviceArray{eltype(T),ndims(T)} ||
    (T <: Tuple && D <: Tuple || T <: NamedTuple && D <: NamedTuple) && isconcretetype(T) && fieldnames(T) == fieldnames(D) &&
        all(map(_on_device, fieldtypes(T), fieldtypes(D)))
@generated _device_tuple(::Type{T}, ::Type{D}) where {T,D} = _on_device(T, D)

# A prepared kernel as plain data: its generated code, and its bound data, which
# all slots read.
struct _DeviceKernel{F,C<:Tuple,O<:Tuple}
    native::F
    constants::C
    callables::O
end
function _DeviceKernel(k::PreparedKernel)
    # A plate's loop stands where it is called, and not in a function of its own.
    ast = _inline_plate_programs(k.ast; expand = (node, call, declared) -> _inline_plate_program(call, declared))
    # The derivative kernels that the code names stand after the kernel's own callables.
    code, derivatives = _with_derivatives(ast, nothing, n -> Expr(:ref, :__callables__, length(k.callables) + n))
    _DeviceKernel(_arena_code(code), _slot_constant(k.constants), (map(_arena_callable, k.callables, k.lowered_recipes)..., derivatives...))
end

# The package's functions that make a vector from an index. In a slot they take the
# arena's storage, as a callee of a method and inside a kernel (`_with_arena_locals`).
const _Fill = Union{typeof(random_uniforms),typeof(random_normals),typeof(random_gammas)}
_draw_of(::typeof(random_uniforms)) = random_uniform
_draw_of(::typeof(random_normals)) = random_normal
_draw_of(::typeof(random_gammas)) = random_gamma
@inline function ProceduresDevice.called(arena::ProceduresDevice.Arena, fill::_Fill, key, start, n, law...)
    # A method without a value of this type has no storage for one.
    ProceduresDevice._holds(arena, Float64) || return fill(key, start, n, law...)
    n < 0 && ProceduresDevice.fail!(arena, ProceduresDevice.WRONG_SHAPE)
    out = ProceduresDevice.allocate(arena, Float64, (max(Int(n), 0),))
    for i in 1:length(out)
        ProceduresDevice._write!(out, _draw_of(fill)(key, start + (i - 1), law...), i)
    end
    out
end
# Whether `f` in a kernel's code names one: in the printed code with its module, in
# an expression with a function of its own as that expression has it.
_names_fill(f::GlobalRef, mod) = (value = _global_value(f.mod, f.name)) !== nothing && something(value) isa _Fill
_names_fill(f::Symbol, mod) = mod !== nothing && _names_fill(GlobalRef(mod, f), mod)
_names_fill(f, mod) = f isa _Fill
# With its module written out, as `ReactiveKernels.random_normals`.
_names_fill(f::Expr, mod) = Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode && f.args[2].value isa Symbol &&
    (within = _module_named(f.args[1], mod); within !== nothing && _names_fill(GlobalRef(within, f.args[2].value), within))
_module_named(x::Module, mod) = x
_module_named(x::GlobalRef, mod) = (value = _global_value(x.mod, x.name)) === nothing ? nothing : _module_named(something(value), mod)
_module_named(x::Symbol, mod) = mod === nothing ? nothing : _module_named(GlobalRef(mod, x), mod)
_module_named(x::Expr, mod) = Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol ?
    (within = _module_named(x.args[1], mod); within === nothing ? nothing : _module_named(GlobalRef(within, x.args[2].value), within)) : nothing
_module_named(x, mod) = nothing
_calls_fill(ex, mod) = ex isa Expr && !(ex.head in (:quote, :inert)) &&
    (ex.head === :call && _names_fill(ex.args[1], mod) || any(a -> _calls_fill(a, mod), ex.args))

# An expression of a kernel that has a function of its own, with the arrays it
# makes in the arena. Others stay as they are.
# `derivatives` stand for the derivative kernels it names, its first arguments after the arena.
struct _InArena{F,D<:Tuple}
    f::F
    derivatives::D
end
struct _BoundToArena{F,A,D<:Tuple}
    f::F
    arena::A
    derivatives::D
end
@inline _BoundToArena(f, arena) = _BoundToArena(f, arena, ())
@inline (b::_BoundToArena)(arguments...) = @inline b.f(b.arena, b.derivatives..., arguments...)
# A sum over a generator that makes arrays: the cell calls it whole.
@inline _plate_reduction_ready(::_BoundToArena, ::Type, ::Type) = false
_arena_callable(f, recipe) = _source_record(f) isa _KernelSource ?
    _arena_callable(f, recipe.source, recipe.op.mod, length(recipe.inputs), recipe.inputs) : f
# `inputs` are the values that the `n` arguments have in the graph, where they are known.
function _arena_callable(f, source, mod, n, inputs)
    record = _source_record(f)
    record isa _KernelSource || return f
    # The source reads its inputs by the names of the kernel it stands in, which
    # need not be those of the values a calling kernel gives it.
    params = _source_params(record, n)
    params === nothing && return f
    params = _spelled_parameter_names(params, _source_symbols!(Set{Symbol}(), source), inputs)
    captures = _source_captures(record)
    source, named, derivatives = _source_derivatives(source, params, captures, mod)
    isempty(derivatives) && !_makes_arrays(source) && !_calls_fill(source, mod) && return f
    names = (_ARENA, named..., params...)
    source = _with_arena_locals(source, Dict{Symbol,DataType}(), mod)
    _kernel_source_native_scope(source) &&
        _constructor_refusal(Expr(:->, Expr(:tuple, names...), source), keys(captures)) !== nothing && return f
    _InArena(_helper_record(names, source, mod, captures), derivatives)
end
# A lazy branch. The code calls it whole, or its condition and then one of its arms.
struct _BranchInArena{F,C,T,E}
    call::F
    condition::C
    then_arm::T
    else_arm::E
end
@inline (b::_BranchInArena)(arguments::Vararg{Any,N}) where {N} = @inline b.call(arguments...)
_each_part(f, b) = _BranchInArena(f(b.call), f(b.condition), f(b.then_arm), f(b.else_arm))
_arena_callable(b::_KernelBranch, recipe) = _arena_callable(b, recipe.source, recipe.op.mod, length(recipe.inputs), recipe.inputs)
function _arena_callable(b::_KernelBranch{CI,TI,EI}, source, mod, n, inputs) where {CI,TI,EI}
    parts = _kernel_branch_parts(source)
    # Preparation rebuilt the arms of one with bound data: they have no source here.
    (parts === nothing || !(_source_record(b.call) isa _KernelSource)) && return _each_part(identity, b)
    part(f, side, at) = _arena_callable(f, side, mod, length(at), isempty(inputs) ? () : map(i -> inputs[i], at))
    _BranchInArena(_arena_callable(b.call, source, mod, n, inputs), part(b.condition, parts[1], CI), part(b.then_arm, parts[2], TI),
        part(b.else_arm, parts[3], EI))
end
@inline _with_arena(arena, f) = f
@inline _with_arena(arena, b::_BranchInArena) =
    _BranchInArena(_with_arena(arena, b.call), _with_arena(arena, b.condition), _with_arena(arena, b.then_arm), _with_arena(arena, b.else_arm))
@inline _with_arena(arena, f::_InArena) = _BoundToArena(f.f, arena, ProceduresDevice._entries(_with_arena, arena, f.derivatives))
# A branch over bound data makes one plate of each arm, and `_LaneGather` picks the
# arm's entries of a live argument. Which view it returns depends on the number of
# cells, its errors are thrown, and it asks for a `Base.RefValue`, which a GPU does
# not have. In a slot a vector's entries are one type of view for all the cases.
struct _LanePositions{L<:AbstractVector{Int}} <: AbstractVector{Int}
    lanes::L
    kind::Int
    cells::Int
end
const _OWN_ENTRY, _FIRST_ENTRY, _EACH_ENTRY = 0, 1, 2
Base.size(p::_LanePositions) = (p.cells,)
Base.IndexStyle(::Type{<:_LanePositions}) = IndexLinear()
@inline Base.getindex(p::_LanePositions, i::Int) =
    p.kind == _EACH_ENTRY ? i : p.kind == _FIRST_ENTRY ? 1 : ProceduresDevice._read(p.lanes, i)
# Positions in a view, as positions in the array it views.
struct _PositionsIn{I<:AbstractVector{Int},P<:AbstractVector{Int}} <: AbstractVector{Int}
    index::I
    positions::P
end
Base.size(p::_PositionsIn) = size(p.positions)
Base.IndexStyle(::Type{<:_PositionsIn}) = IndexLinear()
@inline Base.getindex(p::_PositionsIn, i::Int) = ProceduresDevice._read(p.index, ProceduresDevice._read(p.positions, i))
@inline _positions_in(index::Int, positions) = index
@inline _positions_in(index::AbstractVector{Int}, positions) = _PositionsIn(index, positions)
@inline _entries_at(x::AbstractVector, positions) = Base.SubArray(x, (positions,))
@inline _entries_at(x::SubArray{<:Any,1,<:Any,<:Tuple{Vararg{Union{Int,AbstractVector{Int}}}}}, positions) =
    Base.SubArray(parent(x), map(index -> _positions_in(index, positions), parentindices(x)))
@inline _entries_at(x::ProceduresDevice.Unstored{T,1}, positions) where {T} =
    ProceduresDevice.Unstored{T}(x.arena, size(positions), ProceduresDevice.Picked(x, positions))
@inline _lane_entries(arena, x, lanes, count) = _LaneGather()(x, lanes, count)
@inline _lane_entries(arena, x::Union{Number,Ref}, lanes, count) = x
@inline function _lane_entries(arena, x::AbstractVector, lanes, count)
    n, entries, cells = count[], length(x), length(lanes)
    kind = _OWN_ENTRY
    if entries != n
        # One bound row beside a live array of any length, or one live entry beside many rows.
        kind = n <= 1 ? _EACH_ENTRY : _FIRST_ENTRY
        fits = n == 1 || entries == 1
        fits || ProceduresDevice.fail!(arena, ProceduresDevice.WRONG_SHAPE)
        cells = !fits || cells == 0 ? 0 : n == 1 ? entries : cells
    end
    _entries_at(x, _LanePositions(lanes, kind, cells))
end
_arena_callable(::_LaneGather, recipe) = _InArena(_lane_entries, ())
# The results of its arms in the order of the cells (`_LaneAssemble`). There an entry is
# looked up with a check whose message has the lengths, which a GPU cannot compile.
struct _LanesInOrder{W} end
@inline function (::_LanesInOrder{W})(arena, order, parts::Vararg{Any,N}) where {W,N}
    T, n = Base.promote_eltypeof(parts...), length(order)
    ProceduresDevice._holds(arena, T) || return _LaneAssemble{W}()(order, parts...)
    joined = ProceduresDevice._joined(arena, T, parts)
    W && (n <= 1 || _lane_whole_part(n, parts...)) && return joined
    n <= length(joined) || ProceduresDevice.fail!(arena, ProceduresDevice.WRONG_SHAPE)
    out = ProceduresDevice.allocate(arena, T, (ProceduresDevice.status(arena) == 0 ? n : 0,))
    for i in 1:length(out)
        ProceduresDevice._write!(out, ProceduresDevice._read(joined, ProceduresDevice._read(order, i)), i)
    end
    out
end
_arena_callable(::_LaneAssemble{W}, recipe) where {W} = _InArena(_LanesInOrder{W}(), ())
# A filtered comprehension or one with nested `for` clauses has no size before
# it has run. It stays Julia's, which a kernel on a GPU refuses to compile.
_sized_comprehension(ex) = ex isa Expr && ex.head in (:comprehension, :typed_comprehension) &&
    Meta.isexpr(ex.args[end], :generator) && all(s -> Meta.isexpr(s, :(=)), ex.args[end].args[2:end])
_makes_arrays(ex) = _sized_comprehension(ex) || _made_call(ex) !== nothing ||
    ex isa Expr && !(ex.head in (:quote, :inert)) && any(_makes_arrays, ex.args)

# A call that may make an array out of numbers alone, as `(function, arguments...)`
# for `ProceduresDevice.made`; `nothing` for any other expression. A name decides
# only that `made` is asked: it gets the function the name has at that place.
const _MAKES_ARRAYS = (:zeros, :ones, :fill, :vcat, :hcat, :hvcat, :_native_vcat, :_native_hcat, :_native_hvcat,
                       :_native_broadcast_materialize)
function _made_call(ex)
    ex isa Expr && !any(a -> Meta.isexpr(a, (:parameters, :kw)), ex.args) || return nothing
    ex.head === :vect && return (GlobalRef(Base, :vect), ex.args...)
    ex.head === :ref && _names_number_type(ex.args[1]) && return (GlobalRef(Base, :getindex), ex.args...)
    ex.head === :call && _last_name(ex.args[1]) in _MAKES_ARRAYS ? Tuple(ex.args) : nothing
end
_last_name(f) = f isa Symbol ? f : f isa GlobalRef ? f.name :
    Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode ? f.args[2].value : nothing
_names_number_type(x) = (name = _last_name(x); name isa Symbol && isdefined(Base, name) &&
    (T = getglobal(Base, name); T isa Type && T <: Number))
# What `ProceduresDevice` does not know: how a kernel's own code joins numbers.
const _DeviceColumn = Union{Number,ProceduresDevice.DeviceArray{<:Number,1},Base.ReshapedArray{<:Number,1,<:ProceduresDevice.DeviceArray}}
for f in (:vcat, :_native_vcat)
    @eval @inline ProceduresDevice.made(arena::ProceduresDevice.Arena, ::typeof($f), a::Number, others::Number...) =
        ProceduresDevice.made(arena, Base.vect, a, others...)
    # Base goes through the vectors in a loop, and each may have a type of its own.
    @eval @inline function ProceduresDevice.made(arena::ProceduresDevice.Arena, ::typeof($f), a::_DeviceColumn, others::_DeviceColumn...)
        T = Base.promote_eltypeof(a, others...)
        ProceduresDevice._holds(arena, T) ? ProceduresDevice._joined(arena, T, (a, others...)) : $f(a, others...)
    end
end
for f in (:hcat, :_native_hcat)
    @eval @inline ProceduresDevice.made(arena::ProceduresDevice.Arena, ::typeof($f), a::Number, others::Vararg{Number,N}) where {N} =
        ProceduresDevice._made_of(arena, Base.promote_typeof(a, others...), (1, N + 1), (a, others...))
end
@inline ProceduresDevice.made(arena::ProceduresDevice.Arena, ::typeof(_native_broadcast_materialize),
                              bc::Base.Broadcast.Broadcasted{<:Base.Broadcast.DefaultArrayStyle}) =
    ProceduresDevice._ranges_only(bc) && ProceduresDevice._holds(arena, Base.promote_op(ProceduresDevice._entry, typeof(bc), typeof(ProceduresDevice._shape(arena, bc)))) ?
        ProceduresDevice._stored(arena, bc) : _native_broadcast_materialize(bc)
@inline ProceduresDevice.made(::ProceduresDevice.Arena, ::typeof(_native_broadcast_materialize),
                              bc::Base.Broadcast.Broadcasted{Base.Broadcast.DefaultArrayStyle{0}}) = _native_broadcast_materialize(bc)
# `[a b; c d]` lists its entries row by row.
for f in (:hvcat, :_native_hvcat)
    @eval @inline function ProceduresDevice.made(arena::ProceduresDevice.Arena, ::typeof($f), rows::Tuple{Int,Vararg{Int}},
                                                 a::Number, others::Vararg{Number,N}) where {N}
        columns, height = rows[1], length(rows)
        all(map(==(columns), rows)) && columns * height == N + 1 || return $f(rows, a, others...)
        ProceduresDevice._made_of(arena, Base.promote_typeof(a, others...), (height, columns), (a, others...),
                                  k -> mod(k - 1, height) * columns + div(k - 1, height) + 1)
    end
end

# `[f(a, b) for (a, b) in xs]` with one name per clause: the code of a kernel's
# expression may not take a value apart where it names it.
function _plain_clauses(ex)
    entry, clauses... = ex.args[end].args
    for (k, clause) in enumerate(clauses)
        Meta.isexpr(clause.args[1], :tuple) || continue
        # Counted, so that a kernel's code is the same each time. A comprehension
        # inside this one may take the name again: `names` are read before it.
        whole = Symbol("#entry", k)
        names = _entry_names!(Expr[], clause.args[1], whole)
        names === nothing && continue
        entry = Expr(:let, Expr(:block, names...), Expr(:block, entry))
        clauses[k] = Expr(:(=), whole, clause.args[2])
    end
    Expr(ex.head, ex.args[1:end-1]..., Expr(:generator, entry, clauses...))
end
# `(k, (a, b))` of `value`, name by name; `nothing` for a target of another kind.
function _entry_names!(names, target, value)
    target isa Symbol && return push!(names, Expr(:(=), target, value))
    Meta.isexpr(target, :tuple) || return nothing
    for (k, part) in enumerate(target.args)
        _entry_names!(names, part, Expr(:call, GlobalRef(Base, :getindex), value, k)) === nothing && return nothing
    end
    names
end

# The code of a kernel with the arena's arrays in the locals it declares as
# `Array`s. The declaration goes, and what it did to an assigned value, the
# conversion, stays (`_arena_local`). The code says that it is to be inlined: an
# `@inline` at its call does not reach it, and a call hands the arena over in
# memory, which made a trajectory on a GPU six times slower.
function _arena_code(ast::Expr)
    code = _with_arena_locals(ast, _array_locals!(Dict{Symbol,DataType}(), ast))
    compile(Expr(code.head, Expr(:tuple, _ARENA, code.args[1].args...), Expr(:block, Expr(:meta, :inline), code.args[2])))
end
# The arena's name in that code, its first argument.
const _ARENA = Symbol("#arena")
_declares_array(@nospecialize(T)) = T isa DataType && isconcretetype(T) &&
    (T <: Array || (T <: Union{Tuple,NamedTuple} && any(_declares_array, fieldtypes(T))))
_array_declaration(ex) = Meta.isexpr(ex, :(::), 2) && ex.args[1] isa Symbol && _declares_array(ex.args[2])
function _array_locals!(found, ex)
    ex isa Expr && ex.head !== :quote || return found
    ex.head === :local && foreach(d -> _array_declaration(d) && (found[d.args[1]] = d.args[2]), ex.args)
    foreach(a -> _array_locals!(found, a), ex.args)
    found
end
function _with_arena_locals(ex, types, mod = nothing)
    ex isa Expr && ex.head !== :quote || return ex
    ex.head === :local && return Expr(:local, (_array_declaration(d) ? d.args[1] : _with_arena_locals(d, types, mod) for d in ex.args)...)
    _sized_comprehension(ex) &&
        return Expr(:call, GlobalRef(ProceduresDevice, :collected), _ARENA, (_with_arena_locals(a, types, mod) for a in _plain_clauses(ex).args)...)
    ex.head === :call && _names_fill(ex.args[1], mod) &&
        return Expr(:call, GlobalRef(ProceduresDevice, :called), _ARENA, ex.args[1], (_with_arena_locals(a, types, mod) for a in ex.args[2:end])...)
    made = _made_call(ex)
    made === nothing ||
        return Expr(:call, GlobalRef(ProceduresDevice, :made), _ARENA, (_with_arena_locals(a, types, mod) for a in made)...)
    ex.head === :call && ex.args[1] == GlobalRef(@__MODULE__, :_plate_broadcast_shape) &&
        return Expr(:call, GlobalRef(@__MODULE__, :_shape_in_arena), _ARENA, ex.args[2:end]...)
    converted(name, value) = Expr(:call, GlobalRef(@__MODULE__, :_arena_local), types[name], value)
    if ex.head === :(=)
        target, value = ex.args[1], _with_arena_locals(ex.args[2], types, mod)
        target isa Symbol && haskey(types, target) && return Expr(:(=), target, converted(target, value))
        names = Meta.isexpr(target, :tuple) ? filter(n -> n isa Symbol && haskey(types, n), target.args) : ()
        isempty(names) || return Expr(:block, Expr(:(=), target, value), (Expr(:(=), n, converted(n, n)) for n in names)...)
    end
    Expr(ex.head, Any[_with_arena_locals(a, types, mod) for a in ex.args]...)
end
# The common axes of the arrays of a plate. Of two, Base's `broadcast_shape` puts the
# lengths into a message where they do not fit, which a graphics card cannot compile. This
# works them out without a branch, and arrays that do not fit fail the item.
@inline _shape_in_arena(arena, shapes::Tuple) = _plate_broadcast_shape(shapes)
@inline @generated function _shape_in_arena(arena, shapes::Tuple{S,S2,Vararg{Any}}) where {S<:Tuple,S2<:Tuple}
    axes = fieldtypes(shapes)
    all(s -> s <: Tuple{Vararg{Base.OneTo{Int}}}, axes) || return :(_plate_broadcast_shape(shapes))
    code = Any[:(fits = true)]
    lengths = map(1:maximum(fieldcount, axes)) do d
        n = Symbol(:n, d)
        push!(code, :($n = 1))
        for (k, s) in enumerate(axes)
            fieldcount(s) >= d || continue
            push!(code, :(m = length(getfield(getfield(shapes, $k), $d))), :(fits &= (m == $n) | (m == 1) | ($n == 1)), :($n = ifelse($n == 1, m, $n)))
        end
        n
    end
    Expr(:block, code..., :(fits || ProceduresDevice.fail!(arena, ProceduresDevice.WRONG_SHAPE)),
        Expr(:tuple, (:(Base.OneTo(ifelse(fits, $n, 0))) for n in lengths)...))
end
@inline _arena_local(::Type{D}, value) where {D} = convert(D, value)
@inline _arena_local(::Type{Array{T,N}}, value::ProceduresDevice.DeviceArray{T,N}) where {T,N} = value
@inline function _arena_local(::Type{Array{T,N}}, value::Union{ProceduresDevice.DeviceArray,ProceduresDevice.Wrapped}) where {T,N}
    arena = ProceduresDevice._arena(value)
    ProceduresDevice.store_all!(ProceduresDevice.allocate(arena, T, size(value)::NTuple{N,Int}), value)
end
@generated function _arena_local(::Type{D}, value::Union{Tuple,NamedTuple}) where {D<:Union{Tuple,NamedTuple}}
    parts = Expr(:tuple, (:(_arena_local($(fieldtype(D, k)), getfield(value, $k))) for k in 1:fieldcount(D))...)
    Expr(:block, Expr(:meta, :inline), D <: Tuple ? parts : :(NamedTuple{$(fieldnames(D))}($parts)))
end
# `generated_callfunc` and not `k.native(…)`: the method's own code is a generated
# function too, and Julia would take the call of one by the other for a recursion
# and give up on its type (`_mark_prepared_call_recursion!`).
@inline ProceduresDevice.called(arena::ProceduresDevice.Arena, k::_DeviceKernel, arguments...) =
    @inline RuntimeGeneratedFunctions.generated_callfunc(k.native, arena, _of_all_slots(arena, k.constants), ProceduresDevice._entries(_with_arena, arena, k.callables), arguments...)
# Inside a gradient, where the argument is an array that is only read, so are the data.
@inline ProceduresDevice.called(arena::ProceduresDevice.Arena, k::_DeviceKernel, q::ProceduresDevice.Unstored, constants...) =
    _called_in_gradient(arena, k, q, constants...)
@inline _called_in_gradient(arena, k::_DeviceKernel, arguments...) =
    @inline RuntimeGeneratedFunctions.generated_callfunc(k.native, arena, ProceduresDevice.unstored(_of_all_slots(arena, k.constants)),
        ProceduresDevice._entries(_with_arena, arena, k.callables), arguments...)
@inline _of_all_slots(arena, x) = x
@inline _of_all_slots(arena, x::AbstractArray) = ProceduresDevice.SharedArray(arena, x)
@inline _of_all_slots(arena, x::AbstractRange) = x
@inline _of_all_slots(arena, x::Union{Tuple,NamedTuple}) = ProceduresDevice._entries(_of_all_slots, arena, x)
ProceduresDevice.moved(to, k::_DeviceKernel) =
    _DeviceKernel(k.native, ProceduresDevice.moved(to, k.constants), map(f -> _with_moved(x -> ProceduresDevice.moved(to, x), f), k.callables))

# What stands for a callee inside a slot.
_device_binding(f) = f
function _device_binding(k::PreparedKernel)
    any(c -> c isa Dict, k.constants) && throw(Procedures.ProcedureError(
        "the rows of a `plate_partition` are kept in a `Dict` by this prepared kernel, which a device cannot read; " *
        "give the kernel itself, as `KernelCallee(spec; bound)`"))
    _DeviceKernel(k)
end
_device_binding(c::KernelCallee) = _DeviceKernel(_device_prepared(c))
_device_binding(spec::KernelSpec) = _device_binding(KernelCallee(spec))
ProceduresDevice.device_callee(c::KernelCallee, externals) = _device_binding(c)
ProceduresDevice.device_callee(c::Union{Procedures.External,Procedures.FunctionCallee}, externals) =
    _device_binding(Procedures.callable(c, externals))

ProceduresDevice.DeviceGradient(spec::KernelSpec, data...) = ProceduresDevice.DeviceGradient(KernelCallee(spec), data...)
ProceduresDevice.DeviceGradient(kernel::Union{KernelCallee,PreparedKernel}, data...) =
    _device_gradient(kernel, kernel isa KernelCallee ? kernel.prepared : kernel, data)
function _device_gradient(given, kernel, data)
    isempty(data) || throw(Procedures.ProcedureError(
        "bind the data of a kernel to it (`bound`); `DeviceGradient` takes arrays beside it only for a function"))
    have, want = length(inputs(kernel)), length(outputs(kernel))
    have >= 1 && want == 1 || throw(Procedures.ProcedureError(
        "the gradient inside a method needs a kernel with an input left and one number wanted, not ",
        have, " inputs and ", want, " outputs"))
    density = _device_binding(given)
    # Both would keep their derivatives in the same storage.
    _calls_derivative(density) && throw(Procedures.ProcedureError(
        "a kernel whose gradient is taken inside a method takes a derivative itself; a `DeviceGradient` takes first derivatives only"))
    ProceduresDevice.DeviceGradient(density, ())
end

"""
    prepare_nonallocating(procedure::Procedures.Procedure; externals = (;))

A procedure that runs for one item in storage it keeps and allocates nothing
once that storage is there. It needs no extension. See
[`ProceduresDevice.prepare_single`](@ref).
"""
prepare_nonallocating(p::Procedures.Procedure; externals::NamedTuple = NamedTuple()) =
    ProceduresDevice.prepare_single(p; externals)
