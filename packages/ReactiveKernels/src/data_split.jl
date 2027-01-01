# The data-versus-varying split of one cut: what the cut computes from its data
# inputs alone, worth computing once per data set, and the cut that takes those
# values as inputs. Both halves are ordinary `KernelSpec`s on the data-only
# partition of `partial_evaluation` (`_partial_split`), so every exporter and
# the native preparation take them.
#
# `data_split` judges a value by the Julia code that computes it. A back end
# with rules of its own (`cpp_data_split`) shares the search, the names and the
# order of the plans (`_data_split`), and gives it a judge of its own, which
# answers `Emission.split_input!` and the functions beside it.

"""
    DataSplit

The two cuts [`data_split`](@ref ReactiveKernels.data_split) and
[`cpp_data_split`](@ref) return:

- `data`: the kernel of the values computed once per data set, from the data
  inputs to `prepared`, or `nothing` when there is none.
- `varying`: the kernel of the requested `want`, whose inputs are the
  requested `have` followed by `prepared`.
- `prepared`: the names of those values, a `Vector{Symbol}`.
- `types`: a `NamedTuple` of input types, the ones given and those of
  `prepared`: the `types` either kernel is exported or prepared with.
"""
struct DataSplit
    data::Union{Nothing,KernelSpec}
    varying::KernelSpec
    prepared::Vector{Symbol}
    types::NamedTuple
end
Base.show(io::IO, s::DataSplit) =
    print(io, "DataSplit(prepared = (", join(s.prepared, ", "), "))")

"""
    data_split(spec; data, have, want, types=nothing, keep=(), compact_rows=true) -> DataSplit

Split the cut `have => want` of `spec` around its data inputs `data` (names
from `have`), so that a program computes what depends on the data alone once
per data set instead of at every call:

    split = ReactiveKernels.data_split(model; data = (:x, :y), want = :lp,
        types = (; q = Vector{Float64}, x = Vector{Float64}, y = Vector{Float64}))
    prepared = prepare(split.data)(x, y)
    density = prepare(split.varying)

`split.data` computes the values `split.prepared` from the data inputs, and
`split.varying` computes `want` from `have` followed by `split.prepared`. Both
are ordinary kernels, for [`prepare`](@ref), [`extract`](@ref) and every back
end. `split.data` is `nothing` when there is nothing to prepare.

A value is prepared when the varying part reads it, it depends on a data
input, it is made of numbers (one, a dense array of them, a QR, eigenvalue or singular
value decomposition, or a record), and it is

- an array in storage of its own, or
- any other value whose Julia code runs a loop, such as a sum over the data.

A scalar of a few operations, a range, and an array that only borrows an input
or a prepared value (a view, or a check returning its argument) are computed by
the varying kernel. So is every value of another type, at each call and at any
cost: a `Cholesky` object, a `Diagonal` or an adjoint of a new array, text. Name
the array inside it (`L = cholesky(K).L`), or list the value in `keep` if the
target takes its type.

What is prepared follows from the Julia code and the inputs' types, so no back
end has to be loaded. [`cpp_data_split`](@ref) asks the C++ back end instead:
what crosses its C interface, and what its translation computes.

`types` are the inputs' types, a `NamedTuple` or one for each input.
`split.prepared` follows from the program and these types, never from a data
set's values or sizes. `keep` names ports the data determine which `prepared`
lists first whether or not they qualify, in the order given. `want` may list
several ports; a value any of them needs is prepared.

With `compact_rows=true`, an eligible data-only matrix read by a varying
product is prepared on distinct inputs, with indices for restoring the
requested rows. Request the matrix in `want` or `keep` to retain its full
shape. Use `compact_rows=false` for the previous prepared field layout.
"""
data_split(spec::KernelSpec; data, have = _KERNEL_DEFAULT_BOUNDARY, want = _KERNEL_DEFAULT_BOUNDARY,
           types = nothing, keep = (), compact_rows::Bool = true) =
    Emission.in_latest_world(() -> _data_split(_NativeSplitJudge(), "data_split", spec, data, have, want,
                                               types, keep, compact_rows), DataSplit)

# What the Julia code of its producer says about one data-only value.
struct _NativeSplitValue
    T::Any
    loops::Bool     # computing it runs a loop
    new::Bool       # it is an array in storage of its own
    dependent::Bool # it reads a data input, not only literals
end

# What a call does, as its optimized code shows: whether it runs a loop, and
# whether what it returns is one of its arguments or storage inside one.
struct _SplitCall
    loops::Bool
    passes::Bool
end

# The value of each data-only id seen so far, the recipe and the values each
# was read from, and the calls looked at.
struct _NativeSplitJudge <: Emission.SplitJudge
    known::Dict{ValueId,_NativeSplitValue}
    read::Dict{ValueId,Pair{Int,Vector{_NativeSplitValue}}}
    calls::Dict{Any,_SplitCall}
end
_NativeSplitJudge() = _NativeSplitJudge(Dict{ValueId,_NativeSplitValue}(),
    Dict{ValueId,Pair{Int,Vector{_NativeSplitValue}}}(), Dict{Any,_SplitCall}())

Emission.split_input!(j::_NativeSplitJudge, id, name, T) = (j.known[id] = _NativeSplitValue(T, false, false, true); nothing)

function Emission.split_read!(j::_NativeSplitJudge, p::Plan, bound::Set{ValueId})
    g, known = p.graph, j.known
    prefix, _, _ = _partial_split(p, bound)
    for r in prefix
        outputs = ValueId[canon_id(g, v.id) for v in r.outputs]
        inputs = _NativeSplitValue[known[canon_id(g, v.id)] for v in r.inputs]
        all(outputs) do id
            id in bound && return true
            haskey(known, id) || return false
            recipe, values = j.read[id]
            recipe == r.id && _split_same(values, inputs)
        end && continue
        operands = Any[x.T for x in inputs]
        call = _split_call!(j.calls, r.op, operands)
        dependent = any(x -> x.dependent, inputs)
        for (id, T) in _zip(outputs, _split_native_types(r, operands))
            id in bound && continue
            known[id] = _NativeSplitValue(T, call.loops, _stored_array(T) && !call.passes, dependent)
            j.read[id] = r.id => inputs
        end
    end
    j
end
_split_same(a, b) = length(a) == length(b) && all(i -> a[i] === b[i], eachindex(a, b))

# A value the data kernel computes: a new array, or no array but computed by a
# loop. A scalar of a few operations is recomputed where it is read. So is an
# array that only borrows an input's storage: it would be stored twice, and the
# varying kernel reads it in place.
function Emission.split_prepares(j::_NativeSplitJudge, id)
    v = j.known[id]
    v.dependent && _split_holds_numbers(v.T) && (_stored_array(v.T) ? v.new : v.loops)
end
function Emission.split_bind!(j::_NativeSplitJudge, id)
    v = j.known[id]
    j.known[id] = _NativeSplitValue(_split_input_type(v.T), v.loops, v.new, v.dependent)
    nothing
end
Emission.split_type(j::_NativeSplitJudge, id) = (T = j.known[id].T; T isa Type && isconcretetype(T) ? _split_input_type(T) : nothing)

# A range (one `keep` names) and an array of bits are published as the array of
# their elements.
_split_input_type(@nospecialize(T)) = !(T isa Type) ? T : T <: AbstractUnitRange{<:Integer} ? Vector{eltype(T)} :
    T <: BitArray && isconcretetype(T) ? Array{Bool,ndims(T)} : T

# Whether a value of type `T` is made of numbers: one, a dense array of them, a
# decomposition, a kernel object's parameters, or a record or an array of such
# values, in which `nothing` and a unit range may stand too. C++ takes these as
# inputs, except arrays of three or more dimensions, for which it has no type,
# and arrays of bits inside a record.
function _split_holds_numbers(@nospecialize(T))
    T isa DataType && isconcretetype(T) || return false
    T <: Number && return isbitstype(T)
    T <: Union{Array,BitArray} && return _split_holds_numbers(eltype(T))
    T <: Union{LowerTriangular,UpperTriangular,Symmetric} && return _split_holds_numbers(eltype(T))
    T <: KernelObjectValue && return _split_holds_numbers(T.parameters[2])
    T <: LinearAlgebra.QRCompactWY && return _split_holds_numbers(eltype(T))
    (T <: Union{Tuple,NamedTuple,LinearAlgebra.Eigen,LinearAlgebra.SVD} || _record_struct(T)) && fieldcount(T) > 0 &&
        all(F -> F === Nothing || F <: Union{UnitRange{<:Integer},Base.OneTo{<:Integer}} || _split_holds_numbers(F), fieldtypes(T))
end

# The output types of `r` over its inputs' types, as native inference gives
# them, `Any` where it gives none.
function _split_native_types(r::Recipe, operands::Vector{Any})
    T = try
        _partial_prefix_type(r.op, operands)
    catch err
        err isa InterruptException && rethrow()
        Any
    end
    n = length(r.outputs)
    # A prepared field and its readers see the value after assignment.
    n == 1 && return Any[_assigned_value_type(_assigned_type(r, only(r.outputs)), T)]
    # Positional destructuring takes the leading fields, including when a
    # called kernel returned its results together as a named tuple.
    if T isa DataType && T <: Union{Tuple,NamedTuple} && isconcretetype(T) && fieldcount(T) >= n
        return Any[fieldtype(T, i) for i in 1:n]
    end
    fill!(Vector{Any}(undef, n), Any)
end

# --- What the optimized code of a call shows
#
# Code this walk cannot read counts as a loop that makes a new array: the value
# is then computed once, which is never wrong.

_split_call!(calls, @nospecialize(op), operands) =
    all(T -> T isa Type, operands) ? _split_call!(calls, Tuple{Core.Typeof(op),operands...}) : _SplitCall(true, false)
# Every cell of a plate and every step of a scan.
_split_call!(calls, op::Union{_AuthoredPlateOp,_AuthoredScanOp,PreparedKernel}, operands) = _SplitCall(true, false)
_split_call!(calls, op::_GuardedOp{N}, operands) where {N} = _split_call!(calls, getfield(op, :f), operands[1:N])
function _split_call!(calls, @nospecialize(signature::Type{<:Tuple}))
    get(calls, signature) do
        # Read again inside itself, the call is recursive: that is a loop.
        calls[signature] = _SplitCall(true, false)
        calls[signature] = _split_frame(calls, signature)
    end
end

function _split_frame(calls, @nospecialize(signature))
    # Julia may refuse to reflect on a generated method with abstract arguments.
    Base.isdispatchtuple(signature) || return _SplitCall(true, false)
    typed = _code_typed_by_type(signature; optimize = true)
    length(typed) == 1 || return _SplitCall(true, false)
    code = first(only(typed))
    code isa Core.CodeInfo || return _SplitCall(true, false)
    returning = _split_returning(code.code)
    loops, passes, returns = false, true, false
    for (i, statement) in enumerate(code.code)
        returning[i] || continue
        loops |= _split_loops(calls, code, returning, i, statement)
        if statement isa Core.ReturnNode
            returns = true
            passes &= _split_passes(calls, code, statement.val, Set{Int}())
        end
    end
    _SplitCall(loops, returns && passes)
end

# The statements from which the call still returns. A path that ends in an error
# is no work of the value: its message is built by loops over characters.
function _split_returning(statements)
    returning = fill!(Vector{Bool}(undef, length(statements)), false)
    changed = true
    while changed
        changed = false
        for i in length(statements):-1:1
            returning[i] && continue
            s = statements[i]
            now = s isa Core.ReturnNode ? isdefined(s, :val) :
                s isa Core.GotoNode ? returning[s.label] :
                s isa Core.GotoIfNot ? returning[i + 1] || returning[s.dest] :
                i < length(statements) && returning[i + 1]
            now && (returning[i] = changed = true)
        end
    end
    returning
end

function _split_loops(calls, code, returning, i, @nospecialize(s))
    s isa Core.GotoNode && return s.label <= i
    s isa Core.GotoIfNot && return s.dest <= i && returning[s.dest]
    s isa Expr || return false
    s.head === :invoke && return _split_call!(calls, _readonly_method_instance(s.args[1]).specTypes).loops
    s.head === :foreigncall && return true
    s.head === :call || return false
    f = _readonly_callee(s.args[1])
    !(f isa Core.Builtin) || f in _SPLIT_CALLING_BUILTINS
end

# The builtins that call a function they are given, by the names each Julia
# version has for them.
const _SPLIT_CALLING_BUILTINS = Tuple(getglobal(Core, name) for name in
    (:_apply_iterate, :_apply_pure, :_call_latest, :_call_in_world, :_call_in_world_total, :invokelatest,
     :invoke_in_world, :invoke, :modifyfield!, :modifyglobal!, :modifyglobal_partition, :memoryrefmodify!)
    if isdefined(Core, name))

# Whether `x` is an argument of the call or storage inside one. A value that
# reaches itself again adds nothing.
_split_passes(calls, code, @nospecialize(x), seen) = false
_split_passes(calls, code, x::Core.Argument, seen) = x.n > 1
_split_passes(calls, code, x::Core.PiNode, seen) = _split_passes(calls, code, x.val, seen)
_split_passes(calls, code, x::Core.PhiNode, seen) =
    all(k -> !isassigned(x.values, k) || _split_passes(calls, code, x.values[k], seen), eachindex(x.values))
function _split_passes(calls, code, x::Core.SSAValue, seen)
    x.id in seen && return true
    push!(seen, x.id)
    _split_passes(calls, code, code.code[x.id], seen)
end
function _split_passes(calls, code, s::Expr, seen)
    passes(@nospecialize(v)) = _split_passes(calls, code, v, seen)
    if s.head === :invoke
        _split_call!(calls, _readonly_method_instance(s.args[1]).specTypes).passes &&
            _split_all_pass(passes, code, view(s.args, 3:length(s.args)))
    elseif s.head === :new
        # What can change after it was made may hold other storage by the time it
        # is read: a `Ref`, the box of a reassigned variable, a mutable struct,
        # and a reshaped array, which `push!` moves. A view may copy its
        # indices, never its parent.
        T = _readonly_callee(s.args[1])
        T isa DataType && !ismutabletype(T) &&
            (T <: SubArray ? passes(s.args[2]) : _split_all_pass(passes, code, view(s.args, 2:length(s.args))))
    elseif s.head === :call
        f, args = _readonly_callee(s.args[1]), view(s.args, 2:length(s.args))
        f === Core.tuple ? _split_all_pass(passes, code, args) :
        f === Core.ifelse ? passes(args[2]) && passes(args[3]) :
        f === Core.typeassert ? passes(args[1]) :
        f === Core.getfield ? passes(args[1]) &&
            (!(_split_value_type(code, args[1]) <: SubArray) || args[2] == QuoteNode(:parent)) :
        isdefined(Core, :arrayref) && f === Core.arrayref ? passes(args[2]) :
        isdefined(Core, :memoryrefget) && _identical_in(f, (Core.memoryrefget, Core.memoryrefnew)) && passes(args[1])
    else
        false
    end
end
# Whether every one of `values` that holds storage is an argument's: a view
# holds its parent and numbers.
function _split_all_pass(passes, code, values)
    some = false
    for v in values
        T = _split_value_type(code, v)
        T isa Type && (T <: Type || _readonly_holds_no_reference(T)) && continue
        passes(v) || return false
        some = true
    end
    some
end
_split_value_type(code, x::Core.SSAValue) = Core.Compiler.widenconst(code.ssavaluetypes[x.id])
_split_value_type(code, x::Core.Argument) = Core.Compiler.widenconst(code.slottypes[x.n])
_split_value_type(code, @nospecialize(x)) = Core.Typeof(_readonly_callee(x))

# --- The search, the names and the order of the plans

# The data-only values the varying part of `p` is to take as inputs, in the
# order `p` computes them. The walk starts at what that part reads. A value
# that is not prepared is computed there, so what its recipe reads is needed
# there in turn: `size(basis, 2)` is a scalar the varying kernel computes, and
# `basis` then an input of it. A value computed from another one found here
# waits for the next plan, which takes that one as an input and may then
# compute this one from it: a check returning the basis is not a second basis.
function _split_frontier(judge::Emission.SplitJudge, p::Plan, bound::Set{ValueId})
    g = p.graph
    prefix, residual, owned = _partial_split(p, bound)
    producer = Dict{ValueId,Tuple{Int,Int}}()
    for (k, r) in enumerate(prefix), (i, v) in enumerate(r.outputs)
        id = canon_id(g, v.id)
        id in bound || get!(producer, id, (k, i))
    end
    pending = ValueId[canon_id(g, v.id) for v in _partial_constants(p, owned, residual)]
    seen, found = Set{ValueId}(), ValueId[]
    while !isempty(pending)
        id = pop!(pending)
        (id in seen || !haskey(producer, id)) && continue
        push!(seen, id)
        Emission.split_prepares(judge, id) ? push!(found, id) :
            append!(pending, (canon_id(g, v.id) for v in prefix[first(producer[id])].inputs))
    end
    reached, later = Set{ValueId}(found), Set{ValueId}()
    for r in prefix
        any(v -> canon_id(g, v.id) in reached, r.inputs) || continue
        for v in r.outputs
            id = canon_id(g, v.id)
            id in bound || (push!(reached, id); push!(later, id))
        end
    end
    sort!(filter!(id -> !(id in later), found); by = id -> producer[id])
end

# `spec` with a port for each of the values `ids`, and the ports' names: the
# port a value already has, else the name it is authored under, which for a
# value of a called kernel is its path (`f.PHI`). A generated name drops its
# process-wide counter, and a name already in use is numbered, so one program
# names its values alike in every process and for every data set.
function _split_expose(spec::KernelSpec, ids)
    g, ports, order = getfield(spec, :graph), copy(getfield(spec, :ports)), copy(getfield(spec, :port_order))
    named = Dict{ValueId,Symbol}()
    for name in Iterators.reverse(order)
        named[canon_id(g, ports[name].id)] = name
    end
    for name in order # the port of the class's own value first: a plan shows its name
        haskey(g.aliases, ports[name].id) || (named[ports[name].id] = name)
    end
    authored = _class_name_values(g)
    relabelled = false
    names = map(ids) do id
        get!(named, id) do
            value = g.values[id]
            base = haskey(authored, id) ? g.values[authored[id]].name : Symbol(_stable_generated_name(value.name))
            name, n = base, 1
            while haskey(ports, name)
                n += 1
                name = Symbol(base, :_, n)
            end
            relabelled |= name !== value.name
            ports[name] = value
            push!(order, name)
            name
        end
    end
    exposed = KernelSpec(g, ports, order, getfield(spec, :have_names), getfield(spec, :want_names), nothing)
    # A plan names its inputs by the graph's values, so a port under another
    # name needs a graph whose value has that name.
    (relabelled ? rename(exposed) : exposed), collect(Symbol, names)
end

# `spec` with the sorted table in place of the `Dict`: a value both halves of
# a split hold alike, natively and in every back end.
function _sorted_partitions(spec::KernelSpec)
    g = getfield(spec, :graph)
    any(r -> r.op isa _PartitionTable, g.recipes) || return spec
    recipes = Recipe[r.op isa _PartitionTable ? Recipe(r.id, r.inputs, r.outputs, _PartitionOrder(), r.cost,
        r.cse_key, r.effectful, r.source) : r for r in g.recipes]
    h = _graph_copy(g; recipes)
    KernelSpec(h, getfield(spec, :ports), getfield(spec, :port_order), getfield(spec, :have_names),
               getfield(spec, :want_names), nothing)
end

# `declared(v)` is the type the target takes for an input `v` that `types` leaves out.
function _data_split(judge::Emission.SplitJudge, caller, spec, data, have, want, types, keep, compact_rows = true;
                     declared = valtype)
    spec = _sorted_partitions(spec)
    g = getfield(spec, :graph)
    haves = _kernel_selected_values(spec, have, getfield(spec, :have_names), :have)
    wants = _kernel_selected_values(spec, want, getfield(spec, :want_names), :want)
    types = types === nothing ? NamedTuple() : types isa NamedTuple ? types :
        length(types) == length(haves) ? NamedTuple{Tuple(v.name for v in haves)}(Tuple(types)) :
        throw(ArgumentError("one type is required per HAVE input"))
    for v in haves
        port = g.values[canon_id(g, v.id)]
        T = declared(port)
        T === valtype(port) || haskey(types, v.name) || haskey(types, port.name) ||
            (types = merge(types, NamedTuple{(v.name,)}((T,))))
    end
    boundary = Set{ValueId}(canon_id(g, v.id) for v in haves)
    inputs = _split_names(caller, spec, data, "data")
    isempty(inputs) && throw(ArgumentError("$caller: `data` names no input; " *
        "name the inputs that stay fixed while the others vary"))
    for v in inputs
        canon_id(g, v.id) in boundary || throw(ArgumentError("$caller: `data` names `$(v.name)`, " *
            "which is not an input of this cut; its inputs are " * join(("`$(w.name)`" for w in haves), ", ")))
    end
    kept = _split_names(caller, spec, keep, "keep")
    for v in kept
        canon_id(g, v.id) in boundary && throw(ArgumentError("$caller: `keep` names `$(v.name)`, " *
            "an input of this cut; keep values the data determine"))
    end

    for v in inputs
        id = canon_id(g, v.id)
        T = get(types, v.name, get(types, g.values[id].name, valtype(g.values[id])))
        isconcretetype(T) || throw(ArgumentError("$caller: the data input `$(v.name)` requires a " *
            "concrete type; pass it in `types`"))
        Emission.split_input!(judge, id, v.name, T)
    end
    bound = Set{ValueId}(canon_id(g, v.id) for v in inputs)
    if compact_rows
        selected = plan(g; have = haves, want = wants)
        compact = _compact_row_plan(selected, inputs, types; keep = kept, split = true)
        if compact !== selected
            g = compact.graph
            spec = KernelSpec(g, getfield(spec, :ports), getfield(spec, :port_order),
                              getfield(spec, :have_names), getfield(spec, :want_names), nothing)
        end
    end
    # The prepared values can hold all that reads a data input. The functions then run its
    # check if it needs a varying input too (`InputCheck.owed`).
    checked = plan(g; have = haves, want = wants)
    owing = _owe_checks(checked, bound)
    if owing !== checked
        g = owing.graph
        spec = KernelSpec(g, getfield(spec, :ports), getfield(spec, :port_order),
                          getfield(spec, :have_names), getfield(spec, :want_names), nothing)
    end
    bind!(found) = (union!(bound, found); _each(id -> Emission.split_bind!(judge, id), found))
    ids = ValueId[]
    if !isempty(kept)
        for v in kept
            p = try
                plan(g; have = inputs, want = (v,))
            catch err
                err isa PlanningError || rethrow()
                throw(ArgumentError("$caller: `keep` names `$(v.name)`, which the data inputs do not " *
                    "determine"))
            end
            Emission.split_read!(judge, p, bound)
            push!(ids, canon_id(g, v.id))
        end
        unique!(ids)
        bind!(ids)
    end
    kept_count = length(ids)
    # A prepared value is an input of the next plan, which may select other
    # recipes: the split ends at a plan with nothing left to prepare.
    p = nothing
    while true
        p = plan(g; have = [haves; Value[g.values[id] for id in ids]], want = wants)
        Emission.split_read!(judge, p, bound)
        found = _split_frontier(judge, p, bound)
        isempty(found) && break
        append!(ids, found)
        bind!(found)
    end
    reads = _boundary_reads(p; include_input_types = true)
    ids = ValueId[id for (i, id) in enumerate(ids) if i <= kept_count || id in reads]

    exposed, prepared = _split_expose(spec, ids)
    have_names = Symbol[v.name for v in haves]
    varying = extract(exposed; have = (have_names..., prepared...), want = Tuple(v.name for v in wants))
    isempty(prepared) && return DataSplit(nothing, varying, prepared, types)
    all_types = merge(types, NamedTuple{Tuple(prepared)}(ntuple(length(ids)) do i
        T = Emission.split_type(judge, ids[i])
        T === nothing && throw(ArgumentError(
            "$caller: `keep` names `$(prepared[i])`, which is not a value of data"))
        T
    end))
    DataSplit(extract(exposed; have = Tuple(v.name for v in inputs), want = Tuple(prepared)),
              varying, prepared, all_types)
end

function _split_names(caller, spec, names, keyword)
    names = names isa Symbol ? (names,) : Tuple(names)
    all(n -> n isa Symbol, names) || throw(ArgumentError("$caller: `$keyword` takes port names"))
    allunique(names) || throw(ArgumentError("$caller: `$keyword` names a port twice"))
    _kernel_selected_values(spec, names, Symbol[], Symbol(keyword))
end
