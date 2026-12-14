# The data-versus-varying split of one cut for C++ export: what the cut
# computes from its data inputs alone, worth computing once per data set, and
# the cut that takes those values as inputs. It is the C++ counterpart of
# `jax_source`'s `data` (`_jax_prepare_split`) and of `partial_evaluation`, on
# the same data-only partition (`_partial_split`). Both halves are ordinary
# `KernelSpec`s, so every exporter and the native preparation take them.

"""
    CppDataSplit

The two cuts [`cpp_data_split`](@ref) returns:

- `data`: the kernel of the values computed once per data set, from the data
  inputs to `prepared`, or `nothing` when there is none.
- `varying`: the kernel of the requested `want`, whose inputs are the
  requested `have` followed by `prepared`.
- `prepared`: the names of those values, a `Vector{Symbol}`.
- `types`: a `NamedTuple` of input types, the ones given and those of
  `prepared`: the `types` of either kernel's `cpp_entry`.
"""
struct CppDataSplit
    data::Union{Nothing,KernelSpec}
    varying::KernelSpec
    prepared::Vector{Symbol}
    types::NamedTuple
end
Base.show(io::IO, s::CppDataSplit) =
    print(io, "CppDataSplit(prepared = (", join(s.prepared, ", "), "))")

# What the translation of its producer says about one data-only value.
# `value` is its operand for later recipes (a `_CppValue` whose code is never
# emitted, or a function).
struct _CppDataValue
    value::Any
    loops::Bool     # computing it runs a loop
    allocates::Bool # computing it makes a new array
    dependent::Bool # it reads a data input, not only literals
end

# The translation that classifies data-only values: its context, the value of
# each data-only id seen so far, the values each one was translated from, and
# the functions among the context's first `scanned` helper definitions that run
# a loop.
mutable struct _CppDataScan
    ctx::_CppContext
    known::Dict{ValueId,_CppDataValue}
    read::Dict{ValueId,Vector{_CppDataValue}}
    looping::Set{String}
    scanned::Int
end

# The runtime functions whose work grows with an array or a solve. Every other
# one reads a fixed number of scalars or entries, or a length.
const _CPP_LOOPING_CALLS = ("rk_cpp::sum", "rk_cpp::prod", "rk_cpp::filled", "rk_cpp::copy",
                            "rk_cpp::cumsum_into", "rk_cpp::search_first", "rk_cpp::order_indices",
                            "rk_cpp::gather_ordered", "rk_cpp::matrix_vector", "rk_cpp::linalg_",
                            "rk_cpp::ode_", "rk_cpp::fft_")
# Whether `code` runs a loop, itself or in a function it calls. The text of an
# error message is no code.
function _cpp_runs_loop(s::_CppDataScan, code::AbstractString)
    code = replace(code, r"\"(?:[^\"\\]|\\.)*\"" => "\"\"")
    occursin(r"\b(for|while) \(", code) || any(f -> occursin(f, code), _CPP_LOOPING_CALLS) ||
        (!isempty(s.looping) && any(m -> m.match in s.looping, eachmatch(r"\brk_\w+(?=\()", code)))
end
# Add the looping functions defined since the last scan. A function is defined
# after the ones it calls.
function _cpp_scan_helpers!(s::_CppDataScan)
    helpers = s.ctx.helpers
    for index in (s.scanned + 1):length(helpers.definitions)
        name = get(helpers.functions, index, nothing)
        name !== nothing && _cpp_runs_loop(s, helpers.definitions[index]) && push!(s.looping, name)
    end
    s.scanned = length(helpers.definitions)
    s
end

# Whether the portable C ABI takes and returns a value of type `T`.
function _cpp_crosses_abi(T)
    T isa Type && T !== Union{} && isconcretetype(T) || return false
    # A published range is a vector, another type, and `nothing` holds no number.
    T <: Union{AbstractRange,Nothing} && return false
    try
        _cpp_abi_layout(_CppContext(), _cpp_abi_wire_type(T), "value"; input = false)
        true
    catch err
        err isa CppEmissionError || rethrow()
        false
    end
end

# A value the data entry computes: one the C ABI carries that is a new array, or
# no array but computed by a loop. A scalar of a few operations is recomputed
# where it is read. So is an array that only borrows an input's storage (a
# view, or a check returning its argument): the data entry would copy it, and
# the varying entry reads it in place.
function _cpp_prepares(v::_CppDataValue)
    v.dependent && v.value isa _CppValue && _cpp_crosses_abi(v.value.T) || return false
    v.value.T <: AbstractArray ? v.allocates || v.value.owned === true : v.loops
end

# Translate the recipes of `p` that read `bound` values alone, one at a time,
# and record their values. The lines are read and dropped. A recipe with no C++
# translation keeps the type native inference gives it and counts as a loop
# that makes a new array: `cpp_entry` refuses it wherever it runs, and a native
# kernel of the split computes it once. A recipe is translated again when a
# value it read has changed since, such as one that has become an input of the
# varying cut (`_cpp_bind_data!`): what it computes there may only borrow it.
function _cpp_classify_data!(s::_CppDataScan, p::Plan, bound::Set{ValueId})
    g, ctx, known = p.graph, s.ctx, s.known
    prefix, _, _ = _partial_split(p, bound)
    for r in prefix
        outputs = [canon_id(g, v.id) for v in r.outputs]
        inputs = [known[canon_id(g, v.id)] for v in r.inputs]
        all(id -> id in bound || haskey(known, id) && _cpp_same_values(s.read[id], inputs), outputs) && continue
        values = Dict{ValueId,Any}(canon_id(g, v.id) => x.value for (v, x) in zip(r.inputs, inputs))
        ctx.ownership = _CppOwnership()
        child, depth = _cpp_subcontext(ctx; locals = Dict{Symbol,Any}()), length(ctx.stack)
        translated = try
            _cpp_plan_body!(child, _partial_subplan(p, collect(Value, r.inputs), Value[], Recipe[r]), values)
            all(id -> haskey(values, id), outputs)
        catch err
            err isa InterruptException && rethrow()
            false
        end
        resize!(ctx.stack, depth)
        _cpp_scan_helpers!(s)
        types = translated ? nothing : _cpp_native_types(r, inputs)
        loops = !translated || any(l -> _cpp_runs_loop(s, l), child.lines)
        allocates = !translated || _cpp_may_allocate(child, child.lines)
        dependent = any(x -> x.dependent, inputs)
        for (i, (v, id)) in enumerate(zip(r.outputs, outputs))
            id in bound && continue
            value = translated ? values[id] : _CppValue("", types[i], true)
            # Later recipes read it under a name, as an entry reads its inputs.
            value isa _CppValue &&
                (value = _CppValue(_cpp_name!(ctx, v.name), value.T, value.owned, value.literal))
            known[id] = _CppDataValue(value, loops, allocates, dependent)
            s.read[id] = inputs
        end
    end
    s
end
_cpp_same_values(a, b) = length(a) == length(b) && all(((x, y),) -> x === y, zip(a, b))

# Make the data-only values `ids` inputs of the varying cut. Later recipes read
# each as an entry reads its inputs, borrowed, so an array that only passes one
# on (an `identity` at a called kernel's declared boundary, a check returning
# its argument) is no new storage and is not prepared a second time.
function _cpp_bind_data!(s::_CppDataScan, bound::Set{ValueId}, ids)
    union!(bound, ids)
    for id in ids
        v = s.known[id]
        x = v.value
        x isa _CppValue && x.T isa Type || continue
        s.known[id] = _CppDataValue(_CppValue(x.code, x.T, _cpp_borrowed(x.T), x.literal),
                                    v.loops, v.allocates, v.dependent)
    end
    bound
end

# The output types of `r` over its inputs' types, as native inference gives
# them, `Any` where it gives none.
function _cpp_native_types(r::Recipe, inputs)
    T = try
        _partial_prefix_type(r.op, Any[v.value isa _CppValue ? v.value.T : Core.Typeof(v.value) for v in inputs])
    catch err
        err isa InterruptException && rethrow()
        Any
    end
    n = length(r.outputs)
    n == 1 && return Any[T]
    T isa DataType && T <: Tuple && isconcretetype(T) && fieldcount(T) == n ? Any[fieldtypes(T)...] : fill(Any, n)
end

# The data-only values the varying part of `p` is to take as inputs, in the
# order `p` computes them. The walk starts at what that part reads. A value
# that is not prepared is computed there, so what its recipe reads is needed
# there in turn: `size(basis, 2)` is a scalar the varying entry computes, and
# `basis` then an input of it. A value computed from another one found here
# waits for the next plan, which takes that one as an input and may then
# compute this one from it: a check returning the basis is not a second basis.
function _cpp_data_frontier(p::Plan, bound::Set{ValueId}, known)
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
        _cpp_prepares(known[id]) ? push!(found, id) :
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

# The values `p` reads from its HAVE boundary.
function _cpp_boundary_reads(p::Plan)
    g = p.graph
    reads = Set{ValueId}(canon_id(g, v.id) for r in p.recipes for v in r.inputs)
    union!(reads, (canon_id(g, v.id) for v in p.want))
    union!(reads, (canon_id(g, a.id) for c in p.checks for a in c.args if a isa Value))
end

# `spec` with a port for each of the values `ids`, and the ports' names: the
# port a value already has, else the name it is authored under, which for a
# value of a called kernel is its path (`f.PHI`). A generated name drops its
# process-wide counter, and a name already in use is numbered, so one program
# names its values alike in every process and for every data set.
function _cpp_expose(spec::KernelSpec, ids)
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

"""
    cpp_data_split(spec; data, have, want, types=nothing, keep=()) -> CppDataSplit

Split the cut `have => want` of `spec` around its data inputs `data` (names
from `have`), so that a compiled program computes what depends on the data
alone once per data set instead of at every call:

    split = cpp_data_split(model; data = (:x, :y), want = :lp,
        types = (; q = Vector{Float64}, x = Vector{Float64}, y = Vector{Float64}))
    prepare_data = cpp_entry(split.data; types = split.types, name = :model_data)
    density = cpp_entry(split.varying; types = split.types, name = :model, gradient = :q)

`split.data` computes the values `split.prepared` from the data inputs, and
`split.varying` computes `want` from `have` followed by `split.prepared`. Both
are ordinary kernels: `cpp_source`, `cpp_header`, `cpp_entry` and its R and
WebAssembly bindings, `prepare`, [`extract`](@ref) and
`ReactiveKernels.record_input` take them. `split.data` is `nothing` when there
is nothing to prepare.

A value is prepared when the varying part reads it, it depends on a data
input, the portable C ABI carries its type, and it is

- an array in storage of its own, or
- any other value whose computation runs a loop, such as a sum over the data.

Values inside called kernels count, named by their path (`Symbol("f.PHI")`;
the result itself is `f`). A scalar of a few operations, a range, a value of literals alone, and an array
that only borrows an input or a prepared value (a view, or a check returning
its argument) are computed by the varying kernel, from the data or from
prepared values. A
data-only part inside one statement that also reads a varying input, such as
`sum(log.(w))` in `lp = q * sum(log.(w))`, is computed with that statement:
name it to prepare it.

`types` are the inputs' types, as for [`cpp_entry`](@ref). `split.prepared`
follows from the program and these types, never from a data set's values or
sizes, so one pair of entries serves every data set. `keep` names ports the
data determine which `prepared` lists first whether or not they qualify, in
the order given: an authored definition a caller wants to read, or a value
another cut of `split.varying` takes. `want` may list several ports; a value
any of them needs is prepared.
"""
cpp_data_split(spec::KernelSpec; data, have = _KERNEL_DEFAULT_BOUNDARY,
               want = _KERNEL_DEFAULT_BOUNDARY, types = nothing, keep = ()) =
    _translate_in_latest_world(() -> _cpp_data_split(spec, data, have, want, types, keep), CppDataSplit)

function _cpp_data_split(spec, data, have, want, types, keep)
    g = getfield(spec, :graph)
    haves = _kernel_selected_values(spec, have, getfield(spec, :have_names), :have)
    wants = _kernel_selected_values(spec, want, getfield(spec, :want_names), :want)
    types = types === nothing ? NamedTuple() : types isa NamedTuple ? types :
        length(types) == length(haves) ? NamedTuple{Tuple(v.name for v in haves)}(Tuple(types)) :
        throw(ArgumentError("one type is required per HAVE input"))
    boundary = Set{ValueId}(canon_id(g, v.id) for v in haves)
    inputs = _cpp_split_names(spec, data, "data")
    isempty(inputs) && throw(ArgumentError("cpp_data_split: `data` names no input; " *
        "name the inputs that stay fixed while the others vary"))
    for v in inputs
        canon_id(g, v.id) in boundary || throw(ArgumentError("cpp_data_split: `data` names `$(v.name)`, " *
            "which is not an input of this cut; its inputs are " * join(("`$(w.name)`" for w in haves), ", ")))
    end
    kept = _cpp_split_names(spec, keep, "keep")
    for v in kept
        canon_id(g, v.id) in boundary && throw(ArgumentError("cpp_data_split: `keep` names `$(v.name)`, " *
            "an input of this cut; keep values the data determine"))
    end

    ctx = _CppContext()
    ctx.locals[_CPP_MODE_KEY] = :portable
    push!(ctx.taken, "rk_context")
    known = Dict{ValueId,_CppDataValue}()
    scan = _CppDataScan(ctx, known, Dict{ValueId,Vector{_CppDataValue}}(), Set{String}(), 0)
    for v in inputs
        id = canon_id(g, v.id)
        T = get(types, v.name, get(types, g.values[id].name, valtype(g.values[id])))
        isconcretetype(T) || throw(ArgumentError("cpp_data_split: the data input `$(v.name)` requires a " *
            "concrete type; pass it in `types`"))
        known[id] = _CppDataValue(_CppValue(_cpp_name!(ctx, v.name), T), false, false, true)
    end
    bound = Set{ValueId}(keys(known))
    ids = ValueId[]
    if !isempty(kept)
        for v in kept
            p = try
                plan(g; have = inputs, want = (v,))
            catch err
                err isa PlanningError || rethrow()
                throw(ArgumentError("cpp_data_split: `keep` names `$(v.name)`, which the data inputs do not " *
                    "determine"))
            end
            _cpp_classify_data!(scan, p, bound)
            push!(ids, canon_id(g, v.id))
        end
        unique!(ids)
        _cpp_bind_data!(scan, bound, ids)
    end
    kept_count = length(ids)
    # A prepared value is an input of the next plan, which may select other
    # recipes: the split ends at a plan with nothing left to prepare.
    p = nothing
    while true
        p = plan(g; have = [haves; Value[g.values[id] for id in ids]], want = wants)
        _cpp_classify_data!(scan, p, bound)
        found = _cpp_data_frontier(p, bound, known)
        isempty(found) && break
        append!(ids, found)
        _cpp_bind_data!(scan, bound, found)
    end
    reads = _cpp_boundary_reads(p)
    ids = ValueId[id for (i, id) in enumerate(ids) if i <= kept_count || id in reads]

    exposed, prepared = _cpp_expose(spec, ids)
    have_names = Symbol[v.name for v in haves]
    varying = extract(exposed; have = (have_names..., prepared...), want = Tuple(v.name for v in wants))
    isempty(prepared) && return CppDataSplit(nothing, varying, prepared, types)
    all_types = merge(types, NamedTuple{Tuple(prepared)}(Tuple(_cpp_prepared_type(known[id], name)
                                                               for (id, name) in zip(ids, prepared))))
    CppDataSplit(extract(exposed; have = Tuple(v.name for v in inputs), want = Tuple(prepared)),
                 varying, prepared, all_types)
end

# The type a prepared value arrives as: the data entry publishes a unit range
# (one `keep` names) as the vector of its elements.
function _cpp_prepared_type(v::_CppDataValue, name)
    v.value isa _CppValue && v.value.T isa Type || throw(ArgumentError(
        "cpp_data_split: `keep` names `$name`, which is not a value of data"))
    T = v.value.T
    T <: AbstractUnitRange{<:Integer} ? Vector{eltype(T)} : T
end

function _cpp_split_names(spec, names, keyword)
    names = names isa Symbol ? (names,) : Tuple(names)
    all(n -> n isa Symbol, names) || throw(ArgumentError("cpp_data_split: `$keyword` takes port names"))
    allunique(names) || throw(ArgumentError("cpp_data_split: `$keyword` names a port twice"))
    _kernel_selected_values(spec, names, Symbol[], Symbol(keyword))
end
