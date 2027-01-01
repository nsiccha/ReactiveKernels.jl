"""
    NativeScheduling(; chunk_size, workers=nothing)

Explicit native position-scheduling hints for [`vectorize`](@ref) and
[`prepare_batched`](@ref). `chunk_size` bounds the positions retained in each
worker's output buffers. By default, the worker budget follows the Julia
thread count of the process running the reader. An explicit `workers` sets
an upper bound. Available threads and chunks cap each runtime call. Supply
positive integers for these hints and choose values by measuring your
workload.

One job runs its worker on the calling task. During package-image generation,
two sample positions can exercise worker tasks even on one Julia thread and
even when both positions fit in one chunk. With `workers=1`, the workload
exercises the same worker inline.

For calls using several position workers, materialized data-only prefix plates
also use the worker budget. Their cells share equal-input results within the
call; changing data between calls recomputes the prefix. Scalar dependencies,
reductions and scans retain their native order.

Ordinary batching stays serial. The schedule applies to native primal calls.
Per-position AD uses
the scalar kernel with `prepare_ad` and `replica`, independently of this hint.
"""
struct NativeScheduling
    # Zero stores the default, which follows the loading process's thread
    # count. An explicit budget travels with an image-held reader.
    workers::Int
    chunk_size::Int
    function NativeScheduling(; chunk_size::Integer, workers::Union{Integer,Nothing}=nothing)
        isnothing(workers) || workers > 0 || throw(ArgumentError("workers must be positive"))
        chunk_size > 0 || throw(ArgumentError("chunk_size must be positive"))
        new(something(workers, 0), chunk_size)
    end
end

function Base.getproperty(s::NativeScheduling, name::Symbol)
    name === :workers && iszero(getfield(s, :workers)) && return Threads.nthreads()
    getfield(s, name)
end

function Base.show(io::IO, s::NativeScheduling)
    print(io, "NativeScheduling(chunk_size=", s.chunk_size)
    iszero(getfield(s, :workers)) || print(io, ", workers=", s.workers)
    print(io, ')')
end

_scheduled_worker_count(s::NativeScheduling) = min(s.workers, Threads.nthreads())

const _SCHEDULED_PREFIX_WORKERS = :ReactiveKernels_scheduled_prefix_workers
const _SCHEDULED_PREFIX_LOWERING = :ReactiveKernels_scheduled_prefix_lowering

function _scheduled_prefix(p::Plan)
    isempty(p.want) && return nothing
    # Rebound readers reuse this program even when their worker budget changes.
    # The call supplies that budget, including during image generation.
    task_local_storage(_SCHEDULED_PREFIX_LOWERING, true) do
        prepare(p)
    end
end

# Separate generated cell code from the task launcher. The launcher's closure
# must not be parametrized by the prefix's (potentially very large) tables.
function _scheduled_prefix_cells(@nospecialize(f), @nospecialize(args), domain)
    workers = get(task_local_storage(), _SCHEDULED_PREFIX_WORKERS, 1)::Int
    count = length(domain)
    jobs = min(workers, count)
    jobs == 0 && return nothing
    # A singleton sample can still warm the task that a larger domain uses.
    if jobs == 1 && (workers == 1 || ccall(:jl_generating_output, Cint, ()) == 0)
        return f(args, domain, 1:count)
    end
    captured = Ref{Any}((f, args, domain))
    @sync for worker in 1:jobs
        range = fld((worker - 1) * count, jobs) + 1:fld(worker * count, jobs)
        Threads.@spawn _scheduled_prefix_range(captured[], range)
    end
    nothing
end

function _scheduled_prefix_range(captured, range)
    f, args, domain = captured
    f(args, domain, range)
    nothing
end

# The type-stability audit does not enter the launcher. Its task-local budget
# read and its run-time dispatch of the cells' function are the scheduling
# boundary, paid once per call of the plate, and `@nospecialize` keeps it one
# method instance for every prefix program. The audit enters, in its place,
# the call it makes, `f(args, domain, range)`, for the operand types the
# prepared program passes (`_code_boundary_calls`, `type_stability_audit.jl`).
# Operands of a non-concrete type are themselves findings of the caller; there
# is then no call to audit.
function _code_boundary_calls(::Type{typeof(_scheduled_prefix_cells)}, ci, statement)
    F, A, D = map(x -> _code_argument_type(ci, x), statement.args[3:5])
    all(isconcretetype, (F, A, D)) && A <: Tuple || return ()
    (Tuple{F, A, D, UnitRange{Int}},)
end

# Extract the native loop, retaining its hoisted values and operation tables.
# Each chunk owns its coordinate cache; cells write disjoint output indices.
# `deferred` holds the preparation of the arguments only the cells read, which
# a plate program runs where its cell work starts (`_lower_authored_plate_native!`):
# it is not in `body` yet, but it runs before this loop's call, so a chunk
# receives the prepared arguments it reads rather than unbound names.
function _scheduled_prefix_loop!(runtime_ops, runtime_recipes, body, invariants,
        declarations, loopbody, callargs, index, previous, first_coordinate,
        shares, output_axes; deferred = nothing, held = ())
    domain, range, linear = gensym(:domain), gensym(:range), gensym(:linear)
    chunk = Expr(:block, :($previous = nothing), :($first_coordinate = true),
        declarations...,
        Expr(:for, Expr(:(=), linear, range),
            Expr(:block, :($index = $domain[$linear]), loopbody.args...)),
        :(return nothing))
    bound = _local_symbols!(Set{Symbol}(), body)
    # Loops, not `foreach`: `deferred` and `callargs` are untyped here, and a
    # `foreach` call on an untyped value is invalidated by any package that adds
    # a `foreach` method (JSON 1.x; snag downstream-workl-75f8cba4).
    if deferred !== nothing
        for statement in deferred
            _local_symbols!(bound, statement)
        end
    end
    _local_symbols!(bound, invariants)
    # The invariants an enclosing shared-branch decision holds (`held`).
    union!(bound, held)
    for arg in callargs
        _source_symbols!(bound, arg)
    end
    union!(bound, (_CONSTANTS_ARG, _CALLABLES_ARG))
    used = _source_symbols!(Set{Symbol}(), chunk)
    assigned = _local_symbols!(Set{Symbol}(), chunk)
    captures = sort!(collect(union(intersect(setdiff(used, assigned), bound),
                                    intersect(used, Set(values(shares))))); by=string)
    # A value the cells carry from one cell to the next is declared `local` in
    # `body`, ahead of the loop, and assigned only at the cells that compute
    # it: a scheduled group's output where its roots changed, a late shared
    # invariant at the first cell (`_lower_authored_plate_loop_native!`). The
    # chunk is a function of its own, so each such name is declared again at
    # its scope, as a plate program declares it (`_extract_plate_programs`).
    # Otherwise the loop makes it a local of one iteration, and the next cell
    # reads it unassigned (snag plate-shared-cal-a6eada71).
    declared = setdiff!(_program_bound!(Set{Symbol}(), body),
                        _program_bound!(Set{Symbol}(), body; declarations = false))
    carried = sort!(Symbol[name for name in declared
                           if name in assigned && !(name in bound)]; by=string)
    isempty(carried) || pushfirst!(chunk.args, Expr(:local, carried...))
    # Pass the existing capture tuple intact. Splatting it into a generated
    # function leaves a run-time dispatch in its entry when the plate is wide.
    packed = gensym(:captures)
    unpack = [:($name = $(GlobalRef(Core, :getfield))($packed, $i))
              for (i, name) in enumerate(captures)]
    ast = Expr(:function, Expr(:tuple, packed, domain, range),
               Expr(:block, unpack..., chunk))
    native = compile(ast)
    push!(runtime_ops, native)
    # This is executable table metadata, not an added graph recipe.
    push!(runtime_recipes, Recipe(0, (), (), native, 0.0, nothing, false))
    # Spell the table's reads explicitly so _native_table can still discard
    # unused prepared plate/scan operations in the surrounding kernel.
    reads = _callable_reads(chunk)
    arguments = Any[name === _CALLABLES_ARG && reads !== nothing ?
        Expr(:tuple, (i in reads ? Expr(:ref, _CALLABLES_ARG, i) : nothing
                       for i in 1:maximum(reads; init=0))...) : name for name in captures]
    Expr(:call, GlobalRef(@__MODULE__, :_scheduled_prefix_cells),
        Expr(:ref, _CALLABLES_ARG, length(runtime_ops)), Expr(:tuple, arguments...),
        Expr(:call, GlobalRef(Base, :CartesianIndices), output_axes))
end

# This read-only wrapper preserves the dense parent's native lane projection:
# abstract scalar ports see its column view, concrete Array ports reuse their
# copied lane. Passing a plain SubArray chunk would lose those lane protocols.
struct _ScheduledInput{T,N} <: AbstractArray{T,N}
    data::Array{T,N}
    range::UnitRange{Int}
end
Base.size(x::_ScheduledInput) = (Base.front(size(x.data))..., length(x.range))
@inline Base.getindex(x::_ScheduledInput{T,N}, indices::Vararg{Int,N}) where {T,N} =
    x.data[Base.front(indices)..., first(x.range) + last(indices) - 1]
_replicated_lane(x::_ScheduledInput) = _replicated_lane(x.data)
_replicated_lane(x::_ScheduledInput, type::Type) = _replicated_lane(x.data, type)
_replicated_lane!(slot, x::_ScheduledInput) = _replicated_lane!(slot, x.data)
_replicated_lane!(slot, x::_ScheduledInput, type::Type) = _replicated_lane!(slot, x.data, type)
@inline _replicated_project!(::Nothing, x::_ScheduledInput, index) =
    _replicated_project(x.data, first(x.range) + index - 1)
@inline _replicated_project!(lane::_ReplicatedViewLane, x::_ScheduledInput, index) =
    _replicated_project!(lane, x.data, first(x.range) + index - 1)
@inline _replicated_project!(lane::Array, x::_ScheduledInput, index) =
    _replicated_project!(lane, x.data, first(x.range) + index - 1)

_scheduled_slice(x::Array, range) = _ScheduledInput(x, range)
_scheduled_slice(x::AbstractArray, range) =
    view(x, ntuple(_ -> Colon(), ndims(x) - 1)..., range)
_scheduled_slice(x::Union{Tuple,NamedTuple}, range) = map(y -> _scheduled_slice(y, range), x)

# Keep the scalar, prefix and worker types out of the scheduler's type.
# Their types grow with the graph
# (hundreds of thousands of characters for a composed simulation graph): every
# type built around them, this struct, the workers' vector and the spawned
# tasks' closures among them, cost seconds of compilation, so a scheduled
# reader compiled several times longer than its serial driver (snag
# nativescheduling-51b0fbf9).
struct _ScheduledBatchedKernel{Reuse,S,B,BT,PS,N}
    scalar::PreparedKernel
    prefix::Any
    workers::Vector{Any}
    caches::NTuple{N,_BatchOutputSlot}
    schedule::NativeScheduling
end

# The serial driver, built as the scheduled one is: once for every kernel type.
Base.@nospecializeinfer _batch_output_mode(@nospecialize(kernel), ::Val{false}) = kernel
Base.@nospecializeinfer _batch_output_mode(@nospecialize(kernel), ::Val{true}) =
    _borrowed_batch(kernel)
Base.@nospecializeinfer _position_schedule(@nospecialize(kernel::PreparedKernel),
                                           @nospecialize(batched), ::Nothing,
                                           @nospecialize(mode::Val)) =
    _batch_output_mode(_replica_graph(kernel, batched), mode)

# The boundary of the workers' residual driver, which the scheduler lowers from
# the residual plan alone: a scalar kernel and an owning driver around it would
# only answer these three queries, at the cost of two more lowerings of the
# residual.
struct _ScheduledResidual{IN,OUT}
    plan::Plan
    inputs::IN
    outputs::OUT
end
inputs(r::_ScheduledResidual) = r.inputs
outputs(r::_ScheduledResidual) = r.outputs
plan(r::_ScheduledResidual) = r.plan

# The workers' residual driver. Its boundary types are those of the
# residual's values, which grow with the graph, so it is built without
# compiling its constructor for each (0.11 s of LLVM optimization in a
# web-simulator first view, todo 181xtys).
Base.@nospecializeinfer function _scheduled_residual(p::Plan, @nospecialize(batched))
    boundary, results = Tuple(p.have), Tuple(p.want)
    T = _ScheduledResidual{typeof(boundary),typeof(results)}
    _borrowed_batch(_kernel_new_instance(T, (p, boundary, results)), p, batched)
end

# One empty copy of the residual driver per worker, without a container or
# closure typed by the driver.
function _scheduled_workers(@nospecialize(residual), count::Int)
    workers = Vector{Any}(undef, count)
    for index in eachindex(workers)
        workers[index] = copy(residual)
    end
    workers
end
_scheduled_workers(@nospecialize(residual), schedule::NativeScheduling) =
    _scheduled_workers(residual, _scheduled_worker_count(schedule))

function _position_schedule(@nospecialize(kernel::PreparedKernel), @nospecialize(batched),
                            schedule::NativeScheduling, mode::Val{Reuse}) where {Reuse}
    boundary = inputs(kernel)
    indices = _replica_batch_indices(boundary, batched, kernel.plan.graph)
    batched = _replica_batched_names(boundary, indices)
    _replicated_graph_plan(kernel.plan) || throw(ArgumentError(
        "scalar kernel requires the complete-callable replica fallback"))
    analysis = _replicated_dependency_analysis(kernel.plan, batched)
    parts = _replicated_parts(kernel.plan, analysis)
    prefix = _scheduled_prefix(_kept_shared_part(parts))
    residual = _scheduled_residual(parts.residual, batched)
    graph = kernel.plan.graph
    input_ids = _vector(value -> canon_id(graph, value.id), ValueId, inputs(kernel))
    prefix_ids = _vector(value -> canon_id(graph, value.id), ValueId, parts.prefix.want)
    sources = map(inputs(residual)) do value
        id = canon_id(graph, value.id)
        index = findfirst(==(id), input_ids)
        index === nothing ? -only(findall(==(id), prefix_ids)) : index
    end
    prefix_sources = Tuple(only(findall(==(canon_id(graph, value.id)), input_ids))
                           for value in parts.prefix.have)
    nout = length(outputs(kernel))
    # The type's input types are the model's: build it, and copy it below,
    # without compiling its constructor for each (todo 181xtys).
    T = _ScheduledBatchedKernel{Reuse,Tuple(sources),analysis.positions,analysis.input_types,
                                prefix_sources,nout}
    fields = (kernel, prefix, _scheduled_workers(residual, schedule),
              ntuple(_ -> _BatchOutputSlot(), nout), schedule)
    _kernel_new_instance(T, fields)::_ScheduledBatchedKernel
end

Base.@nospecializeinfer function Base.copy(@nospecialize(k::_ScheduledBatchedKernel))
    original = getfield(k, :workers)::Vector{Any}
    workers = Vector{Any}(undef, length(original))
    for index in eachindex(workers)
        workers[index] = copy(original[index])
    end
    caches = getfield(k, :caches)::Tuple
    _kernel_new_instance(typeof(k), (getfield(k, :scalar), getfield(k, :prefix), workers,
                                     ntuple(_ -> _BatchOutputSlot(), length(caches)),
                                     getfield(k, :schedule)))::_ScheduledBatchedKernel
end

inputs(k::_ScheduledBatchedKernel) = inputs(k.scalar)
outputs(k::_ScheduledBatchedKernel) = outputs(k.scalar)
plan(k::_ScheduledBatchedKernel) = k.scalar.plan
code_expr(k::_ScheduledBatchedKernel) =
    (; prefix=isnothing(k.prefix) ? nothing : code_expr(k.prefix),
       worker=code_expr(first(k.workers)))
batched_ports(k::_ScheduledBatchedKernel{R,S,B}) where {R,S,B} =
    Tuple(inputs(k)[i].name for i in B)
scalar_kernel(k::_ScheduledBatchedKernel) = k.scalar

@generated function _scheduled_worker_args(::_ScheduledBatchedKernel{R,S,B}, args, shared, range) where {R,S,B}
    values = map(S) do index
        index < 0 && return :(getfield(shared, $(-index)))
        value = :(getfield(args, $index))
        index in B ? :(_scheduled_slice($value, range)) : value
    end
    Expr(:tuple, values...)
end

function _scheduled_shared(k::_ScheduledBatchedKernel{R,S,B,BT,PS}, args, budget) where {R,S,B,BT,PS}
    k.prefix === nothing && return ()
    result = task_local_storage(_SCHEDULED_PREFIX_WORKERS, budget) do
        k.prefix(ntuple(i -> getfield(args, PS[i]), length(PS))...)
    end
    length(outputs(k.prefix)) == 1 ? (result,) : result
end

_scheduled_destination(chunk::AbstractArray, count) =
    similar(chunk, (Base.front(size(chunk))..., count))
_scheduled_destination(chunk::Union{Tuple,NamedTuple}, count) =
    map(x -> _scheduled_destination(x, count), chunk)
_scheduled_reuse(cache, chunk, count) = _scheduled_destination(chunk, count)
function _scheduled_reuse(cache::AbstractArray, chunk::AbstractArray, count)
    typeof(cache) === typeof(chunk) && size(cache) == (Base.front(size(chunk))..., count) ?
        cache : _scheduled_destination(chunk, count)
end
function _scheduled_reuse(cache::Tuple, chunk::Tuple, count)
    length(cache) == length(chunk) || return _scheduled_destination(chunk, count)
    map((out, value) -> _scheduled_reuse(out, value, count), cache, chunk)
end
function _scheduled_reuse(cache::NamedTuple{K}, chunk::NamedTuple{L}, count) where {K,L}
    K === L || return _scheduled_destination(chunk, count)
    map((out, value) -> _scheduled_reuse(out, value, count), cache, chunk)
end

_scheduled_output!(slot, chunk, count, args, ::Val{false}) = _scheduled_destination(chunk, count)
function _scheduled_output!(slot, chunk, count, args, ::Val{true})
    _detach_batch_inputs!(slot, args)
    cache = _batch_buffer!(slot, count)
    result = _scheduled_reuse(cache, chunk, count)
    slot[] = result
    result
end

function _scheduled_store!(output::AbstractArray, chunk::AbstractArray, range)
    eltype(output) === eltype(chunk) || throw(ArgumentError("chunk output types differ"))
    Base.front(size(output)) == Base.front(size(chunk)) ||
        throw(DimensionMismatch("chunk output shapes differ"))
    copyto!(view(output, ntuple(_ -> Colon(), ndims(output) - 1)..., range), chunk)
end
function _scheduled_store!(output::Union{Tuple,NamedTuple}, chunk::Union{Tuple,NamedTuple}, range)
    keys(output) == keys(chunk) || throw(ArgumentError("chunk output fields differ"))
    map((out, value) -> _scheduled_store!(out, value, range), output, chunk)
end

function _scheduled_chunk(k::_ScheduledBatchedKernel{R,S,B,BT,PS,N}, workers, index, args, shared, range) where {R,S,B,BT,PS,N}
    result = workers[index](_scheduled_worker_args(k, args, shared, range)...)
    N == 1 ? (result,) : result
end

_scheduled_first_range(job::UnitRange{Int}, chunk_size) =
    first(job):min(last(job), first(job) + chunk_size - 1)

(k::_ScheduledBatchedKernel)(args::Vararg{Any,N}) where {N} = _scheduled_read(k, nothing, args)
function _scheduled_read(k::_ScheduledBatchedKernel{Reuse,S,B,BT,PS,N},
                         destinations, args) where {Reuse,S,B,BT,PS,N}
    length(args) == length(inputs(k)) || throw(MethodError(k, args))
    count = _replicated_validate_axes(args, Val(B), BT)
    if iszero(count)
        empty_outputs = map(v -> _replicated_empty_output(valtype(v)), outputs(k))
        return N == 1 ? only(empty_outputs) : empty_outputs
    end
    budget = _scheduled_worker_count(k.schedule)
    jobs = min(budget, cld(count, k.schedule.chunk_size))
    if ccall(:jl_generating_output, Cint, ()) != 0 &&
            getfield(k.schedule, :workers) !== 1
        # compilecache may have one physical thread and just one chunk of
        # samples. Run the production tasks on disjoint positions, using
        # call-local workers so an image-held reader keeps no virtual pool.
        jobs = max(jobs, min(count, 2))
        workers = _scheduled_workers(first(k.workers), jobs)
        return _run_scheduled(k, args, count, workers, jobs, max(budget, 2), destinations)
    end
    # A reader prepared in a package image can load with more Julia threads.
    while length(k.workers) < jobs
        push!(k.workers, copy(first(k.workers)))
    end
    _run_scheduled(k, args, count, k.workers, jobs, jobs == 1 ? 1 : budget, destinations)
end

function _scheduled_outputs(k::_ScheduledBatchedKernel{Reuse,S,B,BT,PS,N}, first_chunk,
                            count, args, ::Nothing) where {Reuse,S,B,BT,PS,N}
    ntuple(i -> _scheduled_output!(k.caches[i], first_chunk[i], count, args, Val(Reuse)), N)
end

function _scheduled_store_job!(k, workers, index, args, shared, job, first_chunk, result)
    chunk_size = k.schedule.chunk_size
    first_range = _scheduled_first_range(job, chunk_size)
    _scheduled_store!(result, first_chunk, first_range)
    for low in last(first_range)+1:chunk_size:last(job)
        range = low:min(last(job), low + chunk_size - 1)
        chunk = _scheduled_chunk(k, workers, index, args, shared, range)
        _scheduled_store!(result, chunk, range)
    end
    nothing
end

function _run_scheduled(k::_ScheduledBatchedKernel{Reuse,S,B,BT,PS,N},
                        args, count, workers, jobs, budget, destinations) where {Reuse,S,B,BT,PS,N}
    shared = _scheduled_shared(k, args, budget)
    chunk_size = k.schedule.chunk_size
    if budget == 1
        job = 1:count
        first_chunk = _scheduled_chunk(k, workers, 1, args, shared,
                                       _scheduled_first_range(job, chunk_size))
        result = _scheduled_outputs(k, first_chunk, count, args, destinations)
        _scheduled_store_job!(k, workers, 1, args, shared, job, first_chunk, result)
        return N == 1 ? only(result) : result
    end
    ranges = [fld((i - 1) * count, jobs) + 1:fld(i * count, jobs) for i in 1:jobs]
    # Every job's first chunk runs in its own task: computed on the calling
    # thread before any task started, the first job's chunk left the other
    # workers idle for one chunk's time, so four workers over four chunks
    # took two chunks' time (snag scheduled-reader-e32e20f1). The first job's
    # chunk then fixes the output types and shapes. A worker's chunk stays
    # valid until its next call, which its own task makes after storing it.
    firsts = Vector{Any}(undef, jobs)
    @sync for index in 1:jobs
        Threads.@spawn firsts[index] = _scheduled_chunk(k, workers, index, args, shared,
            _scheduled_first_range(ranges[index], chunk_size))
    end
    result = _scheduled_outputs(k, firsts[1], count, args, destinations)
    @sync for index in 1:jobs
        Threads.@spawn _scheduled_store_job!(k, workers, index, args, shared,
                                             ranges[index], firsts[index], result)
    end
    N == 1 ? only(result) : result
end
