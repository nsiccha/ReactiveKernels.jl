module GraphBindingCopyTests
using ReactiveKernels, Test
const RK = ReactiveKernels

@kernel copied_model(x::Float64, y::Float64) = begin
    z = x * y + x
end

# A consumer's binding, which a per-worker copy shares rather than copies.
mutable struct SharedBinding
    owner::RK._GraphBindingOwner
end

# A binding copied with the graph. Like ReactiveKernelsPPL's binding data, it
# refers weakly to the value the graph caches for it.
mutable struct CopiedBinding
    owner::RK._GraphBindingOwner
    graphs::WeakKeyDict{RK.Graph,WeakRef}
end

const OPAQUE = Union{Symbol,String,Module,Method,Core.MethodInstance,DataType,Union,
                     UnionAll,Task,GlobalRef}

# Since Julia 1.11 a dictionary keeps its entries in a `Memory`, whose fields do
# not name them.
const Entries = isdefined(Core, :GenericMemory) ? Union{Array,Core.GenericMemory} : Array

# Visits every object reachable from `root` until `visit` returns true. A
# `WeakRef`'s value is not read: in a defective copy that read is a use of
# freed memory.
function walk(visit, root)
    seen = IdDict{Any,Nothing}()
    stack = Any[root]
    while !isempty(stack)
        x = pop!(stack)
        (isbits(x) || x isa OPAQUE) && continue
        haskey(seen, x) && continue
        seen[x] = nothing
        visit(x) && return true
        x isa WeakRef && continue
        if x isa Entries
            for i in eachindex(x)
                isassigned(x, i) && push!(stack, x[i])
            end
        else
            for f in 1:nfields(x)
                isdefined(x, f) && push!(stack, getfield(x, f))
            end
        end
    end
    false
end
function weak_refs(root)
    found = WeakRef[]
    walk(x -> (x isa WeakRef && push!(found, x); false), root)
    found
end
strongly_holds(root, target) = walk(x -> x === target, root)

@testset "the walk finds what a container holds" begin
    held = Ref{Any}([1.0])
    for container in (Any[held], Dict{Any,Any}(:a => held), IdDict{Any,Any}(:a => held))
        @test strongly_holds(container, held)
        @test !strongly_holds(container, Ref{Any}([1.0]))
    end
end

# Whether the collector cleared `r`, read without dereferencing what it names.
function cleared(r::WeakRef)
    GC.@preserve r begin
        unsafe_load(Ptr{Ptr{Cvoid}}(pointer_from_objref(r))) ==
            ccall(:jl_value_ptr, Ptr{Cvoid}, (Any,), nothing)
    end
end

# Copies `root`, sharing `shared`, and lists the copy's weak references whose
# values nothing in the copy or in `roots` holds strongly. The copying
# dictionary keeps every copied object alive until the list is made, so none
# has been collected yet; it is built here so no caller's frame retains it.
@noinline function copy_and_unheld(root, shared, roots...)
    # A collection before the list is made would clear the references it looks for.
    collects = GC.enable(false)
    try
        copied = Base.deepcopy_internal(root, IdDict{Any,Any}(shared => shared))
        unheld = [r for r in weak_refs(copied)
                  if r.value !== nothing && !any(x -> strongly_holds(x, r.value), (copied, roots...))]
        copied, unheld
    finally
        GC.enable(collects)
    end
end

collect_all() = for _ in 1:4; GC.gc(true); end

@testset "a copied graph's weak binding references are ones the collector clears" begin
    # The graph keeps each binding's value, under a weak reference to the
    # binding's owner (ReactiveKernelsPPL's `_with_query_data`). A per-worker
    # copy that shares the binding (BRM's `copy_laplace` maps its backend to
    # itself) copies that table, and the owner its entry names becomes a copy
    # only that reference reaches. `deepcopy` made that reference one the
    # collector neither registers nor clears, so the copy pointed into freed
    # memory and a copy of the copy segfaulted (snag
    # `deep-copy-the-pr-be6c686e`).
    kernel = prepare(copied_model)
    graph = kernel.plan.graph
    backend = SharedBinding(RK._GraphBindingOwner())
    cache = RK._graph_binding_cache(() -> Dict{Any,Any}(:payload => [1.0, 2.0]),
                                    graph, backend.owner)
    copied, unheld = copy_and_unheld((; kernel, backend), backend, kernel)
    @test copied.backend === backend
    @test copied.kernel.plan.graph !== graph
    # The case this test exists for: a copied reference names a copy nothing holds.
    @test !isempty(unheld)
    collect_all()
    ok = all(cleared, unheld)
    @test ok
    # A reference the collector did not clear points into freed memory, and
    # copying the copy would read it: report that failure rather than crash.
    if ok
        again, unheld_again = copy_and_unheld(copied, backend, kernel)
        collect_all()
        @test all(cleared, unheld_again)
        @test again.kernel(2.0, 3.0) == 8.0
    end
    @test copied.kernel(2.0, 3.0) == 8.0
    @test RK._graph_binding_cache(() -> error("rebuilt"), graph, backend.owner) === cache
    # A copied table's keys name owners by identity, which a copy does not
    # keep. Its first lookup takes it afresh, as after deserialization.
    copied_graph = copied.kernel.plan.graph
    fresh = RK._graph_binding_cache(() -> Dict{Any,Any}(), copied_graph, backend.owner)
    @test fresh !== cache && isempty(fresh)
    @test RK._graph_binding_cache(() -> error("rebuilt"), copied_graph, backend.owner) === fresh
    owner = deepcopy(backend.owner)
    @test owner !== backend.owner && isempty(owner.entries)
    @test RK._graph_binding_cache(() -> Dict{Any,Any}(), graph, owner) !== cache
end

@testset "a graph copied with its binding still holds the binding's copied value" begin
    # A binding may name the graph's value for it only weakly. Copied together,
    # the copied graph keeps the copied value alive, as the original does.
    kernel = prepare(copied_model)
    graph = kernel.plan.graph
    binding = CopiedBinding(RK._GraphBindingOwner(), WeakKeyDict{RK.Graph,WeakRef}())
    value = RK._graph_binding_cache(() -> Dict{Any,Any}(:payload => [1.0, 2.0]),
                                    graph, binding.owner)
    binding.graphs[graph] = WeakRef(value)
    stackdict = IdDict{Any,Any}()
    copied = Base.deepcopy_internal((; kernel, binding), stackdict)
    copied_value = stackdict[value]
    @test copied_value !== value && copied_value == value
    @test strongly_holds(copied.kernel, copied_value)
    @test copied.binding.owner !== binding.owner && isempty(copied.binding.owner.entries)
end

end
