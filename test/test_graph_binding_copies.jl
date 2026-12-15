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

# Every `WeakRef` reachable from `root`, by path. A reference's value is not
# read: in a defective copy that read is the use of freed memory.
function weak_paths(root)
    found = String[]
    seen = IdDict{Any,Nothing}()
    stack = Any[(root, "root")]
    while !isempty(stack)
        x, path = pop!(stack)
        isbits(x) && continue
        x isa Union{Symbol,String,Module,Method,Core.MethodInstance,DataType,Union,
                    UnionAll,Task,GlobalRef} && continue
        haskey(seen, x) && continue
        seen[x] = nothing
        x isa WeakRef && (push!(found, path); continue)
        if x isa Array
            for i in eachindex(x)
                isassigned(x, i) && push!(stack, (x[i], "$path[$i]"))
            end
        else
            for i in 1:nfields(x)
                isdefined(x, i) &&
                    push!(stack, (getfield(x, i), "$path.$(fieldname(typeof(x), i))"))
            end
        end
    end
    found
end

@testset "a deep copy holds none of its graph's weak binding references" begin
    # Bound data registers a cache on the graph of each kernel it queries
    # (ReactiveKernelsPPL's `_with_query_data`). A per-worker copy that shares
    # the binding (BRM's `copy_laplace` maps its backend to itself) used to copy
    # that table. `deepcopy` makes a `WeakRef` the collector neither traces nor
    # clears, so the copied owner it named was freed while the copy still
    # pointed at it, and a copy of the copy segfaulted (snag
    # `deep-copy-the-pr-be6c686e`).
    kernel = prepare(copied_model)
    graph = kernel.plan.graph
    backend = SharedBinding(RK._GraphBindingOwner())
    cache = RK._graph_binding_cache(() -> Dict{Any,Any}(:payload => [1.0, 2.0]),
                                    graph, backend.owner)
    @test !isempty(weak_paths(kernel))
    copied = Base.deepcopy_internal((; kernel, backend), IdDict{Any,Any}(backend => backend))
    @test copied.backend === backend
    @test copied.kernel.plan.graph !== graph
    @test isempty(weak_paths(copied.kernel))
    @test isempty(copied.kernel.plan.graph.preparations.bindings.entries)
    GC.gc(true)
    again = deepcopy(copied)
    @test isempty(weak_paths(again))
    @test Base.invokelatest(again.kernel, 2.0, 3.0) ==
          Base.invokelatest(kernel, 2.0, 3.0) == 8.0
    # The original keeps its cache. A copied graph makes its own on first lookup.
    @test RK._graph_binding_cache(() -> error("rebuilt"), graph, backend.owner) === cache
    copied_graph = copied.kernel.plan.graph
    fresh = RK._graph_binding_cache(() -> Dict{Any,Any}(), copied_graph, backend.owner)
    @test fresh !== cache && isempty(fresh)
    @test RK._graph_binding_cache(() -> error("rebuilt"), copied_graph, backend.owner) === fresh
    # A copied owner is a new owner: it shares no cache with the original.
    owner = deepcopy(backend.owner)
    @test owner !== backend.owner && isempty(owner.entries)
    own = RK._graph_binding_cache(() -> Dict{Any,Any}(:own => 1), graph, owner)
    @test own !== cache && own[:own] == 1
end

end
