using ReactiveKernels, Test

function _shared_getter_chain(depth)
    graph = Graph()
    values = [value!(graph, :source, Float64)]
    calls = zeros(Int, depth)
    for level in 1:depth
        previous = last(values)
        output = value!(graph, Symbol(:level_, level), Float64)
        add!(graph, (previous, previous) => output,
             (a,b) -> (calls[level] += 1; a+b))
        push!(values, output)
    end
    graph, values, calls
end

function _shared_getter_expr_nodes(node)
    node isa Expr || return 0
    count = 1
    for arg in node.args
        count += _shared_getter_expr_nodes(arg)
    end
    count
end

@testset "compiled getters share repeated ancestors" begin
    target_nodes, total_nodes = Int[], Int[]
    for depth in (2,4,8,16)
        graph, values, _ = _shared_getter_chain(depth)
        selected = ReactiveKernels.plan(graph; have=(first(values),), want=(last(values),))
        slots = ReactiveKernels._state_values(selected)
        index = Dict(ReactiveKernels.canon_id(graph,value.id)=>i for (i,value) in enumerate(slots))
        recipes = Dict(recipe.id=>i for (i,recipe) in enumerate(selected.recipes))
        counts = [_shared_getter_expr_nodes(ReactiveKernels._getter_ast(
            selected,index,recipes,ReactiveKernels.canon_id(graph,value.id))) for value in slots]
        push!(target_nodes,last(counts))
        push!(total_nodes,sum(counts))
    end
    # More shared ancestors must not be copied into each getter. Allow source
    # formatting changes while excluding the old exponential expression tree.
    @test maximum(target_nodes) <= 2minimum(target_nodes)
    @test last(total_nodes) <= 10first(total_nodes)
    println("SHARED_GETTER_EXPR_NODES depths=2,4,8,16 target=",target_nodes,
            " total=",total_nodes)

    graph, values, calls = _shared_getter_chain(8)
    program = prepare_reactive(graph; have=(first(values),), want=(last(values),), simplify=false)
    state = program(2.0)
    source = statevalue(program,first(values))
    midpoint = statevalue(program,values[5])
    output = statevalue(program,last(values))
    @test @inferred(get!(state,output)) == 512.0
    @test calls == ones(Int,8)
    @test get!(state,output) == 512.0
    @test calls == ones(Int,8)
    fresh = program(2.0)
    fill!(calls,0)
    freeze!(fresh,midpoint,10.0)
    @test get!(fresh,output) == 160.0
    @test calls == [0,0,0,0,1,1,1,1]
    set!(fresh,source,4.0)
    @test get!(fresh,output) == 160.0
    @test calls == [0,0,0,0,1,1,1,1]
    unfreeze!(fresh,midpoint)
    @test @inferred(get!(fresh,output)) == 1024.0
end

@testset "shared getters retain lazy multi-output and error order" begin
    graph = Graph()
    x, shared, spare, left, right, out =
        [value!(graph,name,Float64) for name in (:x,:shared,:spare,:left,:right,:out)]
    order = Symbol[]
    add!(graph,x=>(shared,spare),v -> begin
        push!(order,:split)
        v < 0 && throw(DomainError(v))
        (10v,3v)
    end)
    add!(graph,shared=>left,v -> (push!(order,:left);v+1))
    add!(graph,(shared,spare)=>right,(a,b) -> (push!(order,:right);a+b))
    add!(graph,(left,right)=>out,(a,b) -> (push!(order,:out);a+b))
    program = prepare_reactive(graph;have=(x,),want=(out,),simplify=false)
    hx, hs, ho = statevalue(program,x), statevalue(program,shared), statevalue(program,out)
    state = program(2.0)
    @test get!(state,ho) == 47.0
    @test order == [:split,:left,:right,:out]
    empty!(order)
    state = program(-1.0)
    freeze!(state,hs,50.0)
    @test_throws DomainError get!(state,ho)
    @test order == [:left,:split]
    set!(state,hx,2.0)
    empty!(order)
    @test get!(state,ho) == 107.0
    @test get!(state,hs) == 50.0
    @test order == [:split,:right,:out]
end

@testset "shared in-place getters retain one owned buffer" begin
    graph = Graph()
    x, doubled, quadrupled =
        [value!(graph,name,Vector{Float64}) for name in (:x,:doubled,:quadrupled)]
    add!(graph,(x,x)=>doubled,+)
    add!(graph,(doubled,doubled)=>quadrupled,+)
    calls = Ref(0)
    refill = (cache,op,a,b) -> (calls[] += 1; cache .= a .+ b)
    program = ReactiveKernels._prepare_reactive(graph; have=(x,), want=(quadrupled,),
        cache_apply=refill,is_mutating=recipe->true,simplify=false)
    state = program([1.0,2.0])
    hx, ho = statevalue(program,x), statevalue(program,quadrupled)
    first_result = get!(state,ho)
    @test first_result == [4.0,8.0]
    @test calls[] == 0
    set!(state,hx,[3.0,4.0])
    @test get!(state,ho) === first_result
    @test first_result == [12.0,16.0]
    @test calls[] == 2
    @test get!(state,ho) === first_result
    @test calls[] == 2
end
