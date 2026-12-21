# Test bridge to BRM's research exporter. It owns the distribution, support
# and coordinate rules. Only the deterministic predictor is emitted from RK.
import ReactiveKernels as RK, ReactiveKernelsPPL as P
import JSON
using Test
include("FlatKernels.jl")
include("fixtures.jl")
include(abspath(ENV["RKPPL_FLATPPL"]))
const F = RKPPLFlatPPL

# The external exporter uses concrete lengths. Parameterize its vector
# declarations for this experiment so the same source accepts a new binding.
function external_sizes!(p)
    sizes = Dict{String,Int}()
    function resize(s, key)
        suffix = ", $(sizes[key]))"
        @assert endswith(s, suffix)
        chopsuffix(s, suffix) * ", $key)"
    end
    for (j, (id, domain)) in enumerate(p.inputs)
        x = p.data[id]
        x isa Vector || continue
        key = "len_$id"
        sizes[key] = length(x)
        p.inputs[j] = id => resize(domain, key)
    end
    for e in p.layout.entries
        isempty(e.dims) && continue
        id = p.names[e.name]
        j = only(findall(pair -> first(pair) == id, p.latent))
        key = "len_$id"
        sizes[key] = only(e.dims)
        i = only(findall(s -> startswith(s, "$id ~ iid("), p.statements))
        p.latent[j] = id => resize(last(p.latent[j]), key)
        p.statements[i] = resize(p.statements[i], key)
    end
    sizes
end

# A fused affine recipe can refer to an identity block of the packed
# vector directly. Build this port in layout order without enumerating
# the array coordinates or substituting a transformed value.
function predictor_plan(spec, layout, ports, query)
    cut() = RK.plan(spec; have=Tuple(sort!(collect(keys(ports)))), want=:mu)
    try
        return cut()
    catch err
        err isa RK.PlanningError && all(e -> e.transform === :identity, layout.entries) ||
            rethrow()
    end
    entries = sort(layout.entries; by=e -> e.offset)
    function pack(args)
        pieces = [isempty(e.dims) ? "[$(args[e.name])]" : string(args[e.name]) for e in entries]
        "cat($(join(pieces, ", ")))"
    end
    ports[:unconstrained] = FlatKernels.Term(pack(ports), Float64, layout.total)
    query[:unconstrained] = pack(query)
    cut()
end

function program(built, plan)
    spec = P.export_spec(built, plan)
    p = F.Program(plan, built.layout)
    # Give the draws identifiers in reverse layout order. A positional
    # comparison that ignores the saved coordinate map must be detectable.
    for e in reverse(built.layout.entries)
        F.identifier(p, e.name)
    end
    draws = [s for s in plan.draw_source.model.args if Meta.isexpr(s, :call, 3) &&
             first(s.args) in (:~, Symbol(".~"))]
    @assert length(draws) == length(built.layout.entries) + 1
    foreach(st -> F.emit!(p, st), draws[1:end-1])
    ports = Dict{Symbol,FlatKernels.Term}()
    query = Dict{Symbol,String}()
    for e in built.layout.entries
        val = p.values[e.name]
        n = isempty(val.dims) ? nothing : only(val.dims)
        ports[e.name] = FlatKernels.Term(val.code, Float64, n)
        query[e.name] = "point.$val"
    end
    for name in (:x, :g)
        haskey(plan.columns, name) || continue
        ports[name] = FlatKernels.input(F.value(p, name).code, plan.columns[name])
        query[name] = ports[name].code
    end
    cut = predictor_plan(spec, built.layout, ports, query)
    kernel = FlatKernels.emit(cut, ports)
    for (id, value) in kernel.constants
        push!(p.inputs, id => "reals")
        p.data[id] = value
    end
    append!(p.statements, kernel.definitions)
    id = F.identifier(p, :mu)
    push!(p.statements, "$id = $(kernel.call)")
    p.values[:mu] = F.Value(id, (kernel.result.n,))
    F.emit!(p, last(draws))
    @assert length(p.observed) == 1 && isempty(p.logweights) && isempty(p.factors)
    @assert length(p.coordinates) == built.layout.total
    sizes = external_sizes!(p)
    expected = [query[v.name] for v in cut.have]
    source = """
    flatppl_compat = "0.1"
    $(join(("$k = external(posintegers)" for k in sort!(collect(keys(sizes)))), "\n"))
    bound = load_data("data.json", cartprod($(F.record(p.inputs))))
    $(join(p.statements, "\n"))
    joint = lawof(record($(F.record(p.joint))))
    posterior = restrict(joint, record($(F.record(p.observed))))
    point = elementof(cartprod($(F.record(p.latent))))
    expected = $(kernel.name)($(join(expected, ", ")))
    inputs = point
    outputs = logdensityof(posterior, point)
    """
    (; source, data=p.data, meta=(; sizes, p.coordinates), cut, kernel)
end

function export_cases(root)
    dest = mkdir(joinpath(root, "models"))
    previous = Dict{Symbol,String}()
    for case in cases()
        println("Export ", case.name)
        built, plan = fixture(case.kind, case.n; case.options...)
        model = program(built, plan)
        @test get!(previous, case.kind, model.source) == model.source
        if case.kind in (:plate, :scan)
            @test any(r -> r.kind === case.kind, RK.recipe_inventory(model.cut))
        end
        if case.kind === :scan
            @test count("scan(", model.source) == 1
        elseif case.kind === :captured
            @test last(only(model.kernel.constants)) == get(case.options, :offset, 0.15)
        end
        dir = mkdir(joinpath(dest, case.name))
        src = joinpath(dir, "main.flatppl")
        write(src, model.source)
        write(joinpath(dir, "data.json"), JSON.json(model.data))
        write(joinpath(dir, "map.json"), JSON.json(model.meta))
        ir = joinpath(root, case.name * ".flatpir")
        run(`$(ENV["FLATPPL"]) infer $src $ir`)
        @test filesize(ir) > 0
    end
    # One row means zero iterations. This version of FlatPPL requires a
    # positive scan length. Avoid silently returning a specialized model.
    @test_throws "empty scan or plate range" program(fixture(:scan, 1)...)
end

if abspath(PROGRAM_FILE) == @__FILE__
    include("guards.jl")
    @testset "FlatPPL export" export_cases(mkpath(only(ARGS)))
end
