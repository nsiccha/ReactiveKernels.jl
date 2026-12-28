# `vec(reshape(v, n, k...))` of a vector `v`, at a cell's rows.
#
# A cell reads `vec(x)` at positions through the rows of `x` they lie in, each
# row with every trailing entry (`_cell_vec_rows`), and row `r` of a reshape
# holds one position per trailing coordinate (`_cell_reshape_rows`). Composed,
# one position of `vec(reshape(v, n, k))` read all `k` entries of its row.
# RKPPL declares a matrix parameter as such a reshape of its packed block, so a
# cell reading `vec(eta)[index]` (BRM's `cdar` state frame) read every week of
# its series, where each of its entries reads one: a factor term read its whole
# series, and its cost grew with the series' length (snag
# `observed-scan-en-20041955`). The positions of `vec(reshape(v, dims...))` are
# `v`'s own. So where cells are lowered, such a `vec` reads `v` directly
# (`_cell_vec_reshapes`): a checked alias of `v` whose validator makes the
# reshape's checks from `v`'s axes, as `_cell_checked_form` does for a package's
# checked alias. The reshape stays for its other readers. Called whole, the
# rewritten recipe computes the authored value.

"""
    _cell_vec_of_reshape(v, dims...)

`vec(reshape(v, dims...))`. Of a vector `v`, position `u` is position `u` of `v`.
"""
_cell_vec_of_reshape(v, dims...) = vec(reshape(v, dims...))

# The checks `vec(reshape(v, dims...))` makes, from the type and full axes of `v`
# (the validator of a `:checked` form, `_cell_checked_form`): the same reshape of
# an index map of those axes, which throws as the reshape of `v` does.
function _cell_vec_of_reshape_check(::Type, axes::Tuple, dims...)
    reshape(LinearIndices(axes), dims...)
    return nothing
end

# The rows of `_cell_vec_of_reshape(v, dims...)` are the rows of `v`; its dimensions
# are read whole, by the validator.
function _cell_vec_reshape_form(r::Recipe)
    n = length(r.inputs)
    roles = fill(:whole, n)
    roles[1] = :leaf
    indices = Vector{Int}[Int[] for _ in 1:n]
    _CellForm(:checked, roles, zeros(Int, n), [1], 0, indices, Any[],
        _cell_direct_reads(indices),
        (; validator = GlobalRef(@__MODULE__, :_cell_vec_of_reshape_check),
           others = collect(2:n)))
end

# `p` with every `vec(x)` whose `x` is a reshape `reshape(v, dims...)` of a vector
# `v` reading `v` instead: `_cell_vec_of_reshape(v, dims...)`. Integer literal
# dimensions become bound constants. A reshape no other recipe reads, and no
# caller wants, is dropped. Runs only where cells are lowered, after outlining
# (`_cell_outlined_pushdowns`), which exposes a `vec` written inside a larger
# expression (`sigma .* vec(eta)[index]`) as a recipe of its own.
function _cell_vec_reshapes(p::Plan; argument_types = nothing, outlined = Set{Int}(),
                            known::IdDict{Recipe,Any} = IdDict{Recipe,Any}())
    old = p.graph
    cidof(v) = canon_id(old, v.id)
    fixed = Set(cidof(v) for v in p.have)
    producers = Dict{ValueId,Vector{Recipe}}()
    for r in p.recipes, o in r.outputs
        push!(get!(producers, cidof(o), Recipe[]), r)
    end
    # Forms of type-dependent shapes (`vec`) are found while typing the plan.
    types = nothing
    # The reshape `x` is read through, its source and its dimensions' parts.
    function through(r)
        length(r.inputs) == 1 && length(r.outputs) == 1 && !r.effectful || return nothing
        cid = cidof(only(r.inputs))
        cid in fixed && return nothing
        candidates = get(producers, cid, Recipe[])
        length(candidates) == 1 || return nothing
        q = only(candidates)
        q.effectful && return nothing
        fq = get!(() -> _cell_form(q; outlined = q.id in outlined), known, q)
        fq isa _CellForm && fq.kind === :reshape || return nothing
        types === nothing && (types = _cell_value_types(p; argument_types, outlined, known))
        f = get(known, r, nothing)
        f isa _CellForm && f.kind === :vec || return nothing
        v = q.inputs[only(fq.leaves)]
        get(types, cidof(v), Any) <: AbstractVector || return nothing
        (q, v, fq.literal)
    end
    found = Dict{Int,Any}()
    for r in p.recipes
        t = through(r)
        t === nothing || (found[r.id] = t)
    end
    isempty(found) && return p
    g = Graph(copy(old.values), copy(old.recipes), copy(old.producers),
              copy(old.aliases), old.version, nothing, copy(old.checks))
    next_id = minimum((r.id for r in p.recipes); init = 0) - 1
    rewritten = Recipe[]
    for r in p.recipes
        t = get(found, r.id, nothing)
        if t === nothing
            push!(rewritten, r)
            continue
        end
        q, v, parts = t
        dims = _runtime_map(enumerate(parts)) do (k, part)
            part isa _CellInputLiteral && return q.inputs[part.input]
            value = value!(g, Symbol(only(r.outputs).name, :_dim, k), Int)
            push!(rewritten, Recipe(next_id, (), (value,), _BoundConstant(part), 0.0,
                                    nothing, false, part))
            next_id -= 1
            value
        end
        push!(rewritten, Recipe(r.id, (v, dims...), r.outputs, _cell_vec_of_reshape,
                                r.cost, nothing, false, r.source))
    end
    # A reshape read only by the `vec`s rewritten above is no longer computed.
    wanted = Set(cidof(v) for v in p.want)
    read = Set(cidof(v) for r in rewritten for v in r.inputs)
    recipes = Recipe[r for r in rewritten if !(any(t -> t[1] === r, values(found)) &&
        all(o -> !(cidof(o) in read) && !(cidof(o) in wanted), r.outputs))]
    template = Plan(g, p.have, p.want, p.recipes, p.producer, p.cost, p.candidates)
    _partial_subplan(template, p.have, p.want, recipes)
end
