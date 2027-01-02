# One name, one computation, across the kernels that `merge` and `compose` join.
#
# A kernel body refuses to assign a name twice: a second computation of a value
# is declared with `@recipe`. `merge` joins the same names of several kernels,
# so it asks the same of them (`_kernel_check_definitions`), and `replace` names
# the values whose earlier computation is cut (`_kernel_replacements`). Both read
# how each value was defined, which a graph records in `definitions` (core.jl).

# --- the record -------------------------------------------------------------

# `follower` was assigned from `source` and is an alias of it: `z = y`, a called
# kernel's formal, or a name given to its result. Under a conversion recipe the
# two are separate values and the recipe says it all.
function _kernel_follow!(graph::Graph, follower::Value, source::Value)
    follower.id == source.id && return graph
    canon_id(graph, follower.id) == canon_id(graph, source.id) &&
        get!(graph.definitions.links, follower.id, source.id)
    graph
end

function _kernel_assign_alias!(graph::Graph, to::Value, from::Value, @nospecialize(op), cost,
                               @nospecialize(source))
    _kernel_alias!(graph, to, from, op, cost, source)
    _kernel_follow!(graph, to, from)
end

function _kernel_assigned!(graph::Graph, ports::Dict{Symbol,Value}, @nospecialize(names::Tuple))
    for name in names
        push!(graph.definitions.assigned, ports[name::Symbol].id)
    end
    graph
end

# Copy the record of `source` onto the values `mapped` clones. `hidden` values
# belong to a called kernel. No later `replace` can name one, so a join there
# is a plain alias of the value it joined. `placed` gives the clone's id of each
# recipe where they differ.
function _kernel_clone_definitions!(graph::Graph, mapped::Dict{ValueId,Value}, source::Graph;
                                    hidden::Bool = false, placed = eachindex(source.recipes),
                                    cut = ())
    links = graph.definitions.links
    record = source.definitions
    hidden || union!(graph.definitions.assigned, (mapped[id].id for id in record.assigned))
    clone(v) = mapped[v.id]
    link!(from, to) = from == to || get!(links, from, to)
    for (id, from) in record.links
        id in cut || link!(mapped[id].id, mapped[from].id)
    end
    isempty(cut) || return graph    # a rebuild records its joins itself
    for join in record.joins
        r = join.recipe
        if hidden
            foreach((new, old) -> link!(clone(new).id, clone(old).id), r.outputs, join.into)
        else
            push!(graph.definitions.joins, _Joined(
                Recipe(maximum(view(placed, 1:r.id); init = 0), map(clone, r.inputs),
                       map(clone, r.outputs), r.op, r.cost, r.cse_key, r.effectful, r.source),
                map(clone, join.into)))
        end
    end
    graph
end

# --- replacing a value --------------------------------------------------------

# Whether `recipe` is the reverse of an earlier recipe of `graph`: it computes
# what that one reads from what that one computes (inverse_edges.jl). `joined`
# recipes carry the number of recipes before them as their id.
function _kernel_reverse_edge(graph::Graph, recipe::Recipe, joined::Bool = false)
    length(recipe.inputs) == 1 || return false
    made = ValueId[canon_id(graph, v.id) for v in recipe.outputs]
    any(producers_of(graph, only(recipe.inputs).id)) do i
        i < recipe.id + joined &&
            any(v -> canon_id(graph, v.id) in made, graph.recipes[i].inputs)
    end
end

# The recipes that compute port `name` of `spec`, reverse edges aside.
function _kernel_definers(spec::KernelSpec, name::Symbol)
    graph = getfield(spec, :graph)
    filter(i -> !_kernel_reverse_edge(graph, graph.recipes[i]),
           producers_of(graph, getfield(spec, :ports)[name].id))
end

# Whether `spec` computes port `name`, or assigns it from another value.
function _kernel_computes(spec::KernelSpec, name::Symbol)
    ports = getfield(spec, :ports)
    haskey(ports, name) || return false
    !isempty(_kernel_definers(spec, name)) ||
        haskey(getfield(spec, :graph).definitions.links, ports[name].id)
end

# For each kernel, the ids of the values whose computation it gives up: of the
# kernels that compute a name in `names`, the last one keeps it.
function _kernel_replacements(@nospecialize(specs::Tuple), names::Vector{Symbol})
    cuts = Set{ValueId}[Set{ValueId}() for _ in specs]
    for name in names
        computing = Int[]
        for p in eachindex(specs)
            _kernel_computes(specs[p]::KernelSpec, name) && push!(computing, p)
        end
        length(computing) > 1 || throw(ArgumentError(string(
            "cannot replace `", name, "`: ",
            isempty(computing) ? "none of the merged kernels computes it" :
                string("only the ", _ordinal(only(computing)), " kernel computes it"),
            ". `replace` names a value that an earlier kernel computes and a later one computes anew.")))
        for p in computing[1:end-1]
            port = getfield(specs[p]::KernelSpec, :ports)[name]
            push!(cuts[p], port.id)
            union!(cuts[p], _kernel_input_assignments(getfield(specs[p]::KernelSpec, :graph), port))
        end
    end
    cuts
end

_ordinal(n::Int) = n <= 3 ? ("first", "second", "third")[n] : string(n, "th")

# The aliases of `spec` that still hold once the values `cut` are computed
# elsewhere: each value that was assigned from another. A join is not one of
# them, since its two computations may now read different values;
# `_kernel_rebuild_recipes!` adds both again and joins them where they agree.
function _kernel_kept_aliases(spec::KernelSpec, cut::Set{ValueId})
    graph = getfield(spec, :graph)
    links = graph.definitions.links
    kept = Tuple{ValueId,ValueId}[(id, from) for (id, from) in links if !(id in cut)]
    # An alias without a record, from code that copied the graph without it.
    root = Dict{ValueId,ValueId}()
    find(id) = (while haskey(root, id); id = root[id]; end; id)
    unite(u, v) = (a = find(u); b = find(v); a == b || (root[a] = b))
    foreach(((id, from),) -> unite(id, from), links)
    for join in graph.definitions.joins
        foreach((new, old) -> unite(new.id, old.id), join.recipe.outputs, join.into)
    end
    replaced = Set{ValueId}(canon_id(graph, id) for id in cut)
    for id in keys(graph.aliases)
        canonical = canon_id(graph, id)
        find(id) == find(canonical) && continue
        canonical in replaced && throw(ArgumentError(string(
            "cannot replace `", only(name for (name, v) in getfield(spec, :ports)
                                     if v.id in cut && canon_id(graph, v.id) == canonical),
            "`: this kernel was rewritten after it was defined and no longer records which ",
            "values were assigned from it. Merge the kernel as it was defined.")))
        push!(kept, (id, canonical))
    end
    sort!(kept)
end

# Add the recipes of `spec` again without its computation of the values in
# `old`, which maps each to a hidden value that takes the old result. A reader
# of the name then reads the name's new computation. The rest keeps its own
# inputs: what a called kernel derives from its own result, and an equal
# computation under another name.
function _kernel_rebuild_recipes!(graph::Graph, mapped::Dict{ValueId,Value}, spec::KernelSpec,
                                  keyed, old::Dict{ValueId,Value})
    source = getfield(spec, :graph)
    joins = source.definitions.joins
    is_old(v) = haskey(old, v.id)
    # In the order they were added: a join follows the recipes it was added after.
    entries = [[(r, false) for r in source.recipes]; [(join.recipe, true) for join in joins]]
    sort!(entries; by = ((r, joined),) -> (r.id, joined), alg = MergeSort)
    # An old result that another name still shares.
    shared = Set{ValueId}(u.id for join in joins for (v, u) in zip(join.recipe.outputs, join.into)
                          if !is_old(v))
    placed = zeros(Int, length(source.recipes))
    splice_key = _SpliceKeys(graph, mapped, source)
    for (r, joined) in entries
        outs = r.outputs
        if any(is_old, r.inputs) || any(is_old, outs)
            if _kernel_reverse_edge(source, r, joined)
                # `x = exp(y)` came with the old `y = log(x)` and goes with it.
                # `y = total / 2` came with `total = 2y`, which still holds.
                any(is_old, r.inputs) && continue
            elseif any(is_old, outs)
                all(v -> is_old(v) && !(v.id in shared), outs) && continue
                outs = map(v -> is_old(v) ? old[v.id] : v, outs)
            end
        end
        added = _add_recipe!(graph, map(v -> mapped[v.id], r.inputs),
            map((v, o) -> v === o ? mapped[v.id] : v, outs, r.outputs), r.op, r.cost,
            splice_key(r), r.effectful, r.source, keyed)
        joined || (placed[r.id] = added.id)
    end
    placed
end

# --- the check ------------------------------------------------------------------

# Refuse a name that two of the kernels assign from different computations. In
# the merged graph the second would be an alternative producer of the first: the
# planner keeps the cheaper one, or the first of two equally cheap ones, so one
# kernel's statement would be ignored without a word. `placed` maps each kernel's
# recipes to the merged graph's, where equal computations are already one.
function _kernel_check_definitions(graph::Graph, @nospecialize(specs::Tuple), placed, replaced)
    first_at = Dict{Symbol,Int}()
    clashes = Tuple{Symbol,Int,Int}[]
    for p in eachindex(specs)
        spec = specs[p]::KernelSpec
        assigned = getfield(spec, :graph).definitions.assigned
        for name in getfield(spec, :port_order)
            getfield(spec, :ports)[name].id in assigned || continue
            q = get!(first_at, name, p)
            q == p || name in replaced || _kernel_same_definition(
                graph, specs[q]::KernelSpec, placed[q], spec, placed[p], name) ||
                push!(clashes, (name, q, p))
        end
    end
    isempty(clashes) && return nothing
    shown(name) = name === _KERNEL_RETURN_PORT ? "the unnamed result" : string("`", name, "`")
    lines = _vector(String, clashes) do (name, q, p)
        one, other = _kernel_definition_text(specs[q], name), _kernel_definition_text(specs[p], name)
        note = ""
        if one == other
            # Two statements that read the same with their dotted operators written
            # by hand. Show the calls as they are recorded, which tells them apart.
            recorded = (_kernel_definition_text(specs[q], name, false),
                        _kernel_definition_text(specs[p], name, false))
            if recorded[1] != recorded[2]
                (one, other), note = recorded, _DOTTED_CALL_NOTE
            end
        end
        _text_of(shown(name), " is ", one, " in the ", _ordinal(q), " kernel and ", other,
               " in the ", _ordinal(p), note)
    end
    names = unique(first.(clashes))
    throw(ArgumentError(string(
        "cannot merge kernels that compute one value differently: ", _join_text(lines, "; "),
        ". The merged kernel would use one of them and ignore the other. Give one its own name ",
        "(`ReactiveKernels.rename`), use the later one with `replace = (",
        _join_text(_vector(_repr_of, String, names), ", "), length(names) == 1 ? ",)`" : ")`",
        ", or declare one with `@recipe` as another way to compute the same value.")))
end

function _kernel_same_definition(graph::Graph, a::KernelSpec, in_a, b::KernelSpec, in_b, name::Symbol)
    left = Int[in_a[i] for i in _kernel_definers(a, name)]
    right = Int[in_b[i] for i in _kernel_definers(b, name)]
    if isempty(left) || isempty(right)
        # An alias of an input: the same one, or one that the other kernel computes.
        return !isdisjoint(_kernel_other_names(a, name), _kernel_other_names(b, name))
    end
    any(i == j || _kernel_same_recipe(graph, graph.recipes[i], graph.recipes[j])
        for i in left, j in right)
end

function _kernel_other_names(spec::KernelSpec, name::Symbol)
    graph, ports = getfield(spec, :graph), getfield(spec, :ports)
    id = canon_id(graph, ports[name].id)
    Symbol[other for (other, v) in ports if other !== name && canon_id(graph, v.id) == id]
end

# `dots` says whether a dotted call of an operator is shown as the operator
# written by hand (`_display_expr`). Without it the calls are shown as they are
# recorded, in the one spelling that the comparison reads (`_kernel_one_spelling`):
# a call of an operator with two operands reads `a .+ b` in both kernels, so only
# what the comparison tells apart stands out.
function _kernel_definition_text(spec::KernelSpec, name::Symbol, dots::Bool = true)
    graph = getfield(spec, :graph)
    definers = _kernel_definers(spec, name)
    source = isempty(definers) ? _NO_KERNEL_SOURCE : graph.recipes[first(definers)].source
    source === _NO_KERNEL_SOURCE || return string("`",
        _display_expr(dots ? source : _kernel_one_spelling(source), dots), "`")
    others = sort!(_kernel_other_names(spec, name))
    isempty(others) ? "computed" : string("`", first(others), "`")
end

const _DOTTED_CALL_NOTE = string(
    " (`@.` writes `a + b + c` as `(+).(a, b, c)`, one call of `+` with three operands; ",
    "`a .+ b .+ c` calls it twice)")

# Two spellings of one statement. `@.` writes `a + b` as `(+).(a, b)`, a call of
# `+` with a dot, and by hand it is `a .+ b`. Julia lowers both to the same code,
# so the comparison reads them as one. An operator with more operands stays as it
# is: `(+).(a, b, c)` calls `+` once with three operands, `a .+ b .+ c` calls it
# twice, and a type may define the two differently. So does everything inside a
# quote or another macro's call, where the expression is a value that a program
# can tell apart.
_kernel_one_spelling(x) = x
function _kernel_one_spelling(ex::Expr)
    ex.head in (:quote, :inert, :macrocall) && return ex
    args = Any[_kernel_one_spelling(arg) for arg in ex.args]
    if ex.head === :. && length(args) == 2 && args[2] isa Expr && args[2].head === :tuple &&
            length(args[2].args) == 2
        dotted = _dotted_operator(args[1], args[2].args)
        dotted === nothing || return Expr(:call, dotted, args[2].args...)
    end
    Expr(ex.head, args...)
end

_kernel_same_source(a, b) =
    _same_code(_kernel_one_spelling(without_line_numbers(a)), _kernel_one_spelling(without_line_numbers(b)))

# Whether two recipes of one graph that structural CSE keeps apart are written
# the same: equal source in one module, over equal captured values and equal
# inputs. CSE has to be certain that both always give the same value, and a
# formula or a call through a global that may change is not certain. The check
# asks only whether the two kernels say the same.
function _kernel_same_recipe(graph::Graph, a::Recipe, b::Recipe)
    length(a.inputs) == length(b.inputs) && length(a.outputs) == length(b.outputs) &&
        _kernel_same_source(a.source, b.source) &&
        _kernel_same_operation(a.op, b.op) &&
        all(_kernel_same_value(graph, u, v) for (u, v) in zip(a.inputs, b.inputs))
end

# A value inside a called kernel has no shared name; compare what computes it.
function _kernel_same_value(graph::Graph, u::Value, v::Value)
    canon_id(graph, u.id) == canon_id(graph, v.id) && return true
    left, right = producers_of(graph, u.id), producers_of(graph, v.id)
    length(left) == length(right) == 1 && only(left) != only(right) &&
        _kernel_same_recipe(graph, graph.recipes[only(left)], graph.recipes[only(right)])
end

Base.@nospecializeinfer function _kernel_same_operation(@nospecialize(a), @nospecialize(b))
    a === b && return true
    if a isa _KernelSourceOp && b isa _KernelSourceOp
        return getfield(a, :mod) === getfield(b, :mod) && _kernel_same_captures(
            _kernel_provenance_captures(a), _kernel_provenance_captures(b))
    elseif a isa _AuthoredPlateOp && b isa _AuthoredPlateOp ||
           a isa _AuthoredScanOp && b isa _AuthoredScanOp
        return typeof(a).parameters[2:end] == typeof(b).parameters[2:end] &&
            _kernel_same_cell(getfield(getfield(a, :kernel), :plan),
                              getfield(getfield(b, :kernel), :plan))
    end
    # Not `isequal`, which would ask an author's `==` whether two callables are one.
    # A type can equal another that is not the same object.
    a isa Type && b isa Type && a == b
end

# The values two closures captured. A native closure is its own record: its
# type differs between two definitions, its fields are the captures.
Base.@nospecializeinfer function _kernel_same_captures(@nospecialize(a), @nospecialize(b))
    a === b && return true
    a isa Function && b isa Function && nfields(a) == nfields(b) &&
        all(getfield(a, i) === getfield(b, i) for i in 1:nfields(a))
end

# The cells of two plates or scans: the same recipes over corresponding values.
function _kernel_same_cell(a::Plan, b::Plan)
    length(a.recipes) == length(b.recipes) && length(a.have) == length(b.have) || return false
    partner = Dict{ValueId,ValueId}(u.id => v.id for (u, v) in zip(a.have, b.have))
    for (r, s) in zip(a.recipes, b.recipes)
        length(r.inputs) == length(s.inputs) && length(r.outputs) == length(s.outputs) &&
            _kernel_same_source(r.source, s.source) &&
            _kernel_same_operation(r.op, s.op) &&
            all(get(partner, u.id, nothing) == v.id for (u, v) in zip(r.inputs, s.inputs)) ||
            return false
        for (u, v) in zip(r.outputs, s.outputs)
            partner[u.id] = v.id
        end
    end
    true
end
