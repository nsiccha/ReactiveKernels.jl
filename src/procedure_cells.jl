# The loop of a plate whose cells are vectors, in the arena: what a cell takes is given
# back before the next one, so that the vectors stand one after the other.

# The loop with that done, or `nothing` where it stays as it is. `convert` prepares an
# expression of the kernel for the arena. For a plate of numbers the calls below do
# nothing: only the type of what the loop fills says which plate it is.
function _cells_given_back(loop, types, convert)
    Meta.isexpr(loop, :for, 2) && Meta.isexpr(loop.args[1], :(=), 2) && _calls_plate_cells(loop.args[1].args[2]) || return nothing
    body = _flat_statements(loop.args[2])
    stores = findall(_unchecked_store, body)
    # Another array that is filled here has to be one that the cell makes itself.
    made = _assignments!(Dict{Symbol,Vector{Any}}(), loop.args[2])
    length(stores) == 1 && count(name -> !haskey(made, name), _stored_into!(Symbol[], loop.args[2])) == 1 || return nothing
    store = only(a for a in body[only(stores)].args if Meta.isexpr(a, :(=)))
    cells, value = store.args[1].args[1], store.args[2]
    value isa Symbol && !(get(types, cells, Any) <: Array{<:Number}) || return nothing
    carried = _carried_names(body, loop.args[1].args[1], only(stores), value)
    carried === nothing && return nothing
    top, kept = gensym(:cell_mark), gensym(:cell_kept)
    own(name) = GlobalRef(ProceduresDevice, name)
    part(k) = Expr(:call, GlobalRef(Core, :getfield), kept, k)
    held, after = Any[value], Any[Expr(:(=), value, part(1))]
    for (name, always) in carried
        # `always` is true for a cell that computes the value anew each time.
        push!(held, always === false ? name : Expr(:if, always, nothing, name))
        moved = Expr(:(=), name, part(length(held)))
        push!(after, always === false ? moved : Expr(:if, always, nothing, moved))
    end
    statements = Any[Expr(:(=), top, Expr(:call, own(:cell_mark), _ARENA, cells))]
    for (k, statement) in enumerate(body)
        if k == only(stores)
            # In a plate of numbers a name may have no value yet, so nothing reads it there.
            push!(statements, Expr(:if, Expr(:call, own(:gives_back), cells), Expr(:block,
                Expr(:(=), kept, Expr(:call, own(:cell_kept), _ARENA, top, Expr(:tuple, held...))), after...)))
            push!(statements, Expr(:call, own(:write_in!), cells, value, convert(store.args[1].args[2])))
        else
            push!(statements, convert(statement))
        end
    end
    Expr(:for, Expr(:(=), loop.args[1].args[1], convert(loop.args[1].args[2])), Expr(:block, statements...))
end
_calls_plate_cells(ex) = Meta.isexpr(ex, :call) && _last_name(ex.args[1]) === :_plate_cells
_flat_statements(ex) = Meta.isexpr(ex, :block) && !_unchecked_store(ex) ?
    reduce(vcat, (_flat_statements(a) for a in ex.args if !(a isa LineNumberNode)); init = Any[]) : Any[ex]
function _stored_into!(found, ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return found
    ex.head === :(=) && Meta.isexpr(ex.args[1], :ref) && ex.args[1].args[1] isa Symbol && push!(found, ex.args[1].args[1])
    foreach(a -> _stored_into!(found, a), ex.args)
    found
end

# The names whose value a cell can have from an earlier one, each with the condition
# under which it has not, or `false`. `nothing` where that is not certain: where such a
# name may have no value yet when the cell is stored, or where a statement after the
# store, the `at`-th one of `body`, reads something else that the cell has made.
function _carried_names(body, index, at, value)
    assigned = _assigned(body)
    first_cell = _first_cell_names(body)
    # What no array can be: a constant, or the place of the cell.
    plain(name) = all(v -> !(v isa Expr || v isa Symbol && v !== index), assigned[name])
    before, sure = _read_before(body, assigned, index)
    found = Pair{Symbol,Any}[]
    for name in sort!(collect(before))
        plain(name) && continue
        # A block that the first cell enters, and that always gives the name a value.
        ways = [k for (k, s) in enumerate(body) if _enters_first(s, first_cell) && name in _surely_assigned(s.args[2], assigned)]
        isempty(ways) && !(name in sure) && return nothing
        always = false
        if length(ways) == 1 && count(s -> haskey(_assigned(Any[s]), name), body) == 1
            way = only(ways)
            condition = first(_choices(body[way].args[1]))
            entered = Any[body[1:way-1]..., _flat_statements(body[way].args[2])..., body[way+1:end]...]
            _asks_unconditional(condition) && !(name in first(_read_before(entered, assigned, index))) && (always = condition)
        end
        push!(found, name => always)
    end
    made = _assigned(body[1:at-1])
    read = foldl(_symbols!, body[at+1:end]; init = Set{Symbol}())
    all(n -> n === value || !haskey(made, n) || n in before || plain(n), read) ? found : nothing
end
_assigned(statements) = foldl(_assignments!, statements; init = Dict{Symbol,Vector{Any}}())
# The name that says that this is the first cell: the loop ends by making it `false`.
_first_cell_names(body) = !isempty(body) && Meta.isexpr(last(body), :(=)) && last(body).args[2] === false ? Any[last(body).args[1]] : Any[]
_enters_first(s, first_cell) = Meta.isexpr(s, :if, 2) && any(in(first_cell), _choices(s.args[1]))
function _read_before(statements, assigned, index)
    before, sure = Set{Symbol}(), Set{Symbol}()
    defined = Set{Symbol}(index isa Symbol ? (index,) : ())
    foreach(s -> _reads_before!(before, sure, defined, assigned, s, true), statements)
    before, sure
end
_surely_assigned(ex, assigned) = (defined = Set{Symbol}(); _reads_before!(Set{Symbol}(), Set{Symbol}(), defined, assigned, ex, false); defined)
_symbols!(found, ex) = ex isa Symbol ? push!(found, ex) :
    ex isa Expr && !(ex.head in (:quote, :inert)) ? foldl(_symbols!, ex.args; init = found) : found
# `a || b || c` as its parts.
_choices(c) = Meta.isexpr(c, :||) ? Any[_choices(c.args[1]); _choices(c.args[2])] : Any[c]
_asks_unconditional(c) = c isa Expr && (_last_name(c.args[1]) === :_plate_unconditional_root ||
    c.head in (:&&, :||) && all(_asks_unconditional, c.args))

function _assignments!(found, ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return found
    if ex.head === :(=)
        for name in (Meta.isexpr(ex.args[1], :tuple) ? ex.args[1].args : (ex.args[1],))
            name = Meta.isexpr(name, :(::)) ? name.args[1] : name
            name isa Symbol && push!(get!(() -> Any[], found, name), ex.args[2])
        end
    end
    foreach(a -> _assignments!(found, a), ex.args)
    found
end
# The names of `assigned` that `ex` reads where this cell need not have given them a
# value. Those in `sure` are read whatever the cell does.
function _reads_before!(before, sure, defined, assigned, ex, always::Bool)
    if ex isa Symbol
        haskey(assigned, ex) && !(ex in defined) && (push!(before, ex); always && push!(sure, ex))
        return nothing
    end
    ex isa Expr && !(ex.head in (:quote, :inert)) || return nothing
    visit(a, d = defined, sometimes = false) = _reads_before!(before, sure, d, assigned, a, always && !sometimes)
    if ex.head === :(=)
        visit(ex.args[2])
        names = Meta.isexpr(ex.args[1], :tuple) ? ex.args[1].args : (ex.args[1],)
        for name in names
            name = Meta.isexpr(name, :(::)) ? name.args[1] : name
            name isa Symbol ? push!(defined, name) : visit(name)
        end
    elseif ex.head in (:if, :elseif)
        visit(ex.args[1])
        ways = map(ex.args[2:end]) do way
            d = copy(defined)
            visit(way, d, true)
            d
        end
        length(ways) == 2 && union!(defined, intersect(ways...))
    elseif ex.head in (:&&, :||)
        visit(ex.args[1])
        visit(ex.args[2], copy(defined), true)
    elseif Meta.isexpr(ex, :for, 2) && Meta.isexpr(ex.args[1], :(=), 2) && _calls_plate_cells(ex.args[1].args[2])
        # A plate in the cell. Its first cell enters the blocks for the first one, so
        # the others have values from there.
        visit(ex.args[1].args[2])
        inside, d = _flat_statements(ex.args[2]), copy(defined)
        first_cell = _first_cell_names(inside)
        ex.args[1].args[1] isa Symbol && push!(d, ex.args[1].args[1])
        foreach(s -> visit(_enters_first(s, first_cell) ? s.args[2] : s, d, true), inside)
    elseif ex.head in (:for, :while, :->, :function, :generator, :comprehension, :typed_comprehension, :try)
        # It may run no time, and what it gives a value stays inside.
        d = copy(defined)
        foreach(a -> visit(a, d, true), ex.args)
    elseif ex.head === :local
        foreach(a -> a isa Symbol || Meta.isexpr(a, :(::)) || visit(a), ex.args)
    else
        foreach(visit, ex.args)
    end
    nothing
end
