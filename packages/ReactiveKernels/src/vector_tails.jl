# ------------------------------------------ the leftover cells of a vector loop
#
# A summed plate whose cells call the vector softplus (shared_softplus.jl) runs
# as a vector loop of `_vector_doubles()` cells a step. The compiler runs the
# cells past the last whole step one at a time, in a scalar copy of the loop,
# where `VectorLogarithms.log1p` takes about twice as long as Base's: a leftover
# cell cost about 30 ns where a cell in a vector step cost 3 to 4 ns (an
# eight-double CPU, a Binomial-logit and a Bernoulli-logit plate). A plate of
# 47 cells then took 386 ns and one of 48 cells 203 ns.
#
# A primal call therefore runs the cells past the last whole step as one more
# step of `width` cells, a loop of constant trip count the compiler turns into
# vector code: lane `k` reads cell `min(c_k, last)`, a cell of the plate, and
# a lane past the last cell adds `-0.0` in place of that cell's value. Every
# lane evaluates the cell body of an existing cell, guards included, and the
# selection is between values already computed (CONTRIBUTING, "Lazy
# branches"). The step runs only when at least `_LAST_STEP_MIN` cells are
# left over: it cost about 42 ns, one leftover cell about 33 ns.
#
# `_compile` applies the rewrite, and `code_expr` of a prepared kernel shows
# the body with it. The kernel keeps the body as lowered (`kernel.ast`) for
# what rewrites or differentiates it: ordinary AD, the opt-in plate reverse and
# the preparations that lower a prepared body again. A body a derivative is
# taken of is compiled without the step (`_compile_as_written`). Enzyme applied
# to a prepared kernel itself meets the step's code, and `_plate_last_step`
# (`within_autodiff()`) then runs every cell in the loop. The cell body is
# emitted once more for the step, whatever the data's size, and the step
# introduces no name, so a body reads alike each time it is shown.

const _VECTOR_TAIL_CALLEES = (:_vector_rk_log1pexp, :_vector_log1pexp,
    :_vector_loglogistic, :_vector_log1mlogistic, :_vector_softplus,
    :_vector_rk_log1pexp_nonpositive, :_vector_softplus_nonpositive)

_vector_tail_softplus(ex) = false
function _vector_tail_softplus(ex::Expr)
    ex.head in (:quote, :inert) && return false
    if ex.head === :call && !isempty(ex.args)
        f = ex.args[1]
        f isa GlobalRef && f.mod === (@__MODULE__) && f.name in _VECTOR_TAIL_CALLEES &&
            return true
    end
    _any_of(_vector_tail_softplus, ex.args)
end

# The position of the cell statement that adds the cell's value to the plate
# total, `total = _plate_total_add(total, value)`, when there is exactly one.
function _vector_tail_total(statements)
    found = nothing
    for (k, st) in enumerate(statements)
        Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol || continue
        add = st.args[2]
        Meta.isexpr(add, :call, 3) && add.args[1] == GlobalRef(@__MODULE__, :_plate_total_add) &&
            add.args[2] === st.args[1] || continue
        found === nothing || return nothing
        found = k
    end
    found
end

# Whether running a cell again changes nothing but the total that statement
# `k` adds to: the other statements only bind names, each before the cell
# reads it, so no value passes from one cell to the next, and nothing is
# stored into an array or a field or passed to a function that writes
# (`f!`). The last step runs the plate's last cell in several lanes.
function _vector_tail_repeats(statements, k::Int)
    total = statements[k].args[1]
    cell = Any[st for (i, st) in enumerate(statements) if i != k]
    _vector_tail_stores(statements) && return false
    _any_of(st -> _mentions_symbol(st, total), cell) && return false
    _mentions_symbol(statements[k].args[2].args[3], total) && return false
    assigned = Set{Symbol}()
    foreach(st -> _vector_tail_assigned!(assigned, st), cell)
    bound = Set{Symbol}()
    _all_of(st -> _vector_tail_reads_bound!(bound, st, assigned), statements)
end
_vector_tail_stores(statements::AbstractVector) = _any_of(_vector_tail_stores, statements)
_vector_tail_stores(node) = false
function _vector_tail_stores(node::Expr)
    node.head in (:quote, :inert) && return false
    # A closure's body runs when it is called, and an update (`x += 1`) reads
    # the name it writes; neither occurs in a lowered vector cell.
    node.head in (:->, :function, :global) && return true
    node.head === :(=) && !(node.args[1] isa Symbol) &&
        !Meta.isexpr(node.args[1], :(::)) && return true
    node.head !== :(=) && endswith(string(node.head), '=') && return true
    if node.head === :call && !isempty(node.args)
        f = node.args[1]
        name = f isa GlobalRef ? f.name : f isa Function ? _nameof(f) : f
        name isa Symbol && name !== :! && endswith(string(name), '!') && return true
    end
    _any_of(_vector_tail_stores, node.args)
end
_vector_tail_assigned!(assigned, node) = nothing
function _vector_tail_assigned!(assigned, node::Expr)
    node.head in (:quote, :inert) && return nothing
    if node.head === :(=)
        target = _program_parameter(node.args[1])
        target === nothing || push!(assigned, target)
    end
    foreach(arg -> _vector_tail_assigned!(assigned, arg), node.args)
end
# Walks `node` in the order it runs; false when it reads a name of `assigned`
# that nothing has bound yet in this cell.
_vector_tail_reads_bound!(bound, node, assigned) = true
_vector_tail_reads_bound!(bound, node::Symbol, assigned) = !(node in assigned) || node in bound
function _vector_tail_reads_bound!(bound, node::Expr, assigned)
    node.head in (:quote, :inert) && return true
    node.head === :local && _all_of(a -> !Meta.isexpr(a, :(=)), node.args) && return true
    if node.head === :(=)
        _vector_tail_reads_bound!(bound, node.args[2], assigned) || return false
        target = _program_parameter(node.args[1])
        target === nothing || push!(bound, target)
        return true
    end
    _all_of(arg -> _vector_tail_reads_bound!(bound, arg, assigned), node.args)
end

# A copy of `ex` with the expressions `new` names by identity replaced. Every
# node is the copy's own: a later rewrite of one loop's expressions in place
# must not reach the other's.
_vector_tail_copy(ex, new) = ex
_vector_tail_copy(ex::Expr, new) = get(new, ex) do
    Expr(ex.head, Any[_vector_tail_copy(arg, new) for arg in ex.args]...)
end

# `ex` with each summed vector-softplus plate loop followed by its last step,
# in the body and in its plate programs, and with each dotted softplus that
# makes its own array as a vector loop (`_vector_broadcast`,
# vector_broadcasts.jl); `ex` itself when it holds neither. A loop holds a
# vector softplus only where the CPU's vectors are wide
# enough (`_vector_softplus_twin`), so a body without one asks nothing of the
# CPU.
_vector_tails(ex) = ex
function _vector_tails(program::_PlateProgram)
    ast = _vector_tails(program.ast)
    ast === program.ast ? program : _PlateProgram(ast, program.axes, program.always_inline)
end
function _vector_tails(ex::Expr)
    ex.head in (:quote, :inert) && return ex
    rewritten = something(_vector_tail_loop(ex), _vector_broadcast(ex), Some(nothing))
    rewritten === nothing || return rewritten
    args = Any[_vector_tails(arg) for arg in ex.args]
    any(i -> args[i] !== ex.args[i], eachindex(args)) ? Expr(ex.head, args...) : ex
end

function _vector_tail_loop(ex::Expr)
    plate = _index_run_simd_plate(ex)
    plate === nothing && return nothing
    axes, index, cellbody = plate
    _vector_tail_softplus(cellbody) || return nothing
    statements = Any[a for a in cellbody.args if !(a isa LineNumberNode)]
    k = _vector_tail_total(statements)
    k === nothing && return nothing
    _vector_tail_repeats(statements, k) || return nothing
    width = _vector_doubles()
    width > 1 || return nothing
    # The loop's range, and the statement that binds a cell's index.
    domain = Ref{Any}(nothing)
    position = Ref{Any}(nothing)
    _index_run_visit(ex) do node
        _index_run_call(node, GlobalRef(@__MODULE__, :_plate_simd_cells), 1) &&
            domain[] === nothing && (domain[] = node)
        node.head === :(=) && node.args[1] === index && position[] === nothing &&
            _index_run_call(node.args[2], GlobalRef(Base, :CartesianIndex), 1) &&
            (position[] = node)
    end
    (domain[] === nothing || position[] === nothing) && return nothing
    cells = domain[]
    lane = position[].args[2].args[2]
    rk(name, args...) = Expr(:call, GlobalRef(@__MODULE__, name), args...)
    # The loop over whole steps is the plate's loop over a shorter range. Its
    # range is no longer the call a plate loop is recognized by, so compiling a
    # compiled body again leaves it as it is.
    whole = _vector_tail_copy(ex, IdDict{Any,Any}(cells => rk(:_plate_whole_steps, cells, width)))
    # The last step is the plate's loop over the lanes of one step.
    add = statements[k]
    step = _vector_tail_copy(ex, IdDict{Any,Any}(
        cells => Expr(:call, GlobalRef(Base, :(:)), 0, width - 1),
        position[] => Expr(:(=), index, Expr(:call, GlobalRef(Base, :CartesianIndex),
            rk(:_plate_step_cell, lane, _vector_tail_copy(cells, IdDict()), width))),
        add => Expr(:(=), add.args[1], Expr(:call, add.args[2].args[1], add.args[2].args[2],
            rk(:_plate_step_value, add.args[2].args[3], lane, _vector_tail_copy(cells, IdDict()), width)))))
    Expr(:block, whole,
        Expr(:if, rk(:_plate_last_step, _vector_tail_copy(cells, IdDict()), width), step))
end
