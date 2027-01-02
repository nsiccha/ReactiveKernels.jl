# Shared factors and terms of a summed plate, taken out of its sum (snag
# `normal-plate-kee-8322185b`).
#
# A summed plate adds one value per cell. When that value is `a + c * t`, with
# `a` and `c` reading only values every cell shares and `t` the part that
# reads the cell, the sum is `n * a + c * sum(t)` over the plate's `n` cells:
# the cells compute only `t`, and the shared work runs once per call. A Normal
# observation plate with one scale is the case that matters most:
#
#     z = (x - location) / scale
#     density = -0.5 * log(2pi) - 0.5 * z^2 - log_scale
#
# is `a = -0.5 * log(2pi) - log_scale`, `c = -0.5 * inv(scale)^2` and
# `t = (x - location)^2`. Each cell then neither divides by the scale nor adds
# the hoisted log scale, and the ordinary reverse no longer accumulates the
# scale's adjoint cell by cell: that serial accumulation is what kept the
# reverse loop scalar, and what derivative arithmetic without `reassoc` cannot
# vectorize at all.
#
# A law that guards a degenerate parameter in every cell (`scale == 0 && x ==
# location ? 1.0 : scale`) reads a shared condition first. Such a condition is
# decided once per call: the factored loop assumes the value under which the
# guard no longer reads the cell, and the plate's own loop runs, unchanged,
# whenever it does not hold. Where the guard is written does not matter. One
# that is a cell statement of its own (`scale = s == 0 && x == m ? 1.0 : s`) is
# lowered as a call of the branch's parts, and is read here through the
# recipe's source (`_spf_branch_form`); the plate's own loop keeps the call.
# An eager `ifelse` on a shared condition is decided the same way, for the
# value that selects its shared operand; the cell still computes the operand
# it does not use, because `ifelse` evaluates both.
#
# A cell's own condition can select a shared value in place of one the cell
# has computed: a law that is `-Inf` off its support computes its density at
# a placeholder there and selects (`x <= 0 ? -Inf : density`). The factored
# cell reads the value it selects otherwise, each cell evaluates the
# condition, and the plate's own loop runs whenever one cell selects the
# shared value (`_spf_cell_selection`).
#
# A shared condition is assumed only where every cell evaluates it: not in
# the arm of a branch, nor behind the first operand of another `&&` or `||`.
# A branch on a shared condition is itself decided once per call, for the arm
# that does the cell's work: one whose other arm is a value every cell shares
# (a law's validity guard, `nu > 0 && scale > 0 ? density : -Inf`), or one
# that reads a value the cell has already computed (`representable ? linked :
# <the same density by another formula>`). Every cell then evaluates that
# arm, so its own shared conditions are decided in turn, and the plate's own
# loop runs whenever one does not hold (`_spf_shared_branch`). Without this,
# guarding a law's parameters would end the factoring of everything the guard
# encloses.
#
# A call can hide such a condition and a shared factor together. A law given
# its log scale standardizes through one function that multiplies the residual
# by `exp(-log_scale)` while that reciprocal is representable and uses other
# formulas outside that range; called as written, every cell evaluates the
# exponential. A function that declares this form (`_rk_shared_part` with a
# `product`, `stable_rewrites.jl`) is read as the product: its condition is
# decided once per call like a guard, its shared part is computed once before
# the factored loop, and the factored cell multiplies. The part is then a
# shared factor as a divisor is, and the plate's own loop keeps the call.
#
# A sum in which an entry of the data and a shared number meet, such as `x - location`
# or `trials - y`, is left as written, and with it the whole cell (`_spf_left`). Where the
# two are close to each other, `x - location` is exact. In `sum(x) - n * location` both
# numbers are large, and what the entries differ by is rounded away: 8 to 11 of
# sixteen digits for seconds since 1970, all of them for nanoseconds. A computed part
# in the same sum, as in `y - (a + b * x)`, changes nothing about that. Only where the
# part is a square, as in a LogNormal cell `-0.5 * z^2 - log(scale) - log_y`, is the cell
# still taken apart if it would otherwise divide or call a function for what all cells share.
#
# Admission. The factored total is the same real number as the plate's sum.
# The runtime checks cover these cases:
# - a shared factor that reads a value (`-0.5 * inv(scale)^2`) is computed once
#   and used only while it is a normal number, so a scale below about 1e-154
#   or above about 1e154 runs the plate's own loop. So must be each value multiplied
#   into it and each product and power on the way: `c * (inv(b) * inv(b))` can be a
#   normal number where `inv(b) * inv(b)` has lost its digits;
# - such a factor multiplies a part the cell did not compute
#   (`(x - location)^2` where the cell squared `z`), which can overflow where
#   the cell does not (a residual above about 1e154), so the partial sum and
#   then the factored total are kept only when finite, and the plate's own
#   loop runs otherwise. A discarded factored loop is still differentiated,
#   with a zero adjoint: each check comes before anything multiplies the value
#   it checks, so that zero never meets an infinite operand and the shared
#   values' derivatives stay those of the plate's own loop;
# - an extracted square must also retain its precision. Its term, factor and
#   sum use the same floating type, and its mean unscaled square must be
#   normal; otherwise the plate's own quotient is squared instead. The mean
#   check bounds the total error from subnormal cell squares at relative
#   rounding precision, including when many such squares sum to normal.
#   Composed powers use a per-cell range check instead;
# - a literal coefficient other than a sign stays in each cell's term.
#   Moving `-0.5` after the sum can overflow an unweighted sum whose weighted
#   cells sum to a finite value. Only what the cells share leaves the sum
#   (`-log(scale)`, a decided guard); without either the plate keeps its own
#   loop, and with them the sum is kept without a finiteness check, as for a
#   literal sign, since nothing multiplies it after the loop;
# - two cell parts with different factors (`-0.5 * z^2 - jacobian` of a
#   LogNormal cell) have no one factor to take out, so each factor goes back
#   into the cell (`_spf_folded!`). One that reads a value is still computed
#   once and used only while it is a normal number. Its products are formed
#   in the cell, so nothing is checked after the loop. Limit: where such a
#   factor multiplies a part that overflows while the cell's own value does
#   not (a residual above about 1e154 at a scale above 1), the factored total
#   is not finite where the plate's is.
# Where the plate's value is not finite, derivatives can differ from the
# plate's own: at a scale so small that a Cauchy cell's `z^2` overflows, the
# density is -Inf in both and the scale's derivative NaN here, -n/scale (of
# the wrong sign) in the plate's own loop.
#
# Shared values are evaluated only where every cell would evaluate them (the
# plate is not empty, and they are not inside a branch a cell decides), so no
# exception moves; a cell's read of its own argument at its index is pure and
# in bounds, and is read once at the start of the cell. The pass runs with the
# stable rewrites (`simplify`, on by default; `simplify = false` keeps the
# literal loop), and not under the opt-in generated plate reverse
# (`plate_reverse.jl`), which differentiates the plate's own loop.
#
# How. This is a pass over the lowered body, before the index runs
# (`index_runs.jl`), which then group the factored loop's cells as they would
# the plate's own. It recognises the `@simd` loop of a total-only plate
# (`_index_run_simd_plate`) whose cell ends in its one running-total update,
# and reads the cell's statements as terms `a + c * t` through `+`, `-`, `*`,
# division by a shared value, integer powers, `abs`, `abs2`, and equal-factor
# products (`(c * t) * (c * t)`); any other call that
# reads the cell is opaque and stays as written. It replaces the loop with
#
#     fast = n > 0 && total isa Number
#     fast && (fast = <the shared conditions may be decided here, and hold>)
#     fast && (factor = c; fast = <factor is a normal number>)   # c reads a value
#     if fast
#         partial = zero(total)
#         <the same loop, each cell adding t to partial>
#         fast = isfinite(partial)                                # c reads a value
#         factored = n * a + c * partial
#         fast = isfinite(factored)                               # c reads a value
#         fast && (total += factored)
#     end
#     if !fast
#         <the plate's own loop>
#     end
#
# A loop it cannot read, or one with nothing to take out (no shared condition,
# and `a` and `c` read no value), is left as it is. The plate's own loop is
# emitted once more beside the factored one, whatever the data's size.

_spf_mark() = "#factored"

# `a + c * t`: `a` and `c` shared expressions (`nothing` for 0 and 1), `t` the
# per-cell part (`nothing` when the value is shared). `orig` computes the value
# as written, for a context that is not algebra (an opaque call's operand).
struct _SPFTerm
    a::Any
    c::Any
    t::Any
    orig::Any
    entry::Int  # 2 where `t` is an entry of the data or a sum with one, 1 where a square stands beside it
    met::Int    # 2 where `a` left a sum with an entry, 1 where a square stood there as well
    _SPFTerm(a, c, t, orig, entry = 0, met = 0) = new(a, c, t, orig, entry, met)
end
_spf_shared(x) = _SPFTerm(x, nothing, nothing, x)
_spf_cell(x, entry = 0) = _SPFTerm(nothing, nothing, x, x, entry)
_spf_isshared(x::_SPFTerm) = x.t === nothing
# `x.entry` for a summand. A product with a shared value is computed: `y * log(rate)`.
_spf_entry(x::_SPFTerm) = _spf_isshared(x) || _spf_reads_value(x.c) ? 0 : x.entry

struct _SPFAbort <: Exception end

mutable struct _SPFCtx
    # What a call read as algebra rests on, by its expression (`_spf_note_moved!`).
    moved::IdDict{Any,Any}
    _SPFCtx(args...) = new(IdDict{Any,Any}(), args...)
    index::Symbol
    percell::Set{Symbol}           # names the cell binds
    atoms::Vector{Pair{Any,Bool}}  # shared condition => the value assumed
    reads::Vector{Pair{Any,Symbol}}  # a cell's read call => its local
    prefix::Symbol
    ops::Any                       # the lowering's callables table
    recipes::Any                   # its recipes by table position, or `nothing`
    effects::Vector{Any}           # operands a decided `ifelse` does not use
    guarded::Int                   # depth inside conditionally evaluated code
    parts::Vector{Pair{Any,Symbol}}  # a shared part's call => its local
    factors::Vector{Pair{Any,Symbol}}  # a factor an addition folds into the cell => its local
    held::Vector{Any}              # a cell's own condition under which it selects a shared value
    # Each read of a name through its term: the name, the term, and `guarded` there.
    seen::Vector{Tuple{Symbol,_SPFTerm,Int}}
    lines::Int                     # lines kept in front of a value under a condition, to name them
end

_spf_ref(name::Symbol) = GlobalRef(Base, name)
_spf_call(f::Symbol, args...) = Expr(:call, _spf_ref(f), args...)

# Shared expressions: `nothing` is 0 for `a`, 1 for `c`.
_spf_neg(x) = _spf_call(:-, x)
_spf_negated(x) = Meta.isexpr(x, :call, 2) && x.args[1] == _spf_ref(:-)
_spf_add(x, y) = x === nothing ? y : y === nothing ? x :
    _spf_negated(y) ? _spf_call(:-, x, y.args[2]) : _spf_call(:+, x, y)
_spf_mul(x, y) = x === nothing ? y : y === nothing ? x : _spf_call(:*, x, y)
# `c * t` inside a cell.
_spf_scale(c, t) = c === nothing ? t : (c == -1 ? _spf_call(:-, t) : _spf_call(:*, c, t))

# Whether a shared expression reads a value (a name), rather than being a
# literal arithmetic of constants such as `-0.5 * log(2pi)`.
_spf_reads_value(x) = x isa Symbol ||
    (x isa Expr && x.head !== :quote && any(a -> _spf_reads_value(a), x.head === :call ? x.args[2:end] : x.args))

# --- terms --------------------------------------------------------------------

function _spf_neg(x::_SPFTerm, orig)
    _spf_isshared(x) && return _spf_shared(orig)
    _SPFTerm(x.a === nothing ? nothing : _spf_neg(x.a),
             x.c === nothing ? -1 : (x.c == -1 ? nothing : _spf_neg(x.c)), x.t, orig, x.entry, x.met)
end
function _spf_add(x::_SPFTerm, y::_SPFTerm, orig, ctx)
    _spf_isshared(x) && _spf_isshared(y) && return _spf_shared(orig)
    entry = max(_spf_entry(x), _spf_entry(y))
    entry > 0 && _any_of(z -> _spf_entry(z) == 1 || _spf_square_base(z.t) !== nothing, (x, y)) && (entry = 1)
    met = x.a === nothing && y.a === nothing ? 0 : max(x.met, y.met, entry)
    _spf_isshared(x) && return _SPFTerm(_spf_add(x.a, y.a), y.c, y.t, orig, entry, met)
    _spf_isshared(y) && return _SPFTerm(_spf_add(x.a, y.a), x.c, x.t, orig, entry, met)
    _exact_equal(x.c, y.c) && return _SPFTerm(_spf_add(x.a, y.a), x.c, _spf_call(:+, x.t, y.t), orig, entry, met)
    x.c === nothing && y.c == -1 &&
        return _SPFTerm(_spf_add(x.a, y.a), nothing, _spf_call(:-, x.t, y.t), orig, entry, met)
    # Two parts with different factors have no one factor to take out: each
    # factor goes back into the cell.
    _SPFTerm(_spf_add(x.a, y.a), nothing,
             _spf_call(:+, _spf_scale(_spf_folded!(ctx, x.c), x.t),
                       _spf_scale(_spf_folded!(ctx, y.c), y.t)), orig, entry, met)
end

# A factor that an addition puts back into the cell. One that reads a value is
# computed once before the loop, as the plate's one factor is, and the
# factored loop runs only while it is a normal number (`_spf_plate`): written
# into the cell as an expression, an infinite `inv(scale)^2` met a zero
# residual there and made the total NaN where every cell's own value is
# finite. A literal, or its negative, stays as written.
function _spf_folded!(ctx::_SPFCtx, c)
    _spf_formed_factor(c) || return c
    k = findfirst(p -> _exact_equal(first(p), c), ctx.factors)
    k === nothing || return last(ctx.factors[k])
    name = Symbol(ctx.prefix, "_factor_", length(ctx.factors) + 1)
    push!(ctx.factors, c => name)
    name
end
# A shared value `s` times `x`.
_spf_times(s, x::_SPFTerm, orig) = _spf_isshared(x) ? _spf_shared(orig) :
    _SPFTerm(x.a === nothing ? nothing : _spf_mul(s, x.a), _spf_mul(s, x.c), x.t, orig, x.entry, x.met)

# Whether the cells keep the plate's own loop because of a sum in which an entry and a
# shared number meet. `leaving` is what the factored loop would compute once.
_spf_left(x::_SPFTerm, leaving) = x.met == 2 || x.met == 1 && !_any_of(_spf_costly, leaving)
# Whether `ex` divides or calls a function, which costs more than a sum or a product.
# Callees are told by identity: an author may define `==` for a function of their own.
function _spf_costly(ex)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return false
    ex.head === :call || return true
    f = _rw_resolve(ex.args[1], @__MODULE__)
    !_any_of(g -> g === f, (Base.:+, Base.:-, Base.:*, _native_mul)) || _any_of(_spf_costly, @view ex.args[2:end])
end

# The term of expression `e`, its names read through `env`.
function _spf_term(e, env::Dict{Symbol,_SPFTerm}, ctx::_SPFCtx)
    if e isa Symbol
        if haskey(env, e)
            term = env[e]
            push!(ctx.seen, (e, term, ctx.guarded))
            return term
        end
        e === ctx.index && return _spf_cell(e)
        e in ctx.percell && throw(_SPFAbort())
        return _spf_shared(e)
    end
    e isa Expr || return _spf_shared(e)        # literals, GlobalRefs, QuoteNodes
    parts = _rw_read_parts(e)
    parts !== nothing && return _spf_cell(_spf_read!(parts[2], env, ctx), 2)
    head = e.head
    if head === :block
        statements = Any[a for a in e.args if !(a isa LineNumberNode)]
        isempty(statements) && throw(_SPFAbort())
        # Assignments to names, then a value: a branch arm the plate lowering
        # writes in place of its call (`_native_plate_lane_branch_expr`).
        # Read as `let` is: each name stands for its value where the block's
        # value reads it. A name it assigns stays out of `env`, so a read of
        # it after the block aborts the pass. A block has no scope of its own:
        # where it assigns a name that stands for a value already, code behind
        # it reads the new value in the cells that ran the block, and `env`
        # would still hold the old one. Such a cell keeps its own loop.
        inner = length(statements) == 1 ? env : copy(env)
        lines = Tuple{Symbol,_SPFTerm,Int}[]
        for s in statements[1:end-1]
            Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol || throw(_SPFAbort())
            name = s.args[1]::Symbol
            haskey(env, name) && throw(_SPFAbort())
            term = _spf_term(s.args[2], inner, ctx)
            inner[name] = term
            push!(lines, (name, term, length(ctx.seen)))
        end
        return _spf_with_lines(_spf_term(statements[end], inner, ctx), lines, ctx)
    elseif head === :let
        return _spf_let(e, env, ctx)
    elseif head === :&& || head === :||
        length(e.args) == 2 || throw(_SPFAbort())
        first = _spf_term(e.args[1], env, ctx)
        if _spf_isshared(first)
            # A literal decides the condition as written.
            first.orig isa Bool && return first.orig == (head === :&&) ?
                _spf_term(e.args[2], env, ctx) : _spf_shared(first.orig)
            if ctx.guarded == 0
                # Decided once per call: the factored cell assumes the value
                # under which the right side is not read (false for `&&`,
                # true for `||`).
                value = head === :||
                push!(ctx.atoms, first.orig => value)
                return _spf_shared(value)
            end
        end
        second = _spf_guarded(e.args[2], env, ctx)
        orig = Expr(head, first.orig, second.orig)
        return _spf_isshared(first) && _spf_isshared(second) ? _spf_shared(orig) : _spf_cell(orig)
    elseif head === :if
        length(e.args) == 3 || throw(_SPFAbort())
        decided = _spf_branch_term(e, env, ctx)
        decided === nothing || return decided
        decided = _spf_shared_branch(e, env, ctx)
        decided === nothing || return decided
        condition = _spf_term(e.args[1], env, ctx)
        condition.orig === true && return _spf_term(e.args[2], env, ctx)
        condition.orig === false && return _spf_term(e.args[3], env, ctx)
        yes = _spf_guarded(e.args[2], env, ctx)
        no = _spf_guarded(e.args[3], env, ctx)
        orig = Expr(:if, condition.orig, yes.orig, no.orig)
        selected = _spf_cell_selection(e, condition, yes, no, env, ctx)
        selected === nothing || return _SPFTerm(selected.a, selected.c, selected.t, orig, selected.entry, selected.met)
        return _spf_isshared(condition) && _spf_isshared(yes) && _spf_isshared(no) ?
            _spf_shared(orig) : _spf_cell(orig, _spf_handed_on(yes, no))
    elseif head === :call
        return _spf_callterm(e, env, ctx)
    elseif head in (:ref, :., :tuple)
        terms = Any[a isa QuoteNode ? _spf_shared(a) : _spf_term(a, env, ctx) for a in e.args]
        orig = Expr(head, Any[t.orig for t in terms]...)
        return all(_spf_isshared, terms) ? _spf_shared(orig) : _spf_cell(orig, head === :ref ? 2 : 0)
    end
    throw(_SPFAbort())
end

# A cell's own condition that selects a shared value or a value the cell has
# already computed (`x <= 0 ? -Inf : density`, a law's value off its
# support): the term of that value. The factored cell assumes the condition
# under which the cell selects it (`ctx.held` keeps the other one), each cell
# evaluates the condition as it does where written, and the plate's own loop
# runs whenever one cell selects the shared value. The selected value is a name
# the cell binds before the condition, so every cell computes it whichever
# value it selects: the factored loop evaluates nothing that a cell evaluates
# only under its condition. `nothing` for a statement a cell evaluates only
# under another condition, and for any other selection.
function _spf_cell_selection(e::Expr, condition::_SPFTerm, yes::_SPFTerm, no::_SPFTerm, env, ctx::_SPFCtx)
    ctx.guarded == 0 && !_spf_isshared(condition) || return nothing
    for (arm, term, other, held) in ((e.args[3], no, yes, condition.orig),
                                     (e.args[2], yes, no, _spf_call(:!, condition.orig)))
        # A name for a name: a binding of the branch's source stands for the
        # value its argument names, never for a computation of its own.
        arm isa Symbol && haskey(env, arm) && term.orig isa Symbol && !_spf_isshared(term) &&
            _spf_isshared(other) || continue
        push!(ctx.held, held)
        return term
    end
    nothing
end

# A branch that every cell reaches and whose whole condition reads no cell
# (a law's guard on its parameters, `nu > 0 && scale > 0 ? density : -Inf`):
# the term of the arm the factored cell assumes, or `nothing` to read the
# branch as written. The arm assumed is the one that does the cell's work
# where the other is a value every cell shares (the law's value off its
# parameter domain), or the value of a name the cell has already computed
# (`representable ? linked : <the same law by another formula>`). The
# condition is decided once per call, as a whole: a shared `&&` in it is not
# split into the value under which its right side is not read, which would
# assume the guard's other arm. Every cell then evaluates the assumed arm, so
# the shared conditions in it are decided in turn, after this one, as the
# cells evaluate them. The plate's own loop runs whenever one does not hold.
function _spf_shared_branch(e::Expr, env, ctx::_SPFCtx)
    ctx.guarded == 0 || return nothing
    state = _spf_state(ctx)
    # Each arm is read as the factored cell would read it were it assumed,
    # the shared branches in it decided, and what that reading adds is
    # undone before the next.
    readable(read, x) = try
        read(x, env, ctx)
    catch err
        err isa _SPFAbort || rethrow()
        nothing
    finally
        _spf_restore!(ctx, state)
    end
    condition = readable(_spf_guarded, e.args[1])
    yes, no = readable(_spf_term, e.args[2]), readable(_spf_term, e.args[3])
    condition !== nothing && _spf_isshared(condition) && !(condition.orig isa Bool) ||
        return nothing
    value = _spf_assumed_arm(e, yes, no, env)
    value === nothing && return nothing
    push!(ctx.atoms, condition.orig => value)
    term = try
        _spf_term(e.args[value ? 2 : 3], env, ctx)
    catch err
        err isa _SPFAbort || rethrow()
        nothing
    end
    term === nothing && _spf_restore!(ctx, state)
    term
end

# Which arm `_spf_shared_branch` assumes (`true` for the first), or `nothing`.
function _spf_assumed_arm(e::Expr, yes, no, env)
    yes !== nothing && no !== nothing && _spf_isshared(yes) != _spf_isshared(no) &&
        return !_spf_isshared(yes)
    for (arm, term, value) in ((e.args[2], yes, true), (e.args[3], no, false))
        term !== nothing && arm isa Symbol && haskey(env, arm) && term.orig isa Symbol &&
            !_spf_isshared(term) && return value
    end
    nothing
end

# What reading a term adds to the context, to be undone when the reading is
# not taken.
_spf_state(ctx::_SPFCtx) = (length(ctx.atoms), length(ctx.reads), length(ctx.effects),
    ctx.guarded, length(ctx.parts), length(ctx.factors), length(ctx.held), length(ctx.seen))
function _spf_restore!(ctx::_SPFCtx, state)
    atoms, reads, effects, guarded, parts, factors, held, seen = state
    resize!(ctx.atoms, atoms)
    resize!(ctx.reads, reads)
    resize!(ctx.effects, effects)
    ctx.guarded = guarded
    resize!(ctx.parts, parts)
    resize!(ctx.factors, factors)
    resize!(ctx.held, held)
    resize!(ctx.seen, seen)
    ctx
end

# The term of code that a cell evaluates only under a condition (a branch
# arm, the right side of `&&` or `||`): no shared condition in it is assumed.
function _spf_guarded(e, env, ctx::_SPFCtx)
    ctx.guarded += 1
    try
        _spf_term(e, env, ctx)
    finally
        ctx.guarded -= 1
    end
end

# The inline source of a cell's lazy-branch statement, which the plate
# lowering writes as a call of the branch's parts
# (`_native_plate_branch_expr`): `if getfield(op, :condition)(…)
# getfield(op, :then_arm)(…) else getfield(op, :else_arm)(…) end`, with `op`
# the recipe's table entry and a nested branch arm written the same way over
# `getfield(op, :then_arm)`. `nothing` for any other `if`, and for a branch
# whose source does not inline (`_inline_source_form`) or captures a value
# (the constants table holds captures only for a statement emitted inline).
function _spf_branch_form(e::Expr, ctx::_SPFCtx)
    ctx.recipes === nothing && return nothing
    condition = e.args[1]
    Meta.isexpr(condition, :call) || return nothing
    part = condition.args[1]
    Meta.isexpr(part, :call, 3) && part.args[1] === :getfield &&
        part.args[3] == QuoteNode(:condition) || return nothing
    reference = part.args[2]
    slot = _callable_slot(reference)
    slot === nothing && return nothing
    1 <= slot <= min(length(ctx.recipes), length(ctx.ops)) || return nothing
    recipe = ctx.recipes[slot]
    recipe isa Recipe && recipe.op isa _KernelSourceOp || return nothing
    branch = getfield(recipe.op, :f)
    branch isa _KernelBranch || return nothing
    # The table holds the branch itself for a spliced cell recipe
    # (`_recipe_table_entry`), and the operation otherwise.
    entry = ctx.ops[slot]
    entry === branch || entry === recipe.op || return nothing
    call = getfield(branch, :call)
    call isa _KernelSource && isempty(_source_captures(call)) || return nothing
    args = Vector{Any}(undef, length(recipe.inputs))
    _spf_branch_args!(args, e, branch, reference, collect(eachindex(args))) || return nothing
    all(i -> isassigned(args, i), eachindex(args)) || return nothing
    form = _inline_source_form(recipe, args, slot)
    form === nothing ? nothing : first(form)
end

# Fills `args` with the expressions the branch statement `e` passes at the
# branch's argument positions; false when `e` is not that statement.
Base.@nospecializeinfer function _spf_branch_args!(
        args::Vector{Any}, e, @nospecialize(branch), reference, positions::Vector{Int})
    Meta.isexpr(e, :if, 3) || return false
    CI, TI, EI = (typeof(branch)::DataType).parameters
    for (x, field, indices) in ((e.args[1], :condition, CI), (e.args[2], :then_arm, TI),
                                (e.args[3], :else_arm, EI))
        callee = Expr(:call, :getfield, reference, QuoteNode(field))
        arm = getfield(branch, field)
        if field !== :condition && arm isa _KernelBranch
            _spf_branch_args!(args, x, arm, callee, Int[positions[i] for i in indices]) ||
                return false
            continue
        end
        # An arm the lane lowering spliced into the cell names no arguments
        # here: a block of its statements (`_native_plate_inline_arm`), or an
        # expression written in place of the arm's call (a literal `-Inf`, a
        # bare call such as `log(x)`). The condition identifies the statement
        # and the factored loop reads the recipe's source, so the arguments
        # come from the other parts; one read only inside such an arm leaves
        # its position unassigned, and the statement is then read as written.
        field !== :condition && !(Meta.isexpr(x, :call) && _exact_equal(x.args[1], callee)) && continue
        Meta.isexpr(x, :call) && length(x.args) == length(indices) + 1 &&
            _exact_equal(x.args[1], callee) || return false
        for (i, a) in _zip(indices, @view x.args[2:end])
            p = positions[i]
            if isassigned(args, p)
                _exact_equal(args[p], a) || return false
            else
                args[p] = a
            end
        end
    end
    true
end

# The term of a cell's lazy-branch statement read through its source, or
# `nothing` to read the statement as written. The source is taken only when
# it decides a shared condition, or selects by a cell's own condition what the
# cell has already computed (`_spf_cell_selection`): otherwise the cell keeps
# the branch's call, and so does the plate's own loop either way.
function _spf_branch_term(e::Expr, env, ctx::_SPFCtx)
    form = _spf_branch_form(e, ctx)
    form === nothing && return nothing
    state = _spf_state(ctx)
    term = try
        _spf_term(form, env, ctx)
    catch err
        err isa _SPFAbort || rethrow()
        nothing
    end
    term !== nothing && (length(ctx.atoms) > state[1] || length(ctx.held) > state[7]) &&
        return term
    _spf_restore!(ctx, state)
    nothing
end

# `let x = v, …; body end`: the bindings read in order, then the body.
function _spf_let(e::Expr, env, ctx)
    bindings = e.args[1]
    list = Meta.isexpr(bindings, :block) ? Any[b for b in bindings.args if !(b isa LineNumberNode)] :
        Any[bindings]
    inner = copy(env)
    lines = Tuple{Symbol,_SPFTerm,Int}[]
    for b in list
        Meta.isexpr(b, :(=), 2) && b.args[1] isa Symbol || throw(_SPFAbort())
        term = _spf_term(b.args[2], inner, ctx)
        # A name in a context that is not algebra reads its value as written.
        inner[b.args[1]] = term
        push!(lines, (b.args[1], term, length(ctx.seen)))
    end
    _spf_with_lines(_spf_term(e.args[2], inner, ctx), lines, ctx)
end

# Whether code read `name` while it stood for `term`: code under `depth`
# conditions and behind the first `from` reads, or any code.
_spf_seen(ctx::_SPFCtx, name::Symbol, term::_SPFTerm, depth::Int, from::Int = 0) =
    _any_of(s -> s[1] === name && s[2] === term && s[3] == depth, @view ctx.seen[from+1:end])
_spf_seen(ctx::_SPFCtx, name::Symbol, term::_SPFTerm) =
    _any_of(s -> s[1] === name && s[2] === term, ctx.seen)

# The value of a block or `let` with the lines `lines`, each a name, its term
# and the number of reads in front of it. Julia computes every line, and a line may throw: `t = sqrt(y)` in a
# cell with a negative `y`. A name stands for its term where code reads it. So
# a line that nothing reads was lost from the factored loop, and a line read
# only under a condition (`y > 0 ? t : 0.0`) was computed only there: the
# kernel returned a number where its own loop throws. A line stays where the
# block's own code reads it, which runs whenever the block does. Every other
# line is computed as well. Where every cell runs the block, every cell
# computes the line, as it computes an operand that a decided `ifelse` does
# not use (`ctx.effects`), and Julia removes it where it cannot throw. Where a
# cell runs the block only under a condition, the line stays in front of the
# value, and the block is read as written.
# Only reads behind a line count for it: in `t = sqrt(y); let t = t; … end`
# both lines have one name and one term, and the second line's own right side
# is no read of it. A line that only gives a statement of the cell another name
# (`t = x`) is kept like any other, since it is what reads the statement; a
# shared name or number computes nothing.
function _spf_with_lines(value::_SPFTerm, lines::Vector{Tuple{Symbol,_SPFTerm,Int}}, ctx::_SPFCtx)
    lost = _SPFTerm[term for (name, term, from) in lines
                    if (term.orig isa Expr || !_spf_isshared(term)) && !_spf_seen(ctx, name, term, ctx.guarded, from)]
    isempty(lost) && return value
    if ctx.guarded == 0
        foreach(term -> push!(ctx.effects, term.orig), lost)
        return value
    end
    statements = Any[]
    for term in lost
        ctx.lines += 1
        push!(statements, Expr(:(=), Symbol(ctx.prefix, "_line_", ctx.lines), term.orig))
    end
    orig = Expr(:block, statements..., value.orig)
    _spf_isshared(value) && all(_spf_isshared, lost) ? _spf_shared(orig) : _spf_cell(orig)
end

# A plate cell's read of an argument at its index: one local per distinct read,
# computed first in the cell.
function _spf_read!(call::Expr, env, ctx::_SPFCtx)
    _identical_in(_rw_resolve(call.args[1], @__MODULE__), (Base.Broadcast._broadcast_getindex, _plate_read, _plate_row_read)) ||
        throw(_SPFAbort())
    for a in call.args[2:end]
        a === ctx.index && continue
        a isa Symbol && !(a in ctx.percell) && !haskey(env, a) && continue
        throw(_SPFAbort())
    end
    k = findfirst(r -> _exact_equal(first(r), call), ctx.reads)
    k === nothing || return last(ctx.reads[k])
    name = Symbol(ctx.prefix, "_read_", length(ctx.reads) + 1)
    push!(ctx.reads, call => name)
    name
end

# A call that is one of its operands times a part its shared operands decide,
# wherever a condition on those holds (`_rk_shared_part`, `product`): a law's
# residual standardized by a log scale is the residual times the reciprocal
# scale while that is representable. The condition is decided once per call,
# as a lazy guard on a shared value is; the factored cell then multiplies by
# the part, which is computed once before the loop, and the plate's own loop
# keeps the call wherever the condition does not hold. `nothing` for any other
# call, one whose shared operands read the cell, and one a cell evaluates only
# under a condition.
function _spf_product_term(f, terms::Vector{_SPFTerm}, ctx::_SPFCtx)
    ctx.guarded == 0 || return nothing
    form = _runtime_call(_rk_shared_part, f)
    form === nothing && return nothing
    product = get(form, :product, nothing)
    product === nothing && return nothing
    length(terms) == form.arity::Int || return nothing
    x = terms[product.cell::Int]
    positions = _shared_part_positions(form)
    !_spf_isshared(x) && _all_of(i -> _spf_isshared(terms[i]), positions) || return nothing
    part, condition = _rw_callable_ref(form.part), _rw_callable_ref(product.condition)
    (part === nothing || condition === nothing) && return nothing
    shared = Any[terms[i].orig for i in positions]
    push!(ctx.atoms, Expr(:call, condition, shared...) => true)
    call = Expr(:call, part, shared...)
    k = findfirst(p -> _exact_equal(first(p), call), ctx.parts)
    name = k === nothing ? Symbol(ctx.prefix, "_part_", length(ctx.parts) + 1) : last(ctx.parts[k])
    k === nothing && push!(ctx.parts, call => name)
    term = _spf_times(name, x, _spf_call(:*, x.orig, name))
    _spf_note_moved!(ctx, term, _SPFTerm[x, _spf_shared(name)])
    term
end

function _spf_callterm(e::Expr, env, ctx::_SPFCtx)
    callee = e.args[1]
    callee isa Symbol && (haskey(env, callee) || callee in ctx.percell) && throw(_SPFAbort())
    if callee isa Expr
        head = _spf_term(callee, env, ctx)
        _spf_isshared(head) || throw(_SPFAbort())
        callee = head.orig
    end
    args = e.args[2:end]
    terms = _SPFTerm[_spf_term(a, env, ctx) for a in args]
    orig = Expr(:call, callee, Any[t.orig for t in terms]...)
    all(_spf_isshared, terms) && return _spf_shared(orig)
    f = _rw_resolve(callee, @__MODULE__)
    if f === nothing
        # A call through the callables table (`__callables__[k]`) of a function.
        slot = _callable_slot(callee)
        slot !== nothing && slot <= length(ctx.ops) && ctx.ops[slot] isa Function &&
            (f = ctx.ops[slot])
    end
    product = f === nothing ? nothing : _spf_product_term(f, terms, ctx)
    product === nothing || return product
    if f === ifelse && length(terms) == 3 && ctx.guarded == 0 &&
            _spf_isshared(terms[1]) && !(terms[1].orig isa Bool) &&
            _spf_isshared(terms[2]) != _spf_isshared(terms[3])
        # Decided once per call, like a lazy guard: the factored cell assumes
        # the condition that selects the shared operand. `ifelse` evaluates
        # both operands, so the cell still computes the other one.
        value = _spf_isshared(terms[2])
        push!(ctx.atoms, terms[1].orig => value)
        push!(ctx.effects, terms[value ? 3 : 2].orig)
        return terms[value ? 2 : 3]
    end
    term = _spf_algebra(f, callee, args, terms, orig, ctx)
    _spf_note_moved!(ctx, term, terms)
    term
end

# The term of a call of `f` with an operand of the cell: arithmetic where `f`
# is, and the call as written otherwise.
function _spf_algebra(f, callee, args, terms::Vector{_SPFTerm}, orig::Expr, ctx::_SPFCtx)
    if f === Base.identity && length(terms) == 1
        x = only(terms)
        return _SPFTerm(x.a, x.c, x.t, orig, x.entry, x.met)
    elseif f === Base.:+
        result = terms[1]
        for k in 2:length(terms)
            result = _spf_add(result, terms[k], k == length(terms) ? orig : nothing, ctx)
        end
        return length(terms) == 1 ? _SPFTerm(result.a, result.c, result.t, orig, result.entry, result.met) : result
    elseif f === Base.:- && length(terms) == 1
        return _spf_neg(terms[1], orig)
    elseif f === Base.:- && length(terms) == 2
        return _spf_add(terms[1], _spf_neg(terms[2], _spf_call(:-, terms[2].orig)), orig, ctx)
    elseif f === Base.:* || f === _native_mul
        cells = findall(!_spf_isshared, terms)
        if length(cells) == 1
            k = only(cells)
            shared = Any[t.orig for (j, t) in enumerate(terms) if j != k]
            s = foldl(_spf_mul, shared; init = nothing)
            return _spf_times(s, terms[k], orig)
        elseif length(cells) == 2
            sq = _spf_square_product(terms, cells, orig)
            sq === nothing || return sq
        end
        return _spf_cell(orig)
    elseif f === Base.:/ && length(terms) == 2 && _spf_isshared(terms[2]) && !_spf_isshared(terms[1])
        return _spf_times(_spf_call(:inv, terms[2].orig), terms[1], orig)
    # A shared factor passes through an integer power, `literal_pow`, `abs` and
    # `abs2` of `c * t`; `_spf_plate` guards extracted squares and powers with
    # `_plate_square_sum_usable` / `_plate_power_range_key` against subnormal
    # range loss.
    elseif f === Base.:^ && length(terms) == 2 && args[2] isa Int && !_spf_isshared(terms[1]) &&
            terms[1].a === nothing
        x = terms[1]
        return _SPFTerm(nothing, x.c === nothing ? nothing : Expr(:call, callee, x.c, args[2]),
                        Expr(:call, callee, x.t, args[2]), orig)
    elseif f === Base.literal_pow && length(terms) == 3 &&
            _rw_resolve(args[1], @__MODULE__) === Base.:^ && !_spf_isshared(terms[2]) &&
            terms[2].a === nothing && _spf_val_int(args[3]) !== nothing
        x = terms[2]
        return _SPFTerm(nothing, x.c === nothing ? nothing : Expr(:call, callee, args[1], x.c, args[3]),
                        Expr(:call, callee, args[1], x.t, args[3]), orig)
    elseif f === Base.abs && length(terms) == 1 && terms[1].a === nothing
        x = terms[1]
        return _SPFTerm(nothing, x.c === nothing ? nothing : Expr(:call, callee, x.c),
                        Expr(:call, callee, x.t), orig, x.entry)
    elseif f === Base.abs2 && length(terms) == 1 && terms[1].a === nothing
        x = terms[1]
        return _SPFTerm(nothing, x.c === nothing ? nothing : Expr(:call, callee, x.c),
                        Expr(:call, callee, x.t), orig)
    end
    f === Base.getindex && return _spf_cell(orig, 2)
    _any_of(g -> g === f, (Base.identity, Base.float, Base.abs, Base.min, Base.max, Base.ifelse)) ||
        f isa Type && f <: AbstractFloat || return _spf_cell(orig)
    _spf_cell(orig, _spf_handed_on(terms...))
end
# `entry` of a value that is one of `terms` as it stands, or its size, or that in another type.
_spf_handed_on(terms...) = maximum(x -> x.a === nothing ? _spf_entry(x) : 0, terms)

# Whole numbers. Taking a part out of a sum or product is the same number for
# real arithmetic, and up to rounding for floating-point numbers. For whole
# numbers it is not: `0xff + 0x03` is `0x02`, and so a cell's `i + s` over
# `UInt8` data is not `i` with `s` added after the sum. The types of a cell are
# not known here. So each call that something is moved through is noted with
# - the call as written, step by step (`0x02 * i * a` is `0x02 * i` first), and what the
#   pass forms in its place (`1.5i + 1.5j` as `1.5(i + j)`, `(i / s)^2` as
#   `inv(s)^2 * i^2`): none of them may be a whole number;
# - its shared operands, which leave the cell: a whole number would be
#   multiplied by the number of cells, or by another one. A whole literal is
#   left out, as `_spf_plate` judges it by its value.
# `_plate_moves_no_whole` asks for the types where the plate is compiled, and the plate's
# own loop runs if one can be a whole number.
_spf_moved(x::_SPFTerm, ctx::_SPFCtx) = !_spf_isshared(x) &&
    (x.a !== nothing || x.c !== nothing || haskey(ctx.moved, x.orig))
function _spf_note_moved!(ctx::_SPFCtx, term::_SPFTerm, terms::Vector{_SPFTerm})
    # A call that stays as written moves nothing.
    (_spf_isshared(term) || term.t === term.orig) && return
    _spf_moved(term, ctx) || _any_of(x -> _spf_moved(x, ctx), terms) || return
    operations = Any[term.orig]
    f = _rw_resolve(term.orig.args[1], @__MODULE__)
    (f === Base.:+ || f === Base.:* || f === _native_mul) &&
        append!(operations, Any[Expr(:call, term.orig.args[1:k]...) for k in 3:length(terms)])
    _spf_formed!(operations, term.t, terms)
    ctx.moved[term.orig] = (; operations,
        leaving = Any[x.orig for x in terms if _spf_isshared(x) && _spf_whole_literal(x.orig, big) === nothing],
        through = Any[x.orig for x in terms if _spf_moved(x, ctx)])
    nothing
end
# The calls in a per-cell part that no operand's part holds already.
function _spf_formed!(out::Vector{Any}, t, terms::Vector{_SPFTerm})
    Meta.isexpr(t, :call) && !_any_of(x -> _exact_equal(x.t, t), terms) || return out
    push!(out, t)
    foreach(a -> _spf_formed!(out, a, terms), @view t.args[2:end])
    out
end

# The operations and the shared values of the cell's value `value` as two
# lists of statements that each end in a tuple of them; `nothing` where
# nothing was moved, and `missing` where something was moved through code that
# has no note, so that nobody can ask. `kept` holds the cell's statements.
function _spf_question(ctx::_SPFCtx, value, result::_SPFTerm, kept)
    statements = Dict{Symbol,Any}(kept)
    operations, leaving, open = Any[], Any[], Any[value]
    result.a === nothing && result.c === nothing && empty!(open)
    # `_spf_plate` multiplies by a literal factor in the cell.
    result.c === nothing || result.c == -1 || _spf_reads_value(result.c) ||
        push!(operations, _spf_scale(result.c, result.t))
    while !isempty(open)
        x = pop!(open)
        ahead = length(open)
        if x isa Symbol && _symbol_haskey(statements, x)
            push!(open, statements[x])
        elseif haskey(ctx.moved, x)
            noted = ctx.moved[x]
            append!(operations, noted.operations)
            append!(leaving, noted.leaving)
            append!(open, noted.through)
            continue
        elseif Meta.isexpr(x, :if, 3)
            # A cell's own condition that selects one arm (`_spf_cell_selection`).
            for held in ctx.held
                held === x.args[1] && push!(open, x.args[3])
                Meta.isexpr(held, :call, 2) && held.args[2] === x.args[1] && push!(open, x.args[2])
            end
        end
        length(open) == ahead && return missing
    end
    isempty(operations) && return nothing
    before = Pair{Symbol,Any}[]
    for bindings in (ctx.parts, ctx.factors, ctx.reads), (rhs, name) in bindings
        push!(before, name => rhs)
    end
    append!(before, kept)
    map((_exact_unique(operations), _exact_unique(leaving))) do asked
        needed = Set{Symbol}()
        foreach(x -> _spf_names!(needed, x), asked)
        body = Any[Expr(:tuple, asked...)]
        for (name, rhs) in reverse(before)
            name in needed || continue
            pushfirst!(body, Expr(:(=), name, rhs))
            _spf_names!(needed, rhs)
        end
        body
    end
end

# The whole number that literals alone give, `nothing` for anything else.
function _spf_whole_literal(ex, of = identity)
    ex isa Integer && return of(ex)
    Meta.isexpr(ex, :call) || return nothing
    f, args = _rw_resolve(ex.args[1], @__MODULE__), ex.args[2:end]
    if f === Base.literal_pow && length(args) == 3
        f, args = Base.:^, Any[args[2], _spf_val_int(args[3])]
    end
    _any_of(g -> g === f, (Base.:+, Base.:-, Base.:*, _native_mul, Base.:^, Base.abs, Base.abs2)) || return nothing
    values = Any[_spf_whole_literal(a, of) for a in args]
    _any_of(isnothing, values) || f === Base.:^ && last(values) < 0 ? nothing : f(values...)
end
# Whether an operation on literals wraps around in `ex`, as `0x80 * 0x02` does.
_spf_literal_wraps(ex) = ex isa Expr && (_any_of(_spf_literal_wraps, ex.args) ||
    _spf_whole_literal(ex) != _spf_whole_literal(ex, big))
# Whether a literal is too large to be multiplied by a number of cells.
_spf_large_literal(ex) = (n = _spf_whole_literal(ex, big); n !== nothing && abs(n) > typemax(Int32))

_spf_val_int(::Val{N}) where {N} = N isa Int ? N : nothing
_spf_val_int(ex) = Meta.isexpr(ex, :call, 2) &&
    _rw_resolve(ex.args[1], @__MODULE__) === Base.Val &&
    ex.args[2] isa Int ? ex.args[2] : nothing

# Peel signs and multiplicative factors out of a shared coefficient expression.
function _spf_mul_factors!(factors::Vector{Any}, c)
    c === nothing && return false
    c === -1 && return true
    if _spf_negated(c)
        return !_spf_mul_factors!(factors, c.args[2])
    elseif Meta.isexpr(c, :call) &&
            _identical_in(_rw_resolve(c.args[1], @__MODULE__), (Base.:*, _native_mul))
        neg = false
        for a in @view c.args[2:end]
            neg = xor(neg, _spf_mul_factors!(factors, a))
        end
        return neg
    end
    push!(factors, c)
    false
end

# Split two shared factor lists into `(common, rem_x, rem_y)` by structural equality.
function _spf_common_factors(fx::Vector{Any}, fy::Vector{Any})
    common = Any[]
    rem_x = Any[]
    used = falses(length(fy))
    for a in fx
        j = findfirst(i -> !used[i] && _exact_equal(fy[i], a), eachindex(fy))
        if j === nothing
            push!(rem_x, a)
        else
            used[j] = true
            push!(common, a)
        end
    end
    rem_y = Any[fy[i] for i in eachindex(fy) if !used[i]]
    common, rem_x, rem_y
end

# Factor a product of two cell terms with the same per-cell base (`z * z`,
# `-0.5 * z * z`, `(-0.5 * z) * z`, `(-z) * z`, etc.) as a square.
function _spf_square_product(terms::Vector{_SPFTerm}, cells::Vector{Int}, orig)
    x, y = terms[cells[1]], terms[cells[2]]
    same_base = _exact_equal(x.t, y.t)
    x.a === nothing && y.a === nothing && same_base || return nothing
    fx, fy = Any[], Any[]
    neg = xor(_spf_mul_factors!(fx, x.c), _spf_mul_factors!(fy, y.c))
    common, rem_x, rem_y = _spf_common_factors(fx, fy)
    # Two independent non-shared factors (e.g. `(t / s1) * (t / s2)`) can cancel
    # overflow/underflow when multiplied before the loop; require one side to be
    # a shared multiple of the other, with at most one extra factor.
    isempty(rem_x) || isempty(rem_y) || return nothing
    rem = isempty(rem_x) ? rem_y : rem_x
    length(rem) <= 1 || return nothing
    shared = Any[t.orig for (j, t) in enumerate(terms) if j != cells[1] && j != cells[2]]
    # Without a runtime shared factor inside the square, reordering a non-sign
    # multiplier across the square (`(-0.5 * t) * t` -> `-0.5 * t^2`) can
    # overflow without a runtime fallback guard.
    c_common = foldl(_spf_mul, common; init = nothing)
    if !_spf_reads_value(c_common) && (!isempty(rem) || !isempty(shared))
        return nothing
    end
    c_sq = c_common === nothing ? nothing : _spf_call(:^, c_common, 2)
    c_extra = foldl(_spf_mul, Any[shared; rem]; init = nothing)
    if neg
        c_extra = c_extra === nothing ? -1 : _spf_neg(c_extra)
    end
    c_out = c_extra === -1 ? (c_sq === nothing ? -1 : _spf_neg(c_sq)) : _spf_mul(c_extra, c_sq)
    _SPFTerm(nothing, c_out, _spf_call(:^, x.t, 2), orig)
end
# `_spf_add` with an `orig` of `nothing` is an intermediate of an n-ary sum.
_spf_add(x::_SPFTerm, y::_SPFTerm, ::Nothing, ctx) =
    _spf_add(x, y, _spf_call(:+, x.orig, y.orig), ctx)

# --- the loop -----------------------------------------------------------------

# Names bound anywhere in `ex` by assignment or `local`.
function _spf_bound!(out::Set{Symbol}, ex)
    ex isa Expr || return out
    ex.head in (:quote, :inert) && return out
    if ex.head === :(=) && ex.args[1] isa Symbol
        push!(out, ex.args[1])
    elseif ex.head === :local
        for a in ex.args
            a isa Symbol && push!(out, a)
        end
    end
    foreach(a -> _spf_bound!(out, a), ex.args)
    out
end
# Names `ex` reads.
_spf_names!(out::Set{Symbol}, ex) = ex isa Symbol ? push!(out, ex) :
    ex isa Expr && !(ex.head in (:quote, :inert)) ? (foreach(a -> _spf_names!(out, a), ex.args); out) : out

# The factored cell of a summed plate's cell statements, or `nothing`.
function _spf_factor(cellbody::Expr, index::Symbol, ops, recipes = nothing)
    statements = Any[s for s in cellbody.args if !(s isa LineNumberNode)]
    isempty(statements) && return nothing
    last_statement = statements[end]
    Meta.isexpr(last_statement, :(=), 2) || return nothing
    accumulator, update = last_statement.args
    # Factoring a shared coefficient distributes over the additive update.
    # The three-operand log fold has no such distributive identity.
    accumulator isa Symbol &&
        _index_run_call(update, GlobalRef(@__MODULE__, :_plate_total_add), 2) &&
        update.args[2] === accumulator && update.args[3] isa Symbol || return nothing
    value = update.args[3]
    percell = _spf_bound!(Set{Symbol}(), cellbody)
    push!(percell, index)
    ctx = _SPFCtx(index, percell, Pair{Any,Bool}[], Pair{Any,Symbol}[],
                  Symbol(accumulator, _spf_mark()), ops, recipes, Any[], 0, Pair{Any,Symbol}[],
                  Pair{Any,Symbol}[], Any[], Tuple{Symbol,_SPFTerm,Int}[], 0)
    env = Dict{Symbol,_SPFTerm}()
    kept = Pair{Symbol,Any}[]
    # Operands a decided `ifelse` does not use: every cell still computes them.
    unused = Set{Symbol}()
    # The statements whose value the cells share: a local for the value as
    # written, the statement's name and its term.
    shared = Tuple{Symbol,Symbol,_SPFTerm}[]
    try
        for s in statements[1:end-1]
            Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol || return nothing
            name = s.args[1]
            name === accumulator && return nothing
            term = _spf_term(s.args[2], env, ctx)
            for operand in ctx.effects
                local_name = Symbol(ctx.prefix, "_unused_", length(unused) + 1)
                push!(unused, local_name)
                push!(kept, local_name => operand)
            end
            empty!(ctx.effects)
            if _spf_isshared(term)
                env[name] = term
                if term.orig isa Expr
                    local_name = Symbol(ctx.prefix, "_shared_", length(shared) + 1)
                    push!(shared, (local_name, name, term))
                    push!(kept, local_name => term.orig)
                end
            else
                push!(kept, name => term.orig)
                # Structure worth taking out is read as algebra; otherwise
                # the statement's value is read by its name.
                env[name] = term.a === nothing && term.c === nothing ? _spf_cell(name, term.entry) :
                    _SPFTerm(term.a, term.c, term.t, name, term.entry, term.met)
            end
        end
    catch err
        err isa _SPFAbort && return nothing
        rethrow()
    end
    _symbol_haskey(env, value) || return nothing
    result = env[value::Symbol]
    _spf_isshared(result) && return nothing
    a, c, t = result.a, result.c, result.t
    isempty(ctx.atoms) && !_spf_reads_value(a) && !_spf_reads_value(c) && return nothing
    # The statements the per-cell part and the cells' own conditions read, in
    # their order.
    held = _exact_unique(ctx.held)
    needed = union!(_spf_names!(Set{Symbol}(), t), unused)
    foreach(condition -> _spf_names!(needed, condition), held)
    # Julia runs every statement of a cell, and a statement may throw. One that
    # nothing reads stays in the cell. So does a shared one that is read only
    # under a condition: its value is written out where it is read, so it
    # would be computed only there. A shared one that code of every cell reads
    # is computed there, or once for all cells as part of `a` or `c`.
    for (name, _) in kept
        name !== value && _symbol_haskey(env, name) && !_spf_seen(ctx, name, env[name]) &&
            push!(needed, name)
    end
    for (local_name, name, term) in shared
        _spf_seen(ctx, name, term, 0) || push!(needed, local_name)
    end
    keep = Pair{Symbol,Any}[]
    for (name, rhs) in reverse(kept)
        name in needed || continue
        pushfirst!(keep, name => rhs)
        _spf_names!(needed, rhs)
    end
    # The folded factors the per-cell part still reads.
    factors = Pair{Symbol,Any}[name => value for (value, name) in ctx.factors if name in needed]
    leaving = Any[a, c]
    foreach(factor -> _spf_reads_value(last(factor)) && push!(leaving, last(factor)), factors)
    read = copy(needed)
    foreach(ex -> _spf_names!(read, ex), leaving)
    foreach(part -> last(part) in read && push!(leaving, first(part)), ctx.parts)
    _spf_left(result, leaving) && return nothing
    question = _spf_question(ctx, value, result, kept)
    question === missing && return nothing
    # Each read as the cell spells it (`_rw_read_parts`), computed first.
    reads = Any[Expr(:(=), name, Expr(:block, Expr(:inbounds, true),
                     Expr(:local, Expr(:(=), Symbol(name, :_value), call)),
                     Expr(:inbounds, :pop), Symbol(name, :_value)))
                for (call, name) in ctx.reads if name in needed]
    # A condition of the cells and the answer it needs.
    atoms = _exact_unique((p, q) -> last(p) === last(q) && _exact_equal(first(p), first(q)), ctx.atoms)
    (; accumulator, a, c, t, atoms, held, prefix = ctx.prefix,
       question,
       parts = Any[Expr(:(=), name, call) for (call, name) in ctx.parts],
       factors,
       statements = Any[reads; Any[Expr(:(=), name, rhs) for (name, rhs) in keep]])
end

# `ex` (a plate's `@simd` loop) with its cell statements after the index
# replaced by `statements`.
function _spf_with_cell(ex::Expr, index::Symbol, statements::Vector{Any})
    done = Ref(false)
    _index_run_replace(ex) do node
        done[] && return node
        node.head === :block || return node
        body = Any[a for a in node.args if !(a isa LineNumberNode)]
        isempty(body) && return node
        first_statement = body[1]
        Meta.isexpr(first_statement, :(=), 2) && first_statement.args[1] === index &&
            _index_run_call(first_statement.args[2], GlobalRef(Base, :CartesianIndex), 1) ||
            return node
        done[] = true
        Expr(:block, first_statement, statements...)
    end
end

# For a sum of squares, a normal mean bounds the total absolute rounding
# error from subnormal cell squares by ordinary relative rounding error.
# Checking only the sum would miss many subnormal squares summing to normal.
# A wider sum or factor cannot certify the precision of a narrower power.
@inline _plate_square_sum_usable(partial::AbstractFloat, count) =
    isfinite(partial) && partial >= count * floatmin(partial)
@inline _plate_square_sum_usable(partial::T, count, term::T, factor::T) where {T<:AbstractFloat} =
    _plate_square_sum_usable(partial, count)
@inline _plate_square_sum_usable(partial, count, term, factor) = false

# The base expression of a cell square (`t^2`, `literal_pow(^, t, Val(2))`,
# `abs2(t)`, or `t * t`), or `nothing`.
function _spf_square_base(ex)
    ex isa Expr && ex.head === :call || return nothing
    f = _rw_resolve(ex.args[1], @__MODULE__)
    if f === Base.:^ && length(ex.args) == 3 && ex.args[3] === 2
        return ex.args[2]
    elseif f === Base.abs2 && length(ex.args) == 2
        return ex.args[2]
    elseif f === Base.literal_pow && length(ex.args) == 4 &&
            _rw_resolve(ex.args[2], @__MODULE__) === Base.:^ && _spf_val_int(ex.args[4]) === 2
        return ex.args[3]
    elseif (f === Base.:* || f === _native_mul) && length(ex.args) == 3 && _exact_equal(ex.args[2], ex.args[3])
        return ex.args[2]
    end
    nothing
end

# The base expression of a cell power `p >= 2` (`t^p`, `literal_pow(^, t, Val(p))`,
# `abs2(t)`, or `t * t`), or `nothing`.
function _spf_power_base(ex)
    base = _spf_square_base(ex)
    base === nothing || return base
    ex isa Expr && ex.head === :call || return nothing
    f = _rw_resolve(ex.args[1], @__MODULE__)
    if f === Base.:^ && length(ex.args) == 3 && ex.args[3] isa Int && ex.args[3] >= 2
        return ex.args[2]
    elseif f === Base.literal_pow && length(ex.args) == 4 &&
            _rw_resolve(ex.args[2], @__MODULE__) === Base.:^
        n = _spf_val_int(ex.args[4])
        n !== nothing && n >= 2 && return ex.args[3]
    end
    nothing
end

# The factor `c` step by step. `c * (inv(b) * inv(b))` can be a normal number where
# `inv(b) * inv(b)` has lost digits, so each value multiplied into the factor and each product
# and power on the way gets a name, which is checked as well (`_plate_step_usable`), also
# where the author wrote only numbers. A sign and a size lose nothing. `made` holds
# `step => its name` and `statements` what each name is, in order and each once; what is
# returned computes `c` from the names.
function _spf_factor_steps!(statements::Vector{Pair{Symbol,Any}}, made::Vector{Pair{Any,Symbol}}, c, prefix)
    c isa Symbol || c isa Expr || return c
    k = findfirst(m -> _exact_equal(first(m), c), made)
    k === nothing || return last(made[k])
    if c isa Symbol
        push!(made, c => c)
        push!(statements, c => c)
        return c
    end
    value = c
    if c.head === :call
        operands = _spf_step_operands(c)
        value = Expr(:call, Any[k in operands ? _spf_factor_steps!(statements, made, a, prefix) : a
                                for (k, a) in enumerate(c.args)]...)
        f = _rw_resolve(c.args[1], @__MODULE__)
        (f === Base.:- || f === Base.abs) && length(c.args) == 2 && return value
    end
    name = Symbol(prefix, "_step_", length(statements) + 1)
    push!(statements, name => value)
    push!(made, c => name)
    name
end
# The arguments of the call `c` that are steps of their own: none of a call of the author's.
function _spf_step_operands(c::Expr)
    f = _rw_resolve(c.args[1], @__MODULE__)
    f === Base.:* || f === _native_mul ? (2:length(c.args)) : f === Base.literal_pow ? (3:3) :
        f === Base.:^ || f === Base.abs2 || f === Base.inv ||
        (f === Base.:- || f === Base.abs) && length(c.args) == 2 ? (2:2) : (1:0)
end
# Statements that compute the factor `c` as `name` and clear `fast` unless it can be used. What is
# computed and then discarded is still differentiated, with a zero adjoint, and zero times an
# infinite slope is NaN: the slope of `r^2` is `2r`, that of `inv(b)` is `inv(b)^2`. So the sizes of the values
# decide (`_plate_step`), before any step is computed, and the steps are computed from values that are 1 where the
# factor cannot be used (`_plate_safe_operand`). A call of the author's is evaluated once.
function _spf_factor_admitted(fast::Symbol, name::Symbol, c, prefix)
    statements = Pair{Symbol,Any}[]
    value = _spf_factor_steps!(statements, Pair{Any,Symbol}[], c, prefix)
    # The last step is the factor.
    !isempty(statements) && first(statements[end]) === value && (value = last(pop!(statements)))
    known(x) = Meta.isexpr(x, :call) && !isempty(_spf_step_operands(x::Expr))
    through(f, x::Expr) = (operands = _spf_step_operands(x);
        Expr(:call, Any[k in operands ? f(a) : a for (k, a) in enumerate(x.args)]...))
    # The operand of an `inv` stays as it is where it can, so that `inv(s)` with `s = exp(u)` is still `exp(-u)`.
    whole(a) = a isa Symbol && !(a in own) || a isa Expr && !known(a) ? a : using_(a)
    function keeping(x::Expr)
        _rw_resolve(x.args[1], @__MODULE__) === Base.inv || return through(using_, x)
        a = whole(x.args[2])
        Expr(:if, fast, Expr(:call, x.args[1], a), Expr(:call, GlobalRef(@__MODULE__, :_plate_unused), a))
    end
    usable(check, x) = Expr(:(=), fast, Expr(:call, GlobalRef(@__MODULE__, check), x))
    safe(x) = Expr(:call, GlobalRef(@__MODULE__, :_plate_safe_operand), fast, x)
    calls, kept = Any[], Any[]
    own = Set{Symbol}(step for (step, computed) in statements if known(computed))
    tried, used = Dict{Symbol,Symbol}(), Dict{Symbol,Symbol}()
    for (step, computed) in statements
        known(computed) ? (tried[step] = Symbol(step, "_tried")) :
            step === computed || push!(calls, Expr(:(=), step, computed))
        # A shared value has the name of this factor too: another plate can be divided by the same one.
        # It can be called `step_2` itself.
        used[step] = step === computed ? Symbol(prefix, "_shared_", step, "_used") : Symbol(step, "_used")
    end
    # `-` and `abs` have no name of their own, stand around the name of a step, and change no size.
    signed(x) = length(x.args) == 2 && _identical_in(_rw_resolve(x.args[1], @__MODULE__), (Base.:-, Base.abs))
    sized(a) = known(a) && signed(a) ? sized(a.args[2]) :
        Expr(:call, GlobalRef(@__MODULE__, :_plate_size), a isa Symbol ? get(tried, a, a) : a)
    try_call(x) = signed(x) ? sized(x) : Expr(:call, GlobalRef(@__MODULE__, :_plate_step), through(sized, x).args...)
    using_(a) = a isa Symbol ? used[a] : known(a) ? keeping(a) : safe(a)
    decided = if known(value)
        usable(:_plate_factor_usable, try_call(value))
    else
        push!(calls, Expr(:(=), name, value))
        usable(:_plate_factor_usable, name)
    end
    for (step, computed) in reverse(statements)
        decided = Expr(:block, (known(computed) ? (Expr(:(=), tried[step], try_call(computed)),) : ())...,
                       usable(:_plate_step_usable, get(tried, step, step)), Expr(:if, fast, decided))
    end
    for (step, computed) in statements
        push!(kept, Expr(:(=), used[step], known(computed) ? keeping(computed) : safe(step)))
    end
    known(value) && push!(kept, Expr(:(=), name, keeping(value)))
    Expr(:if, fast, Expr(:block, calls..., decided, kept...))
end
# Whether the pass formed `c`, or it reads a value. A literal and its negative stay in the cell as they are.
_spf_formed_factor(c) = _spf_reads_value(c) || c isa Expr && !(_spf_negated(c) && !(c.args[2] isa Expr))

# A composed cell (for example a sum of powers) cannot use the single
# square's error bound. Check each moved power instead. Integer min keeps
# this check a vectorizable reduction.
function _spf_power_checks!(checks, ex, factor)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return checks
    base = _spf_power_base(ex)
    base === nothing || push!(checks, Expr(:call, GlobalRef(@__MODULE__, :_plate_power_range_key), ex, base, factor))
    foreach(a -> _spf_power_checks!(checks, a, factor), ex.args)
    checks
end

@inline _plate_power_range_key(power::Float64, base, factor::Float64) =
    ifelse(iszero(base), _plate_full_key(), _plate_key(abs(power)))
@inline _plate_power_range_key(power::T, base, factor::T) where {T<:AbstractFloat} =
    ifelse(abs(power) >= floatmin(power) || iszero(base), _plate_full_key(), zero(_plate_full_key()))
@inline _plate_power_range_key(power, base, factor) = zero(_plate_full_key())
# The bits of a number that is not negative, as a whole number in the same order, and the largest such number.
# A shader keeps a `Float64` in 32 bits and has methods of its own for these two (`storage.jl` of ReactiveKernelsWGSL).
@inline _plate_key(x::Float64) = reinterpret(UInt64, x)
@inline _plate_full_key() = typemax(UInt64)

# A condition the cells share is decided once only where that changes nothing a
# caller observes (CONTRIBUTING.md, Lazy branches). Statements that set `fast`,
# which says whether the plate has cells, to whether it does and `atoms` hold.
#
# A condition of comparisons and arithmetic, such as a law's `scale > 0`, asks
# Julia about each call of it (`_spf_plain_queries!`). Any other is a program of
# its own, asked for beside one of the first cell (`_plate_decided_once`).
# `visible` names what the plate's surroundings bind. `nothing` where the
# programs would take too many values.
function _spf_decided(fast::Symbol, atoms, axes, index::Symbol, cellbody::Expr, ops, visible::Set{Symbol})
    holds(atom, value) = value ? atom : Expr(:call, _spf_ref(:!), atom)
    plain = Any[]
    if _all_of(((atom, value),) -> _spf_plain_queries!(plain, atom, true, ops) &&
                                   (push!(plain, holds(atom, value)); true), atoms)
        isempty(plain) && return Any[]
        return Any[:($fast = $(foldl((x, y) -> Expr(:&&, x, y), plain; init = fast)))]
    end
    condition = foldr((x, y) -> Expr(:&&, x, y),
                      Any[holds(atom, value) for (atom, value) in atoms]; init = true)
    # The last statement adds the cell's value to the running total.
    statements = Any[s for s in cellbody.args if !(s isa LineNumberNode)]
    cell = Expr(:block, Expr(:(=), index, Expr(:call, GlobalRef(@__MODULE__, :_plate_first_cell), axes)),
                statements[1:end-1]...)
    both = Expr(:block, condition, cell)
    decided = _spf_program_call(:_plate_decided_once, Any[condition], Any[cell.args..., nothing], visible)
    decided === nothing && return nothing
    Any[Expr(:if, fast, Expr(:block, Expr(:(=), fast, decided))),
        Expr(:if, fast, Expr(:block, Expr(:(=), fast, condition)))]
end

# The call `name(first, second, values...)` of two programs, each a list of
# statements, over the names around the plate that they read. `nothing` where
# these are too many values.
function _spf_program_call(name::Symbol, first::Vector{Any}, second::Vector{Any}, visible::Set{Symbol})
    both = Expr(:block, Expr(:block, first...), Expr(:block, second...))
    own = _program_bound!(Set{Symbol}(), both)
    captures = Symbol[name for name in _program_symbols!(Symbol[], Set{Symbol}(), both)
                      if _symbol_in(name, visible) && !_symbol_in(name, own)]
    length(captures) <= _PLATE_CALL_MAX_ARGUMENTS || return nothing
    program(body) = _PlateProgram(Expr(:function, Expr(:tuple, captures...), Expr(:block, body...)))
    Expr(:call, GlobalRef(@__MODULE__, name), program(first), program(second), captures...)
end

# Statements that set `fast` to `condition` where no whole number is moved
# (`_spf_question`), or `nothing` where the programs would take too many values.
# The question comes first: Julia knows its answer from the types, and then
# compiles no factored loop where the plate's own loop runs in any case.
function _spf_moves_no_whole(fast::Symbol, condition, question, axes, index::Symbol, visible::Set{Symbol})
    question === nothing && return Any[Expr(:(=), fast, condition)]
    cell = Expr(:(=), index, Expr(:call, GlobalRef(@__MODULE__, :_plate_first_cell), axes))
    operations, leaving = map(body -> Any[cell, body...], question)
    asked = _spf_program_call(:_plate_moves_no_whole, operations, leaving, visible)
    asked === nothing ? nothing :
        Any[Expr(:(=), fast, asked), Expr(:if, fast, Expr(:block, Expr(:(=), fast, condition)))]
end

# The questions under which the condition `e` of comparisons and arithmetic is
# decided once: whether each call in it, asked before it is evaluated, always
# gives the same value and cannot throw for the types of its operands. False
# for any other condition. `decides` where `e` has to be a `Bool`.
const _SPF_PLAIN_CALLS = (>, <, >=, <=, ==, !=, !, &, |, +, -, *, /, abs, inv, min, max,
    isfinite, isnan, isinf, iszero, isone, signbit, isinteger)
function _spf_plain_queries!(queries::Vector{Any}, e, decides::Bool, ops)
    if e isa Symbol
        decides && push!(queries, Expr(:call, GlobalRef(Core, :isa), e, GlobalRef(Core, :Bool)))
        return true
    end
    e isa Expr || return e isa (decides ? Bool : Number)
    if e.head === :&& || e.head === :||
        # The right side is asked for only where the cells evaluate it.
        left, right = Any[], Any[]
        _spf_plain_queries!(left, e.args[1], true, ops) || return false
        _spf_plain_queries!(right, e.args[2], true, ops) || return false
        append!(queries, left)
        isempty(right) && return true
        asked = foldl((x, y) -> Expr(:&&, x, y), right)
        push!(queries, e.head === :&& ? Expr(:||, Expr(:call, _spf_ref(:!), e.args[1]), asked) :
                                        Expr(:||, e.args[1], asked))
        return true
    end
    e.head === :call || return false
    f = _rw_resolve(e.args[1], @__MODULE__)
    slot = f === nothing ? _callable_slot(e.args[1]) : nothing
    slot === nothing || slot > length(ops) || (f = ops[slot])
    _any_of(g -> g === f, _SPF_PLAIN_CALLS) || return false
    _all_of(a -> _spf_plain_queries!(queries, a, f === !, ops), @view e.args[2:end]) || return false
    asked = decides ? :_plate_condition_movable : :_plate_operand_movable
    push!(queries, Expr(:call, GlobalRef(@__MODULE__, asked), e.args...))
    true
end

# The factored form of one plate loop, or `nothing`.
function _spf_plate(ex::Expr, ops, recipes, visible)
    plate = _index_run_simd_plate(ex)
    plate === nothing && return nothing
    axes, index, cellbody = plate
    factored = _spf_factor(cellbody, index, ops, recipes)
    factored === nothing && return nothing
    (; accumulator, a, c, t, atoms, held, prefix, parts, factors, question) = factored
    (_spf_literal_wraps(a) || _spf_literal_wraps(c) || _spf_large_literal(a)) && return nothing
    fast, partial, count, term, total, factor, precise, selected = (Symbol(prefix, s) for s in
        ("", "_partial", "_count", "_term", "_total", "_factor", "_precise", "_held"))
    runtime = _spf_reads_value(c)
    # A nontrivial literal coefficient can change the range of the reduction
    # when moved after it, so it stays in the sum: each cell's term keeps the
    # per-cell weighting as written. A sign alone does not change the
    # magnitude of the terms or partials. What leaves the sum is then only
    # what the cells share (a term such as `-log(scale)`, a decided guard);
    # a plate with neither keeps its own loop.
    if !runtime && c !== nothing && c != -1
        isempty(atoms) && !_spf_reads_value(a) && return nothing
        if _spf_formed_factor(c)
            push!(factors, Symbol(prefix, "_literal") => c)
            c = first(factors[end])
        end
        t, c = _spf_scale(c, t), nothing
    end
    square = _spf_square_base(t) !== nothing
    checks = runtime && !square ? _exact_unique(_spf_power_checks!(Any[], t, factor)) : Any[]
    # Whether a cell selected a shared value by its own condition
    # (`_spf_cell_selection`): each cell evaluates the condition, and the
    # factored total is kept only when none did. The flag is a `UInt8`: LLVM
    # vectorizes a sum beside an integer it accumulates, and not beside a
    # `Bool`, which left the whole loop scalar (todo 0048fw7).
    loop = _spf_with_cell(ex, index, Any[factored.statements...,
        (:($selected = $(_spf_ref(:|))($selected, $(_spf_ref(:rem))($h::$(_spf_ref(:Bool)), $(_spf_ref(:UInt8)))))
            for h in held)...,
        Expr(:(=), term, t),
        (:($precise = $(_spf_ref(:min))($precise, $check)) for check in checks)...,
        Expr(:(=), partial, Expr(:call, GlobalRef(@__MODULE__, :_plate_total_add), partial, term))])
    decided = _spf_decided(fast, atoms, axes, index, cellbody, ops, visible)
    condition = Expr(:&&, Expr(:call, _spf_ref(:>), count, 0),
                     Expr(:call, GlobalRef(Core, :isa), accumulator, _spf_ref(:Number)))
    asked = _spf_moves_no_whole(fast, condition, question, axes, index, visible)
    (decided === nothing || asked === nothing) && return nothing
    # A factor that reads a value is computed once, and the factored loop runs
    # only while it is a normal number: a zero, subnormal or infinite factor
    # would lose what each cell's own division keeps. Such a factor multiplies
    # a part the cell did not compute (`(x - location)^2` for `z^2`), which can
    # overflow where the cell's own value does not, so the factored total is
    # kept only when finite. A literal sign multiplies the cell's own
    # subexpressions, which overflow where the cell does, and is decided
    # before the loop alone: a factored loop whose result were
    # discarded would still be differentiated, its zero adjoint times an
    # infinite partial poisoning the shared values' derivatives with NaN.
    combined = _spf_scale(runtime ? factor : c, partial)
    a === nothing || (combined = _spf_call(:+, _spf_call(:*, count, a), combined))
    usable = runtime ? _spf_factor_admitted(fast, factor, c, factor) : nothing
    add = :($accumulator = $(GlobalRef(@__MODULE__, :_plate_total_add))($accumulator, $total))
    # The partial sum is checked before the factor multiplies it, and the
    # total before it is kept: every product on a path whose result is
    # discarded then has finite operands, so its zero adjoint stays zero.
    partial_ok = square ?
        :($(GlobalRef(@__MODULE__, :_plate_square_sum_usable))($partial, $count, $term, $factor)) :
        :($(_spf_ref(:isfinite))($partial))
    isempty(checks) || (partial_ok = :($precise >= $(GlobalRef(@__MODULE__, :_plate_key))($(_spf_ref(:floatmin))($(_spf_ref(:Float64)))) && $partial_ok))
    keep = runtime ? quote
        $fast = $partial_ok
        if $fast
            $total = $combined
            $fast = $(_spf_ref(:isfinite))($total)
            if $fast
                $add
            end
        end
    end : quote
        $total = $combined
        $add
    end
    # Checked first: a total discarded for a cell that selected a shared
    # value is then never formed.
    isempty(held) || (keep = quote
        $fast = $(_spf_ref(:iszero))($selected)
        if $fast
            $keep
        end
    end)
    factored_loop = quote
        if $fast
            $partial = $(GlobalRef(@__MODULE__, :_plate_run_seed))($accumulator)
            $((isempty(held) ? () : (:($selected = $(0x00)),))...)
            $loop
            $keep
        end
        if !$fast
            $ex
        end
    end
    # A shared part is computed where its condition holds, before the factor
    # that may read it.
    shared = isempty(parts) ? () : (Expr(:if, fast, Expr(:block, parts...)),)
    # A factor folded into the cell is admitted before the loop as the one
    # factor is: each is computed only while every earlier check held.
    folded = Any[_spf_factor_admitted(fast, name, value, name) for (name, value) in factors]
    Expr(:block,
         (runtime && square ? (Expr(:local, term),) : ())...,
         :($count = $(_spf_ref(:length))($(_spf_ref(:CartesianIndices))($axes))),
         asked...,
         decided...,
         shared...,
         folded...,
         (isempty(checks) ? () : (:($precise = $(GlobalRef(@__MODULE__, :_plate_full_key))()),))...,
         (usable === nothing ? () : (usable,))...,
         factored_loop.args...)
end

@inline _plate_factor_usable(c::AbstractFloat) = isfinite(c) && abs(c) >= floatmin(c)
# A factor whose type was unknown while the loop was generated can be an array
# (`w' * x` with one row `w'` for all cells), which no sum of numbers takes out.
@inline _plate_factor_usable(c) = c isa Number && isfinite(c)
# A step on the way to a factor. An array is one only in a product that the cell has as written.
@inline _plate_step_usable(c::AbstractFloat) = _plate_factor_usable(c)
@inline _plate_step_usable(c) = !(c isa Number) || isfinite(c)
# The sizes decide whether each step is a normal number: the powers of two at or below and above a value, and what
# a step gives for those. They are the same for all values nearby, so they have no slope, and no step is computed
# for a factor that is not used. Next to the smallest and the largest numbers a factor is refused that could be used.
struct _PlateSize{T<:Real}
    low::T
    high::T
end
# What is no number, as `w'` in `w' * x`, and what a step of it and a size gives, which can have any.
struct _PlateWhole{T}
    value::T
end
struct _PlateUnsized end
@inline _plate_size(x::Base.IEEEFloat) = (low = _plate_power_below(x); _PlateSize(low, low + low))
@inline _plate_size(x::Union{AbstractFloat,Integer,Rational,Complex}) = (size = abs(x); _PlateSize(size, size))
# A number type of a package need not have `abs`: its value stands for its size, with its sign.
@inline _plate_size(x::Real) = _PlateSize(x, x)
@inline _plate_size(x::Union{_PlateSize,_PlateUnsized}) = x
@inline _plate_size(x) = _PlateWhole(x)
# 0 for a number below the normal ones, and `Inf` for one that is not finite. A shader keeps a `Float64` in 32 bits and
# has a method of its own.
@inline _plate_power_below(x::T) where {T<:Base.IEEEFloat} =
    reinterpret(T, reinterpret(Base.uinttype(T), x) & Base.exponent_mask(T))
# The size of `f(args...)`, a product, a power or an inverse of sizes, which grows with all of them, or falls with the only
# one of an inverse or a negative power; and its value where no argument has a size.
@inline function _plate_step(f::F, args::Vararg{Any,N}) where {F,N}
    _plate_has_size(args...) || return f(map(_plate_whole, args)...)
    _plate_has_whole(args...) && return _PlateUnsized()
    low, high = f(map(_plate_low, args)...), f(map(_plate_high, args)...)
    _plate_falls(f, args...) ? _plate_between(high, low) : _plate_between(low, high)
end
@inline _plate_falls(f, args::Vararg{Any,N}) where {N} = false
@inline _plate_falls(::typeof(inv), x) = true
@inline _plate_falls(::typeof(^), x, power::Real) = power < 0
@inline _plate_falls(::typeof(Base.literal_pow), ::typeof(^), x, ::Val{P}) where {P} = P isa Real && P < 0
@inline _plate_has_size() = false
@inline _plate_has_size(x, rest::Vararg{Any,N}) where {N} = _plate_has_size(rest...)
@inline _plate_has_size(::Union{_PlateSize,_PlateUnsized}, rest::Vararg{Any,N}) where {N} = true
@inline _plate_has_whole() = false
@inline _plate_has_whole(x, rest::Vararg{Any,N}) where {N} = _plate_has_whole(rest...)
@inline _plate_has_whole(::Union{_PlateWhole,_PlateUnsized}, rest::Vararg{Any,N}) where {N} = true
@inline _plate_between(low::Real, high::Real) = _PlateSize(low, high)
@inline _plate_between(low, high) = _PlateUnsized()
@inline _plate_low(x) = x
@inline _plate_low(x::_PlateSize) = x.low
@inline _plate_high(x) = x
@inline _plate_high(x::_PlateSize) = x.high
@inline _plate_whole(x) = x
@inline _plate_whole(x::_PlateWhole) = x.value
@inline _plate_factor_usable(size::_PlateSize{<:AbstractFloat}) = size.low >= floatmin(size.low) && isfinite(size.high)
@inline _plate_factor_usable(size::_PlateSize) = isfinite(size.high)
@inline _plate_factor_usable(::_PlateUnsized) = false
@inline _plate_step_usable(size::Union{_PlateSize,_PlateUnsized}) = _plate_factor_usable(size)
# A value that a factor is computed from: 1 where the factor is not used.
@inline _plate_safe_operand(usable::Bool, x::AbstractFloat) = ifelse(usable, x, one(x))
@inline _plate_safe_operand(usable::Bool, x) = x
# What stands for `inv(x)` where it is not used. That is a branch and no choice of an operand: LLVM turns the
# `inv` of a choice into a choice of `inv(x)`, whose slope is infinite where `x` is 0.
@inline _plate_unused(x::Number) = inv(one(x))
@inline _plate_unused(x) = x

# A block this pass produced: one of its statements binds the count. The name
# carries a further suffix where the plate stands in a cell that was embedded in
# another plate's (`_rewrite_embedded`).
_spf_produced(ex::Expr) = ex.head === :block && _any_of(ex.args) do a
    name = Meta.isexpr(a, :(=), 2) ? a.args[1] : nothing
    name isa Symbol && occursin(_spf_mark() * "_count", String(name))
end

# A weighted fit can refuse its total because a shared addend cancels
# against the squares. Taking the addend out of the fallback loop again
# would lose the very same cancellation. Keep this arm's cell arithmetic.
const _LS_WEIGHTED_ROWS = LineNumberNode(0, Symbol("#weighted-rows"))

# `arguments` are the names the body's function takes.
function _lower_summed_plate_factors_native(body::Expr, ops, recipes = nothing, arguments = ())
    _simplify() && !_footprint_recording() || return body
    visible = _program_bound!(Set{Symbol}((_CALLABLES_ARG, _CONSTANTS_ARG)), body)
    _each(a -> push!(visible, _signature_name(a)), arguments)
    _index_run_replace(body) do ex
        # A loop this pass already rewrote keeps its own loop in the fallback:
        # a fresh node stops the descent, so the pass is idempotent.
        (_spf_produced(ex) || (_is_ls_arm_block(ex) && length(ex.args) >= 2 &&
            ex.args[2] == _LS_WEIGHTED_ROWS)) && return Expr(ex.head, ex.args...)
        ex.head === :let || return ex
        replacement = _spf_plate(ex, ops, recipes, visible)
        replacement === nothing ? ex : replacement
    end
end
