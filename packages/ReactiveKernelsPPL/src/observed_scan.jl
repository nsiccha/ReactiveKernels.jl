# Observed carried arrays of a `@scan` (rkppl-use §5, §13).
#
# Data classifies statements: a carried array whose name is observed data
# is an observed carried array. Its seed and step `~` statements are
# observations: each one's density, at the observed entry, is the
# conditional density of that entry given the earlier ones, and its reads of
# the array read the data. A carried array that is not data keeps its latent
# trajectory.
#
# Lowering states this as an ordinary program. When every carried array is
# observed (no per-step innovation, no history read), each seed's and step's
# conditional density reads only data and values computed outside the scan,
# so the densities are independent given the parameters: they are RK plates,
# one per seed and one over the steps, whose lag reads `x[t - k]` go through
# shifted index ranges (`_observed_scan_plates`). One dotted `LogDensity`
# observation of the response reads those densities entry by entry:
#
#     @scan begin                          _rkppl_scan_observed_y = _observed_scan_values(:y, y, T)
#         y[1] ~ D1(…)                     _rkppl_scan_seed_1_y = plate(1:1) do e
#         for t in 2:T                         <D1 density at _rkppl_scan_observed_y[e]>
#             y[t] ~ D(…, y[t - 1])   ⟶    end
#         end                              _rkppl_scan_steps_y = plate(2:T, 1:(T - 1)) do t, t1
#     end                                      <D density at _rkppl_scan_observed_y[t], reading [t1]>
#                                          end
#                                          _rkppl_scan_logdensity_y = vcat(_rkppl_scan_seed_1_y,
#                                              _rkppl_scan_steps_y)
#                                          y .~ LogDensity.(_observed_scan_logdensity,
#                                              _rkppl_scan_logdensity_y)
#
# Otherwise the densities chain through a latent value, and a scan computes
# them in a carried array of its own, reading the observed values
# (`_observed_scan_rewrite`). Either way the response keeps every observation
# contract (`likelihood`, `:pointwise` with one density per entry, absent
# responses, arrays per index in a dotted `@plate` cell). In a `@plate` cell
# the observed array is the loop index's array, `y[g][t]`, read in place. The
# unbound spelling `y[g][t] ~ …` in a cell is a latent trajectory per index,
# exactly as a cell-local carried array returned as `y[g]`.

# An observation's density, computed from the observed trajectory: the law is
# the density it is given.
@kernel _observed_scan_logdensity(value, density) = density

const _OBSERVED_SCAN_LAW = GlobalRef(@__MODULE__, :_observed_scan_logdensity)

# The same law over a top-level observed array's checked values
# (`_observed_scan_values`) as well. The plates read those values only in their
# bodies, which binding leaves to preparation; the response holding them keeps
# their check at binding, as the scan holding them did.
@kernel _observed_scan_checked_logdensity(value, density, checked) = density

const _OBSERVED_SCAN_CHECKED_LAW = GlobalRef(@__MODULE__, :_observed_scan_checked_logdensity)

# Bind-time check of a top-level observed carried array: a vector of real
# numbers with one entry per scan index (no `len` when the scan's length is
# the array's own).
_observed_scan_values(name::Symbol, value) =
    (_check_observed_scan_entries(name, value); value)
function _observed_scan_values(name::Symbol, value, len)
    _check_observed_scan_entries(name, value)
    # More entries would broadcast against fewer densities. The scan reads
    # past fewer entries and fails there, at evaluation, which is where a
    # one-entry array is checked: an absent array's bind-time stand-in has
    # one entry (`_absent_definition_value`).
    n = length(value)
    n == len || n == 1 || _observed_scan_length_error(name, n, len)
    return value
end

# One index's observed array, `name[index]`, as an error message names it. It
# prints only when a check fails: a cell factor term evaluates the check in
# every call, and a formatted string there cost an allocation per term.
struct _ObservedScanCellName{I}
    name::Symbol
    index::I
end
Base.print(io::IO, n::_ObservedScanCellName) = print(io, n.name, "[", n.index, "]")

# Cell check of one index's observed array; returns the scan's upper bound.
# `margins`: every seed and step observing the array is dotted, so an entry
# may be a vector of reals, one per margin (`_observed_scan_margin_arrays`).
function _observed_scan_cell_bound(name::Symbol, index, value, hi, margins::Bool = false)
    label = _ObservedScanCellName(name, index)
    _check_observed_scan_entries(label, value, margins)
    hi isa Integer || throw(ArgumentError(
        "the `@scan` upper bound for `$label` must be an integer; got $(repr(hi))"))
    length(value) == hi || _observed_scan_length_error(label, length(value), hi)
    return hi
end
# An absent observed array (a prediction design) has no entries to check.
_observed_scan_cell_bound(::Symbol, index, ::_Absent, hi, margins::Bool = false) = hi

_observed_scan_length_error(name, n, len) = throw(DimensionMismatch(
    "observed `@scan` array `$name` has $n entries, but the scan writes $len; " *
    "an observed carried array holds one entry per scan index"))

# Every entry is a real number or, when only dotted statements observe the
# array (`margins`), every entry is a vector of real numbers: one value per
# margin, each margin observed under its own law (`_observed_scan_margins`).
function _check_observed_scan_entries(name, value, margins::Bool = false)
    value isa AbstractVector || throw(ArgumentError(
        "observed `@scan` array `$name` must be a vector, one entry per scan index; " *
        "got $(typeof(value))"))
    any(ismissing, value) && throw(ArgumentError(
        "observed `@scan` array `$name` holds missing entries; each entry is " *
        "conditioned on the earlier ones, so missing entries are not built yet"))
    all(x -> x isa Real, value) && return nothing
    margins || throw(ArgumentError(
        "observed `@scan` array `$name` must hold real numbers; got eltype " *
        "$(eltype(value)). Entries holding one value per margin are observed " *
        "by a scan in a `@plate` cell whose seeds and steps of the array are all " *
        "dotted, `$(_observed_scan_array_name(name))[i][t] .~ D.(…)`, one law per margin"))
    all(_observed_scan_margin_entry, value) || throw(ArgumentError(
        "observed `@scan` array `$name` must hold real numbers, or vectors of real " *
        "numbers (one per margin); got eltype $(eltype(value))"))
    any(x -> any(ismissing, x), value) && throw(ArgumentError(
        "observed `@scan` array `$name` holds missing margins; each entry is " *
        "conditioned on the earlier ones, so missing entries are not built yet"))
    return nothing
end

_observed_scan_margin_entry(x) = x isa AbstractVector && all(m -> m isa Real || ismissing(m), x)
_observed_scan_array_name(name::_ObservedScanCellName) = name.name
_observed_scan_array_name(name) = name

# The observed density of a seed or step `~ Dist(args…)` at the observed
# value `x`: the stated density with its support normalizer, `-Inf` outside
# the stated support. A seed is one expression, so the normalizer's
# intermediates are written inline.
_observed_scan_density(call, x, what, translate) =
    _observed_scan_law_density(_scan_parse_dist(call, what)..., x, translate)

function _observed_scan_law_density(family, args, support, x, translate)
    args = Any[translate(a) for a in args]
    support = support isa Tuple ? (support[1], map(translate, support[2:end])...) : support
    pre = Expr[]
    density = _scan_density!(pre, (; family, args, support), identity, x,
        :_rkppl_scan_tail)
    for p in pre
        lhs = p.args[1]
        density = _replace_symbol(density, Meta.isexpr(lhs, :(::)) ? lhs.args[1] : lhs,
            p.args[2])
    end
    valid = _observed_scan_support(family, support, args, x)
    valid === nothing && return density
    return :(if $valid
        $density
    else
        $(-Inf)
    end)
end

# A dotted seed or step, `y[t] .~ D.(args…)`, observes its entry as Julia's
# broadcast does (rkppl-use §5, "Margins"). An entry that is a
# number has one density, the scalar statement's; an entry that is a vector
# of reals has one density per margin, under the law its broadcast arguments
# give that margin. The stated scalar density, a closure over one margin and
# its law's arguments, is broadcast over the entry and those arguments
# (`_observed_scan_margins`). A dotted constructor's arguments, a wrapper's
# included, are broadcast operands; an undotted constructor is one law every
# margin shares, so each of its arguments is one number (`Ref`). `nothing`
# when the law is not a constructor call or passes a keyword argument other
# than a `truncated` bound: the scalar statement reads it, or refuses it.
function _observed_scan_margin_density(call, x, what, translate)
    operands = Any[]
    law = _observed_scan_margin_law!(operands, call, what)
    law === nothing && return nothing
    family, args, support = _scan_parse_law(law, what)
    margin = :_rkppl_scan_margin
    density = _observed_scan_law_density(family, args, support, margin, identity)
    params = Any[_observed_scan_margin_param(k) for k in eachindex(operands)]
    closure = Expr(:->, Expr(:tuple, margin, params...), Expr(:block, density))
    return Expr(:call, GlobalRef(@__MODULE__, :_observed_scan_margins), closure,
        QuoteNode(Symbol(what)), x, Any[translate(o) for o in operands]...)
end

_observed_scan_margin_param(k) = Symbol(:_rkppl_scan_margin_, k)

# `call` with each value argument replaced by a closure parameter, whose
# broadcast operand `operands` receives.
function _observed_scan_margin_law!(operands, call, what)
    parts = _constructor_parts(_observed_scan_positional_bounds(call))
    parts === nothing && return nothing
    out = Any[parts.head]
    for (i, a) in enumerate(parts.args)
        (Meta.isexpr(a, :parameters) || Meta.isexpr(a, :kw)) && return nothing
        if i == 1 && _symbol_in(parts.head, _DISTRIBUTION_WRAPPERS)
            inner = _observed_scan_margin_law!(operands, a, what)
            inner === nothing && return nothing
            push!(out, inner)
            continue
        end
        push!(operands, parts.dotted ? a : Expr(:call, GlobalRef(Base, :Ref),
            Expr(:call, GlobalRef(@__MODULE__, :_one_distribution_argument), a,
                QuoteNode(Symbol("@scan: $what: the undotted `$call` is one law every " *
                    "margin of the entry shares, so its arguments must be numbers; " *
                    "`$a` is not one. Broadcast it to read one element per margin: " *
                    "`$(_dotted_spelling(call))`")))))
        push!(out, _observed_scan_margin_param(length(operands)))
    end
    return Expr(:call, out...)
end

# `truncated(D; lower, upper)`, dotted or not, with its bounds positional.
function _observed_scan_positional_bounds(call)
    _is_dotted_call(call) || return _positional_bound_keywords(call)
    plain = _positional_bound_keywords(Expr(:call, call.args[1], call.args[2].args...))
    return Expr(:., plain.args[1], Expr(:tuple, plain.args[2:end]...))
end

# The densities of one observed entry `x` under a dotted law: `f(margin,
# args…)` broadcast over `x` and the law's arguments, as `x .~ D.(args…)`
# broadcasts. A number has one density and a vector of reals one per
# margin. The broadcast must not extend the entry: a law with more margins
# than the entry holds would score values that were never observed. So an
# argument is one number (or `Ref`), or, for an entry holding margins, a
# vector with one element per margin (or one element every margin reads).
@inline function _observed_scan_margins(f::F, what::Symbol, x, args::Vararg{Any,N}) where {F,N}
    _observed_scan_margin_args(what, x, args...)
    return broadcast(f, x, args...)
end
@inline _observed_scan_margin_args(what::Symbol, x) = nothing
@inline function _observed_scan_margin_args(what::Symbol, x, a, rest...)
    _observed_scan_margin_fits(x, a) || _observed_scan_margin_error(what, x, a)
    return _observed_scan_margin_args(what, x, rest...)
end
_observed_scan_margin_fits(x, a) = true
_observed_scan_margin_fits(x, a::AbstractArray) = false
_observed_scan_margin_fits(x::AbstractVector, a::AbstractVector) =
    axes(a) == axes(x) || length(a) == 1
_observed_scan_margin_count(v) = v isa Real ? "one value" :
    v isa AbstractVector ? "$(length(v)) margins" : "an array of size $(size(v))"
@noinline _observed_scan_margin_error(what, x, a) = throw(DimensionMismatch(
    "@scan: $what observes an entry holding $(_observed_scan_margin_count(x)), but " *
    "an argument of its law holds $(_observed_scan_margin_count(a)); each observed " *
    "margin has one law"))

# The density of an observed seed or step `s` at its entry `x`. In a
# `@plate` cell's scan (`margins`) a dotted statement observes each margin
# its entry holds; otherwise the statement's density is the scalar one. A
# top-level carried array holds numbers (`_observed_scan_values`).
function _observed_scan_entry_density(s, x, what, translate, margins::Bool)
    if margins && _is_broadcast_sample(s)
        density = _observed_scan_margin_density(s.args[3], x, what, translate)
        density === nothing || return density
    end
    return _observed_scan_density(s.args[3], x, what, translate)
end

# The observed carried arrays whose every seed and step is dotted: their
# entries may hold one value per margin. An undotted `~` observes one
# number, so an array it observes holds numbers.
function _observed_scan_margin_arrays(block, observed)
    dotted, undotted = Set{Symbol}(), Set{Symbol}()
    walk(s) = if Meta.isexpr(s, :for)
        foreach(walk, s.args[2].args)
    elseif s isa Expr && (_is_sample(s) || _is_broadcast_sample(s))
        lhs = _observed_scan_lhs(s)
        Meta.isexpr(lhs, :ref, 2) || return
        a = _observed_scan_target(lhs)
        a !== nothing && _symbol_in(a, observed) &&
            push!(_is_broadcast_sample(s) ? dotted : undotted, a)
    end
    foreach(walk, block.args)
    return setdiff(dotted, undotted)
end

_replace_symbol(ex, name::Symbol, value) = ex === name ? value :
    ex isa Expr ? Expr(ex.head, (_replace_symbol(a, name, value) for a in ex.args)...) : ex

# The condition that `x` lies in the stated support: the family's natural
# support intersected with a `truncated` / `restricted` / half override.
function _observed_scan_support(family, support, args, x)
    conds = Any[]
    natural = SAMPLED_SUPPORT[family]
    natural === :positive && push!(conds, :($x >= 0))
    natural === :unit && push!(conds, :(0 <= $x), :($x <= 1))
    natural === :interval && push!(conds, :($(args[1]) <= $x), :($x <= $(args[2])))
    if support === :positive
        push!(conds, :($x >= 0))
    elseif support isa Tuple
        head = support[1]
        lo, hi = head === :upper ? (-Inf, support[2]) :
            head === :lower ? (support[2], Inf) : (support[2], support[3])
        lo isa Real && lo == -Inf || push!(conds, :($lo <= $x))
        hi isa Real && hi == Inf || push!(conds, :($x <= $hi))
    end
    isempty(conds) && return nothing
    return foldl((a, b) -> :($a && $b), conds)
end

# A scan block's seed statements: everything before its loop.
_observed_scan_setups(block) = [s for s in block.args
    if !(s isa LineNumberNode) && !Meta.isexpr(s, :for)]

_observed_scan_lhs(s) = Meta.isexpr(s, :call, 3) && _symbol_in(s.args[1], (:~, :.~)) ? s.args[2] :
    Meta.isexpr(s, :(=), 2) ? s.args[1] : nothing

_observed_scan_sample(s) = Meta.isexpr(s, :call, 3) && _symbol_in(s.args[1], (:~, :.~))

# Every statement writing an observed carried array is a `~` statement: an
# assignment would replace an observed value.
function _check_observed_scan_writes(spec::ScanSpec, observed, shown)
    for st in (spec.setup..., spec.step...)
        target = st isa ScanSetup ? st.target : (st.indexed ? st.target : nothing)
        target in observed && st.kind === :assign && _scan_fail(
            "`$(shown(target))` is observed data; its seeds and steps are `~` " *
            "statements, and an assignment `$(shown(target))[…] = …` would replace " *
            "an observed value")
    end
    return nothing
end

# Rewrite one scan block's statements: a `~` writing an observed array at
# index `idx` becomes the density of that entry in the array's density
# trajectory; every other statement is kept, with `translate` applied.
function _observed_scan_rewrite(block, observed, lps, value, translate, hi,
        margins::Bool = false, shown = identity)
    rewrite(s) = begin
        lhs = _observed_scan_lhs(s)
        if _observed_scan_sample(s) && Meta.isexpr(lhs, :ref, 2)
            a = _observed_scan_target(lhs)
            if a !== nothing && _symbol_in(a, observed)
                idx = lhs.args[2]
                x = value(a, idx)
                return Expr(:(=), Expr(:ref, lps[a::Symbol], idx),
                    _observed_scan_entry_density(s, x, "observation `$(repr(shown(lhs)))`",
                        translate, margins))
            end
        end
        return translate(s)
    end
    out = Any[]
    for s in block.args
        if Meta.isexpr(s, :for)
            head = s.args[1]
            range = head.args[2]
            newrange = hi === nothing ? range :
                Expr(:call, range.args[1], range.args[2], hi)
            body = Any[x isa LineNumberNode ? x : rewrite(x) for x in s.args[2].args]
            push!(out, Expr(:for, Expr(:(=), head.args[1], newrange), Expr(:block, body...)))
        else
            push!(out, s isa LineNumberNode ? s : rewrite(s))
        end
    end
    return Expr(:block, out...)
end

# The observed array a write `a[idx]` targets: its name at top level. A cell
# rewrite has already respelled `y[g][idx]` as the placeholder name.
_observed_scan_target(lhs) = lhs.args[1] isa Symbol ? lhs.args[1] : nothing

# Replace reads `a[idx]` of observed arrays by `source(a)[idx]`.
_observed_scan_reads(ex, sources) = ex isa Expr ?
    (Meta.isexpr(ex, :ref) && length(ex.args) >= 2 && ex.args[1] isa Symbol &&
        _symbol_haskey(sources, ex.args[1]) ?
        Expr(:ref, sources[ex.args[1]::Symbol], (_observed_scan_reads(a, sources) for a in ex.args[2:end])...) :
        Expr(ex.head, (_observed_scan_reads(a, sources) for a in ex.args)...)) : ex

_observed_scan_statement(lhs, lp) = Expr(:call, :.~, lhs,
    Expr(:., GlobalRef(@__MODULE__, :LogDensity), Expr(:tuple, _OBSERVED_SCAN_LAW, lp)))
_observed_scan_statement(lhs, lp, checked) = Expr(:call, :.~, lhs,
    Expr(:., GlobalRef(@__MODULE__, :LogDensity),
        Expr(:tuple, _OBSERVED_SCAN_CHECKED_LAW, lp, checked)))

# The step an index names: `0` for the loop index `t`, `k` for a backward lag
# `t - k` (a literal or a bound integer name), otherwise `nothing`.
function _observed_scan_lag(idx, t::Symbol)
    idx === t && return 0
    Meta.isexpr(idx, :call, 3) && idx.args[1] === :- && idx.args[2] === t &&
        (idx.args[3] isa Integer || idx.args[3] isa Symbol) || return nothing
    return idx.args[3]
end

_observed_scan_mentions(ex, names) = ex isa Symbol ? ex in names :
    ex isa Expr && any(a -> _observed_scan_mentions(a, names), ex.args)

# Rewrite the reads of one seed or step body for its plate. A read `x[i]` whose
# index `position(i)` names a plate element reads through that element:
# an observed array reads its data (`source`), a name reads itself, and any
# other array expression that reads no step value is computed once before
# the plate (`hoist`). Other reads of an observed array read its data.
function _observed_scan_plate_reads(ex, observed, source, position, steplocal, hoist)
    walk(e) = begin
        e isa Expr || return e
        if e.head === :ref && length(e.args) == 2
            base, idx = e.args
            q = position(idx)
            if q !== nothing
                base in observed && return Expr(:ref, source(base), q)
                base isa Symbol && !(base in steplocal) && return Expr(:ref, base, q)
                base isa Expr && !_observed_scan_mentions(base, steplocal) &&
                    !_observed_scan_mentions(base, observed) &&
                    return Expr(:ref, hoist(base), q)
            end
            base in observed && return Expr(:ref, source(base), walk(idx))
        end
        return Expr(e.head, Any[walk(a) for a in e.args]...)
    end
    return walk(ex)
end

_observed_scan_plate(seqs, elements, body) = Expr(:do,
    Expr(:call, GlobalRef(ReactiveKernels, :plate), seqs...),
    Expr(:->, Expr(:tuple, elements...), Expr(:block, body...)))

# Once every carried array of a scan is observed data, each seed's and step's
# conditional density reads only data, parameters and values computed outside
# the scan: given the parameters, the densities are independent. State them
# as RK plates (rkppl-use §5), as the latent scan states its conditional
# densities over the completed trajectory (`_scan_density_plate`): one
# one-entry plate per seed and one plate over the steps, concatenated in entry
# order. A read `x[t - k]` reads through its own index sequence
# `(lo - k):(hi - k)`, and a seed's read `x[j]` through `j:j`, so each entry
# reads exactly its own positions (`_cell_plate_form`) and RK can split the
# observation's total into one term per entry (`prepare_cell_factors`).
# Returns each observed array's entries expression, or `nothing` when the
# densities chain and the scan stays sequential: a carried array that is not
# data, a per-step innovation, or a history read (its window accumulates over
# the earlier entries, which a scan computes incrementally).
_observed_scan_plateable(spec::ScanSpec, observed) =
    all(in(observed), spec.states) && !_scan_has_history(spec) &&
    all(st -> st.kind === :sample ? st.indexed : !st.indexed, spec.step)

function _observed_scan_plates(block, spec::ScanSpec, observed, source, hi, fresh, hoist,
        define, margins::Bool = false, shown = identity)
    _observed_scan_plateable(spec, observed) || return nothing
    items = Any[x for x in block.args if !(x isa LineNumberNode)]
    seeds = items[1:end-1]
    steps = Any[x for x in last(items).args[2].args if !(x isa LineNumberNode)]
    length(steps) == length(spec.step) || return nothing
    t, lo = spec.loopvar, spec.lo
    steplocal = Set{Symbol}(st.target for st in spec.step if st.kind === :assign)
    out = Dict{Symbol,Any}()
    for a in spec.states
        parts = Any[]
        for s in seeds
            lhs = _observed_scan_lhs(s)
            Meta.isexpr(lhs, :ref, 2) && lhs.args[1] === a || continue
            k = lhs.args[2]
            entries = Dict{Any,Symbol}(k => fresh(Symbol(:_rkppl_scan_entry_, a)))
            seedpos = idx -> idx isa Integer ?
                get!(() -> fresh(Symbol(:_rkppl_scan_entry_, a)), entries, idx) : nothing
            seedreads = ex -> _observed_scan_plate_reads(ex, observed, source, seedpos,
                steplocal, hoist)
            density = _observed_scan_entry_density(s, Expr(:ref, source(a), entries[k]),
                "observation `$(repr(shown(lhs)))`", seedreads, margins)
            # The seed's own entry first: its sequence labels the plate's row.
            order = sort!(collect(keys(entries)); by = j -> (j != k, j))
            push!(parts, define(Symbol(:_rkppl_scan_seed_, k, :_), a,
                _observed_scan_plate(Any[:($j:$j) for j in order],
                    Any[entries[j] for j in order], Any[density])))
        end
        lags = Dict{Any,Symbol}(0 => t)
        steppos = idx -> let k = _observed_scan_lag(idx, t)
            k === nothing ? nothing :
                get!(() -> fresh(Symbol(:_rkppl_scan_, t, :_lag)), lags, k)
        end
        stepreads = ex -> _observed_scan_plate_reads(ex, observed, source, steppos,
            steplocal, hoist)
        body = Any[]
        for (s, st) in zip(steps, spec.step)
            if st.kind === :assign
                push!(body, Expr(:(=), s.args[1], stepreads(s.args[2])))
            elseif st.target === a
                push!(body, _observed_scan_entry_density(s, Expr(:ref, source(a), t),
                    "observation `$(repr(shown(s.args[2])))`", stepreads, margins))
                break
            end
        end
        # The loop index first: its sequence `lo:hi` labels the steps' rows.
        order = sort!(collect(keys(lags)); by = k -> (k !== 0, string(k)))
        shifted(x, k) = x isa Integer && k isa Integer ? x - k : :($x - $k)
        seqs = Any[k === 0 ? :($lo:$hi) : :($(shifted(lo, k)):$(shifted(hi, k)))
                   for k in order]
        push!(parts, define(:_rkppl_scan_steps_, a,
            _observed_scan_plate(seqs, Any[lags[k] for k in order], body)))
        out[a] = length(parts) == 1 ? only(parts) :
            Expr(:call, GlobalRef(Base, :vcat), parts...)
    end
    return out
end

# A top-level `@scan` whose carried arrays include observed data: the checked
# observed values, the scan stating their densities, and one observation per
# observed array. `nothing` when no carried array is data.
function _observed_scan_statements(arg::Expr, data, defined, taken)
    block = arg.args[end]
    spec = parse_scan_block(block)
    observed = [a for a in spec.states if a in data]
    isempty(observed) && return nothing
    _check_observed_scan_writes(spec, observed, identity)
    fresh(base) = _cell_scan_fresh!(taken, base)
    values = Dict(a => fresh(Symbol(:_rkppl_scan_observed_, a)) for a in observed)
    lps = Dict(a => fresh(Symbol(:_rkppl_scan_logdensity_, a)) for a in observed)
    out = Any[]
    # The historical unsupplied length name (`for t in 2:T`) takes the
    # consuming response's rows: here, the observed array's own length.
    hi, len = spec.hi, spec.hi
    if hi isa Symbol && !(hi in data) && !(hi in defined)
        hi = fresh(Symbol(:_rkppl_scan_length_, first(observed)))
        len = nothing
    end
    check = GlobalRef(@__MODULE__, :_observed_scan_values)
    for (k, a) in enumerate(observed)
        bound = k == 1 ? len : hi
        push!(out, Expr(:(=), values[a], Expr(:call, check, QuoteNode(a), a,
            (bound === nothing ? () : (bound,))...)))
        k == 1 && len === nothing &&
            push!(out, Expr(:(=), hi, Expr(:call, GlobalRef(Base, :length), values[a])))
    end
    hoisted = Dict{Any,Symbol}()
    hoist(ex) = get!(hoisted, ex) do
        name = fresh(:_rkppl_scan_value)
        push!(out, Expr(:(=), name, ex))
        name
    end
    define(stem, a, ex) = (name = fresh(Symbol(stem, a));
        push!(out, Expr(:(=), name, ex)); name)
    plates = _observed_scan_plates(block, spec, Set(observed), a -> values[a], hi,
        fresh, hoist, define)
    if plates === nothing
        translate(ex) = _observed_scan_reads(ex, values)
        rewritten = _observed_scan_rewrite(block, Set(observed), lps,
            (a, idx) -> Expr(:ref, values[a::Symbol], idx), translate, hi === spec.hi ? nothing : hi)
        push!(out, Expr(:macrocall, arg.args[1:end-1]..., rewritten))
        append!(out, (_observed_scan_statement(a, lps[a]) for a in observed))
    else
        append!(out, (Expr(:(=), lps[a], plates[a]) for a in observed))
        append!(out, (_observed_scan_statement(a, lps[a], values[a]) for a in observed))
    end
    return out
end

# A `@scan` block in a `@plate for ivar in …` cell whose carried arrays are
# written as the loop index's array, `y[ivar][k]`. Observed data (`y` bound)
# becomes the cell's observation of `y[ivar]`; otherwise `y[ivar]` is the
# cell's per-index output of a latent trajectory.
function _observed_cell_scan(c, ivar, data, taken, nested = Set{Symbol}())
    block = c.args[end]
    names = Symbol[]
    for s in _observed_scan_setups(block)
        lhs = _observed_scan_lhs(s)
        Meta.isexpr(lhs, :ref, 2) && Meta.isexpr(lhs.args[1], :ref, 2) &&
            lhs.args[1].args[1] isa Symbol && lhs.args[1].args[2] === ivar &&
            !(_symbol_in(lhs.args[1].args[1], names)) && push!(names, lhs.args[1].args[1])
    end
    isempty(names) && return nothing
    fresh(base) = _cell_scan_fresh!(taken, base)
    placeholders = Dict(y => fresh(Symbol(:_rkppl_scan_, y)) for y in names)
    respell(ex) = ex isa Expr ?
        (Meta.isexpr(ex, :ref) && length(ex.args) >= 2 && Meta.isexpr(ex.args[1], :ref, 2) &&
            ex.args[1].args[1] in names && ex.args[1].args[2] === ivar ?
            Expr(:ref, placeholders[ex.args[1].args[1]], (respell(a) for a in ex.args[2:end])...) :
            Expr(ex.head, (respell(a) for a in ex.args)...)) : ex
    spelled = respell(block)
    # A statement as written, for messages: `y[ivar][k]` again.
    written = Dict(p => y for (y, p) in placeholders)
    unspell(ex) = ex isa Expr ?
        (Meta.isexpr(ex, :ref) && length(ex.args) >= 2 && ex.args[1] isa Symbol &&
            haskey(written, ex.args[1]) ?
            Expr(:ref, Expr(:ref, written[ex.args[1]], ivar), (unspell(a) for a in ex.args[2:end])...) :
            Expr(ex.head, (unspell(a) for a in ex.args)...)) : ex
    observed = [y for y in names if y in data]
    latent = [y for y in names if !(y in data)]
    # Latent per-index trajectories: cell-local carried arrays returned as
    # `y[ivar]`.
    if isempty(observed)
        return Any[Expr(:macrocall, c.args[1:end-1]..., spelled),
            (Expr(:(=), Expr(:ref, y, ivar), placeholders[y]) for y in latent)...]
    end
    # Validate the scan as written, with the loop index's arrays as carried
    # arrays (the cell bound may be any data expression).
    parsed = deepcopy(spelled)
    forx = last(filter(x -> !(x isa LineNumberNode), parsed.args))
    range = forx.args[1].args[2]
    Meta.isexpr(range, :call, 3) && range.args[1] === :(:) ||
        _scan_fail("a cell scan takes the range lo:hi")
    hi = range.args[3]
    range.args[3] = fresh(:_ppl_cell_scan_bound)
    spec = parse_scan_block(parsed)
    obs = Set(placeholders[y] for y in observed)
    shown = Dict(placeholders[y] => Expr(:ref, y, ivar) for y in names)
    _check_observed_scan_writes(spec, obs, p -> shown[p])
    # Arrays only dotted seeds and steps observe may hold one value per
    # margin at each entry; the cell observes their margins as a nested
    # dotted cell (`_expand_nested_plates`), one density per margin.
    margins = _observed_scan_margin_arrays(spelled, obs)
    out = Any[]
    # The scan's bound, checked against each observed array's length.
    bound = hi
    for y in observed
        checked = fresh(Symbol(:_rkppl_scan_bound_, y))
        permargin = placeholders[y] in margins
        push!(out, Expr(:(=), checked, Expr(:call,
            GlobalRef(@__MODULE__, :_observed_scan_cell_bound), QuoteNode(y), ivar,
            Expr(:ref, y, ivar), bound, (permargin ? (true,) : ())...)))
        permargin && push!(nested, y)
        bound = checked
    end
    # A fully observed scan states its entries' densities as plates: each cell
    # local it reads (the observed array `y[ivar]` included) is computed once
    # per cell, and the plates read it at their entries.
    if isempty(latent)
        hoisted = Dict{Any,Symbol}()
        hoist(ex) = get!(hoisted, ex) do
            name = fresh(:_rkppl_scan_value)
            push!(out, Expr(:(=), name, ex))
            name
        end
        cellvalues = Dict(placeholders[y] => Expr(:ref, y, ivar) for y in observed)
        shown = Dict(placeholders[y] => y for y in observed)
        define(stem, p, ex) = (name = fresh(Symbol(stem, shown[p]));
            push!(out, Expr(:(=), name, ex)); name)
        plates = _observed_scan_plates(spelled, spec, obs, p -> hoist(cellvalues[p]),
            bound, fresh, hoist, define, true, unspell)
        if plates !== nothing
            for y in observed
                output = fresh(Symbol(:_rkppl_scan_density_, y))
                push!(out, Expr(:(=), Expr(:ref, output, ivar), plates[placeholders[y]]))
                push!(out, _observed_scan_statement(Expr(:ref, y, ivar),
                    Expr(:ref, output, ivar)))
            end
            return out
        end
    end
    lps = Dict(placeholders[y] => fresh(Symbol(:_rkppl_scan_logdensity_, y)) for y in observed)
    sources = Dict(placeholders[y] => Expr(:ref, y, ivar) for y in observed)
    translate(ex) = _observed_scan_reads(ex, sources)
    rewritten = _observed_scan_rewrite(spelled, obs, lps,
        (a, idx) -> Expr(:ref, sources[a], idx), translate, bound, true, unspell)
    push!(out, Expr(:macrocall, c.args[1:end-1]..., rewritten))
    for y in latent
        push!(out, Expr(:(=), Expr(:ref, y, ivar), placeholders[y]))
    end
    for y in observed
        lp = lps[placeholders[y]]
        output = fresh(Symbol(:_rkppl_scan_density_, y))
        push!(out, Expr(:(=), Expr(:ref, output, ivar), lp))
        push!(out, _observed_scan_statement(Expr(:ref, y, ivar), Expr(:ref, output, ivar)))
    end
    return out
end

# Observed (and per-index) carried arrays of every `@scan` in the program:
# top-level blocks and blocks in `@plate` cells.
function _expand_observed_scans(args, data::Set{Symbol}; nested::Set{Symbol} = Set{Symbol}())
    taken = union(data, _expr_names(Expr(:block, args...)))
    defined = Set{Symbol}(a.args[1] for a in args
        if Meta.isexpr(a, :(=), 2) && a.args[1] isa Symbol)
    out = Any[]
    for arg in args
        if Meta.isexpr(arg, :macrocall) && arg.args[1] === Symbol("@scan") &&
                length(arg.args) >= 3 && arg.args[end] isa Expr
            rewritten = _observed_scan_statements(arg, data, defined, taken)
            rewritten === nothing || (append!(out, rewritten); continue)
        elseif Meta.isexpr(arg, :macrocall) && arg.args[1] === Symbol("@plate") &&
                length(arg.args) == 3 && Meta.isexpr(arg.args[3], :for) &&
                Meta.isexpr(arg.args[3].args[1], :(=), 2) &&
                arg.args[3].args[1].args[1] isa Symbol &&
                Meta.isexpr(arg.args[3].args[2], :block)
            loop = arg.args[3]
            ivar = loop.args[1].args[1]
            cells = Any[]
            changed = false
            for c in loop.args[2].args
                expanded = _is_cell_scan_block(c) && c.args[end] isa Expr ?
                    _observed_cell_scan(c, ivar, data, taken, nested) : nothing
                expanded === nothing ? push!(cells, c) :
                    (append!(cells, expanded); changed = true)
            end
            changed && (push!(out, Expr(:macrocall, arg.args[1:2]...,
                Expr(:for, loop.args[1], Expr(:block, cells...)))); continue)
        end
        push!(out, arg)
    end
    return out
end
