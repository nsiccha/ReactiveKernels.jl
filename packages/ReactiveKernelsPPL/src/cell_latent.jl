# A dotted cell latent, `v[i] .~ D.(args…)` in a `@plate` cell with `v` not
# data, states one iteration of its Julia loop: `v[i]` holds the broadcast of
# `D` over the arguments' values at index `i`. That is a number when they are
# all numbers, and otherwise an array of their broadcast shape, whose size
# may vary by index. The coordinates of every index are one ordinary array
# parameter, in plate order, under the declaration's prior with each
# argument's entries flattened in that order. The prior, transform and
# Jacobian are therefore the array prior's, and each cell reads its own block.
# The shapes must follow from data at binding. They are read from data per
# index, from scalar parameters, from model values read at an index (as
# Julia indexes them) and from the dotted arithmetic between them.

struct _CellLatentScope
    data::Set{Symbol}               # data and data-only definitions
    definitions::Dict{Symbol,Any}   # model-level definitions
    scalars::Set{Symbol}            # scalar parameters declared at model level
    numbers::Set{Symbol}            # sampled model values holding numbers
end

# The values a cell constructor argument reads that are numbers in every
# cell, so the argument needs no check where the graph computes it (as
# `_proven_number_result` settles at model level): the model's scalar
# parameters that the cell does not rebind, the cell's own scalar latents
# read at its index (`theta[i]` after `theta[i] ~ Normal(m, s)`), cell
# definitions of these (`q = …` read as `q`, `q[i] = …` read as `q[i]`), and
# elementwise arithmetic over them and literal numbers. Every other argument
# keeps its check. A checked argument becomes a column of the cell, so
# leaving a shared scalar unchecked also keeps it one shared read instead of
# a copy per cell. Only the cell's own statements
# use it; nested cells keep every check.
struct _CellNumbers
    scalars::Set{Symbol}            # model scalar parameters the cell keeps
    latents::Set{Symbol}            # numbers read at `ivar`: scalar latents, `q[ivar] = …`
    ivar::Symbol
    definitions::Dict{Symbol,Any}   # the cell's single `name = expr` definitions
end

# `body` is the cell of `@plate for ivar in R; body; end`; `scalars` are the
# model's scalar parameters and `data` its data and data-only definitions,
# whose bound values may be arrays at every index.
function _cell_numbers(ivar::Symbol, body, scalars::Set{Symbol}, data::Set{Symbol})
    rebound = Set{Symbol}((ivar,))
    function visit(ex)
        ex isa Expr || return
        ex.head in (:quote, :inert) && return
        if Meta.isexpr(ex, :(=), 2) || _is_sample(ex) || _is_broadcast_sample(ex)
            lhs = ex.head === :(=) ? ex.args[1] : ex.args[2]
            name = lhs isa Symbol ? lhs :
                Meta.isexpr(lhs, :ref) && lhs.args[1] isa Symbol ? lhs.args[1]::Symbol : nothing
            name === nothing || push!(rebound, name)
        end
        foreach(visit, ex.args)
    end
    visit(body)
    statements = Meta.isexpr(body, :block) ? body.args : Any[body]
    latents = Set{Symbol}()
    definitions = Dict{Symbol,Any}()
    indexed = Pair{Symbol,Any}[]    # `name[ivar] = expr`, in statement order
    assigned = Dict{Symbol,Int}()
    for st in statements
        st isa Expr || continue
        if Meta.isexpr(st, :(=), 2)
            lhs = st.args[1]
            name = lhs isa Symbol ? lhs :
                Meta.isexpr(lhs, :ref) && lhs.args[1] isa Symbol ? lhs.args[1]::Symbol : nothing
            name === nothing && continue
            assigned[name] = get(assigned, name, 0) + 1
            lhs isa Symbol && (definitions[name] = st.args[2])
            Meta.isexpr(lhs, :ref, 2) && lhs.args[2] === ivar &&
                push!(indexed, name => st.args[2])
        elseif _is_sample(st) && Meta.isexpr(st.args[2], :ref, 2) &&
                st.args[2].args[1] isa Symbol && st.args[2].args[2] === ivar &&
                _scalar_sampling_constructor(st.args[3])
            # `~` takes one draw, so a scalar constructor's draw is a number.
            push!(latents, st.args[2].args[1])
        end
    end
    # Follow only a name the cell defines once; a latent is never data or
    # a definition.
    for (name, n) in assigned
        n > 1 && delete!(definitions, name)
        delete!(latents, name)
    end
    setdiff!(latents, data)
    numbers = _CellNumbers(setdiff(scalars, rebound, data), latents, ivar, definitions)
    # A single definition at the cell's index (`q[i] = m .+ b[i]`, as an
    # inlined submodel writes its locals) reads back as a number at `ivar`
    # when its value is one. Statement order settles a chain in one pass.
    for (name, rhs) in indexed
        assigned[name] == 1 && !(name in data) &&
            _cell_proven_number(rhs, numbers) && push!(numbers.latents, name)
    end
    return numbers
end

function _cell_proven_number(ex, numbers::_CellNumbers, active = Set{Symbol}())
    ex isa Number && return true
    if ex isa Symbol
        if haskey(numbers.definitions, ex)
            ex in active && return false
            push!(active, ex)
            result = _cell_proven_number(numbers.definitions[ex], numbers, active)
            delete!(active, ex)
            return result
        end
        return ex in numbers.scalars
    end
    ex isa Expr || return false
    Meta.isexpr(ex, :ref, 2) &&
        return _symbol_in(ex.args[1], numbers.latents) && ex.args[2] === numbers.ivar
    head, args = if Meta.isexpr(ex, :call) && !isempty(ex.args)
        (ex.args[1], ex.args[2:end])
    elseif _is_dotted_call(ex)
        (ex.args[1], ex.args[2].args)
    else
        return false
    end
    head isa Symbol || return false
    # Broadcasting over numbers gives a number: `m .+ t` reads like `m + t`.
    op = startswith(String(head), ".") && Base.isoperator(head) ?
        Symbol(chopprefix(String(head), ".")) : head
    (op in ELEMENTWISE_FNS || op in (:+, :-, :*, :/, :^, :tanh) ||
        haskey(_AUXILIARY_LINKS, op)) || return false
    return all(a -> _cell_proven_number(a, numbers, active), args)
end

_cell_number(value, numbers::_CellNumbers) = _cell_proven_number(value, numbers)

function _one_distribution_number(what, call::Expr, a, whole, numbers::_CellNumbers;
        named::Bool)
    _cell_proven_number(a, numbers) && return a
    return _one_distribution_number(what, call, a, whole, nothing; named)
end

# The right-hand side of a statement that takes one draw: `~` in a cell or
# a scan state. Dotting its constructor over an array argument would give
# `~` an array of distributions, so the refusal names the element read
# instead (`x[i]` at the cell's index `ivar`, when known).
struct _OneDraw
    whole::Any
    ivar::Union{Nothing,Symbol}
end

_dotted_spelling(w::_OneDraw) = _dotted_spelling(w.whole)

function _one_distribution_refusal(what, call, a, whole::_OneDraw)
    read = whole.ivar === nothing ? "" : a isa Symbol ? " (`$a[$(whole.ivar)]`)" :
        " at `$(whole.ivar)`"
    return _author_names("$what: `~` takes one distribution here, so the " *
        "arguments of `$call` must be numbers; `$a` is not one. Read one " *
        "element of the array it holds$read")
end

# Validate the authored constructor before cell expansion changes its
# arguments into columns. Only its distribution spine is syntax: all
# other expressions are checked as complete results by the shared scalar
# validator, except the values `numbers` proves are numbers. A dotted spine
# keeps the cell's own broadcasting axes.
function _cell_distribution_call(rhs, what; one = false, whole = rhs,
        numbers::Union{Nothing,_CellNumbers} = nothing)
    parts = _constructor_parts(rhs)
    parts === nothing && return rhs
    f = parts.head
    (_scalar_sampling_constructor(rhs) || _symbol_in(f, _VECTOR_PARAMETER_FAMILIES)) || return rhs
    if one || !parts.dotted
        one && (whole = _OneDraw(whole, numbers === nothing ? nothing : numbers.ivar))
        return _one_distribution_call(what, rhs,
            whole, numbers; named = false)
    end
    args = Any[i == 1 && _symbol_in(f, _DISTRIBUTION_WRAPPERS) ?
        _cell_distribution_call(a, what; whole, numbers) : a
        for (i, a) in enumerate(parts.args)]
    return Expr(:., f, Expr(:tuple, args...))
end

# `numbers` applies to `st` itself when it is a sample; statements nested
# below it (another cell) are checked without it.
function _check_cell_distributions(st, numbers::Union{Nothing,_CellNumbers} = nothing;
        at::AbstractString = "")
    st isa Expr || return st
    if _is_sample(st) || _is_broadcast_sample(st)
        whole = st.args[3]
        rhs = _shared_vector_constructor(whole; broadcast = _is_broadcast_sample(st))
        return Expr(:call, st.args[1], st.args[2],
            _cell_distribution_call(rhs, "$(at)cell $(st.args[2])";
                one = _is_sample(st), whole, numbers))
    end
    st.head in (:quote, :inert) && return st
    return Expr(st.head, map(a -> _check_cell_distributions(a; at), st.args)...)
end

# An authored `@plate` at `line`: check each cell statement's constructor.
function _check_cell_plate(plate::Expr, scalars::Set{Symbol}, data::Set{Symbol}, line::Int)
    at = line > 0 ? "`@plate` (line $line) " : ""
    loop = plate.args[end]
    Meta.isexpr(loop, :for, 2) && Meta.isexpr(loop.args[1], :(=), 2) &&
        loop.args[1].args[1] isa Symbol || return _check_cell_distributions(plate; at)
    body = loop.args[2]
    numbers = _cell_numbers(loop.args[1].args[1], body, scalars, data)
    check(st) = _check_cell_distributions(st, numbers; at)
    body = Meta.isexpr(body, :block) ? Expr(:block, map(check, body.args)...) : check(body)
    return Expr(plate.head, plate.args[1:end-1]..., Expr(:for, loop.args[1], body))
end

# Model-level `x ~ D(…)` with a scalar prior: a number wherever it is read.
function _scalar_parameter_names(args)
    out = Set{Symbol}()
    for st in args
        Meta.isexpr(st, :call, 3) && st.args[1] === :~ && st.args[2] isa Symbol ||
            continue
        _scalar_prior_object(st.args[3]) && push!(out, st.args[2])
    end
    return out
end
_scalar_prior_object(ex) = Meta.isexpr(ex, :call) && !isempty(ex.args) &&
    (_symbol_in(ex.args[1], _SCALAR_PRIOR_HEADS) || _symbol_in(ex.args[1], (:truncated, :restricted)) &&
        length(ex.args) >= 2 && _scalar_prior_object(ex.args[2]))

# Sampled model values that hold numbers, so that reading one at an index
# gives a number (or an array of numbers for an array index): every
# model-level declaration (a number, or an array of numbers whatever its
# prior), the scalar latents and multivariate rows of a latent `@plate`, and
# the carried arrays of a `@scan`. Data are observations, not parameters.
function _number_value_names(args, data::Set{Symbol})
    out = Set{Symbol}()
    add!(name) = name isa Symbol && !(name in data) && push!(out, name)
    for st in args
        st isa Expr || continue
        if Meta.isexpr(st, :call, 3) && _symbol_in(st.args[1], (:~, :.~))
            add!(_declared_value_name(st.args[2]))
        elseif Meta.isexpr(st, :macrocall, 3) && st.args[1] === Symbol("@plate") &&
                Meta.isexpr(st.args[3], :for) && Meta.isexpr(st.args[3].args[1], :(=), 2)
            ivar = st.args[3].args[1].args[1]
            for c in st.args[3].args[2].args
                Meta.isexpr(c, :call, 3) && _symbol_in(c.args[1], (:~, :.~)) &&
                    Meta.isexpr(c.args[2], :ref) && length(c.args[2].args) >= 2 &&
                    c.args[2].args[2] === ivar || continue
                rhs = c.args[3]
                _cell_row_lhs(c.args[2], ivar) && (add!(c.args[2].args[1]); continue)
                (length(c.args[2].args) == 2 ? _scalar_prior_object(rhs) :
                    Meta.isexpr(rhs, :call) && _symbol_in(rhs.args[1], (:MvNormal, :MvNormalCholesky))) ||
                    continue
                add!(c.args[2].args[1])
            end
        elseif Meta.isexpr(st, :macrocall) && st.args[1] === Symbol("@scan") &&
                Meta.isexpr(st.args[end], :block)
            for c in st.args[end].args
                lhs = Meta.isexpr(c, :(=), 2) ? c.args[1] :
                    Meta.isexpr(c, :call, 3) && _symbol_in(c.args[1], (:~, :.~)) ? c.args[2] : nothing
                Meta.isexpr(lhs, :ref) && add!(lhs.args[1])
            end
        end
    end
    return out
end

# The value a declaration's left-hand side names: `x`, `x[…]`, `eachrow(B[…])`.
_declared_value_name(lhs::Symbol) = lhs
_declared_value_name(lhs::Expr) = Meta.isexpr(lhs, :ref) ? _declared_value_name(lhs.args[1]) :
    Meta.isexpr(lhs, :call, 2) && _symbol_in(lhs.args[1], (:eachrow, :eachcol)) ?
        _declared_value_name(lhs.args[2]) : nothing
_declared_value_name(lhs) = nothing

# After hygienic substitution, a local `w[1:n] .~ …` has the cell's
# indexed binding as its base: `component.w[i][1:n] .~ …`.
_cell_sized_lhs(lhs) = Meta.isexpr(lhs, :ref) && length(lhs.args) in (2, 3) &&
    all(_is_literal_range, lhs.args[2:end])

_cell_row_lhs(lhs, ivar) = Meta.isexpr(lhs, :ref) && length(lhs.args) >= 3 &&
    lhs.args[1] isa Symbol && lhs.args[2] === ivar &&
    all(_is_literal_range, lhs.args[3:end])

# A declared array local belongs to each iteration, just like a local
# assignment. Give it an indexed binding before the ordinary cell-array
# pass packs its runtime shape. This is the same representation used by a
# sized declaration inside a submodel called in a plate.
function _scope_sized_cell_latents(st, taken, data)
    loop = st.args[3]
    Meta.isexpr(loop, :for) && Meta.isexpr(loop.args[1], :(=), 2) &&
        Meta.isexpr(loop.args[2], :block) || return st
    ivar = loop.args[1].args[1]
    ivar isa Symbol || return st
    body = loop.args[2]
    for c in loop.args[2].args
        sized = _cell_sized_declaration(c)
        sized isa Expr && sized.args[1] isa Symbol &&
            !_symbol_in(sized.args[1], data) || continue
        name = sized.args[1]
        cellname = _cell_scan_fresh!(taken, Symbol(:_rkppl_cell_, name))
        body = _hsubst(body, Dict(name => Expr(:ref, cellname, ivar)))
    end
    return Expr(st.head, st.args[1:2]...,
        Expr(:for, loop.args[1], body))
end

# The sized array a cell statement declares: `w[1:n] .~ D.(…)`, and the
# multivariate slice declarations `eachrow(B[1:n, 1:K]) .~ D(…)`,
# `eachcol(B[1:K, 1:n]) .~ D(…)` and `b[1:K] ~ D(…)` (below). `nothing` for
# any other statement.
function _cell_sized_declaration(c)
    c isa Expr || return nothing
    if _is_broadcast_sample(c)
        lhs = c.args[2]
        if Meta.isexpr(lhs, :call, 2) && _symbol_in(lhs.args[1], (:eachrow, :eachcol))
            lhs = lhs.args[2]
            Meta.isexpr(lhs, :ref, 3) || return nothing
        end
        return _cell_sized_lhs(lhs) ? lhs : nothing
    end
    _is_sample(c) && _mv_head(c.args[3]) !== nothing || return nothing
    lhs = c.args[2]
    return Meta.isexpr(lhs, :ref, 2) && _cell_sized_lhs(lhs) ? lhs : nothing
end

# --- Multivariate slices per index ----------------------------------------
#
# A cell draws a multivariate law per slice of an array it owns, as a model
# states it for a declared array (§3): `eachrow(v[i][1:n, 1:K]) .~
# MvNormalCholesky(mu, F)` draws each of the n rows of `v[i]`,
# `eachcol(v[i][1:K, 1:n]) .~ D(…)` each column and `v[i][1:K] ~ D(…)` the
# one vector. A per-cell submodel's `eachrow(b[1:n, 1:K]) .~ D(…)` reaches
# the cell in this form, and so does a cell's own local `eachrow(b[1:n,
# 1:K])` (`_scope_sized_cell_latents`). The arguments are that index's
# values (a cell local, another draw of the same cell), so each index has its
# own law. The extents come from data at each index. The coordinates of every
# index are one flat array parameter in plate order, as for a dotted cell
# latent; the normal and Student-t laws have real support, so the
# coordinates are the values. Each cell reads its block in place and adds
# the slice array's density there (`mv_slices.jl`, the density of the same
# declaration at model level) to the prior, so the iteration over indices
# stays in the retained plate and the slices of one index stay in the
# vectorized density.

# `(; cell, axes, slices, rhs)` of a cell's multivariate slice declaration
# over a cell value `cell = v[i]`, or `nothing`.
function _cell_slice_declaration(c, ivar::Symbol, data::Set{Symbol})
    c isa Expr || return nothing
    if _is_broadcast_sample(c)
        lhs = c.args[2]
        Meta.isexpr(lhs, :call, 2) && _symbol_in(lhs.args[1], (:eachrow, :eachcol)) &&
            Meta.isexpr(lhs.args[2], :ref, 3) || return nothing
        slices = _symbol_in(lhs.args[1], (:eachrow,)) ? :rows : :cols
        array = lhs.args[2]
    elseif _is_sample(c) && _mv_head(c.args[3]) !== nothing
        array = c.args[2]
        Meta.isexpr(array, :ref, 2) || return nothing
        slices = :vector
    else
        return nothing
    end
    cell = array.args[1]
    Meta.isexpr(cell, :ref, 2) && cell.args[1] isa Symbol && cell.args[2] === ivar &&
        !_symbol_in(cell.args[1], data) || return nothing
    return (; cell, axes = array.args[2:end], slices, rhs = c.args[3])
end

# The density call of one index's slices: the declared array's slice
# density (`_slice_prior_call!`) over the cell's value and that index's
# arguments.
function _cell_slice_density(what, slices::Symbol, rhs, value)
    if slices !== :vector && _is_ref_call(rhs) && Meta.isexpr(rhs.args[2], :call) &&
            _mv_head(rhs.args[2]) !== nothing
        rhs = rhs.args[2]
    end
    head = _mv_head(rhs)
    head === nothing && _sfail("$what: each slice is a vector, drawn by a " *
        "multivariate distribution — `MvNormalCholesky(mu, F)`, `MvNormal(mu, " *
        "Sigma)`, `MvTDistCholesky(nu, mu, F)` or `MvTDist(nu, mu, Sigma)` — " *
        "got $(repr(rhs))")
    _symbol_in(head, (:MvNormal, :MvNormalCholesky, :MvTDist, :MvTDistCholesky)) ||
        _sfail("$what: `$head` slices of an array per index are not built yet; " *
            "a cell draws `MvNormalCholesky`, `MvNormal`, `MvTDistCholesky` or " *
            "`MvTDist` slices")
    dotted = rhs.head === :.
    dotted && !Meta.isexpr(rhs.args[2], :tuple) &&
        _sfail("$what: malformed broadcast $(repr(rhs))")
    raw = dotted ? rhs.args[2].args : _plain_args(rhs, "`$head`")
    args = Any[_slice_prior_arg(what, head, a, dotted) for a in raw]
    ref(f) = GlobalRef(@__MODULE__, f)
    orientation(o::Symbol) = Expr(:call, ref(o === :rows ? :_SliceRows :
        o === :cols ? :_SliceCols : :_SliceWhole))
    arguments = Any[]
    elements = false
    for a in values(_mv_slice_args(Val(head), what, args))
        if _is_slice_elements(a)
            # A collection broadcast element by element (`D.(mus, Ref(F))`):
            # slice `g` takes element `g`, as in `_slice_prior_call!`.
            elements = true
            push!(arguments, Expr(:call, ref(:_SliceElements), a.args[2]))
        elseif _is_slice_iterator(a)
            push!(arguments, Expr(:call, ref(:_PerSlice),
                orientation(_symbol_in(a.args[1], (:eachrow,)) ? :rows : :cols),
                _slice_value_expr(a.args[2])))
        else
            push!(arguments, a isa Real ? Float64(a) : _slice_value_expr(a))
        end
    end
    stem = _MV_SLICE_STEMS[head]
    density = elements ? Symbol(:_, stem, :_varying_slices_logpdf) : _slice_density(Val(stem))
    return Expr(:call, ref(density), orientation(slices), value, arguments...)
end

# Rewrite one plate's multivariate slice declarations. Returns the
# model-level statements before the plate, the plate, the packed array of
# each declaration, the cells' prior sums and the statements after the plate
# that sum the cells.
function _expand_cell_slice_latents(st, taken, data::Set{Symbol})
    sites = Dict{Symbol,Tuple{Symbol,Symbol}}()
    loop = st.args[3]
    (Meta.isexpr(loop, :for) && Meta.isexpr(loop.args[1], :(=), 2) &&
        Meta.isexpr(loop.args[2], :block)) || return Any[], st, sites, Symbol[], Any[]
    ivar, domain = loop.args[1].args
    ivar isa Symbol || return Any[], st, sites, Symbol[], Any[]
    any(c -> _cell_slice_declaration(c, ivar, data) !== nothing, loop.args[2].args) ||
        return Any[], st, sites, Symbol[], Any[]
    fresh(base) = _cell_scan_fresh!(taken, base)
    ref(f) = GlobalRef(@__MODULE__, f)
    iterator = deepcopy(domain)
    if Meta.isexpr(iterator, :call) && _symbol_in(iterator.args[1], (:eachindex, :axes))
        iterator.args[1] = GlobalRef(Base, iterator.args[1])
    end
    indices = Expr(:call, GlobalRef(Base, :collect), iterator)
    position = Expr(:call, ref(:_ppl_cell_scan_position), iterator, ivar)
    locals = Pair{Symbol,Any}[]
    column(rhs) = _plate_column_call(ivar, _needed_cell_locals(locals, rhs), rhs,
        nothing; indices)
    prelude, cells, priors, post = Any[], Any[], Symbol[], Any[]
    for c in loop.args[2].args
        Meta.isexpr(c, :(=), 2) && c.args[1] isa Symbol && push!(locals, c.args[1] => c.args[2])
        decl = _cell_slice_declaration(c, ivar, data)
        decl === nothing && (push!(cells, c); continue)
        name = decl.cell.args[1]
        what = "cell latent `$(repr(c.args[2]))`"
        Meta.isexpr(domain, :call) && domain.args[1] === :levels && _sfail("$what: " *
            "multivariate slices of an array per index over `levels(…)` are not " *
            "built yet; iterate `eachindex`, `axes` or a range")
        all(_is_literal_range, decl.axes) || _sfail("$what: the array an index " *
            "owns is declared with `1:n` axes whose extents come from data " *
            "(`eachrow($name[$ivar][1:n, 1:K]) .~ MvNormalCholesky(mu, F)`), " *
            "got $(join(map(repr, decl.axes), ", "))")
        prefix = Symbol(:_rkppl_latent_, name)
        site, dims = fresh(prefix), fresh(Symbol(prefix, :_dims))
        offsets, count = fresh(Symbol(prefix, :_offsets)), fresh(Symbol(prefix, :_size))
        blocks, dimscells = fresh(Symbol(prefix, :_blocks)), fresh(Symbol(prefix, :_shapes))
        pos, block = fresh(Symbol(prefix, :_cell)), fresh(Symbol(prefix, :_block))
        prior = fresh(Symbol(prefix, :_prior))
        Symbol(prior, :_cells) in taken && _sfail("$what: internal name " *
            "`$(Symbol(prior, :_cells))` is already used by the model")
        push!(taken, Symbol(prior, :_cells))
        density = _cell_slice_density(what, decl.slices, decl.rhs, decl.cell)
        celldims = Expr(:tuple, (Expr(:call, ref(:_ppl_cell_extent),
            _array_axis(name, axis, data)) for axis in decl.axes)...)
        push!(prelude, Expr(:(=), dimscells, column(celldims)))
        push!(prelude, Expr(:(=), dims, Expr(:call, ref(:_ppl_cell_latent_shapes),
            QuoteNode(name), dimscells, length(decl.axes))))
        push!(prelude, Expr(:(=), offsets,
            Expr(:call, ref(:_ppl_cell_latent_offsets), dims)))
        push!(prelude, Expr(:(=), blocks, Expr(:call, ref(:_ppl_cell_blocks), offsets)))
        push!(prelude, Expr(:(=), count, Expr(:call, ref(:_ppl_cell_latent_size), offsets)))
        push!(prelude, Expr(:call, :.~, Expr(:ref, site, Expr(:call, :(:), 1, count)),
            :(Flat.())))
        push!(cells, Expr(:(=), pos, position))
        push!(locals, pos => position)
        # The block as a view in a statement of its own, as for a dotted cell
        # latent: the cell's footprint is this index's block.
        push!(cells, Expr(:(=), block,
            Expr(:call, GlobalRef(Base, :view), site, :($blocks[$pos]))))
        push!(cells, Expr(:(=), decl.cell,
            Expr(:call, ref(:_ppl_cell_latent_block), block, :($dims[$pos]))))
        push!(cells, Expr(:(=), Expr(:ref, Symbol(prior, :_cells), ivar), density))
        push!(priors, prior)
        push!(post, :($prior = sum($(Symbol(prior, :_cells)))))
        sites[site] = (name, dims)
    end
    return prelude, Expr(st.head, st.args[1:2]...,
        Expr(:for, loop.args[1], Expr(:block, cells...))), sites, priors, post
end

function _is_cell_array_latent(c, ivar::Symbol, data::Set{Symbol})
    Meta.isexpr(c, :call, 3) && c.args[1] === :.~ && _is_cell_latent_object(c.args[3]) ||
        return false
    lhs = c.args[2]
    _cell_row_lhs(lhs, ivar) && return !_symbol_in(lhs.args[1], data)
    cell = _cell_sized_lhs(lhs) ? lhs.args[1] : lhs
    return Meta.isexpr(cell, :ref, 2) && cell.args[1] isa Symbol &&
        cell.args[2] === ivar && !(_symbol_in(cell.args[1], data))
end

_is_cell_latent_object(ex) = _scalar_prior_object(ex) ||
    _is_dotted_call(ex) && ex.args[1] isa Symbol && _cell_object_call(ex.args[1])

# Visit the value arguments of a prior. A bounded prior's first argument
# is itself a distribution. An undotted base constructs one law per cell:
# each of its arguments is taken whole and shared across that cell's draws.
function _map_cell_prior_args(f, ex)
    dotted = _is_dotted_call(ex)
    head = ex.args[1]
    args = dotted ? ex.args[2].args : ex.args[2:end]
    mapped = map(eachindex(args)) do j
        a = args[j]
        if j == 1 && head in (:restricted, :truncated) &&
                (_is_cell_latent_object(a) || _scalar_prior_object(a))
            return _map_cell_prior_args(f, a)
        end
        return f(a, !dotted)
    end
    return dotted ? _dotted_obj(head, mapped...) : Expr(:call, head, mapped...)
end

# What one plate's cells say about the shapes of the values they read.
struct _CellShapes
    ivar::Symbol
    scope::_CellLatentScope
    locals::Vector{Pair{Symbol,Any}}
    dataonly::Set{Symbol}                       # cell locals reading only data
    scalars::Set{Symbol}                        # scalar latents of the cell
    arrays::Dict{Symbol,Tuple{Symbol,Symbol}}   # array latent => (dims, position)
    # Indexed cell definitions `v[i] = rhs`, such as a per-cell submodel's
    # values (`z.mu[i]`): `v[i]` holds `rhs`.
    defined::Dict{Symbol,Any}
end

_cell_reads_only_data(ex, cx::_CellShapes) = all(s -> s in cx.scope.data ||
    s === cx.ivar || s in cx.dataonly, _value_symbols(ex))

function _push_cell_local!(cx::_CellShapes, name::Symbol, rhs)
    push!(cx.locals, name => rhs)
    _cell_reads_only_data(rhs, cx) && push!(cx.dataonly, name)
    return cx
end

# The shape of a cell expression: `:scalar` when it is a number before any
# data is bound, an expression computing its axes from data at each index,
# or `(nothing, why)` when the shape is not known before sampling.
const _CELL_SCALAR_CALLS = (:+, :-, :*, :/, :^, :exp, :log, :log1p, :expm1,
    :sqrt, :abs, :abs2, :tanh, :logistic, :logit, :log10, :sin, :cos,
    :min, :max, :inv)

function _cell_latent_shape(ex, cx::_CellShapes, active::Set{Symbol} = Set{Symbol}())
    ex isa Number && return :scalar
    Meta.isexpr(ex, :call) &&
        ex.args[1] === GlobalRef(@__MODULE__, :_one_distribution_argument) && return :scalar
    ex isa Union{Symbol,Expr} || return (nothing, "it is not a value")
    _cell_reads_only_data(ex, cx) &&
        return Expr(:call, GlobalRef(Base, :axes), ex)
    if ex isa Symbol
        k = findlast(l -> first(l) === ex, cx.locals)
        k === nothing || return _cell_latent_shape(last(cx.locals[k]), cx, active)
        ex in cx.scope.scalars && return :scalar
        # A free name reads its module constant, as `Inf` does.
        !haskey(cx.scope.definitions, ex) && isdefined(Base, ex) &&
            getfield(Base, ex) isa Number && return :scalar
        if haskey(cx.scope.definitions, ex) && !(ex in active)
            push!(active, ex)
            shape = _cell_latent_shape(cx.scope.definitions[ex], cx, active)
            delete!(active, ex)
            return shape
        end
        return (nothing, "`$ex` is not data, a scalar parameter or a cell value")
    end
    if Meta.isexpr(ex, :ref, 2) && ex.args[1] isa Symbol && ex.args[2] === cx.ivar
        ex.args[1] in cx.scalars && return :scalar
        if haskey(cx.arrays, ex.args[1])
            dims, pos = cx.arrays[ex.args[1]]
            return Expr(:call, GlobalRef(@__MODULE__, :_ppl_cell_latent_axes), dims, pos)
        end
        name = ex.args[1]
        if haskey(cx.defined, name) && !(name in active)
            push!(active, name)
            shape = _cell_latent_shape(cx.defined[name], cx, active)
            delete!(active, name)
            return shape
        end
    end
    if ex.head === :ref && all(i -> i isa Integer, ex.args[2:end])
        return :scalar
    end
    # A model value read at an index (`m[i]`, `m[g[i]]`, `B[i, 1]`).
    if ex.head === :ref && ex.args[1] isa Symbol &&
            !any(l -> first(l) === ex.args[1], cx.locals) &&
            !(ex.args[1] in cx.scalars) && !haskey(cx.arrays, ex.args[1])
        return _cell_read_shape(ex.args[1], ex.args[2:end], cx, active)
    end
    dotted = _is_dotted_call(ex) ? ex.args[2].args :
        Meta.isexpr(ex, :call) && ex.args[1] isa Symbol &&
            startswith(string(ex.args[1]), ".") ? ex.args[2:end] : nothing
    if dotted !== nothing
        return _cell_broadcast_shape(Any[Meta.isexpr(a, :call, 2) && a.args[1] === :Ref ?
            :scalar : _cell_latent_shape(a, cx, active) for a in dotted])
    end
    if Meta.isexpr(ex, :call) && ex.args[1] isa Symbol
        f = ex.args[1]
        f in REDUCTION_FNS && length(ex.args) == 2 && return :scalar
        f in _CELL_SCALAR_CALLS && return _cell_call_shape(f,
            Any[_cell_latent_shape(a, cx, active) for a in ex.args[2:end]])
    end
    return (nothing, "`$ex` computes from sampled values, and its shape is " *
        "not known before sampling")
end

# The shape of an undotted scalar call over its arguments' shapes.
function _cell_call_shape(f::Symbol, shapes)
    for s in shapes
        s isa Tuple && return s
    end
    all(s -> s === :scalar, shapes) && return :scalar
    f in (:+, :-, :*, :/) || return (nothing, "`$f` of an array is not elementwise")
    return Expr(:call, GlobalRef(@__MODULE__, :_ppl_cell_latent_call_axes),
        QuoteNode(f), (s === :scalar ? :(()) : s for s in shapes)...)
end

# The shape of `name[idx...]`, a model value read at an index in a cell:
# Julia indexes an array of numbers to a number at scalar indices, and to
# the indices' shapes otherwise. Data a definition computes from must hold
# numbers too, which binding checks.
function _cell_read_shape(name::Symbol, idx, cx::_CellShapes, active::Set{Symbol})
    name in cx.scope.data && return (nothing, "`$name` is indexed by a sampled value")
    checks = _cell_number_checks!(Any[], name, cx, active)
    checks isa Tuple && return checks
    index = _cell_index_shape(idx, cx, active)
    (index isa Tuple || isempty(checks)) && return index
    return Expr(:call, GlobalRef(@__MODULE__, :_ppl_cell_number_entries),
        Expr(:tuple, (QuoteNode(c) for c in checks)...), Expr(:tuple, checks...),
        index === :scalar ? :(()) : index)
end

# Does a model-level expression hold numbers? The data it reads are checked
# at binding (`checks`); sampled values hold numbers; arithmetic, scalar
# functions, concatenations and reads of numbers hold numbers.
function _cell_number_checks!(checks, ex, cx::_CellShapes, active::Set{Symbol})
    ex isa Number && return checks
    if _cell_reads_only_data(ex, cx)
        push!(checks, ex)
        return checks
    end
    if ex isa Symbol
        (ex in cx.scope.numbers || ex in cx.scope.scalars) && return checks
        if haskey(cx.scope.definitions, ex) && !(ex in active)
            push!(active, ex)
            out = _cell_number_checks!(checks, cx.scope.definitions[ex], cx, active)
            delete!(active, ex)
            return out
        end
        return (nothing, "`$ex` is not data, a declared parameter or a model definition")
    end
    unknown = (nothing, "`$ex` computes from sampled values, and its shape is " *
        "not known before sampling")
    ex isa Expr || return unknown
    Meta.isexpr(ex, :ref) && return _cell_number_checks!(checks, ex.args[1], cx, active)
    Meta.isexpr(ex, Symbol("'"), 1) && return _cell_number_checks!(checks, ex.args[1], cx, active)
    # `[a, b]` holds its elements, so they must be numbers; `[a; b]` and
    # `[a b]` concatenate theirs.
    if Meta.isexpr(ex, :vect)
        all(a -> _cell_latent_shape(a, cx, active) === :scalar, ex.args) || return unknown
        return checks
    end
    operands = ex.head in (:vcat, :hcat, :row) ? ex.args :
        _is_dotted_call(ex) && ex.args[1] isa Symbol && ex.args[1] in _CELL_SCALAR_CALLS ?
            ex.args[2].args :
        Meta.isexpr(ex, :call) && ex.args[1] isa Symbol &&
            (ex.args[1] in _CELL_SCALAR_CALLS || ex.args[1] in REDUCTION_FNS ||
             ex.args[1] in (:adjoint, :transpose, :vec, :vcat, :hcat) ||
             startswith(string(ex.args[1]), ".") &&
                Symbol(string(ex.args[1])[2:end]) in _CELL_SCALAR_CALLS) ?
            filter(a -> !Meta.isexpr(a, (:parameters, :kw)), ex.args[2:end]) : nothing
    operands === nothing && return unknown
    for a in operands
        checks = _cell_number_checks!(checks, a, cx, active)
        checks isa Tuple && return checks
    end
    return checks
end

# The shape of indexing an array of numbers: a number at scalar indices
# (the loop index, positions, `end`, integers read per index), otherwise
# the indices' shapes in order, as Julia's indexing gives.
function _cell_index_shape(idx, cx::_CellShapes, active::Set{Symbol})
    shapes = Any[]
    for j in idx
        j === :(:) && return (nothing, "a `:` read of a model value is not built yet; " *
            "read its entries by position")
        s = j === cx.ivar || j isa Integer || _is_endpoint_position(j) ? :scalar :
            _cell_latent_shape(j, cx, active)
        s isa Tuple && return s
        push!(shapes, s)
    end
    all(s -> s === :scalar, shapes) && return :scalar
    return Expr(:call, GlobalRef(@__MODULE__, :_ppl_cell_index_axes),
        (s === :scalar ? :(()) : s for s in shapes)...)
end

function _cell_broadcast_shape(shapes)
    for s in shapes
        s isa Tuple && return s
    end
    all(s -> s === :scalar, shapes) && return :scalar
    return Expr(:call, GlobalRef(Base.Broadcast, :broadcast_shape),
        (s === :scalar ? :(()) : s for s in shapes)...)
end

# Rewrite one plate's dotted array latents. Each becomes a model-level packed
# array with an ordinary array prior, read per cell as its block. Returns
# the model-level statements, the plate, and each packed array's authored
# name and dimensions.
function _expand_cell_array_latents(st, taken, scope::_CellLatentScope)
    sites = Dict{Symbol,Tuple{Symbol,Symbol}}()
    loop = st.args[3]
    (Meta.isexpr(loop, :for) && Meta.isexpr(loop.args[1], :(=), 2) &&
        Meta.isexpr(loop.args[2], :block)) || return Any[], st, sites
    ivar, domain = loop.args[1].args
    ivar isa Symbol || return Any[], st, sites
    observations = _data_only_cell_observations(loop.args[2].args, ivar, scope.data)
    any(position -> position ∉ observations &&
        _is_cell_array_latent(loop.args[2].args[position], ivar, scope.data),
        eachindex(loop.args[2].args)) ||
        return Any[], st, sites
    Meta.isexpr(domain, :call) && domain.args[1] === :levels && _sfail("cell " *
        "latents `v[k] .~ D.(…)` holding arrays over `levels(…)` are not built " *
        "yet; iterate `eachindex`, `axes` or a range")
    fresh(base) = _cell_scan_fresh!(taken, base)
    iterator = deepcopy(domain)
    if Meta.isexpr(iterator, :call) && _symbol_in(iterator.args[1], (:eachindex, :axes))
        iterator.args[1] = GlobalRef(Base, iterator.args[1])
    end
    indices = Expr(:call, GlobalRef(Base, :collect), iterator)
    position = Expr(:call, GlobalRef(@__MODULE__, :_ppl_cell_scan_position), iterator, ivar)
    cx = _CellShapes(ivar, scope, Pair{Symbol,Any}[], Set{Symbol}(), Set{Symbol}(),
        Dict{Symbol,Tuple{Symbol,Symbol}}(), Dict{Symbol,Any}())
    prelude, cells = Any[], Any[]
    column(rhs) = _plate_column_call(ivar, _needed_cell_locals(cx.locals, rhs), rhs,
        nothing; indices)
    for (cell_position, c) in enumerate(loop.args[2].args)
        if Meta.isexpr(c, :(=), 2) && c.args[1] isa Symbol
            _push_cell_local!(cx, c.args[1], c.args[2])
        elseif _is_cell_latent_block(c) && Meta.isexpr(c.args[1], :ref, 2) &&
                c.args[1].args[2] === ivar &&
                c.args[2].args[1] == GlobalRef(@__MODULE__, :_ppl_cell_joint_constrain)
            # A joint latent's value has its geometry's shape at the index.
            _, _, shape, pos = filter(a -> !Meta.isexpr(a, :parameters), c.args[2].args[2:end])
            cx.arrays[c.args[1].args[1]] = (shape.args[1], pos)
        elseif _is_cell_latent_block(c) && Meta.isexpr(c.args[1], :ref, 2) &&
                c.args[1].args[2] === ivar && Meta.isexpr(c.args[2].args[3], :ref, 2)
            # An array of multivariate slices (`_expand_cell_slice_latents`)
            # has its declared dimensions at the index.
            shape = c.args[2].args[3]
            cx.arrays[c.args[1].args[1]] = (shape.args[1], shape.args[2])
        elseif Meta.isexpr(c, :(=), 2) && Meta.isexpr(c.args[1], :ref, 2) &&
                c.args[1].args[2] === ivar && c.args[1].args[1] isa Symbol &&
                !_is_cell_latent_block(c)
            cx.defined[c.args[1].args[1]] = c.args[2]
        elseif Meta.isexpr(c, :call, 3) && c.args[1] === :~ &&
                Meta.isexpr(c.args[2], :ref, 2) && c.args[2].args[2] === ivar &&
                c.args[2].args[1] isa Symbol && !_symbol_in(c.args[2].args[1], scope.data)
            push!(cx.scalars, c.args[2].args[1])
        end
        (cell_position ∉ observations && _is_cell_array_latent(c, ivar, scope.data)) ||
            (push!(cells, c); continue)
        lhs = c.args[2]
        row = _cell_row_lhs(lhs, ivar)
        sized = row || _cell_sized_lhs(lhs)
        cell = row ? Expr(:ref, lhs.args[1], ivar) : sized ? lhs.args[1] : lhs
        name = cell.args[1]
        declared_axes = row ? lhs.args[3:end] : sized ? lhs.args[2:end] : Any[]
        if row
            for (localname, value) in Iterators.reverse(cx.locals)
                declared_axes = [_hsubst(a, Dict(localname => value)) for a in declared_axes]
            end
            any(a -> _expr_has_sym(a, ivar), declared_axes) &&
                _sfail("rectangular array `$name`: row axes depending on the plate " *
                    "index are not supported yet; `$name[$ivar][1:n]` declares " *
                    "separate arrays with per-cell shapes")
        end
        shapes = Any[]
        _map_cell_prior_args(c.args[3]) do leaf, shared
            shared && return leaf
            shape = _cell_latent_shape(leaf, cx)
            !sized && shape isa Tuple && _sfail("cell latent `$name[$ivar] .~ …`: at each " *
                "index `$name[$ivar]` holds the broadcast of its arguments, so " *
                "their shapes must follow from data; the shape of " *
                "`$(repr(leaf))` does not: $(last(shape))")
            push!(shapes, shape)
            return leaf
        end
        if !sized && all(s -> s === :scalar, shapes)
            # Numbers at every index: one scalar draw per index.
            push!(cx.scalars, name)
            push!(cells, Expr(:call, :~, c.args[2], c.args[3]))
            continue
        end
        prefix = Symbol(:_rkppl_latent_, name)
        site, dims = row ? name : fresh(prefix), fresh(Symbol(prefix, :_dims))
        offsets, count = fresh(Symbol(prefix, :_offsets)), fresh(Symbol(prefix, :_size))
        blocks = fresh(Symbol(prefix, :_blocks))
        celldims = if sized
            Expr(:tuple, (Expr(:call, GlobalRef(@__MODULE__, :_ppl_cell_extent),
                _array_axis(name, axis, scope.data)) for axis in declared_axes)...)
        else
            Expr(:call, GlobalRef(@__MODULE__, :_ppl_cell_latent_dims),
                _cell_broadcast_shape(shapes))
        end
        dimscells = fresh(Symbol(prefix, :_shapes))
        push!(prelude, Expr(:(=), dimscells, column(celldims)))
        table = Expr(:call, GlobalRef(@__MODULE__, :_ppl_cell_latent_shapes),
            QuoteNode(name), dimscells)
        sized && push!(table.args, length(declared_axes))
        push!(prelude, Expr(:(=), dims, table))
        push!(prelude, Expr(:(=), offsets,
            Expr(:call, GlobalRef(@__MODULE__, :_ppl_cell_latent_offsets), dims)))
        push!(prelude, Expr(:(=), blocks,
            Expr(:call, GlobalRef(@__MODULE__, :_ppl_cell_blocks), offsets)))
        push!(prelude, Expr(:(=), count,
            Expr(:call, GlobalRef(@__MODULE__, :_ppl_cell_latent_size), offsets)))
        # A shared number broadcasts against the packed array as written;
        # every other argument contributes its entries at each index.
        k = 0
        object = _map_cell_prior_args(c.args[3]) do leaf, shared
            k += 1
            if !_expr_has_sym(leaf, ivar) && !any(l -> _expr_has_sym(leaf, first(l)), cx.locals) &&
                    _cell_latent_shape(leaf, cx) === :scalar &&
                    !_retained_cell_expr(leaf, ivar, Set{Symbol}())
                return leaf
            end
            entries = fresh(Symbol(prefix, :_arg, k, :_cells))
            flat = fresh(Symbol(prefix, :_arg, k))
            cell_dims = Expr(:ref, dims, position)
            values = shared ?
                Expr(:call, GlobalRef(Base, :fill), leaf, Expr(:call, GlobalRef(Base, :prod), cell_dims)) :
                Expr(:call, GlobalRef(@__MODULE__, :_ppl_cell_latent_entries), leaf, cell_dims)
            push!(prelude, Expr(:(=), entries, column(values)))
            push!(prelude, Expr(:(=), flat, Expr(:call,
                GlobalRef(@__MODULE__, :_ppl_cell_latent_flatten), entries)))
            if row
                # The existing cell packing is row-major; Julia's declared
                # array has its iteration axis first. Reshape and permute
                # those runtime dimensions without repeating the body.
                extents = [_array_axis(name, axis, scope.data) for axis in declared_axes]
                nrows = Expr(:call, GlobalRef(Base, :length), indices)
                shape = Expr(:tuple, extents..., nrows)
                order = Expr(:tuple, length(extents) + 1, (1:length(extents))...)
                return Expr(:call, GlobalRef(Base, :permutedims),
                    Expr(:call, GlobalRef(Base, :reshape), flat, shape), order)
            end
            return flat
        end
        # The flattened arguments now contain one validated constructor
        # argument per draw. Broadcast the generated constructor over those
        # entries, independently of the author's outer-cell spelling.
        object = first(_dotify_cell(object, ivar, Set{Symbol}(), true))
        if row
            nrows = Expr(:call, GlobalRef(Base, :length), dims)
            push!(prelude, Expr(:call, :.~, Expr(:ref, site,
                Expr(:call, :(:), 1, nrows), declared_axes...), object))
            # Keep reads of the declared matrix as Julia indexing. This
            # local also gives an otherwise declaration-only cell a body;
            # unused reads are removed by the ordinary dependency planner.
            localrow = fresh(Symbol(prefix, :_row))
            push!(cells, Expr(:(=), localrow,
                Expr(:ref, name, ivar, (:(:) for _ in declared_axes)...)))
            continue
        end
        push!(prelude, Expr(:call, :.~, Expr(:ref, site, Expr(:call, :(:), 1, count)), object))
        pos = fresh(Symbol(prefix, :_cell))
        push!(cells, Expr(:(=), pos, position))
        # The block as a view in a statement of its own: constructing it reads
        # no coordinates, and the footprint maps the cell's reads of it to
        # this index's positions (`_ppl_cell_blocks`). Nested in the value's
        # call, the packed array would be that call's operand, read whole.
        block = fresh(Symbol(prefix, :_block))
        push!(cells, Expr(:(=), block,
            Expr(:call, GlobalRef(Base, :view), site, :($blocks[$pos]))))
        push!(cells, Expr(:(=), cell, Expr(:call,
            GlobalRef(@__MODULE__, :_ppl_cell_latent_block), block, :($dims[$pos]))))
        _push_cell_local!(cx, pos, position)
        cx.arrays[name] = (dims, pos)
        sites[site] = (name, dims)
    end
    return prelude, Expr(st.head, st.args[1:2]...,
        Expr(:for, loop.args[1], Expr(:block, cells...))), sites
end

# A cell reading its array latent's block, or constraining its joint latent's
# block. Such a plate is retained, one iteration per index, as a cell `@scan`
# is.
_is_cell_latent_block(c) = Meta.isexpr(c, :(=), 2) && Meta.isexpr(c.args[2], :call) &&
    (c.args[2].args[1] == GlobalRef(@__MODULE__, :_ppl_cell_latent_block) ||
     c.args[2].args[1] == GlobalRef(@__MODULE__, :_ppl_cell_joint_constrain))

# --- Joint cell latents: `c[i] ~ F(args…)` with a joint geometry ---
#
# An undotted cell latent whose RHS has a geometry other than one
# scalar coordinate states one draw of `F(args…)` at each index: a value of
# the geometry's shape there, under ONE density of the whole value. The
# geometry's shape and packed dimension are data-only expressions of the
# authored arguments, evaluated at each index at binding. The coordinates of
# every index are one flat array parameter in plate order, with no density or
# transform of its own. Each cell constrains its block through the geometry
# and adds its density and log-Jacobian, so the iteration stays in the
# retained plate.

# Names the program gives values: data, every left-hand side (in plates and
# scans too) and every loop variable. They shadow module bindings, as Julia's
# local names do.
function _program_value_names!(out::Set{Symbol}, ex)
    ex isa Expr || return out
    if Meta.isexpr(ex, :(=), 2) || Meta.isexpr(ex, :call, 3) && _symbol_in(ex.args[1], (:~, :.~))
        lhs = Meta.isexpr(ex, :(=)) ? ex.args[1] : ex.args[2]
        name = _declared_value_name(lhs)
        name isa Symbol && push!(out, name)
        Meta.isexpr(ex, :(=)) && _program_value_names!(out, ex.args[2])
        return out
    end
    if Meta.isexpr(ex, :for) && Meta.isexpr(ex.args[1], :(=), 2) && ex.args[1].args[1] isa Symbol
        push!(out, ex.args[1].args[1])
    end
    foreach(a -> _program_value_names!(out, a), ex.args)
    return out
end

_is_cell_joint_candidate(c, ivar::Symbol, data::Set{Symbol}) =
    Meta.isexpr(c, :call, 3) && c.args[1] === :~ &&
    Meta.isexpr(c.args[2], :ref, 2) && c.args[2].args[1] isa Symbol &&
    c.args[2].args[2] === ivar && !(_symbol_in(c.args[2].args[1], data)) &&
    Meta.isexpr(c.args[3], :call) &&
    (_external_rhs(c.args[3]) || _is_lkj_cholesky_call(c.args[3]))

# The resolved RHS and its geometry, when that geometry is not one scalar
# coordinate; `nothing` leaves the statement to the scalar cell path, which
# reports any resolution or geometry error itself.
function _cell_joint_geometry(rhs::Expr, mod::Module, names::Set{Symbol})
    # Built-in joint laws use the same packed-cell machinery as caller-owned
    # geometries. Keep dimensions and prior arguments in the cell's dataflow.
    if _is_lkj_cholesky_call(rhs)
        args = _plain_args(rhs, "`LKJCholesky`")
        length(args) in (2, 3) || _sfail("`LKJCholesky` takes (K, eta[, uplo])")
        call = Expr(:call, GlobalRef(@__MODULE__, :_CellLKJ), args...)
        length(args) == 2 && push!(call.args, 'L')
        return call, sampling_geometry(_CellLKJ, Tuple(call.args[2:end]), ())
    end
    head = rhs.args[1]
    head isa Symbol && (head in names || !isdefined(mod, head)) && return nothing
    call = try
        _resolve_module_calls(rhs, mod, names, "sampling RHS")
    catch e
        e isa SurfaceLoweringError || rethrow()
        return nothing
    end
    Meta.isexpr(call, :call) && _is_constructor_head(call.args[1]) || return nothing
    constructor = _call_head_value(call.args[1])
    geometry = try
        sampling_geometry(constructor, Tuple(deepcopy(call.args[2:end])), ())
    catch e
        e isa Union{ArgumentError,MethodError} || rethrow()
        return nothing
    end
    geometry isa ParameterGeometry || return nothing
    geometry.shape == () && geometry.unconstrained == 1 && return nothing
    return call, geometry
end

# Rewrite one plate's joint cell latents. Returns the model-level statements
# before the plate, the plate, the geometry of each packed array, the cells'
# prior sums and the statements after the plate that sum the cells.
function _expand_cell_joint_latents(st, taken, data::Set{Symbol}, mod::Module,
        names::Set{Symbol})
    sites = Dict{Symbol,CellGeometry}()
    loop = st.args[3]
    (Meta.isexpr(loop, :for) && Meta.isexpr(loop.args[1], :(=), 2) &&
        Meta.isexpr(loop.args[2], :block)) || return Any[], st, sites, Symbol[], Any[]
    ivar, domain = loop.args[1].args
    ivar isa Symbol || return Any[], st, sites, Symbol[], Any[]
    any(c -> _is_cell_joint_candidate(c, ivar, data), loop.args[2].args) ||
        return Any[], st, sites, Symbol[], Any[]
    cellnames = _program_value_names!(union(names, Set([ivar])), loop)
    fresh(base) = _cell_scan_fresh!(taken, base)
    iterator = deepcopy(domain)
    if Meta.isexpr(iterator, :call) && _symbol_in(iterator.args[1], (:eachindex, :axes))
        iterator.args[1] = GlobalRef(Base, iterator.args[1])
    end
    indices = Expr(:call, GlobalRef(Base, :collect), iterator)
    locals = Pair{Symbol,Any}[]
    column(rhs) = _plate_column_call(ivar, _needed_cell_locals(locals, rhs), rhs,
        nothing; indices)
    prelude, cells, priors, post = Any[], Any[], Symbol[], Any[]
    ref(f) = GlobalRef(@__MODULE__, f)
    for c in loop.args[2].args
        Meta.isexpr(c, :(=), 2) && c.args[1] isa Symbol && push!(locals, c.args[1] => c.args[2])
        found = _is_cell_joint_candidate(c, ivar, data) ?
            _cell_joint_geometry(c.args[3], mod, cellnames) : nothing
        found === nothing && (push!(cells, c); continue)
        # Shared LKJ draws over levels already have a stack lowering. Keep
        # that declaration for _desugar_levels_cell instead of treating it
        # as a ragged joint cell latent.
        if _is_lkj_cholesky_call(c.args[3]) &&
                Meta.isexpr(domain, :call) && domain.args[1] === :levels
            push!(cells, c)
            continue
        end
        call, g = deepcopy(found[1]), found[2]
        name = c.args[2].args[1]
        Meta.isexpr(domain, :call) && domain.args[1] === :levels && _sfail("cell " *
            "latent `$name[$ivar] ~ …` with a joint geometry over `levels(…)` is " *
            "not built yet; iterate `eachindex`, `axes` or a range")
        prefix = Symbol(:_rkppl_latent_, name)
        site, geometry = fresh(prefix), fresh(Symbol(prefix, :_geometry))
        shapecells, shapes = fresh(Symbol(prefix, :_shape_cells)), fresh(Symbol(prefix, :_shapes))
        sizecells, offsets = fresh(Symbol(prefix, :_size_cells)), fresh(Symbol(prefix, :_offsets))
        blocks = fresh(Symbol(prefix, :_blocks))
        count, pos = fresh(Symbol(prefix, :_size)), fresh(Symbol(prefix, :_cell))
        prior, logjac = fresh(Symbol(prefix, :_prior)), fresh(Symbol(prefix, :_logjac))
        for s in (prior, logjac)
            Symbol(s, :_cells) in taken && _sfail("cell latent `$name`: internal " *
                "name `$(Symbol(s, :_cells))` is already used by the model")
            push!(taken, Symbol(s, :_cells))
        end
        positional = Any[a for a in call.args[2:end] if !Meta.isexpr(a, :parameters)]
        keywords = Any[k for a in call.args[2:end] if Meta.isexpr(a, :parameters) for k in a.args]
        for k in keywords
            Meta.isexpr(k, :kw, 2) && k.args[1] isa Symbol || _sfail("cell latent " *
                "`$name[$ivar] ~ …`: keyword argument $(repr(k)) is not built yet; " *
                "write `keyword = value`")
        end
        # How the host reads an argument at an index: a value that reads the
        # loop index or a cell local is a column of its per-index values.
        cellvalue(a) = !(a isa Union{Number,QuoteNode,GlobalRef}) &&
            !isdisjoint(_cell_free_syms!(Set{Symbol}(), a),
                union(Set([ivar]), Set(first.(locals))))
        function hostvalue(a, label)
            cellvalue(a) || return :shared => a
            col = fresh(Symbol(prefix, :_, label))
            push!(prelude, Expr(:(=), col, column(a)))
            return :cells => col
        end
        arguments = Pair{Symbol,Any}[hostvalue(a, Symbol(:arg, k)) for (k, a) in enumerate(positional)]
        hostkeywords = Pair{Symbol,Pair{Symbol,Any}}[k.args[1] => hostvalue(k.args[2], k.args[1])
            for k in keywords]
        push!(prelude, Expr(:(=), geometry, Expr(:call, ref(:_ppl_cell_joint_endpoints),
            call.args[1], Expr(:tuple, (_sampling_ast_literal(a) for a in call.args[2:end])...))))
        push!(prelude, Expr(:(=), shapecells, column(Expr(:tuple, deepcopy.(g.shape)...))))
        push!(prelude, Expr(:(=), shapes, Expr(:call, ref(:_ppl_cell_joint_shapes),
            QuoteNode(name), shapecells, length(g.shape))))
        push!(prelude, Expr(:(=), sizecells, column(deepcopy(g.unconstrained))))
        push!(prelude, Expr(:(=), offsets, Expr(:call, ref(:_ppl_cell_joint_offsets),
            QuoteNode(name), sizecells)))
        push!(prelude, Expr(:(=), blocks, Expr(:call, ref(:_ppl_cell_blocks), offsets)))
        push!(prelude, Expr(:(=), count, Expr(:call, ref(:_ppl_cell_latent_size), offsets)))
        push!(prelude, Expr(:call, :.~, Expr(:ref, site, Expr(:call, :(:), 1, count)),
            :(Flat.())))
        geometry_expr = Expr(:call, ref(:sampling_geometry), call.args[1],
            Expr(:tuple, (_sampling_ast_literal(a) for a in call.args[2:end])...), Expr(:tuple))
        block = fresh(Symbol(prefix, :_block))
        function endpoint(f, edge)
            graph = _sampling_graph_call(g, edge, geometry_expr,
                Any[block, :($shapes[$pos]), positional...], keywords)
            graph === nothing && return _external_endpoint_call(ref(f),
                Any[geometry, block, :($shapes[$pos]), pos, positional...], keywords)
            return graph
        end
        push!(cells, Expr(:(=), pos, Expr(:call, ref(:_ppl_cell_scan_position), domain, ivar)))
        push!(locals, pos => Expr(:call, ref(:_ppl_cell_scan_position), domain, ivar))
        # Keep the view visible to footprint analysis when an endpoint is an
        # ordinary Julia call. Both endpoints receive only this cell's block.
        push!(cells, Expr(:(=), block, Expr(:call, GlobalRef(Base, :view), site, :($blocks[$pos]))))
        # The composed transform has the same shape check as the numerical
        # endpoint. Keep the checked value in the dependency chain.
        if g.constrain isa _SamplingGraphEndpoint
            value = fresh(Symbol(prefix, :_value))
            push!(cells, :($value = $(endpoint(:_ppl_cell_joint_constrain, :constrain))))
            push!(cells, Expr(:(=), c.args[2],
                :($(ref(:_ppl_cell_joint_checked))($value, $shapes[$pos], $pos))))
        else
            push!(cells, Expr(:(=), c.args[2], endpoint(:_ppl_cell_joint_constrain, :constrain)))
        end
        density_graph = _external_graph_density((;rhs=call))
        density_value = c.args[2]
        if _call_head_value(call.args[1]) === _CellLKJ
            # The built-in LKJ latent keeps its prior in coordinate space;
            # a rounded factor cannot retain arbitrarily small log diagonals.
            density_graph = (endpoint=ref(:_cell_lkj_coordinate_density),
                constructor=nothing, first_argument=1, graph=_cell_lkj_coordinate_density)
            density_value = block
        end
        if density_graph === nothing
            push!(cells, Expr(:(=), Expr(:ref, Symbol(prior, :_cells), ivar),
                Expr(:call, ref(:sampling_logdensity), deepcopy(call), c.args[2])))
        else
            density = _external_graph_density_call(density_graph,
                Any[density_value, positional[density_graph.first_argument:end]...], keywords)
            density[end] = Expr(:(=), Expr(:ref, Symbol(prior, :_cells), ivar), density[end])
            append!(cells, density)
        end
        push!(cells, Expr(:(=), Expr(:ref, Symbol(logjac, :_cells), ivar),
            endpoint(:_ppl_cell_joint_logjac, :logjac)))
        push!(priors, prior)
        push!(post, :($prior = sum($(Symbol(prior, :_cells)))))
        push!(post, :($logjac = sum($(Symbol(logjac, :_cells)))))
        sites[site] = CellGeometry(name, g, shapes, offsets, arguments, hostkeywords, logjac, prior)
    end
    return prelude, Expr(st.head, st.args[1:2]...,
        Expr(:for, loop.args[1], Expr(:block, cells...))), sites, priors, post
end

# --- Values the rewritten program computes -------------------------------

# One index's dimensions: the broadcast axes of the arguments there.
_ppl_cell_latent_dims(axes::Tuple) = map(length, axes)

@traceable function _ppl_cell_extent(n)
    n isa Integer && !(n isa Bool) && n >= 0 || throw(ArgumentError(
        "a cell latent's declared extent must be a nonnegative integer"))
    return Int(n)
end

# Every index's dimensions. With one rank at every index each cell's block
# has one concrete type. Different ranks are valid Julia but make the cells
# type unstable, so they are warned about rather than refused.
function _ppl_cell_latent_shapes(name::Symbol, cells::AbstractVector)
    isempty(cells) && return Tuple{}[]
    N = length(first(cells))
    all(d -> d isa NTuple{N,Int}, cells) && return NTuple{N,Int}[d for d in cells]
    @warn "cell latent `$name`: its arguments broadcast to values of " *
        "different dimensions at different indices " *
        "($(join(sort!(unique(length.(cells))), ", ")) dimensions), so its cells " *
        "read values of different types and the prepared program is not type " *
        "stable; give every index's `$name[i]` the same number of dimensions"
    return Tuple{Vararg{Int}}[d for d in cells]
end

# A sized declaration establishes its rank even when the plate has no cells.
_ppl_cell_latent_shapes(::Symbol, cells::AbstractVector, rank::Int) =
    NTuple{rank,Int}[d for d in cells]

function _ppl_cell_latent_offsets(dims::AbstractVector{<:Tuple})
    offsets = Vector{Int}(undef, length(dims) + 1)
    offsets[1] = 0
    for (k, d) in enumerate(dims)
        offsets[k + 1] = offsets[k] + prod(d)
    end
    return offsets
end
_ppl_cell_latent_size(offsets::AbstractVector{Int}) = last(offsets)

# The axes of an earlier array latent of the cell at its position.
_ppl_cell_latent_axes(dims, pos) = map(Base.OneTo, dims[pos])

# Julia's result shape of an undotted `+`, `-`, `*` or `/` with an array
# operand: equal shapes for a sum, one array beside numbers for a product.
function _ppl_cell_latent_call_axes(f::Symbol, axes::Tuple...)
    arrays = filter(!isempty, collect(axes))
    isempty(arrays) && return ()
    f in (:+, :-) && return Base.Broadcast.broadcast_shape(axes...)
    length(arrays) == 1 && return only(arrays)
    throw(ArgumentError("a cell latent argument applies `$f` to several arrays; " *
        "write its elementwise form (`.$f`)"))
end

# The axes of an array read at indices: the indices' axes in order.
_ppl_cell_index_axes(axes::Tuple...) = (Iterators.flatten(axes)...,)

# A model value read at an index is an array of numbers only when the data
# it computes from hold numbers.
function _ppl_cell_number_entries(names::Tuple, values::Tuple, axes::Tuple)
    for (name, x) in zip(names, values)
        x isa Number || x isa AbstractArray &&
            (eltype(x) <: Number || all(v -> v isa Number, x)) ||
            throw(ArgumentError("a cell latent argument reads a model value at an " *
                "index, which is a number only when `$name` holds numbers; it " *
                "holds a $(typeof(x))"))
    end
    return axes
end

# One index's entries of an argument, broadcast to that index's dimensions
# (column-major), in one fresh vector.
_ppl_cell_latent_entries(x::Number, dims::Tuple) = fill(x, prod(dims))
function _ppl_cell_latent_entries(x::AbstractArray, dims::Tuple)
    Base.Broadcast.check_broadcast_axes(map(Base.OneTo, dims), x)
    out = Vector{eltype(x)}(undef, prod(dims))
    for (k, I) in enumerate(CartesianIndices(dims))
        # A singleton dimension of `x` stretches, as broadcasting does.
        out[k] = x[ntuple(d -> size(x, d) == 1 ? 1 : I[d], Val(ndims(x)))...]
    end
    return out
end

# Every index's entries, in plate order, in one fresh vector.
function _ppl_cell_latent_flatten(cells::AbstractVector)
    n = 0
    for c in cells
        n += length(c)
    end
    T = isempty(cells) ? Float64 : mapreduce(eltype, promote_type, cells)
    out = Vector{T}(undef, n)
    k = 0
    for c in cells, x in c
        out[k += 1] = x
    end
    return out
end

# The geometry's `constrain` and `logjac` endpoints, the only parts the cells
# call: its shape expressions are evaluated at binding instead, and as AST
# they would make the folded constant mutable to Enzyme.
function _ppl_cell_joint_endpoints(constructor, arguments::Tuple)
    g = sampling_geometry(constructor, arguments, ())
    g isa ParameterGeometry || throw(ArgumentError(
        "sampling_geometry for $constructor must return ParameterGeometry"))
    return (g.constrain, g.logjac)
end

_ppl_cell_joint_extent(n) = n isa Integer && !(n isa Bool) && n >= 0

# Each index's constrained shape, from the joint geometry's extents there.
function _ppl_cell_joint_shapes(name::Symbol, cells::AbstractVector, rank::Int...)
    for (k, extents) in enumerate(cells)
        extents isa Tuple && all(_ppl_cell_joint_extent, extents) || throw(ArgumentError(
            "cell latent `$name`: its geometry's shape at index $k must be a tuple " *
            "of nonnegative integers, got $(repr(extents))"))
    end
    return _ppl_cell_latent_shapes(name, [map(Int, extents) for extents in cells], rank...)
end

# Each index's packed block is `(offsets[k] + 1):offsets[k + 1]`.
function _ppl_cell_joint_offsets(name::Symbol, sizes::AbstractVector)
    offsets = Vector{Int}(undef, length(sizes) + 1)
    offsets[1] = 0
    for (k, n) in enumerate(sizes)
        _ppl_cell_joint_extent(n) || throw(ArgumentError("cell latent `$name`: its " *
            "geometry's packed dimension at index $k must be a nonnegative integer, " *
            "got $(repr(n))"))
        offsets[k + 1] = offsets[k] + n
    end
    return offsets
end

_ppl_cell_joint_block(site, offsets, pos::Int) =
    view(site, (offsets[pos] + 1):offsets[pos + 1])

# Each index's packed block of a cell latent, dotted or joint, as data: a
# bound table exposes a cell's packed read to the graph compiler, whereas a
# range computed in the cell stays in the residual. The cell reads its block
# through a view, `view(site, blocks[pos])`, so its strict footprint is that
# block, not every index's coordinates; an observation that selects entries
# of a joint latent's identity value reads only those. The table holds unit
# ranges: a view indexed by an integer vector loaded from data is a container
# of constant memory beside the active packed vector, which native Enzyme
# Reverse rejects (CONTRIBUTING.md); a range holds no array.
# A joint geometry receives the selected block, never the unrelated cells.
_ppl_cell_blocks(offsets) =
    UnitRange{Int}[(offsets[k] + 1):offsets[k + 1] for k in 1:length(offsets)-1]

# A cell's constrained value of its joint latent: the geometry's `constrain`
# on its packed block, read in place, with the cell's argument values.
# Specialized and inlined as the endpoint wrappers (`_sampling_constrain`).
# With plain `args...` and no inlining, a law with two or more arguments, or
# with a type among them, called the endpoint with boxed arguments in every
# cell, and Enzyme differentiated that call at run time.
@inline function _ppl_cell_joint_constrain(endpoints::Tuple, block, shape,
        pos::Int, args::Vararg{Any,N}; kwargs...) where {N}
    value = @inline first(endpoints)(block, shape, args...; kwargs...)
    _ppl_cell_joint_check(value, shape, pos)
    return value
end
@inline _ppl_cell_joint_logjac(endpoints::Tuple, block, shape, pos::Int,
        args::Vararg{Any,N}; kwargs...) where {N} =
    @inline last(endpoints)(block, shape, args...; kwargs...)

function _ppl_cell_joint_check(value, shape::Tuple, pos::Int)
    (isempty(shape) ? value isa Number : value isa AbstractArray && size(value) == shape) ||
        throw(ArgumentError("a cell latent's geometry constrained index $pos to " *
            "$(summary(value)); its shape there is $shape"))
    return nothing
end

function _ppl_cell_joint_checked(value, shape::Tuple, pos::Int)
    _ppl_cell_joint_check(value, shape, pos)
    return value
end
# The shape check returns its first argument: the checked value's reads are
# reads of the block it checks (`ReactiveKernels._footprint_access`).
ReactiveKernels._footprint_checked_alias(::typeof(_ppl_cell_joint_checked)) = 1

# The same check from the value's type and axes, for a strict cell that reads
# the value at rows (`ReactiveKernels._checked_alias_validator`). A value of
# unknown abstract type is checked by its axes alone.
function _ppl_cell_joint_check_rows(::Type{T}, axes::Tuple, shape::Tuple, pos::Int) where {T}
    valid = isempty(shape) ? T <: Number :
        (T <: AbstractArray || !(isconcretetype(T) || T <: Number)) &&
            map(length, axes) == shape
    valid || throw(ArgumentError("a cell latent's geometry constrained index $pos " *
        "to a $T with axes $axes; its shape there is $shape"))
    return nothing
end
ReactiveKernels._checked_alias_validator(::typeof(_ppl_cell_joint_checked)) =
    _ppl_cell_joint_check_rows

# A dotted cell latent's value at an index, from the view of its packed block
# (`_ppl_cell_blocks`): a number, the vector itself, or an array of its
# dimensions. The packed values are read in place. Only the view reaches the
# packed array, so a footprint reads this index's block, never another's.
_ppl_cell_latent_block(block, ::Tuple{}) = block[1]
_ppl_cell_latent_block(block, ::Tuple{Int}) = block
_ppl_cell_latent_block(block, dims::Tuple) = reshape(block, dims)

# --- Draws: one array per index under the authored name ------------------

function _cell_latent_dims(layout, site::Symbol)
    _, dims = layout.cell_latents[site]
    haskey(layout.bound_values, dims) || throw(ContractValidationError(
        "[layout] cell latent $(first(layout.cell_latents[site])) needs bound data"))
    return layout.bound_values[dims]
end

function _cell_latent_nested(layout, site::Symbol, v::AbstractVector)
    dims = _cell_latent_dims(layout, site)
    offsets = _ppl_cell_latent_offsets(dims)
    return [isempty(d) ? v[offsets[k] + 1] :
        reshape(v[(offsets[k] + 1):offsets[k + 1]], d) for (k, d) in enumerate(dims)]
end

function _cell_latent_flat(layout, site::Symbol, value)
    name = first(layout.cell_latents[site])
    dims = _cell_latent_dims(layout, site)
    value isa AbstractVector && length(value) == length(dims) || throw(
        ContractValidationError("[layout] cell latent $name needs one value per " *
            "index ($(length(dims)))"))
    for (k, (x, d)) in enumerate(zip(value, dims))
        size(x) == d || throw(ContractValidationError("[layout] cell latent " *
            "$name[$k] has size $(size(x)), want $d"))
    end
    return reduce(vcat, (vec(collect(x)) for x in value); init = Float64[])
end

function _cell_latent_coordinates(layout, site::Symbol)
    shown = _draw_name(layout, site)
    names = Symbol[]
    for (k, d) in enumerate(_cell_latent_dims(layout, site))
        if isempty(d)
            push!(names, Symbol(shown, ".", k))
        else
            for j in CartesianIndices(d)
                push!(names, Symbol(shown, ".", k, ".", join(Tuple(j), ".")))
            end
        end
    end
    return names
end

# --- Draws of a joint cell latent: its geometry at each index -------------

# Each index's shape and packed block, and a reader of the arguments the
# geometry's endpoints take there. `values` holds the constrained values of
# the other parameters, which the arguments may read.
function _cell_geometry_frame(layout, site::Symbol, values)
    g = layout.cell_geometries[site]
    lookup = _layout_lookup(layout, values)
    shapes, offsets = lookup(g.shapes), lookup(g.offsets)
    read((kind, v)) = kind === :cells ? lookup(v) : _eval_value_expr(v, lookup, g.name)
    args = map(read, g.arguments)
    keywords = map(k -> first(k) => read(last(k)), g.keywords)
    at(k) = (Tuple(kind === :cells ? x[k] : x for ((kind, _), x) in zip(g.arguments, args)),
        (; (first(kw) => (first(last(kw)) === :cells ? last(v)[k] : last(v))
            for (kw, v) in zip(g.keywords, keywords))...))
    return g, shapes, offsets, at
end

function _cell_geometry_constrain(layout, site::Symbol, seg::AbstractVector, values)
    g, shapes, offsets, at = _cell_geometry_frame(layout, site, values)
    last(offsets) == length(seg) || throw(ContractValidationError(
        "[layout] cell latent $(g.name) packs $(last(offsets)) coordinates, got $(length(seg))"))
    out = Any[]
    for k in eachindex(shapes)
        args, kwargs = at(k)
        v = g.geometry.constrain(_ppl_cell_joint_block(seg, offsets, k), shapes[k], args...; kwargs...)
        _ppl_cell_joint_check(v, shapes[k], k)
        push!(out, v)
    end
    return isempty(out) ? out : [x for x in out]
end

function _cell_geometry_unconstrain(layout, site::Symbol, value, values)
    g, shapes, offsets, at = _cell_geometry_frame(layout, site, values)
    value isa AbstractVector && length(value) == length(shapes) || throw(
        ContractValidationError("[layout] cell latent $(g.name) needs one value per " *
            "index ($(length(shapes)))"))
    u = Vector{_host_value_type(value)}(undef, last(offsets))
    for k in eachindex(shapes)
        _ppl_cell_joint_check(value[k], shapes[k], k)
        args, kwargs = at(k)
        block = g.geometry.unconstrain(value[k], shapes[k], args...; kwargs...)
        n = offsets[k + 1] - offsets[k]
        block isa AbstractVector && length(block) == n || throw(ContractValidationError(
            "[layout] cell latent $(g.name)[$k]: its geometry's inverse returned " *
            "$(summary(block)), want $n packed coordinates"))
        u[(offsets[k] + 1):offsets[k + 1]] .= block
    end
    return u
end

function _cell_geometry_logjac(layout, site::Symbol, seg::AbstractVector, values)
    g, shapes, offsets, at = _cell_geometry_frame(layout, site, values)
    total = zero(_host_eltype(seg))
    for k in eachindex(shapes)
        args, kwargs = at(k)
        total += g.geometry.logjac(_ppl_cell_joint_block(seg, offsets, k), shapes[k],
            args...; kwargs...)
    end
    return total
end

# `c.k.j` for packed coordinate `j` of index `k`, or `c.k.<label>` with the
# geometry's coordinate names.
function _cell_geometry_coordinates(layout, site::Symbol)
    g = layout.cell_geometries[site]
    lookup = _layout_lookup(layout, Dict{Symbol,Any}())
    offsets = lookup(g.offsets)
    shown = _draw_name(layout, site)
    labels = g.geometry.coordinate_names
    names = Symbol[]
    for k in 1:(length(offsets) - 1)
        n = offsets[k + 1] - offsets[k]
        if labels === nothing
            append!(names, (Symbol(shown, ".", k, ".", j) for j in 1:n))
        else
            length(labels) == n || throw(ContractValidationError("[layout] cell latent " *
                "$(g.name)[$k]: its geometry names $(length(labels)) coordinates, it packs $n"))
            append!(names, (Symbol(shown, ".", k, ".", label) for label in labels))
        end
    end
    return names
end
