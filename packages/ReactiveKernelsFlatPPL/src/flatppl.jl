# The target FlatPPL requests are answered by (`Emission.emit`).
struct FlatPPLTarget <: Emission.Target end
Emission.register_target!(:flatppl, FlatPPLTarget())

"""
    ReactiveKernels.flatppl_segments(groups::Vector{Vector{Float64}})
    ReactiveKernels.flatppl_segments(groups::Vector{Vector{Int}})

Pack a column of vectors for a FlatPPL plate over the entries of each cell.
Supply the returned `values`, `starts` and `ends` arrays as the fields
of a single record argument. In `starts`, 1 begins a nonempty cell,
0 continues it and 2 marks a padding zero for an empty cell. The
outer column must contain at least one cell.

The integer record also contains `cells`, the one-based cell of each
entry in `values`. Integer data such as counts can have empty cells. A
vector of positions, as in `z[g]`, needs an entry in every cell, because
a gather has no neutral padding index.
"""
flatppl_segments

function Emission.emission(::FlatPPLTarget, ::typeof(flatppl_segments), groups::Union{Vector{Vector{Float64}},Vector{Vector{Int}}})
    isempty(groups) && throw(ArgumentError("FlatPPL kernel: empty outer column"))
    T = eltype(eltype(groups))
    values, starts, ends, cells = T[], Int[], Int[], Int[]
    for (cell, xs) in enumerate(groups)
        if isempty(xs)
            push!(values, zero(T))
        else
            append!(values, xs)
        end
        # A padded cell and a cell containing one real zero have different lengths.
        push!(starts, isempty(xs) ? 2 : 1)
        while length(starts) < length(values)
            push!(starts, 0)
        end
        push!(ends, length(values))
        append!(cells, fill(cell, length(values) - length(cells)))
    end
    T === Float64 && return (; values, starts, ends)
    (; values, starts, ends, cells)
end

module _FlatPPL

# The translator writes text, and its methods meet many combinations of operand types.
# Without this line Julia infers them all before the first translation, which took 45 s.
Base.Experimental.@compiler_options infer=false

import ..ReactiveKernels as RK
import LinearAlgebra
import LogExpFunctions

const REFUSAL = "FlatPPL kernel: "
unsupported(message) = throw(ArgumentError("$REFUSAL$message"))
is_refusal(e) = e isa ArgumentError && startswith(e.msg, REFUSAL)

# Lengths validate this binding. They never supply the text of an array size.
# For integer index operands keep the range that can reach a gather.
struct Term
    code::String
    element::DataType
    n::Union{Nothing,Int}
    bounds::Union{Nothing,Tuple{Int,Int}}
    # A mapped vector denotes a scalar in the cell. An unmapped vector
    # denotes the whole array even if it happens to have the same length.
    mapped::Bool
    # A Julia helper can dispatch differently on a view, range or vector.
    julia_type::Type
end
Term(code, T, n=nothing, bounds=nothing, mapped=false) =
    Term(code, T, n, bounds, mapped, n === nothing ? T : Vector{T})
Base.print(io::IO, x::Term) = print(io, x.code)
rename(x::Term, name) = Term(name, x.element, x.n, x.bounds, x.mapped, x.julia_type)
mapped(x, flag) = Term(x.code, x.element, x.n, x.bounds, flag && x.n !== nothing, x.julia_type)
input(code, ::Bool) = Term(code, Bool)
function input(code, data::Union{Float64,Int,Vector{Float64},Vector{Int}})
    n = data isa Vector ? length(data) : nothing
    n == 0 && unsupported("empty input $code")
    bounds = eltype(data) == Int ? (data isa Int ? (data, data) : extrema(data)) : nothing
    Term(code, eltype(data), n, bounds)
end
function input(code, data::Vector{Vector{Float64}})
    isempty(data) && unsupported("empty outer column")
    Term(code, Vector{Float64}, length(data))
end
function input(code, data::Union{Vector{Bool},BitVector})
    isempty(data) && unsupported("empty input $code")
    Term(code, Bool, length(data), nothing, false, typeof(data))
end
# FlatPPL has no function values. A function stays itself, and each call of it
# is translated from its body, as for a helper that the kernel names. A
# singleton such as Val(2) only selects methods, so it has no text either.
input(code, f::Function) = f
input(code, data) = is_constant(data) && !(data isa Union{AbstractIrrational,Float32,String}) ? Constant(data) :
    unsupported("unsupported $(typeof(data)) input for $code")

struct MatrixTerm
    code::String
    rows::Int
    cols::Int
    julia_type::Type
    # A packed matrix still has its original column-major sequence. Keep
    # the row expression too, so a plate can restore the same two axes.
    packed::Union{Nothing,NamedTuple{(:values,:rows),Tuple{Term,Term}}}
end
Base.print(io::IO, x::MatrixTerm) = print(io, x.code)
function input(code, data::Matrix{Float64})
    isempty(data) && unsupported("empty input $code")
    MatrixTerm(code, size(data)..., typeof(data), nothing)
end

# Integers or flags over the axes of a matrix, such as the column numbers
# reshape(eachindex(x), 1, :) beside the row numbers eachindex(x), or a
# comparison of the two. `values` holds the type and range of the entries.
# A reshaped vector keeps its own expression. A matrix input uses the matrix
# name until a call to vec asks for the entries in column order.
struct DiscreteMatrix
    code::String
    rows::Int
    cols::Int
    julia_type::Type
    values::Term
end
Base.print(io::IO, x::DiscreteMatrix) = print(io, x.code)
input(code, data::Matrix{Int}) = DiscreteMatrix(code, size(data)..., typeof(data), input(code, vec(data)))

function packed_matrix(ctx, x, rows, cols)
    x isa Term && x.element in (Float64, Int) && x.n !== nothing && !x.mapped ||
        unsupported("reshape requires a real or integer vector")
    all(d -> d isa Term && d.element === Int && d.n === nothing &&
             d.bounds !== nothing && first(d.bounds) == last(d.bounds) &&
             first(d.bounds) > 0, (rows, cols)) || unsupported("invalid reshape dimensions")
    m, k = first(rows.bounds), first(cols.bounds)
    Base.Checked.checked_mul(m, k) == x.n || unsupported("incompatible reshape dimensions")
    T = Base.promote_op(reshape, argument_type(x), Int, Int)
    isconcretetype(T) && T <: AbstractMatrix{x.element} || unsupported("unknown reshape type")
    count = standalone_step(ctx) ? fixed_length!(ctx, rows) : check_size(ctx, rows)
    stack_columns(ctx, x, count, m, k, T)
end
stack_columns(ctx, x, rows, m, k, T) = haskey(ctx, :cell) ?
    stacked(gathered_columns!(ctx, x, rows), x, rows, m, k, T) : stack_columns(x, rows, m, k, T)
# Translations in other packages call this form, which has no cell to serve.
stack_columns(x, rows, m, k, T) = stacked("colstack(splitblocks($x, $rows))", x, rows, m, k, T)
function stacked(code, x, rows, m, k, T)
    x.element === Int ? DiscreteMatrix(code, m, k, T, x) : MatrixTerm(code, m, k, T, (; values=x, rows))
end

# A plate of row vectors and a matrix share a FlatPPL representation.
# Keep their Julia semantics distinct until the rows are assembled.
struct SelectedRows
    code::String
    rows::Int
    cols::Int
    mapped::Bool
end
Base.print(io::IO, x::SelectedRows) = print(io, x.code)

function matrix_index(x, i, cols)
    i === (:) && return select_column(getindex, x, i, cols)
    if i isa Term && i.element === Int && cols isa Term
        # Gather along the remaining axis of a single row or column.
        # Two vector indices would instead select a rectangular submatrix.
        if i.n === nothing && cols.n !== nothing
            return gather(matrix_index(x, i, (:)), cols)
        end
        return gather(select_column(getindex, x, (:), cols), i)
    end
    x isa MatrixTerm && cols === (:) && i isa Term && i.element === Int &&
        i.bounds !== nothing || unsupported("expected a matrix row selection")
    1 <= first(i.bounds) <= last(i.bounds) <= x.rows || unsupported("row index outside $x")
    code = "$x[$i, :]"
    i.n === nothing && return Term(code, Float64, x.cols)
    i.mapped && return SelectedRows(code, i.n, x.cols, true)
    MatrixTerm(code, i.n, x.cols, Matrix{Float64}, nothing)
end

function stack_rows(rows, width, nrows)
    rows isa SelectedRows && !rows.mapped || unsupported("expected a plate of rows")
    matches(x, n) = x isa Term && x.element === Int && x.n === nothing && x.bounds == (n, n)
    matches(nrows, rows.rows) || unsupported("row count differs from the declared axis")
    matches(width, rows.cols) || unsupported("row width differs from the declared axis")
    MatrixTerm(rows.code, rows.rows, rows.cols, Matrix{Float64}, nothing)
end

function select_column(f, x, rows, i)
    # In z[:, b] each cell supplies one b and needs its entire column.
    x isa MatrixTerm && rows === (:) && is_cell_scalar(i) && i.element === Int &&
        throw(NeedsWholeCell())
    x isa MatrixTerm && rows === (:) && i isa Term && i.element === Int &&
        i.n === nothing && i.bounds !== nothing || unsupported("expected a scalar column index")
    1 <= first(i.bounds) <= last(i.bounds) <= x.cols || unsupported("column index outside $x")
    # The target reads the same values. A Julia helper may distinguish a
    # copied column from a view when selecting its method.
    T = Base.promote_op(f, x.julia_type, Colon, Int)
    Term("$x[:, $i]", Float64, x.rows, nothing, false, T)
end

# Preserve a structural tuple as a group of terms. A runtime index is
# never a license to choose a tuple field based on one binding. An entry can
# be a whole vector or matrix, which the reader of that field uses as it is.
function fields(args)
    all(x -> x isa Union{Static,Symbol,Tuple,Term,MatrixTerm,DiscreteMatrix,Group}, args) ||
        unsupported("a tuple entry that is not a number, an array or a constant")
    Tuple(args)
end
function gather(xs::Tuple, i::Term)
    i.element === Int && i.n === nothing && i.bounds !== nothing &&
        i.code == string(first(i.bounds)) || unsupported("tuple index must be a literal")
    j = first(i.bounds)
    1 <= j <= length(xs) || unsupported("index outside tuple")
    xs[j]
end
gather(::MatrixTerm, _) = unsupported("matrix indexing")

function constant!(ctx, x::Float64)
    # FlatPPL prints a literal NaN this way. It cannot be stored in JSON.
    isnan(x) && return Term(NOT_A_NUMBER, Float64)
    isinf(x) && return Term(signbit(x) ? "(-inf)" : "inf", Float64)
    ctx.literals && return Term(signbit(x) ? "($x)" : "$x", Float64)
    name = "$(ctx.name)_c$(length(ctx.constants)+1)"
    push!(ctx.constants, name => x)
    Term("bound.$name", Float64)
end

function axis(args)
    n = nothing
    for a in args
        a.n === nothing && continue
        n === nothing || a.n == n || unsupported("unequal vector lengths")
        n = a.n
    end
    n
end

function gather(x::Term, i::Term, f=getindex; ctx=nothing)
    x.element === Vector{Float64} && unsupported("ragged gather")
    !x.mapped && x.n !== nothing && i.bounds !== nothing || unsupported("unverified index $x[$i]")
    exact = 1 <= first(i.bounds) <= last(i.bounds) <= x.n
    # An interval loses the relation between two indices, as in a position
    # (g - 1) * T + t. The values of this binding keep it.
    exact || ctx !== nothing && selected_inside(ctx, i, x.n) || unsupported("index outside $x")
    # An offsets vector can end with a boundary that no cell reads.
    # Restrict its extrema only after checking the entire index range.
    raw = ctx === nothing ? nothing : get(ctx.indices, x, nothing)
    bounds = raw === nothing || !exact ? x.bounds : extrema(view(raw, first(i.bounds):last(i.bounds)))
    if i.n === nothing || i.mapped
        result = Term("$x[$i]", x.element, i.n, bounds, i.mapped)
        ctx !== nothing && x.element === Int && defer!(ctx, result, getindex, (x, i))
        if ctx !== nothing && haskey(ctx, :cell) && i.n === nothing
            ctx.offsets[result] = (getindex, x, i)
        end
        return result
    end
    T = Base.promote_op(f, x.julia_type, i.julia_type)
    result = Term("$x[$i]", x.element, i.n, bounds, false, T)
    ctx !== nothing && x.element === Int && defer!(ctx, result, getindex, (x, i))
    result
end

# Empty cells are represented by a zero. Lift only transformations
# that preserve this padding and read the very same segment layout.
struct SegmentItems
    column::Term
    item::String
    # The operation and its operands, for a use other than a sum.
    op::Any
    args::Tuple
end
items(x::SegmentItems) = x
function items(x)
    x isa Term && x.mapped && x.element === Vector{Float64} ||
        unsupported("expected a real vector within a cell")
    SegmentItems(x, "data.values[i]", nothing, ())
end
# The sum or the product of each segment.
function segment_fold!(ctx, f, x, n, item, data)
    step = "$(ctx.name)_$f$(length(ctx.definitions)+1)"
    op, start = f === prod ? ("*", "1.0") : ("+", "0.0")
    # Both carry values are valid scalars. A new segment discards the
    # old carry before it takes its first value.
    push!(ctx.definitions,
          "$step(state, i, data) = ifelse(data.starts[i] == 0, state, $start) $op $item")
    code = "scan($step, $start, indicesof($x.values), $data)[$x.ends]"
    Term(code, Float64, n, nothing, true)
end
sum!(ctx, x::SegmentItems) = segment_fold!(ctx, sum, x.column, x.column.n, x.item, x.column)
# An empty cell holds one zero, and its product is one.
prod!(ctx, x::SegmentItems) = segment_fold!(ctx, prod, x.column, x.column.n,
    "ifelse(data.starts[i] == 2, 1.0, $(x.item))", x.column)
sum!(ctx, x::MatrixTerm) =
    x.packed === nothing ? Term("sum($x)", Float64) : sum!(ctx, x.packed.values)
function sum!(ctx, x)
    x.element === Vector{Float64} && x.mapped && return sum!(ctx, items(x))
    x.element === Float64 && x.n !== nothing && !x.mapped || unsupported("sum domain")
    Term("sum($x)", Float64)
end

const CELL_RANGE = "a range whose ends are values of each cell. FlatPPL fixes the number of entries when it " *
    "compiles. Use the length of a vector of the cell, or a condition in an inner plate over the whole vector, " *
    "as in plate(eachindex(v)) do t; t <= m ? v[t] : 0.0; end"
# The product of integers can be an array size, so the bound inputs have to fix it.
# FlatPPL itself fixes only the product of a whole input when it compiles.
function check_size(ctx, n)
    source = get(ctx.values, n, nothing)
    source isa Deferred || return n
    if source.f === prod
        x = only(source.args)
        haskey(ctx.indices, x) && occursin(r"^[\w.]+\z", x.code) ||
            unsupported("an array size from the product of computed integers or of a part of a vector. " *
                "Use the product of a whole input, or multiply its entries, as in n[1] * n[2]")
    end
    foreach(x -> check_size(ctx, x), source.args)
    n
end
prod!(ctx, x::MatrixTerm) =
    x.packed === nothing ? Term("prod($x)", Float64) : prod!(ctx, x.packed.values)
function prod!(ctx, x)
    x isa Term && x.element === Vector{Float64} && x.mapped && return prod!(ctx, items(x))
    is_vector(x) && x.element in (Int, Float64) || unsupported("prod needs a whole vector or matrix of numbers")
    x.element === Float64 && return Term("prod($x)", Float64)
    haskey(ctx, :cell) && !haskey(ctx.cell.shared, x) &&
        unsupported("prod of integers that a cell computes. Compute the product outside the plate")
    values = known(ctx, x)
    # Equal entries are known as one number.
    values isa Int && (values = fill(values, x.n))
    values isa AbstractVector{Int} || unsupported("prod of integers that the inputs do not fix")
    value = foldl(Base.Checked.checked_mul, values)
    y = Term("prod($x)", Int, nothing, (value, value))
    ctx.values[y] = Deferred(prod, (x,), value)
    y
end

include("flatppl_constants.jl")
include("flatppl_closures.jl")
include("flatppl_records.jl")
include("flatppl_statements.jl")
include("flatppl_matrices.jl")
include("flatppl_cells.jl")
include("flatppl_cell_scans.jl")
include("flatppl_history.jl")
include("flatppl_loops.jl")
include("flatppl_folds.jl")
include("flatppl_reads.jl")
include("flatppl_shared.jl")

# Use RK's source reader. In particular a captured helper denotes a function
# instance with its own bindings, even when two instances share a source name.
# `read` translates the body. An arm of a branch passes its own reader.
function source!(ctx, @nospecialize(f), @nospecialize(args), source=RK._NO_KERNEL_SOURCE; mod=nothing, read=expr!)
    # This reader moves a whole guard into a function. Inside an arm,
    # arm_call! does that and passes the condition of the arm along.
    if haskey(ctx, :history) && read === expr!
        if f isa RK._KernelReduction && any(x -> x === ctx.history, args)
            aligned = aligned_sum!(ctx, f, args)
            aligned === nothing || return aligned
        end
        if f isa RK._KernelBranch && all(x -> x isa Term && x.n === nothing, args)
            # A guard and its arms may reuse a whole lag sum. Pass the
            # arguments once and translate the guard with the usual reader.
            formals = [rename(x, "arg$i") for (i,x) in enumerate(args)]
            scope = local_context(ctx)
            foreach((x, a) -> know!(scope, x, fact(ctx, a)), formals, args)
            result = source!(scope, f.call, formals, source; mod)
            y = scalar_helper!(ctx, formals, args, result)
            return y.element === Int ? know!(ctx, y, known(scope, result)) : y
        elseif any(x -> !(x isa Term && x.n === nothing), args) &&
               any(x -> x isa Term && x.n === nothing && compound(x), args)
            return history_step!(ctx, f, args, source, mod)
        end
    end
    # The call retains the complete source, including the guard and both
    # arms of a branch. Check those together before emitting a selection.
    f isa Union{RK._KernelSplit,RK._KernelReduction,RK._KernelBranch} && (f = f.call)
    f isa RK._KernelSource && f.companion !== nothing ||
        unsupported("operation without a generated body")
    names, body, captures = RK.Emission.operation_body((m...) -> unsupported(string(m...)), f, source)
    length(names) == length(args) || unsupported("source arity")
    env = Dict{Symbol,Any}(zip(names, args))
    mod === nothing && (mod = RK._kernel_endpoint_source_module(f))
    read(ctx, typed_locals(body), env, mod, captures)
end

function helper_source(f, types)
    source = RK._provided_source(f, types)
    if source === nothing
        # Ordinary named Julia functions use the same method reader as
        # cpp_source and jax_source. Never execute a helper on sample data.
        # A package in the RK repository can provide ordinary helpers too.
        # Resolve their selected method just like any other package's.
        f isa Function && Base.issingletontype(typeof(f)) &&
            (!RK._julia_own_module(parentmodule(typeof(f))) || record_method(f, types)) ||
            unsupported(f isa Function && !Base.issingletontype(typeof(f)) ?
                "the function $f holds captured values. Make them inputs or use compile_helper" :
                "no recorded source for $f")
        source = RK._lowered_source(f, types)
        # Lowered code has no expression for a body with an early return or an
        # `if` that assigns. An owner may have recorded such a body.
        source isa Union{String,Nothing} || return source
        # A broader recorded method must not replace the plain method Julia
        # selected just because the latter has control flow we cannot read.
        recorded = RK.Emission.has_recorded_source(f, types) === true ?
            RK._traceable_source(typeof(f), types...) : nothing
        # A recorded keyword method can also accept a positional call.
        if recorded !== nothing && !recorded[6] && recorded[4] == which(f, Tuple{types...}).sig
            return (recorded[1], undotted(RK.Emission.splice_static_parameters(recorded[2], recorded[5])), recorded[3])
        end
        # A body that builds a closure has only its lowered code to read.
        source isa String && (source = RK._lowered_source(f, types; loops=true, closures=true))
        source isa Union{String,Nothing} || return source
        unsupported(source isa String ? source : "no source for $f")
    end
    source
end
function helper_source(f::RK._LoweredClosure, types)
    source = RK._lowered_source(f, types; closures=true)
    source isa String && unsupported(source)
    source === nothing ? unsupported("no source for $(called(f))") : source
end
# A recorded body keeps x .* y as written, a call of the name `.*`.
function undotted(ex)
    ex isa Expr || return ex
    args = Any[undotted(x) for x in ex.args]
    op = ex.head === :call && first(args) isa Symbol ? String(first(args)) : ""
    length(op) > 1 && startswith(op, ".") && Base.isoperator(Symbol(op[2:end])) || return Expr(ex.head, args...)
    Expr(:., Symbol(op[2:end]), Expr(:tuple, args[2:end]...))
end
# A derivative rule is the calculation it differentiates. FlatPPL has no
# derivative rules, so its target differentiates that calculation.
const DerivativeCall = Union{RK.ScalarDerivativeRule,RK.DerivativeRule}
function helper_source(rule::DerivativeCall, types)
    names, steps, result = rule_primal(rule)
    lines = map(steps) do (output, index, args)
        index === :local &&
            return Expr(:local, Expr(:(::), output, RK._rule_step_declared_type(args)))
        output === nothing && return Expr(:call, GlobalRef(RK, :_input_check),
                                          QuoteNode(RK._rule_step_check(index)), args...)
        op = rule.primal_ops[index]
        target = output isa Symbol ? output : Expr(:tuple, output...)
        Expr(:(=), target, Expr(:call, QuoteNode(op), args...))
    end
    value = result isa Symbol ? result : Expr(:tuple, result...)
    (names, Expr(:let, Expr(:block), Expr(:block, lines..., value)), RK)
end
rule_primal(::RK.ScalarDerivativeRule{Name,N,Inputs,Primal}) where {Name,N,Inputs,Primal} = Primal
rule_primal(::RK.DerivativeRule{Name,N,Inputs,Primal}) where {Name,N,Inputs,Primal} = Primal

argument_type(x::Union{MatrixTerm,DiscreteMatrix}) = x.julia_type
argument_type(f::Function) = typeof(f)
argument_type(x::Constant) = typeof(x.value)
argument_type(::Type{T}) where {T} = Type{T}
argument_type(x::Tuple) = contract_type(x)
function argument_type(x::Term)
    # A mapped column is one scalar of the cell, so it selects the method.
    x.mapped && return x.element
    isconcretetype(x.julia_type) || unsupported("unknown helper argument type")
    x.julia_type
end
function helper!(ctx, @nospecialize(f), @nospecialize(args); read=expr!)
    types = Tuple(argument_type(x) for x in args)
    key = (f, types)
    key in ctx.active && unsupported("recursive helper $f")
    endless = RK._translation_endless(Any[Tuple{Core.Typeof(g),S...} for (g, S) in ctx.active],
                                      Tuple{Core.Typeof(f),types...})
    endless === nothing || unsupported("recursive helper $f, which $(first(endless))")
    source = helper_source(f, types)
    names, body, mod = source[1:3]
    length(names) == length(args) || unsupported("helper arity")
    length(source) >= 7 && !isempty(source[7]) && unsupported("helper keywords")
    length(source) >= 9 && !isempty(source[9]) && unsupported("helper defaults")
    env = Dict{Symbol,Any}(zip(names, args))
    # The lowered code of a Vararg method can read its last arguments as one tuple.
    if length(source) == 4 && source[4] !== nothing
        tuple_name, entries = source[4]
        env[tuple_name] = Tuple(env[name] for name in entries)
    end
    push!(ctx.active, key)
    try
        if Meta.isexpr(body, :block) && any(x -> Meta.isexpr(x, :for), body.args)
            return fill_loop!(ctx, f, statements(body), env, mod, read)
        end
        read(ctx, body, env, mod, (;))
    finally
        pop!(ctx.active)
    end
end

function scalar_helper!(ctx, formals, args, results::Tuple)
    # A FlatPPL function returns one number. Give each entry its own, over
    # the operands it reads, so that a chain of tuples does not repeat text.
    map(results) do result
        result isa Tuple && return scalar_helper!(ctx, formals, args, result)
        result isa Union{MatrixTerm,DiscreteMatrix} && return array_of_helper(ctx, args)
        result isa Term || return result
        i = findfirst(x -> x === result, formals)
        i === nothing || return args[i]
        literal(result) && return result
        used = findall(x -> occursin(Regex("\\b\\Q$(x.code)\\E\\b"), result.code), formals)
        scalar_helper!(ctx, formals[used], args[used], result)
    end
end
function scalar_helper!(ctx, formals, args, result)
    result isa Closure && unsupported("a helper that returns $result")
    # A scalar identity preserves checked integer bounds (for example
    # a bound length used in the next packed slice).
    length(args) == 1 && result === only(formals) && return only(args)
    n = axis(args)
    # A call without an axis can also return a vector, such as fill(x, m).
    result isa Term && (result.n === nothing || n === nothing && !result.mapped) ||
        return array_of_helper(ctx, args)
    # FlatPPL has no zero-argument functions. With no formals the expression
    # already names everything it needs in the caller.
    isempty(formals) && return result
    id = "$(ctx.name)_helper$(length(ctx.definitions)+1)"
    push!(ctx.definitions, "$id($(join(formals, ", "))) = $result")
    dot = n === nothing ? "" : "."
    Term("$id$dot($(join(args, ", ")))", result.element, something(n, Some(result.n)), result.bounds)
end

# A cell can form an array from its scalars in a helper. No column holds it.
function array_of_helper(ctx, args)
    ctx.columns && any(x -> x.mapped, args) && throw(NeedsWholeCell())
    unsupported("non-scalar result of scalar helper")
end
# Whether the caller must read the body of `f` with its own operands: a function
# of scalars cannot return a matrix, and in a cell its arguments fix no length.
function forms_array(ctx, f, args)
    T = Base.promote_op(f, map(argument_type, args)...)
    entries = T isa DataType && T <: Tuple ? fieldtypes(T) : (T,)
    any(E -> E !== Union{} && (E <: AbstractMatrix || haskey(ctx, :cell) && E <: AbstractVector), entries)
end

# A package may handle its own callable by dispatch. Returning nothing
# requests the ordinary source reader.
_flatppl_function_call(ctx, f, args) = nothing
# FlatPPL shifts by the largest entry too, and does so for the derivative.
function _flatppl_function_call(ctx, ::typeof(LogExpFunctions.logsumexp), args)
    x = only(args)
    x isa Term && x.element === Float64 && x.n !== nothing && !x.mapped || return nothing
    Term("logsumexp($x)", Float64)
end
# Whether an arm may use that translation of `f`. The target evaluates an arm
# where it is not selected too. RK then passes 1 for every number, so the value
# and its derivatives must be finite there.
_flatppl_valid_in_arm(ctx, f) = false
_flatppl_valid_in_arm(ctx, ::typeof(LogExpFunctions.logsumexp)) = true

# Use only checked operands of the two ends of the same range. Equality
# of the values at this binding does not establish a common start.
function packed_extent(ctx, start, stop)
    last_op = get(ctx.offsets, stop, nothing)
    last_op === nothing && return nothing
    op, a, b = last_op
    op === (+) || return nothing
    one = Term("1", Int, nothing, (1, 1))
    # start : (start + (n - 1))
    shortened = get(ctx.offsets, b, nothing)
    if a === start && shortened !== nothing && shortened[1] === (-) && shortened[3] === one
        return shortened[2]
    end
    # (offset + 1) : (offset + n)
    first_op = get(ctx.offsets, start, nothing)
    first_op === ((+), a, one) && return b
    # A literal offset plus one can already be folded into the start.
    lo = first(start.bounds)
    if start === Term(string(lo), Int, nothing, (lo, lo)) &&
       a === Term(string(lo - 1), Int, nothing, (lo - 1, lo - 1))
        return b
    end
    nothing
end

# A region of a derivative rule keeps the plan that its compiled body runs.
const Prepared = Union{RK.PreparedKernel,RK._KernelPreparedChild,RK._RuleRegion}
function prepared!(ctx, @nospecialize(f), @nospecialize(args); recipe=recipe!)
    kernel = f isa RK._KernelPreparedChild ? f.kernel : f
    kernel.plan === RK._EXECUTION_PLAN && unsupported("discarded prepared plan")
    length(kernel.plan.want) == 1 || unsupported("prepared kernel needs one output")
    only(body!(ctx, expressible(kernel.plan), args; recipe))
end

# A helper may start an accumulation at zero(eltype(x)).
element_type(x::MatrixTerm) = Float64
element_type(x::Term) = x.mapped && x.element === Vector{Float64} ? Float64 :
    x.n === nothing || x.mapped ? eltype(x.element) : x.element
element_type(x::SegmentItems) = Float64
element_type(x::CellOperand) = eltype(contract_type(x))
element_type(x) = unsupported("eltype of a non-numeric value")
number(ctx, f, x::Term) = number(ctx, f, branch_scalar(x) ? x.element : nothing)
number(ctx, f, ::Type{Float64}) = constant!(ctx, f(Float64))
number(ctx, f, ::Type{Int}) = Term(string(f(Int)), Int, nothing, (f(Int), f(Int)))
number(ctx, f, _) = unsupported("$f of a non-scalar value")

function call!(ctx, @nospecialize(f), @nospecialize(args); broadcast=false)
    f isa Constant && (f = f.value)
    f isa RK._TypeOperation && (f = RK._type_operation_type(f))
    is_materialize(f) && return only(args)
    is_broadcasted(f) && return call!(ctx, first(args), args[2:end]; broadcast=true)
    f isa Closure && return call!(ctx, f.method, broadcast ? dotted_operands(f, args) : operands(f, args); broadcast)
    f isa Applied && !broadcast && return call!(ctx, f.f, supplied(f, args))
    broadcast && any(x -> x isa Shared, args) && return shared_call!(ctx, f, args)
    f === identity && return only(args)
    if !broadcast
        # The exception is a Julia value. Only a checked operation can use it
        # to declare a failed trial, and its message is never FlatPPL text.
        if f === RK.FactorizationFailure && length(args) == 1 &&
           only(args) isa Constant && only(args).value isa String
            return Constant(RK.FactorizationFailure(only(args).value))
        end
        value = fold_or_share((g, xs) -> call!(ctx, g, xs), f, args)
        value === nothing || return value
        args = from_the_left((g, xs) -> call!(ctx, g, xs), f, args)
        is_entrywise(f, args) && return call!(ctx, f, args; broadcast=true)
    end
    if f isa Prepared
        broadcast && unsupported("broadcast of a prepared kernel")
        return prepared!(ctx, f, args)
    end
    if f isa RK._KernelSourceOp
        broadcast && unsupported("broadcast of an inlined operation")
        return source!(ctx, f.f, args, f.source; mod=RK._kernel_endpoint_source_module(f))
    end
    # A derivative rule keeps the operations of its graph, one of which can be
    # split, a reduction or a branch. Each has the whole expression as source.
    f isa Union{RK._KernelSource,RK._KernelSplit,RK._KernelReduction,RK._KernelBranch} &&
        return source!(ctx, f, args)
    f isa RK.ADDerivativeKernel && unsupported("an $(RK._ad_kernel_constructor(f)) has no FlatPPL " *
        "translation: a FlatPPL module has no automatic differentiation; jax_source translates it")
    if !broadcast
        value = _flatppl_function_call(ctx, f, args)
        value === nothing || return value
    end
    # A split expression may spell carry.field as getproperty(carry, :field).
    if !broadcast && f === getproperty && length(args) == 2 &&
       args[1] isa Union{NamedTuple,Record,Constant} && args[2] isa Symbol
        return read_field(args...)
    end
    f isa Group && unsupported("a call of a $(f.julia_type)")
    if !broadcast
        value = type_query(ctx, f, args)
        value === nothing || return value
    end
    if any(x -> x isa HistoryWindow, args)
        !broadcast && f === getindex && length(args) == 2 && first(args) isa HistoryWindow ||
            unsupported("history= requires a checked lag or weighted sum")
        return read_index(ctx, args...)
    end
    if any(x -> x isa Union{Symbol,Closure,Shared}, args) && !((f === sum || f === prod) && first(args) isa Closure)
        refuse_shared(f, args)
        # A helper can take a name or a closure and pass it on.
        !broadcast && takes_values(f) && return helper!(ctx, f, args)
        any(x -> x isa Symbol, args) && unsupported("symbol argument to $f")
        unsupported("$(first(filter(x -> x isa Closure, collect(Any, args)))) as an argument of $f")
    end
    any(is_group, args) && return group_call!(ctx, f, args, broadcast)
    is_copy(f) && !broadcast && length(args) == 1 && return copied!(ctx, f, only(args))
    if any(x -> x isa StepRows, args)
        !broadcast && f in (getindex, RK._readonly_gather) && length(args) == 3 || throw(NeedsWholeCell())
        return matrix_index(args...)
    end
    if ctx.columns && ctx.row_scans && !broadcast && f === reshape &&
       length(args) == 3 && is_real_cell_vector(first(args))
        return reshape_rows!(ctx, args...)
    end
    if ctx.columns && ctx.row_scans && (any(x -> x isa CellRows, args) ||
       any(is_real_cell_vector, args) && (broadcast ? any(x -> x isa MatrixTerm, args) :
                                        f === hcat || f === RK._native_hcat))
        return row_call!(ctx, f, args, broadcast)
    end
    if ctx.columns && f === eachindex && !broadcast && length(args) == 1 &&
       !(only(args) isa Union{BlockColumn,CellPositions}) && is_cell_vector(only(args))
        return cell_positions(ctx, cell_layout(ctx, only(args)), 1, Base.OneTo{Int})
    end
    if ctx.columns && ctx.row_scans && !broadcast && f in (getindex, RK._readonly_gather) &&
       length(args) == 2 && is_real_cell_vector(args[1]) &&
       (args[2] isa CellPositions || scalar_index(args[2]) && literal(args[2]))
        return read_index(ctx, args...)
    end
    ctx.columns && (reads_as_array(f, args, broadcast) || any(x -> x isa CellPositions, args)) && throw(NeedsWholeCell())
    broadcast && dots_vectors(f, args) && return dotted_cells!(ctx, f, args)
    if !broadcast && length(args) == 1
        x = only(args)
        f === eltype && return element_type(x)
        (f === zero || f === one) && return number(ctx, f, x)
        (f === permutedims || f === transpose || f === adjoint) && is_vector(x) && return row_vector(ctx, f, x)
        if f === ones || f === zeros
            x isa Term && x.element === Int && x.n === nothing && x.bounds !== nothing &&
                first(x.bounds) == last(x.bounds) && first(x.bounds) > 0 ||
                unsupported("$f requires one positive length")
            return Term("$f($(fixed_length!(ctx, x)))", Float64, first(x.bounds))
        end
    end
    f === Base.vect && !broadcast && return vector_literal(ctx, args)
    f === fill && !broadcast && return filled!(ctx, args)
    if (f === sum || f === prod) && !broadcast && length(args) == 2
        first(args) isa Union{Function,Closure} || unsupported("$f(f, x) of $(first(args)), which is not a function")
        return call!(ctx, f, (call!(ctx, first(args), args[2:end]; broadcast=true),))
    end
    (f === eachrow || f === eachcol) && !broadcast && return slices!(ctx, f, args)
    f === size && !broadcast && length(args) == 1 && return axis_lengths(ctx, only(args))
    if !broadcast && f === reduce && length(args) == 2 && first(args) === hcat
        return stack_plate_columns(ctx, last(args))
    end
    if any(x -> x isa CellOperand, args)
        return cell_call!(ctx, f, args, broadcast)
    end
    if !broadcast && !isempty(args)
        x = first(args)
        if f === last && length(args) == 1 && x isa Term && !x.mapped &&
           x.n !== nothing && x.element === Float64
            x.n > 0 || unsupported("last of an empty vector")
            name = "$(ctx.name)_last$(length(ctx.definitions)+1)"
            push!(ctx.definitions, "$name(xs) = xs[lengthof(xs)]")
            return Term("$name($x)", Float64)
        end
        if x isa Term && x.element === Vector{Float64} && !x.mapped
            f === vec && length(args) == 1 && return x
            if f === eachindex && length(args) == 1
                # There is one end per cell, including empty cells.
                ids = Term("indicesof($x.ends)", Int, x.n, (1, x.n), false, Base.OneTo{Int})
                ctx.indices[ids] = collect(1:x.n)
                return ids
            end
            (f === getindex || f === RK._readonly_gather) && length(args) == 2 &&
                return read_index(ctx, args...)
        end
    end
    if f === reshape && !broadcast
        length(args) == 3 || unsupported("expected two reshape dimensions")
        count(d -> d === (:), args[2:3]) == 1 && return open_reshape(ctx, args...)
        return packed_matrix(ctx, args...)
    end
    (f === hcat || f === RK._native_hcat) && !broadcast && return hcat_columns!(ctx, args)
    if f === RK._stack_rows && !broadcast
        length(args) == 3 || unsupported("row assembly arity")
        return stack_rows(args...)
    end
    f === tuple && !broadcast && return fields(args)
    f isa RK._KernelRecord && !broadcast && return NamedTuple{RK._record_names(f)}(Tuple(args))
    if !broadcast
        value = value_call!(ctx, f, args)
        value === nothing || return value
    end
    takes_values(f) || (args = promote_constants(ctx, args))
    if any(x -> x isa Tuple, args)
        !broadcast && length(args) == 2 && first(args) isa Tuple &&
            f in (getindex, RK._readonly_gather) && return gather(args...)
        !broadcast && takes_values(f) || unsupported("tuple operation $f")
        return helper!(ctx, f, args)
    end
    if !broadcast && f !== RK._native_vcat && takes_columns(f, args)
        return helper!(ctx, f, args)
    end
    if any(x -> x isa SelectedRows, args)
        broadcast && (f === (*) || f === RK._native_mul) && length(args) == 2 &&
            all(x -> x isa SelectedRows && x.mapped, args) ||
            unsupported("operation on selected rows")
        a, b = args
        a.rows == b.rows && a.cols == b.cols || unsupported("unequal selected row axes")
        return SelectedRows("($a .* $b)", a.rows, a.cols, true)
    end
    if f === size && !broadcast && length(args) == 2
        x, d = args
        scalar_axis = d isa Term && d.element === Int && d.n === nothing
        # An array has length one along every axis beyond its own. An axis that is an
        # input would make the text depend on its value.
        scalar_axis && literal(d) && first(d.bounds) > (x isa Term ? 1 : 2) &&
            (x isa Union{MatrixTerm,DiscreteMatrix} || is_vector(x)) && return Term("1", Int, nothing, (1, 1))
        if x isa Union{MatrixTerm,DiscreteMatrix}
            scalar_axis && d.bounds in ((1, 1), (2, 2)) ||
                unsupported("expected matrix dimension 1 or 2")
            extent = first(d.bounds) == 1 ? x.rows : x.cols
        else
            x isa Term && !x.mapped && x.n !== nothing && x.element in (Int, Float64) ||
                unsupported("expected a vector or matrix for size")
            scalar_axis && d.bounds == (1, 1) || unsupported("expected vector dimension 1")
            extent = x.n
        end
        return Term("sizeof($x)[$d]", Int, nothing, (extent, extent))
    end
    if f === axes && !broadcast && length(args) == 2
        # Julia's axis of an array is the range 1:size(x, d) of another type.
        y = call!(ctx, (:), (Term("1", Int, nothing, (1, 1)), call!(ctx, size, args)))
        return Term(y.code, Int, y.n, y.bounds, false, Base.OneTo{Int})
    end
    if any(x -> x isa DiscreteMatrix, args)
        broadcast && return matrix_broadcast!(ctx, f, args)
        x = first(args)
        f === vec && length(args) == 1 && x.values.element === Int && return column_major!(ctx, x)
        unsupported("operation $f on a matrix of integers or flags")
    end
    if any(x -> x isa MatrixTerm, args)
        broadcast && return matrix_broadcast!(ctx, f, args)
        if length(args) == 1
            x = only(args)
            f === sum && return sum!(ctx, x)
            f === prod && return prod!(ctx, x)
            if f === vec
                v = column_major!(ctx, x)
                return Term(v.code, Float64, v.n, nothing, false, Base.promote_op(vec, x.julia_type))
            end
        end
        if (f === permutedims || f === transpose || f === adjoint) && length(args) == 1
            # The entries are real, so the conjugate transpose is the transpose.
            T = Base.promote_op(f, only(args).julia_type)
            return MatrixTerm("transpose($(only(args)))", only(args).cols, only(args).rows, T, nothing)
        end
        f === getindex && length(args) == 3 && return matrix_index(args...)
        f === view && length(args) == 3 && return select_column(view, args...)
        if f === (*) || f === RK._native_mul
            length(args) == 2 || unsupported("matrix product arity")
            return matrix_product(args...)
        end
        if f isa RK._RowDots
            # The data split kept one entry per distinct (row, group)
            # pair. Apply the original rowwise product to just those pairs.
            a, w, rows, groups = args
            right = matrix_index(w, groups, (:))
            left = matrix_index(a, rows, (:))
            return row_sums(matrix_broadcast!(ctx, *, (left, right)))
        end
        f === RK.rk_cholesky_lower && return checked_cholesky!(ctx, args)
        f === RK.rk_try_cholesky_lower && return try_cholesky!(ctx, args)
        f === RK.rk_try_triangular_solve && return try_solve!(ctx, args)
        f === LinearAlgebra.diag && return diagonal(args)
        (f === LinearAlgebra.LowerTriangular || f === LinearAlgebra.UpperTriangular) &&
            return triangle!(ctx, f, args)
        return helper!(ctx, f, args)
    end
    f === sum && !broadcast && return sum!(ctx, only(args))
    f === prod && !broadcast && return prod!(ctx, only(args))
    if (f === all || f === any) && !broadcast && length(args) == 1 && only(args).element === Bool
        x = only(args)
        is_vector(x) || unsupported("$f needs a whole vector")
        return defer!(ctx, Term("$(f === all ? "lall" : "lany")($x)", Bool), f, args)
    end
    if f === cumsum && !broadcast && length(args) == 1
        x = only(args)
        x isa Term && x.element === Float64 && x.n !== nothing && !x.mapped ||
            unsupported("cumsum requires a real vector")
        return Term("cumsum($x)", Float64, x.n)
    end
    if any(x -> x isa SegmentItems || x isa Term && x.element === Vector{Float64}, args)
        f === length && !broadcast && length(args) == 1 &&
            return cell_length(ctx, items(only(args)).column)
        (f === vcat || f === RK._native_vcat) && !broadcast &&
            return any(is_cell_column, args) ? join_columns!(ctx, args) : cell_vcat!(ctx, args)
        broadcast && any(is_cell_vector, args) || return unhandled_cell_call(ctx, f, args, broadcast)
        if length(args) == 2 && all(is_cell_vector, args) &&
           (f === (*) || f === RK._native_mul || f === (+) || f === (-))
            a, b = items.(args)
            op = f === RK._native_mul ? (*) : f
            # A sum over one column reads its padding zeros unchanged.
            a.column === b.column && return SegmentItems(
                a.column, "($(a.item) $op $(b.item))", op, Tuple(args))
        end
        return cell_broadcast!(ctx, f, args)
    end
    if f === vec
        x = only(args)
        !broadcast && !x.mapped && x.n !== nothing || unsupported("expected a vector for $f")
        # A linearized column already has one axis.
        return x
    end
    broadcast && f in (getindex, view, RK._readonly_gather, vcat, RK._native_vcat,
                        (:), eachindex, length) && unsupported("broadcast of $f")
    if f in (getindex, view, RK._readonly_gather) && length(args) == 2
        f === view && args[2].n === nothing && unsupported("scalar view")
        return gather(args..., f; ctx)
    end
    if f === RK._native_vcat || f === vcat
        ctx.columns && any(is_cell_scalar, args) && throw(NeedsWholeCell())
        !isempty(args) && all(x -> x isa Term && !x.mapped && x.element === Float64, args) ||
            unsupported("concatenation requires real scalars or vectors")
        parts = map(x -> x.n === nothing ? "[$x]" : x.code, args)
        code = length(parts) == 1 ? only(parts) : "cat($(join(parts, ", ")))"
        return Term(code, Float64, sum(x -> something(x.n, 1), args))
    end
    if f === (:) && length(args) == 2
        # Each cell has a range of its own, such as 2:length(x) for its vector x.
        if ctx.columns && any(x -> x.mapped, args)
            range = cell_range!(ctx, args...)
            range === nothing || return range
            range = counted_range(ctx, args...)
            range === nothing || return range
            ctx.positions[] = true
            unsupported(CELL_RANGE)
        end
        start, stop = args
        if standalone_step(ctx) && !(step_size(ctx, start) && step_size(ctx, stop))
            return step_range!(ctx, start, stop)
        end
        all(x -> x.n === nothing && x.bounds !== nothing &&
                 first(x.bounds) == last(x.bounds), args) || unsupported("range $start:$stop")
        lo, hi = first(start.bounds), last(stop.bounds)
        lo >= 1 || unsupported("range must start at a positive index")
        hi >= lo || unsupported("empty scan or plate range")
        foreach(x -> check_size(ctx, x), args)
        # In length(column[i]) the cell index picks a vector, but all
        # vectors have the same size. A scalar such as counts[i] can vary.
        if haskey(ctx, :cell)
            for endpoint in args
                step_size(ctx, endpoint) && continue
                any(x -> occursin(Regex("\\b$x\\b"), endpoint.code), ctx.cell.scalars) &&
                    unsupported(CELL_RANGE)
            end
        end
        # A scalar broadcast argument is dynamic in the target. Build
        # a common range at the caller, where its size is still known.
        outer_stop = !haskey(ctx, :cell) || is_size(ctx, stop) ? nothing : outside_cell(ctx, stop)
        if outer_stop !== nothing
            outer_start = outside_cell(ctx, start)
            outer_start === nothing && unsupported("cell-dependent start of a scan")
            series = call!(ctx.cell.parent, (:), (outer_start, outer_stop))
            push!(ctx.cell.actual, "[$series]")
            slot = length(ctx.cell.actual)
            param = rename(series, "arg$slot")
            ctx.cell.ranges[param] = (slot, outer_start)
            return param
        end
        extent = packed_extent(ctx, start, stop)
        code = start.code == "1" ? "indicesof(zeros($stop))" :
               extent !== nothing ? "(indicesof(zeros($extent)) .+ ($start - 1))" :
               start.code == "2" ? "(indicesof(zeros($stop - 1)) .+ 1)" :
               "(indicesof(zeros($stop - $start + 1)) .+ ($start - 1))"
        return Term(code, Int, hi-lo+1, (lo, hi), false, UnitRange{Int})
    end
    if f === eachindex || f === length
        x = only(args)
        (x.mapped || x.n === nothing) && unsupported("scalar axis")
        f === length && return Term("lengthof($x)", Int, nothing, (x.n, x.n))
        return Term("indicesof($x)", Int, x.n, (1, x.n), false, Base.OneTo{Int})
    end
    # A helper can take a function and call it. Julia's own functions cannot.
    if !broadcast && any(x -> x isa Static, args) && all(x -> x isa Union{Term,Static}, args) &&
       takes_values(f)
        return helper!(ctx, f, args)
    end
    all(x -> x isa Term, args) || unsupported("non-numeric arguments to $f" * (f isa Type && f <: Exception ?
        ". FlatPPL has no exceptions. Where a matrix may have no factor, rk_try_cholesky_lower returns a flag instead" : ""))
    if !broadcast && any(x -> x.n !== nothing && !x.mapped, args)
        if any(x -> x.mapped, args)
            ctx.columns && throw(NeedsWholeCell())
            unsupported("mixed vector and cell call to $f")
        end
        return helper!(ctx, f, args)
    end
    # Lengths that happen to be equal would pair the entries of a whole vector with the cells.
    broadcast && !ctx.columns && any(is_vector, args) && any(x -> x.mapped, args) &&
        unsupported("mixed vector and cell call to $f")
    result = scalar!(ctx, f, args; broadcast)
    result isa Tuple && broadcast && unsupported("broadcast of $f, which returns a tuple")
    cell = any(x -> x.mapped, args)
    each_term(x -> mapped(x, cell), result)
end

# A dotted call is two calls, in a kernel and in an ordinary function.
is_broadcasted(f) = f === RK._native_broadcasted || f === Base.broadcasted
is_materialize(f) = f === RK._native_broadcast_materialize || f === Base.materialize

# Whether `f` is a helper to read, rather than one of Julia's own functions.
takes_values(f) = !RK._julia_own_module(parentmodule(typeof(f))) &&
    !(f === RK._native_mul || f === RK._native_exp)

# A package may name the FlatPPL function that computes `f` of real numbers.
# An arm calls it with every operand 1.0 where the arm is not selected, so its
# value and its derivatives must be finite there.
_flatppl_elementwise(ctx, f) = nothing
const NOT_A_NUMBER = "divide(0.0, 0.0)"

# At x = 0 the value of xlogy is zero but its slope in x is log(y).
# At y = 0 or +Inf the product would be NaN and a constant zero would
# lose the infinite slope. The signed square root has the same value and
# vertical tangent there. Give both the unused root and log a regular input.
function _flatppl_elementwise(ctx, ::typeof(LogExpFunctions.xlogy))
    once!(ctx, :xlogy) do id
        # log(1 + z) maps both zeros to +0 with unit slope. We need +0
        # both under sqrt (for the sign of its slope) and in Julia's result.
        # XLA can remove an addition of 0.0 and leave a negative zero.
        push!(ctx.definitions,
            "$(id)_zero(z, reset) = ifelse(reset, log(1.0 + ifelse(reset, z, 0.0)), z)",
            "$(id)_value(x, y, corner) = ifelse(corner, " *
            "ifelse(iszero(y), -1.0, 1.0) * sqrt(log(1.0 + ifelse(corner, x, 1.0))), " *
            "x * log(ifelse(corner, 1.0, y)))")
        "$id(x, y) = $(id)_zero($(id)_value(x, y, iszero(x) && (iszero(y) || (inf <= y))), iszero(x))"
    end
end

function scalar!(ctx, @nospecialize(f), @nospecialize(args); broadcast=false)
    y = scalar_call!(ctx, f, args; broadcast)
    keeps_nonnegative(ctx, f, args) ? nonnegative!(ctx, y) : y
end
function scalar_call!(ctx, @nospecialize(f), @nospecialize(args); broadcast=false)
    n = axis(args)
    dot = n === nothing ? "" : "."
    f === RK._native_mul && (f = *)
    f === RK._native_exp && (f = exp)
    if f === div || f === rem
        length(args) == 2 || unsupported("$f requires two Int operands")
        return defer!(ctx, integer_division!(ctx, f, args..., n), f, args)
    elseif (f === min || f === max) && length(args) >= 2
        return foldl((a, b) -> extremum!(ctx, f, a, b), args)
    end
    if (f === float || f === (+)) && length(args) == 1 && only(args).element === Float64
        return Term(only(args).code, Float64, n)
    end
    if (f === (+) || f === (*)) && length(args) > 2 && all(x -> x.element in (Int, Float64), args)
        # Keep Julia's left-to-right order, including in a broadcast or plate.
        return foldl((a,b) -> scalar!(ctx, f, (a,b)), args)
    end
    f === abs2 && length(args) == 1 && return scalar!(ctx, *, (only(args), only(args)))
    if f === sign && length(args) == 1 && only(args).element === Float64
        # x * 0.0 keeps NaN and the sign of zero, with a zero derivative.
        name = "$(ctx.name)_sign$(length(ctx.definitions)+1)"
        push!(ctx.definitions, "$name(x) = ifelse((x <= 0) && !(0 <= x), -1.0, " *
              "ifelse((0 <= x) && !(x <= 0), 1.0, x * 0.0))")
        return Term("$name$dot($(only(args)))", Float64, n)
    end
    if is_predicate(f)
        return predicate!(ctx, f, args)
    elseif f === ifelse && length(args) == 3 && args[1].element === Bool
        # Julia's ifelse evaluates both arms too, so no lane needs protection.
        return select!(ctx, args...)
    end
    if f === (-) && length(args) == 1 && only(args).element === Int
        x = only(args)
        bounds = x.bounds === nothing ? nothing : extrema(Base.Checked.checked_neg.(x.bounds))
        return defer!(ctx, Term("(-$x)", Int, n, bounds), -, args)
    end
    # Packed positions often combine an offset with an index. Track the
    # extrema, including a negative stride, until the eventual gather.
    if f in (+, -, *) && length(args) == 2 && all(x -> x.element === Int, args)
        a, b = args
        # A count carried by a scan has no known range. It cannot be an index.
        any(x -> x.bounds === nothing, args) && return Term("($a $dot$f $b)", Int, n)
        op = f === (+) ? Base.Checked.checked_add :
             f === (-) ? Base.Checked.checked_sub : Base.Checked.checked_mul
        bounds = extrema(op(i, j) for i in a.bounds for j in b.bounds)
        result = defer!(ctx, Term("($a $dot$f $b)", Int, n, bounds), f, args)
        if n === nothing && (f === (+) || f === (-))
            ctx.offsets[result] = (f, a, b)
        end
        return result
    end
    # A real scale or offset promotes the result. Leave the integer input
    # itself available for dimensions and checked indices.
    if (f === (*) || f === (+) || f === (-)) && length(args) == 2 &&
       ((args[1].element === Int && args[2].element === Float64) ||
        (args[1].element === Float64 && args[2].element === Int))
        return Term("($(args[1]) $dot$f $(args[2]))", Float64, n)
    end
    if f === (^) && length(args) == 2 && all(x -> x.element === Float64, args)
        # Real exponentiation requires a positive base.
        return Term("($(args[1]) $dot^ $(args[2]))", Float64, n)
    end
    if f === (/) && length(args) == 2 &&
       args[1].element === Int && args[2].element === Float64
        return Term("($(args[1]) $dot/ $(args[2]))", Float64, n)
    end
    if f === (/) && length(args) == 2 &&
       (args[1].element === Float64 || (n === nothing && args[1].element === Int)) &&
       args[2].element === Int && args[2].n === nothing && args[2].bounds !== nothing &&
       first(args[2].bounds) > 0
        return Term("($(args[1]) $dot/ $(args[2]))", Float64, n)
    end
    if f in (+, -, *, /)
        all(x -> x.element === Float64, args) || unsupported("integer arithmetic in $f")
        f === (-) && length(args) == 1 && return Term("(-$(only(args)))", Float64, n)
        length(args) == 2 || unsupported("arity of $f")
        return Term("($(args[1]) $dot$f $(args[2]))", Float64, n)
    elseif is_elementary(f) && length(args) == 1 && only(args).element in (Int, Float64) &&
           !(f === abs && only(args).element === Int)
        x = to_real(only(args))
        f === inv && return Term("(1.0 $dot/ $x)", Float64, n)
        return Term("$f$dot($x)", Float64, n)
    end
    name = _flatppl_elementwise(ctx, f)
    name === nothing || return Term("$name$dot($(join(to_real.(args), ", ")))", Float64, n)
    !broadcast && !any(x -> x.mapped, args) && forms_array(ctx, f, args) && return helper!(ctx, f, args)
    # A dotted call selects the scalar method, even if the package also
    # translates a whole-vector method. Undotted calls tried the hook in call!.
    # The body keeps what the binding fixes about an integer or a flag, so it
    # can settle a check such as `n >= 0 || throw(...)`.
    inner = local_context(ctx)
    formals = [know!(inner, Term("arg$i", x.element, nothing, x.bounds), fact(ctx, x))
               for (i,x) in enumerate(args)]
    result = broadcast ? _flatppl_function_call(inner, f, formals) : nothing
    result === nothing && (result = helper!(inner, f, formals))
    y = scalar_helper!(ctx, formals, args, result)
    y isa Term && result isa Term ? know!(ctx, y, fact(inner, result)) : y
end

# Julia's functions of one real number that FlatPPL has under the same name,
# and inv. Julia converts an integer argument to a real, except for abs.
is_elementary(f) = any(g -> g === f, (tanh, exp, expm1, sin, cos, abs, sqrt, log, log1p, inv))

# FlatPPL's min and max differentiate their first argument on ties. Julia
# selects by signbit(a-b), including -0.0. atan2(d,-1) preserves the sign
# of either zero and never evaluates at the origin.
function extremum!(ctx, @nospecialize(f), a, b)
    a.element === b.element && a.element in (Int, Float64) ||
        unsupported("$f requires two Int or two Float64 operands")
    n = axis((a, b))
    dot = n === nothing ? "" : "."
    if a.element === Int
        settled = size_extremum(f, a, b)
        settled === nothing || return settled
        bounds = a.bounds === nothing || b.bounds === nothing ? nothing : f.(a.bounds, b.bounds)
        return defer!(ctx, Term("$f$dot($a, $b)", Int, n, bounds), f, (a, b))
    end
    negative, other = f === min ? ("a", "b") : ("b", "a")
    name = once!(ctx, nameof(f)) do id
        "$id(a, b) = ifelse((a <= b) || (b <= a), " *
        "ifelse(atan2(a - b, -1.0) < 0.0, $negative, $other), a - b)"
    end
    Term("$name$dot($a, $b)", Float64, n)
end

# No array is empty, so its size is at least one for every binding. This settles
# min(1, n) and max(1, n), and leaves an array of that size a fixed shape.
function size_extremum(f, a, b)
    for (k, n) in ((a, b), (b, a))
        bound = k.n === nothing ? tryparse(Int, k.code) : nothing
        bound !== nothing && bound <= 1 && n.n === nothing &&
            startswith(n.code, r"lengthof\(|sizeof\(") && return f === min ? k : n
    end
    nothing
end

# A mapped column supplies one scalar per plate cell. A whole array cannot
# serve as a Julia condition or as an operand of a scalar branch.
branch_scalar(x) = x isa Term && (x.n === nothing || x.mapped)

is_predicate(f) = any(op -> op === f, (<, <=, >, >=, ==, !=, &, |, !,
                                          isinf, isnan, isfinite, isodd, iseven))

function predicate(f, args)
    all(x -> x isa Term, args) || unsupported("condition on $(join(map(summary, args), " and "))")
    n = axis(args)
    dot = n === nothing ? "" : "."
    if f === (!) && length(args) == 1 && only(args).element === Bool
        return Term("($(dot)!$(only(args)))", Bool, n)
    end
    if f in (isinf, isnan, isfinite) && length(args) == 1 && only(args).element === Float64
        return Term("$f$dot($(only(args)))", Bool, n)
    elseif f in (isodd, iseven) && length(args) == 1 && only(args).element === Int
        # FlatPPL's mod is 0 or 1 here, for a negative integer too.
        return Term("(mod$dot($(only(args)), 2) $dot== $(f === isodd ? 1 : 0))", Bool, n)
    end
    length(args) == 2 || unsupported("branch comparison")
    a, b = args
    if (f === (&) || f === (|)) && a.element === b.element === Bool
        op = f === (&) ? "&&" : "||"
        return Term("($a $dot$op $b)", Bool, n)
    end
    # In a comparison with a real, the integer literal zero is exact, and so
    # is any integer up to 2^53.
    exact(x) = x.element === Float64 || x.element === Int && x.bounds !== nothing &&
        maximum(abs, x.bounds) <= 2^53
    all(x -> x.element === Int, args) || all(exact, args) || unsupported("branch comparison")
    if a.element !== b.element
        a, b = map(x -> x.code == "0" ? x : real_literal(x), (a, b))
    end
    # Use the same two ordered comparisons for strict order and real
    # equality (FlatPPL's == is discrete). Both are false for NaN. Keep
    # the tie explicit so a strict selection differentiates its false arm
    # at equality, even when the two values there are equal.
    ab, ba = "($a $dot<= $b)", "($b $dot<= $a)"
    f === (<=) && return Term(ab, Bool, n)
    f === (>=) && return Term(ba, Bool, n)
    f === (<) && return Term("($ab $dot&& $(dot)!$ba)", Bool, n)
    f === (>) && return Term("($ba $dot&& $(dot)!$ab)", Bool, n)
    f === (==) || f === (!=) || unsupported("branch comparison")
    eq = "($ab $dot&& $ba)"
    Term(f === (==) ? eq : "($(dot)!$eq)", Bool, n)
end

function selection(c, a, b)
    a.element === b.element && a.element in (Float64, Int) || unsupported("non-real selection")
    n = axis((c, a, b))
    dot = n === nothing ? "" : "."
    bounds = a.bounds === nothing || b.bounds === nothing ? nothing : extrema((a.bounds..., b.bounds...))
    Term("ifelse$dot($c, $a, $b)", a.element, n, bounds, n !== nothing)
end

# Julia promotes an integer literal beside a real, as in 2 * x. The value is
# exact up to 2^53. An integer input stays an integer.
function real_literal(x)
    x.element === Int && x.bounds !== nothing || return x
    k = first(x.bounds)
    x.code == string(k) && abs(k) <= 2^53 || return x
    Term(string(Float64(k)), Float64)
end

# The operand of an operation in an arm: 1 where the arm is not selected.
guarded(ctx, x, active) = x
function guarded(ctx, x::Term, active)
    (active === nothing || x.element === Bool) && return x
    x.element === Int && return guarded_index(x, active)
    # The cells share a whole vector, so any cell that selects the arm needs it.
    whole = is_vector(x)
    whole && active.n !== nothing && (active = Term("lany($active)", Bool))
    y = select!(ctx, active, x, Term("1.0", Float64))
    whole ? mapped(y, false) : y
end
# A package's own translation, which it declared valid for such operands.
function guarded_call!(ctx, @nospecialize(f), @nospecialize(args), active)
    _flatppl_valid_in_arm(ctx, f) && all(x -> x isa Union{Term,Static}, args) || return nothing
    any(x -> is_vector(x) && x.element !== Float64, args) && return nothing
    _flatppl_function_call(ctx, f, map(x -> guarded(ctx, x, active), args))
end

# A helper with Julia source can be read in an arm. RK cannot protect the
# operands inside a package's own translation, so an arm refuses that one
# unless the package declares it with `valid_in_arm`.
function branch_helper(ctx, @nospecialize(f), @nospecialize(args))
    f isa Function && takes_values(f) && _flatppl_elementwise(ctx, f) === nothing &&
        (Base.issingletontype(typeof(f)) || f isa DerivativeCall) || return false
    _flatppl_function_call(ctx, f, args) === nothing ||
        unsupported("lazy branch: package translation of $f")
    true
end

# A call in an arm repeats its operands and the condition, so nested guards
# would multiply the emitted text. Once one of them is a compound expression,
# the call becomes a FlatPPL function of them. Literals stay in its body.
literal(x) = occursin(r"^\(?-?(\d[\w.]*|inf|true|false|bound\.\w+)\)?\z", x.code)
compound(x) = count(r"\w+", x.code) > 8
# The FlatPPL operands of a call, with the entries of its tuples in order.
terms(x::Term) = (x,)
terms(x::Tuple) = mapreduce(terms, (a, b) -> (a..., b...), x; init=())
terms(::Union{Static,Symbol}) = ()
terms(x) = unsupported("lazy branch: non-scalar operand")
each_term(f, x::Term) = f(x)
each_term(f, x::Tuple) = map(y -> each_term(f, y), x)
each_term(f, x) = x
function arm_call!(translate, ctx, args, active)
    operands = Any[y for x in args if !(x isa Group) for y in terms(x)]
    guarded = active === nothing ? operands : [operands; active]
    # A FlatPPL function called per cell cannot take a whole vector as well.
    any(is_vector, operands) && return translate(ctx, args, active)
    # A helper can return a whole vector even when it takes a scalar per
    # cell, e.g. if it ignores that scalar. Never turn its entries into cells.
    cells = any(x -> x.mapped, guarded)
    place(x) = cells ? mapped(x, true) : x
    # The body reads the fields of a record where they are.
    any(compound, guarded) && !any(is_group, args) || return each_term(translate(ctx, args, active)) do x
        cells && is_vector(x) && unsupported("lazy branch: a vector in each cell")
        place(x)
    end
    # The formals of nested calls share their names, but not their values.
    inner = local_context(ctx)
    names, actual = Any[], Any[]
    i = 0
    formals = map(args) do arg
        each_term(arg) do x
            i += 1
            literal(x) && return x
            push!(actual, x)
            push!(names, know!(inner, Term("arg$i", x.element, nothing, x.bounds), fact(ctx, x)))
            last(names)
        end
    end
    condition = active === nothing ? nothing : know!(inner, Term("active", Bool), known(ctx, active))
    result = translate(inner, formals, condition)
    if result isa Term
        literal(result) && return result
        k = findfirst(x -> x === result, names)
        k === nothing || return actual[k]
    end
    active === nothing || (push!(names, condition); push!(actual, active))
    lifted = scalar_helper!(ctx, names, actual, result)
    result isa Term || return each_term(place, lifted)
    know!(ctx, place(lifted), fact(inner, result))
end

is_vector(x) = x isa Term && x.n !== nothing && !x.mapped
# Julia's -x, x * a, a * x and x / a of a real vector x and a number a are the dotted
# operations, also for the vector of one cell. So is a product of one vector and several numbers.
function is_entrywise(f, args)
    length(args) == 1 && return f === (-) && is_real_vector(only(args))
    (f === (*) || f === RK._native_mul) &&
        return count(is_real_vector, args) == 1 && all(x -> is_real_vector(x) || is_factor(x), args)
    f === (/) && length(args) == 2 && is_real_vector(first(args)) && is_factor(last(args))
end
is_real_vector(x) = is_vector(x) && x.element === Float64 || is_real_cell_vector(x)
is_factor(x) = branch_scalar(x) && x.element in (Float64, Int)
# Julia computes 2 * n * x and 0.1f0 * n * x from the left: the first product is one of integers,
# or of single precision, whatever comes after it.
function from_the_left(call, f, args)
    (f === (*) || f === (+) || f === RK._native_mul) && length(args) > 2 || return args
    leads(x) = x isa Constant ? x.value isa Real : branch_scalar(x) && x.element === Int
    k = findfirst(!leads, args)
    k === nothing || k < 3 ? args : (foldl((a, b) -> call(f, (a, b)), args[1:k-1]), args[k:end]...)
end
# A dotted call in an arm protects each entry, as a cell of a plate does.
function arm_broadcast!(ctx, @nospecialize(f), @nospecialize(args), active)
    f isa Closure && return arm_broadcast!(ctx, f.method, dotted_operands(f, args), active)
    if any(x -> x isa Shared, args)
        shared = Any[shared_operand(f, x) for x in args]
        return arm_broadcast!(ctx, f, Any[x isa Shared ? x.value : x for x in shared], active)
    end
    # A condition per cell has the axis of the cells, not that of the call.
    any(x -> x isa Term && x.mapped, (args..., active)) && unsupported("lazy branch: broadcast in a cell")
    axis(x for x in args if x isa Term)
    each_term(x -> mapped(x, false), branch_call!(ctx, f, map(x -> each_term(y -> mapped(y, true), x), args), active))
end

# FlatPPL's ifelse is eager. Supply each partial or nonlinear operation
# with regular arguments on inactive lanes, *before* evaluating it. For
# example, merely selecting away log(0) leaves a 0/0 in the reverse pass.
# Addition, subtraction and float(::Float64) have constant partials.
function branch_call!(ctx, @nospecialize(f), @nospecialize(args), active)
    f isa Constant && (f = f.value)
    f isa RK._TypeOperation && (f = RK._type_operation_type(f))
    is_materialize(f) && return only(args)
    is_broadcasted(f) && return arm_broadcast!(ctx, first(args), args[2:end], active)
    f isa Closure && return branch_call!(ctx, f.method, operands(f, args), active)
    value = fold_or_share((g, xs) -> branch_call!(ctx, g, xs, active), f, args)
    value === nothing || return value
    args = from_the_left((g, xs) -> branch_call!(ctx, g, xs, active), f, args)
    is_entrywise(f, args) && return arm_broadcast!(ctx, f, args, active)
    # The entries were computed under the condition of the arm.
    if (f === sum || f === prod) && length(args) == 2 && first(args) isa Union{Function,Closure} && is_vector(last(args))
        return call!(ctx, f, (arm_broadcast!(ctx, first(args), (last(args),), active),))
    end
    any(is_vector, args) && f in (sum, prod, all, any, length) && return call!(ctx, f, args)
    is_copy(f) && length(args) == 1 && return copied!(ctx, f, only(args))
    # Every entry is the scalar, which was computed under the same condition.
    f === fill && return filled!(ctx, args)
    value = type_query(ctx, f, args)
    value === nothing || return value
    f === tuple && return Tuple(args)
    value = value_call!(ctx, f, args)
    value === nothing || return value
    takes_values(f) || (args = promote_constants(ctx, args))
    any(is_vector, args) && (is_predicate(f) || f === ifelse) &&
        unsupported("lazy branch: non-scalar operand of $f")
    is_predicate(f) && return mapped(predicate!(ctx, f, args), true)
    f === identity && return only(args)
    # Julia evaluates both values of ifelse, here within the same arm.
    f === ifelse && length(args) == 3 && first(args).element === Bool &&
        return mapped(select!(ctx, args...), true)
    value = guarded_call!(ctx, f, args, active)
    value === nothing || return value
    # The operations of a called kernel or helper belong to the arm, so
    # they are read under the same condition.
    reader(active) = (ctx, ex, env, mod, captures) -> branch!(ctx, ex, env, mod, captures, active)
    # A branch or a reduction inside a derivative rule keeps its whole source.
    if f isa Union{RK._KernelSourceOp,RK._KernelSource,RK._KernelSplit,RK._KernelReduction,RK._KernelBranch}
        g, source = f isa RK._KernelSourceOp ? (f.f, f.source) : (f, RK._NO_KERNEL_SOURCE)
        return arm_call!(ctx, args, active) do ctx, args, active
            source!(ctx, g, args, source;
                    mod=RK._kernel_endpoint_source_module(f), read=reader(active))
        end
    elseif f isa Prepared
        return arm_call!(ctx, args, active) do ctx, args, active
            prepared!(ctx, f, args; recipe=function (ctx, r, xs)
                RK.recipe_kind(r) in (:plate, :scan) &&
                    unsupported("lazy branch: loop in a kernel")
                r.op isa RK._KernelSourceOp || return branch_call!(ctx, r.op, xs, active)
                arm_call!(ctx, xs, active) do ctx, xs, active
                    source!(ctx, r.op.f, xs, r.source; read=reader(active))
                end
            end)
        end
    elseif branch_helper(ctx, f, args)
        return arm_call!(ctx, args, active) do ctx, args, active
            helper!(ctx, f, args; read=reader(active))
        end
    end
    all(x -> x isa Term, args) || unsupported("lazy branch: non-numeric arguments to $f")
    any(is_vector, args) && unsupported("lazy branch: non-scalar operand of $f")
    # Integer arithmetic has no derivative and no invalid operand, except
    # for a zero divisor, which div refuses on every lane.
    if (f in (+, -, *, div) || f === RK._native_mul) && length(args) >= (f === (-) ? 1 : 2) &&
       all(x -> x.element === Int, args)
        return mapped(scalar!(ctx, f, args), true)
    end
    f === abs2 && length(args) == 1 && return branch_call!(ctx, *, (only(args), only(args)), active)
    any(x -> x.element === Float64, args) && (args = map(real_literal, args))
    elementwise = _flatppl_elementwise(ctx, f) !== nothing
    (elementwise || is_elementary(f) && f !== abs) && (args = map(to_real, args))
    # An integer may scale a real, as in 0.1 * t. scalar! promotes the result.
    mixed = f in (+, -, *, /) || f === RK._native_mul
    any(x -> x.element === Float64, args) &&
        all(x -> x.element === Float64 || mixed && x.element === Int, args) ||
        unsupported("lazy branch: non-real arithmetic in $f($(join(args, ", ")))")
    if f === (*) || f === RK._native_mul || f === (/) || elementwise || is_elementary(f) ||
       any(op -> op === f, (RK._native_exp, min, max, sign))
        # Operands shared by all lanes need one condition for all of them.
        # Their result is then computed once, not in every lane.
        shared = active !== nothing && active.n !== nothing && all(x -> x.n === nothing, args)
        chosen = shared ? Term("lany($active)", Bool) : active
        args = map(x -> guarded(ctx, x, x.element === Float64 ? chosen : active), args)
    elseif !(f === (+) || f === (-) || (f === float && length(args) == 1))
        unsupported("lazy branch: unsupported call to $f")
    end
    mapped(scalar!(ctx, f, args), true)
end

# The two literal forms Julia's readers leave in a scalar body: x^2, which
# keeps its integer exponent, and 2pi, whose factors are not Float64.
literal_square(f, ex) = (f === (^) && length(ex.args) == 3 && ex.args[3] === 2) ||
    (f === Base.literal_pow && length(ex.args) == 4 &&
     ex.args[2] === (^) && ex.args[4] === Val(2))
literal_two_pi(f, ex) = (f === RK._native_mul || f === (*)) && length(ex.args) == 3 &&
    ex.args[2] === 2 && (ex.args[3] === GlobalRef(Base.MathConstants, :π) ||
                         ex.args[3] === GlobalRef(Base.MathConstants, :pi))

function branch!(ctx, ex, env, mod, captures, active=nothing)
    lower(x) = expr!(ctx, x, env, mod, captures)
    arm(x, active) = branch!(ctx, x, env, mod, captures, active)
    child(x) = arm(x, active)
    under(c) = active === nothing ? c : mapped(predicate!(ctx, &, (active, c)), true)
    scope(bindings, body; arm=false) = scoped!((x, inner) -> branch!(ctx, x, inner, mod, captures, active),
        bindings, body, env; type=(T, inner) -> julia_type(T, inner, mod, captures),
        bind=x -> bind!(ctx, x), arm,
        statement=(x, inner) -> run_branch!(ctx, x, inner, mod, captures, active))
    if Meta.isexpr(ex, :let, 2)
        if is_fold(ex.args[2])
            sum! = haskey(ctx, :history) ? masked_sum! : fold_sum!
            return sum!(ctx, ex.args..., env, mod, captures, active)
        end
        # An inlined kernel call: argument bindings, type checks and locals.
        return scope(ex.args...)
    elseif Meta.isexpr(ex, :block)
        lines = statements(ex)
        length(lines) == 1 && return child(only(lines))
        # Julia keeps an arm's assignments in the surrounding scope. The
        # caller marks those names as unassigned afterwards, since the other
        # arm may not set them.
        return scope(Expr(:block), ex; arm=true)
    elseif Meta.isexpr(ex, (:if, :elseif), 3) || Meta.isexpr(ex, :&&, 2) || Meta.isexpr(ex, :||, 2)
        c = condition(child(ex.args[1]))
        # A condition that the source alone decides leaves one arm.
        choice = literal_value(ctx, c)
        if choice isa Bool
            if ex.head in (:if, :elseif)
                taken = ex.args[choice ? 2 : 3]
                active === nothing || return child(taken)
                # Outside any other arm Julia always runs this one.
                failure = thrown(taken, mod, captures)
                failure === nothing || unsupported("a check fails for these inputs: $failure")
                return lower(taken)
            end
            return choice === (ex.head === :&&) ? child(ex.args[2]) : c
        end
        neg = mapped(predicate!(ctx, !, (c,)), true)
        k = settled_arm!(ctx, c, ex, mod, captures, active)
        # Outside any other arm Julia returns the value that the check lets pass,
        # which can be a whole array.
        k === nothing || return k == 1 ? c : active === nothing ? lower(ex.args[k]) : child(ex.args[k])
        if ex.head in (:if, :elseif)
            yes = arm(ex.args[2], under(c))
            no = arm(ex.args[3], under(neg))
            return arm_select!(ctx, c, yes, no)
        end
        conjunction = ex.head === :&&
        rhs = condition(arm(ex.args[2], under(conjunction ? c : neg)))
        return mapped(predicate!(ctx, conjunction ? (&) : (|), (c, rhs)), true)
    elseif Meta.isexpr(ex, :comparison)
        # A chain with a dot goes entry by entry.
        written = RK.Emission.written_comparisons(ex)
        written === ex || return child(RK._kernel_native_broadcasts(written))
        # Julia stops at the first comparison that fails, as && does.
        pairs = [Expr(:call, ex.args[i], ex.args[i-1], ex.args[i+1]) for i in 2:2:length(ex.args)-1]
        return child(foldr((a, b) -> Expr(:&&, a, b), pairs))
    elseif Meta.isexpr(ex, :tuple) && !isempty(ex.args) &&
           !any(x -> Meta.isexpr(x, (:(=), :parameters, :...)), ex.args)
        return Tuple(child.(ex.args))
    elseif !(ex isa Symbol) && (x = named_value(ex, env)) !== nothing
        return arm_operand(x)
    elseif Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode && !(ex.args[1] isa Symbol) && holds_value(ex, env)
        return arm_operand(read_field(child(ex.args[1]), ex.args[2].value))
    elseif Meta.isexpr(ex, :ref) && length(ex.args) in (2, 3) && is_named(ex.args[1], env)
        return guarded_read(ctx, lower(ex.args[1]), child.(ex.args[2:end])..., active)
    elseif Meta.isexpr(ex, :call)
        head = first(ex.args)
        singleton = singleton_call(ex, env, mod, captures)
        singleton === nothing || return singleton
        head isa Union{Symbol,GlobalRef,Static,QuoteNode} || is_constant(head) || Meta.isexpr(head, :., 2) ||
            unsupported("lazy branch: callee")
        f = lower(head)
        if is_broadcasted(f) && dotted_square(ex.args)
            x = child(ex.args[end-1])
            return arm_broadcast!(ctx, *, (x, x), active)
        elseif literal_square(f, ex)
            x = child(ex.args[end-1])
            return branch_call!(ctx, *, (x, x), active)
        elseif literal_two_pi(f, ex)
            return constant!(ctx, 2π)
        elseif (f === getindex || f === RK._readonly_gather) && length(ex.args) in (3, 4) && is_named(ex.args[2], env)
            return guarded_read(ctx, lower(ex.args[2]), child.(ex.args[3:end])..., active)
        elseif f === isempty && length(ex.args) == 2 && is_named(ex.args[2], env)
            return call!(ctx, f, (lower(ex.args[2]),))
        elseif f in (length, size) && length(ex.args) in (2, f === length ? 2 : 3) && is_named(ex.args[2], env)
            # The length of an array that exists does not depend on the arm.
            return call!(ctx, f, lower.(ex.args[2:end]))
        elseif f in (isa, typeof, ndims) && length(ex.args) == (f === isa ? 3 : 2) && is_named(ex.args[2], env)
            # Neither does the type of a value, which can also be a matrix.
            return type_query(ctx, f, lower.(ex.args[2:end]))
        elseif active === nothing && any(x -> x isa Symbol && get(env, x, nothing) isa Union{MatrixTerm,CellRows}, ex.args[2:end])
            # Julia always makes this call, so it can take whole matrices.
            return lower(ex)
        end
        return branch_call!(ctx, f, child.(ex.args[2:end]), active)
    elseif Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)
        return arm_broadcast!(ctx, lower(first(ex.args)), child.(ex.args[2].args), active)
    elseif Meta.isexpr(ex, (:<:, :>:), 2)
        return subtype_test(ctx, ex.head, child.(ex.args)...)
    elseif Meta.isexpr(ex, :new)
        return closure(ex, child)
    elseif Meta.isexpr(ex, (:for, :while))
        refuse_loop(ex)
    end
    # Do not let a general expression reader speculate a gather, an
    # assignment, a call through a computed callee, or another effect.
    ex isa Union{Symbol,GlobalRef,Float64,Int,Bool,Static,QuoteNode} || is_constant(ex) ||
        Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode ||
        unsupported("lazy branch: deferred expression")
    arm_operand(lower(ex))
end
function arm_operand(x)
    x isa CellPositions && throw(NeedsWholeCell())
    x isa Union{Tuple,Static,Group,Closure,Shared,Symbol} || branch_scalar(x) || is_vector(x) && x.element !== Vector{Float64} ||
        unsupported("lazy branch: non-scalar operand")
    x
end
is_named(ex, env) = ex isa Symbol || named_value(ex, env) !== nothing

# Julia helpers carry a Val object, but _kernel_native_broadcasts
# constructs Base.Val(2) inside the broadcast. Recognize it only as
# the literal exponent of Base.^, never as a general numeric value.
function dotted_square(args)
    length(args) == 5 && args[2] === GlobalRef(Base, :literal_pow) &&
        args[3] === GlobalRef(Base, :^) || return false
    exponent = args[5]
    Meta.isexpr(exponent, :call, 2) && exponent.args[1] === GlobalRef(Base, :Val) &&
        exponent.args[2] === 2
end

# Julia uses :ref both for indexing and for T[...]. A local value can
# shadow a type name or the module at the start of a qualified name.
function real_vector_head(head, env, mod, captures)
    head isa QuoteNode && (head = head.value)
    root = head
    while Meta.isexpr(root, :., 2)
        root = first(root.args)
    end
    root isa Symbol && haskey(env, root) && return false
    head === Float64 || RK._helper_binding(head, mod, captures) === Float64
end

# The entries of an iterated tuple as a vector. Julia keeps the type of each
# entry, so a cell of mixed types has no single FlatPPL reading.
function tuple_column(ctx, xs)
    all(x -> x isa Term && x.element === Int && x.n === nothing, xs) && !isempty(xs) || return vector_literal(ctx, xs)
    bounds = any(x -> x.bounds === nothing, xs) ? nothing : extrema(Iterators.flatten(x.bounds for x in xs))
    Term("[$(join(xs, ", "))]", Int, length(xs), bounds)
end

function vector_literal(ctx, entries)
    ctx.columns && any(is_cell_scalar, entries) && throw(NeedsWholeCell())
    # The number of entries comes from the authored expression.
    !isempty(entries) && all(x -> x isa Term && x.element === Float64 &&
                             x.n === nothing, entries) ||
        unsupported("expected a nonempty vector of real scalars")
    Term("[$(join(entries, ", "))]", Float64, length(entries))
end

refuse_loop(ex) = unsupported("a $(ex.head) loop. Write a recurrence as a scan and an " *
                              "accumulation as a sum of a broadcast")
function expr!(ctx, ex, env, mod, captures)
    if ex isa Symbol && haskey(env, ex)
        env[ex] === nothing && unsupported("uninitialized local $ex")
        return env[ex]
    end
    if Meta.isexpr(ex, :let, 2)
        body = ex.args[2]
        if is_fold(body)
            reads_history(ctx, body, env) &&
                return masked_sum!(ctx, ex.args..., env, mod, captures, nothing)
            return fold_sum!(ctx, ex.args..., env, mod, captures)
        end
        return scoped!((x, inner) -> expr!(ctx, x, inner, mod, captures), ex.args..., env;
                       type=(T, inner) -> julia_type(T, inner, mod, captures),
                       bind=x -> bind!(ctx, x),
                       statement=(x, inner) -> run_branch!(ctx, x, inner, mod, captures, nothing))
    end
    ex isa QuoteNode && ex.value isa Symbol && return ex.value
    ex isa QuoteNode && ex.value isa RK._KernelSourceOp && return ex.value
    ex isa QuoteNode && return expr!(ctx, ex.value, env, mod, captures)
    ex isa Bool && return Term(string(ex), Bool)
    ex isa Float64 && return constant!(ctx, ex)
    # Literal structural indices, e.g. a first element or a lag-one start.
    # A bound index instead comes from an integer input with checked bounds.
    ex isa Int && return Term(string(ex), Int, nothing, (ex, ex))
    ex isa Union{Static,Prepared} && return ex
    is_constant(ex) && return Constant(ex)
    field = Meta.isexpr(ex, :., 2) && ex.args[2] isa QuoteNode
    if !(ex isa Symbol)
        x = named_value(ex, env)
        x === nothing || return x
    end
    if field && holds_value(ex, env)
        return read_field(expr!(ctx, ex.args[1], env, mod, captures), ex.args[2].value)
    elseif ex isa Union{Symbol,GlobalRef} || field
        (ex === :nothing || ex isa GlobalRef && ex.name === :nothing) && return Constant(nothing)
        v = RK._helper_binding(ex, mod, captures)
        v === nothing && unsupported("unknown binding $ex")
        v isa Integer && unsupported("supply integer capture $ex as an index port")
        return expr!(ctx, v, env, mod, captures)
    end
    lower(x) = expr!(ctx, x, env, mod, captures)
    if Meta.isexpr(ex, :if, 3) || Meta.isexpr(ex, (:&&, :||), 2) || Meta.isexpr(ex, :comparison)
        result = branch!(ctx, ex, env, mod, captures)
        # A name set in one arm has no value on the other. Refuse a later
        # read instead of resolving it to a global of the same name.
        for name in RK._kernel_scope_assignments!(Set{Symbol}(), ex)
            env[name] = nothing
        end
        return result
    elseif Meta.isexpr(ex, :block)
        result = nothing
        lines = statements(ex)
        for (k, line) in enumerate(lines)
            if is_statement(line, k == length(lines))
                run_branch!(ctx, line, env, mod, captures, nothing)
                result = nothing
            else
                result = lower(line)
            end
        end
        return result
    elseif Meta.isexpr(ex, :(=), 2) && (ex.args[1] isa Symbol || Meta.isexpr(ex.args[1], (:tuple, :(::))))
        return assign!(env, ex.args[1], lower(ex.args[2]);
                       type=(T, env) -> julia_type(T, env, mod, captures))
    elseif Meta.isexpr(ex, :tuple)
        # Named entries leave the surrounding step's locals unchanged.
        keywords = Meta.isexpr(ex, :tuple, 1) && Meta.isexpr(only(ex.args), :parameters)
        entries = keywords ? only(ex.args).args : ex.args
        if keywords || any(x -> Meta.isexpr(x, :(=)), entries)
            pairs = map(entries) do x
                keywords && x isa Symbol && return x => lower(x)
                Meta.isexpr(x, keywords ? :kw : :(=), 2) && x.args[1] isa Symbol ||
                    unsupported("named tuple entry")
                x.args[1] => lower(x.args[2])
            end
            return NamedTuple(pairs)
        end
        return fields(lower.(entries))
    elseif Meta.isexpr(ex, :vect, 1)
        x = lower(only(ex.args))
        ctx.columns && is_cell_scalar(x) && throw(NeedsWholeCell())
        x isa Term && x.n === nothing || unsupported("vector of vectors")
        return Term("[$x]", x.element, 1, x.bounds)
    elseif Meta.isexpr(ex, :vect)
        return vector_literal(ctx, lower.(ex.args))
    elseif Meta.isexpr(ex, :ref) && real_vector_head(first(ex.args), env, mod, captures)
        return vector_literal(ctx, lower.(ex.args[2:end]))
    elseif Meta.isexpr(ex, :ref, 3)
        x = lower.(ex.args)
        return first(x) isa Group ? call!(ctx, getindex, x) : matrix_index(x...)
    elseif Meta.isexpr(ex, :ref, 2)
        x, i = ex.args
        if Meta.isexpr(i, :call, 3) && i.args[3] === :end && lower(i.args[1]) === (:)
            return history_tail(ctx, lower(x), lower(i.args[2]))
        end
        return read_index(ctx, lower(x), lower(i))
    elseif Meta.isexpr(ex, :call)
        singleton = singleton_call(ex, env, mod, captures)
        singleton === nothing || return singleton
        f = lower(first(ex.args))
        if ctx.columns && f === collect && length(ex.args) == 2
            result = collect_entries!(ctx, ex.args[2], lower)
            result === nothing || return result
        end
        if f === stack && length(ex.args) == 3 && Meta.isexpr(ex.args[2], :parameters, 1)
            kw = only(ex.args[2].args)
            Meta.isexpr(kw, :kw, 2) && kw.args[1] === :dims && (kw.args[2] === 1 || kw.args[2] === 2) ||
                unsupported("expected literal dims=1 or dims=2 for a stack of vectors")
            x = lower(ex.args[3])
            x isa CellSeries && x.fields === nothing || unsupported("expected real vectors of one length")
            kw.args[2] === 1 && return MatrixTerm("rowstack($x)", x.n, x.width, Matrix{Float64}, nothing)
            return stack_plate_columns(ctx, x)
        end
        if f === sum && length(ex.args) == 3 && Meta.isexpr(ex.args[2], :parameters, 1)
            kw = only(ex.args[2].args)
            Meta.isexpr(kw, :kw, 2) && kw.args[1] === :dims && kw.args[2] in (1, 2) ||
                unsupported("expected literal dims=1 or dims=2 for a matrix sum")
            x = lower(ex.args[3])
            x isa MatrixTerm || unsupported("expected a matrix for a sum over dims")
            # Reduce along the axis without emitting a term per row or column.
            # Julia retains the singleton axis until a caller uses vec.
            if kw.args[2] == 1
                values = Term("(transpose($x) * ones(sizeof($x)[1]))", Float64, x.cols)
                return stack_columns(ctx, values, Term("1", Int, nothing, (1, 1)), 1, x.cols, Matrix{Float64})
            end
            values = row_sums(x)
            rows = Term("sizeof($x)[1]", Int, nothing, (x.rows, x.rows))
            return stack_columns(ctx, values, rows, x.rows, 1, Matrix{Float64})
        end
        if f === LogExpFunctions.logsumexp && length(ex.args) == 3 && Meta.isexpr(ex.args[2], :parameters, 1)
            kw = only(ex.args[2].args)
            Meta.isexpr(kw, :kw, 2) && kw.args[1] === :dims && kw.args[2] in (1, 2) ||
                unsupported("expected literal dims=1 or dims=2 for logsumexp of a matrix")
            return logsumexp_axis!(ctx, lower(ex.args[3]), kw.args[2])
        end
        dotted = is_broadcasted(f) && dotted_square(ex.args)
        if dotted || literal_square(f, ex)
            x = lower(ex.args[end-1])
            dotted && (x isa Union{MatrixTerm,CellRows} || is_cell_vector(x)) ||
                x isa Term && x.element === Float64 && (dotted || x.n === nothing || x.mapped) ||
                unsupported("non-real square")
            return call!(ctx, *, (x,x); broadcast=dotted)
        elseif literal_two_pi(f, ex)
            return constant!(ctx, 2π)
        end
        return call!(ctx, f, lower.(ex.args[2:end]))
    elseif Meta.isexpr(ex, Symbol("'"), 1)
        return call!(ctx, adjoint, (lower(only(ex.args)),))
    elseif Meta.isexpr(ex, (:<:, :>:), 2)
        return subtype_test(ctx, ex.head, lower.(ex.args)...)
    elseif Meta.isexpr(ex, :new)
        return closure(ex, lower)
    elseif Meta.isexpr(ex, (:for, :while))
        refuse_loop(ex)
    elseif Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple)
        return call!(ctx, lower(first(ex.args)), lower.(ex.args[2].args); broadcast=true)
    end
    unsupported("expression $ex")
end

# Julia names the lags and the output columns separately. FlatPPL returns
# the next carry at every step. Match columns by the actual step expressions,
# using internal field names independent of Julia's spelling.
struct ScanRows
    code::String
    positions::NamedTuple
    n::Int
    init::Union{Nothing,NamedTuple}
end

function scan_paths(rows, path=rows.code, init=rows.init)
    column(j) = "$path.v$j"
    code = init === nothing ? map(column, rows.positions) :
           map((j, seed) -> "cat([$seed], $(column(j)))", rows.positions, init)
    map(c -> Term(c, Float64, rows.n), code)
end

# A carry holds numbers and whole vectors, such as one number per state.
is_carried(x) = x isa Term && (x.n === nothing || x.element === Float64 && !x.mapped)
same_carry(a, b) = b isa Term && b.element === a.element && b.n === a.n && !b.mapped
function scan_record(xs, value=nothing)
    all(x -> is_carried(x) && x.element === Float64, xs) ||
        unsupported("scan needs fields that are real numbers or vectors")
    fields = ["v$j = $x" for (j, x) in enumerate(xs)]
    value === nothing || push!(fields, "value = $value")
    "record($(join(fields, ", ")))"
end

function scan_columns(code, init, state, output, n, initial)
    function position(x)
        j = findfirst(==(x), values(state))
        j === nothing && unsupported("scan output is not a carried value")
        x.n === nothing || unsupported("a scan output that is a vector per step")
        j
    end
    if output isa NamedTuple
        initial && keys(init) != keys(output) && unsupported("scan initial output fields")
        return ScanRows(code, map(position, output), n + initial, initial ? init : nothing)
    end
    initial && unsupported("record seed with scalar output")
    Term("$code.v$(position(output))", Float64, n)
end

# Reused formal names in different helpers must not share bounds evidence.
local_context(ctx) = merge(ctx, (; indices=empty(ctx.indices), offsets=empty(ctx.offsets),
                                   values=empty(ctx.values), locals=nothing, trial_checks=nothing))
function formal_arg(ctx, inner, x, name)
    param = rename(x, name)
    haskey(ctx.indices, x) && (inner.indices[param] = ctx.indices[x])
    x.n === nothing && know!(inner, param, fact(ctx, x))
    param
end

# One entry per step. In a scan of its own the steps are the lanes. A scan
# inside a plate cell already counts the cells, and leaves its steps unknown.
function step_arg(ctx, inner, x, name)
    param = Term(name, x.element, nothing, x.bounds)
    haskey(ctx, :cell) ? param : know!(inner, param, known(ctx, x))
end

# For a scan reading data[offsets[i] + t - 1] over 2:stop, a complete
# uniform partition proves the step count from the two input shapes.
# A loaded scalar stop alone is not a static shape in StableHLO.
function packed_scan_axis!(ctx, xs, item, params, args)
    slot, start = ctx.cell.ranges[xs]
    start.code == "2" || return
    one = Term("1", Int, nothing, (1, 1))
    pairs = Tuple{Int,Int}[]
    for (op, data, index) in values(ctx.offsets)
        op === getindex && data.element === Float64 || continue
        sub = get(ctx.offsets, index, nothing)
        sub !== nothing && sub[1] === (-) && sub[3] === one || continue
        add = get(ctx.offsets, sub[2], nothing)
        add !== nothing && add[1] === (+) && add[3] === item || continue
        base = get(ctx.offsets, add[2], nothing)
        base !== nothing && base[1] === getindex || continue
        offsets = base[2]
        raw = get(ctx.indices, offsets, nothing)
        raw !== nothing && length(raw) >= 2 && last(raw) == data.n &&
            raw == 0:xs.n:data.n || continue
        # Both inputs must be shared through the scan and its outer plate.
        d, o = findfirst(==(data), params), findfirst(==(offsets), params)
        d !== nothing && o !== nothing || continue
        haskey(ctx.cell.shared, args[d]) && haskey(ctx.cell.shared, args[o]) || continue
        push!(pairs, (d, o))
    end
    isempty(pairs) && return
    # Prefer the first inputs in argument order if several packs qualify.
    d, o = minimum(pairs)
    values_arg, offsets_arg = ctx.cell.shared[args[d]], ctx.cell.shared[args[o]]
    width = "div(lengthof($values_arg), lengthof($offsets_arg) - 1)"
    ctx.cell.actual[slot] = "[(indicesof(zeros($width)) .+ 1)]"
end

# The compiler knows the size of an array in the scan context, but not
# the value of an integer field. Pass a shared range as an array.
standalone_step(ctx) = haskey(ctx, :step) && !haskey(ctx, :cell)
function step_size(ctx, n)
    is_size(ctx, n) && return true
    # Keep shape arithmetic such as length(x) - 1 inside the step.
    source = get(ctx.values, n, nothing)
    source isa Deferred && source.f === (-) && all(a -> step_size(ctx, a), source.args)
end
function step_range!(ctx, start, stop)
    scope = ctx.step
    bounds = map(x -> outside(ctx, scope, x), (start, stop))
    any(isnothing, bounds) && unsupported("a scan step needs a range size fixed by array sizes, " *
        "literals or integers shared by all steps")
    series = call!(scope.parent, (:), bounds)
    slot = findfirst(p -> last(p) == series, scope.passed)
    if slot === nothing
        slot = length(scope.passed) + 1
        push!(scope.passed, "range$slot" => series)
    end
    rename(series, "ctx.$(first(scope.passed[slot]))")
end

function scan!(ctx, op, step, args; rows=nothing)
    ctx.columns && return row_scan!(ctx, op, step, args)
    RK._scan_has_history(op) && return history_scan!(ctx, op, step, args)
    shared = RK._scan_shared_parameters(op)
    all(j -> args[j] isa Union{Term,Function} || (j in shared ? args[j] isa Union{Group,MatrixTerm} :
             args[j] isa MatrixSlices), 2:length(args)) ||
        unsupported("scan needs sequences of numbers, matrix rows or columns, and arrays that all steps share")
    iterated = [j for j in 2:length(args) if !(j in shared || args[j] isa Function)]
    isempty(iterated) && unsupported("scan needs a sequence")
    all(j -> args[j] isa MatrixSlices || args[j] isa Term && args[j].n !== nothing &&
             args[j].element in (Float64, Int) && !args[j].mapped, iterated) ||
        unsupported("scan needs vector operands")
    n = axis(args[iterated])
    init, xs = args[1], args[first(iterated)]
    record = init isa NamedTuple && length(init) > 1
    if record
        seed = scan_record(init)
        firstarg = NamedTuple{keys(init)}(ntuple(j -> rename(init[j], "state.v$j"), length(init)))
    else
        # A one-field named carry uses the original scalar scan.
        seed = init isa NamedTuple && length(init) == 1 ? only(init) : init
        is_carried(seed) || unsupported("scan domain")
        # An integer carry changes at each step. The seed's range is not its own.
        carry = seed.element === Int ? Term("state", Int) : rename(seed, "state")
        firstarg = init isa NamedTuple ? NamedTuple{keys(init)}((carry,)) : carry
    end
    # A FlatPPL scan consumes one axis. Multiple series share an index
    # and keep the original arrays in the context, in argument order.
    indexed = length(iterated) > 1 || xs isa MatrixSlices || rows !== nothing
    columns = filter(j -> !(args[j] isa Union{Function,Group}), indexed ? (2:length(args)) : shared)
    series = indexed ? "indicesof($xs)" : xs.code
    inner = local_context(ctx)
    params = Any[rows === nothing ? firstarg : restarted(firstarg)]
    passed = Pair{String,Any}[]
    for j in 2:length(args)
        a = args[j]
        item = indexed ? "ctx.arg$j[item]" : "item"
        push!(params, a isa Function ? a : a isa Group ? pass_fields!(ctx, inner, passed, a, "ctx", "arg$j") :
                      a isa MatrixSlices ? series_arg(a, item) :
                      a isa MatrixTerm ? MatrixTerm("ctx.arg$j", a.rows, a.cols, a.julia_type, nothing) :
                      j in shared ? formal_arg(ctx, inner, a, "ctx.arg$j") : step_arg(ctx, inner, a, item))
    end
    if rows !== nothing
        for j in rows
            params[j] = StepRows(params[j], params[2])
        end
    end
    if !haskey(ctx, :cell)
        outer = IdDict{Term,Term}()
        for j in shared
            args[j] isa Term && (outer[params[j]] = args[j])
        end
        for (field, x) in passed
            x isa Term && (outer[rename(x, "ctx.$field")] = x)
        end
        inner = merge(inner, (; step=ScanStep(ctx, outer, passed)))
    end
    before = length(ctx.definitions)
    state, output = body!(inner, step, params)
    if !indexed && haskey(ctx, :cell) && haskey(ctx.cell.ranges, xs)
        packed_scan_axis!(inner, xs, params[first(iterated)],
            [params; [rename(y, "ctx.$f") for (f, y) in passed if y isa Term]],
            [args...; [y for (f, y) in passed if y isa Term]])
    end
    if init isa NamedTuple
        state isa NamedTuple && keys(state) == keys(init) || unsupported("changed scan fields")
        record || (state = only(state))
    end
    all(pair -> same_carry(pair...), record ? zip(values(init), values(state)) : ((seed, state),)) ||
        unsupported("a scan step that changes the type or the length of its carry")
    # A FlatPPL scan returns the carry of every step. An output that the carry
    # does not hold becomes one more field of it, which no step reads.
    apart = output isa Term && !any(==(output), record ? values(state) : (state,))
    if apart
        output.n === nothing && output.element === Float64 ||
            unsupported("scan with distinct carry and output, which must then be one real number")
        RK._scan_includes_init(op) && unsupported("include_init for an output that differs from the carry")
    elseif !record
        state == output && state.n === nothing || unsupported("scan with distinct carry and output")
    end
    result = record ? scan_record(state, apart ? output : nothing) :
             apart ? "record(carry = $state, value = $output)" : state
    name = "$(ctx.name)_step$(length(ctx.definitions)+1)"
    context = ["arg$j = $(args[j])" for j in columns]
    rows === nothing || push!(context, "seed = $seed")
    append!(context, "$f = $x" for (f, x) in read_fields(passed, "ctx", ["$result"; ctx.definitions[before+1:end]]))
    formal = isempty(context) ? "" : ", ctx"
    actual = isempty(context) ? "" : ", record($(join(context, ", ")))"
    apart && record && (seed = scan_record(init, "0.0"))
    if apart && !record
        push!(ctx.definitions, "$(name)_next(state, item$formal) = $result")
        result = "$(name)_next(state.carry, item$formal)"
        seed = "record(carry = $seed, value = 0.0)"
    end
    push!(ctx.definitions, "$name(state, item$formal) = $result")
    code = "scan($name, $seed, $series$actual)"
    apart && return Term("$code.value", Float64, n)
    initial = RK._scan_includes_init(op)
    record && return scan_columns(code, init, state, output, n, initial)
    Term(initial ? "cat([$seed], $code)" : code, state.element, n + initial)
end

# One vector per cell, or a record of vectors for a named scan. Keep
# the cell axis until the last consumer has selected its columns.
struct CellSeries <: CellOperand
    code::String
    n::Int
    width::Int
    fields::Union{Nothing,Tuple}
    julia_type::Type
end
CellSeries(code, n, width, fields) = CellSeries(code, n, width, fields, Vector{Float64})

# A dotted call such as vcat.(a) gives one real vector per row. When vcat
# joins columns, give those rows the same boundaries as other equal blocks.
# A named scan returns records, which cannot join a column of real vectors.
is_cell_column(x::CellSeries) = x.fields === nothing
function cell_values!(ctx, x::CellSeries)
    segments = equal_segments!(ctx)
    record = "$segments(lengthof($x), lengthof($x[1]))"
    layout = CellLayout(record, fill(x.width, x.n), false, true)
    CellValues("joinblocks($x)", layout, x.n, false)
end

# A column of index vectors. The bounds hold for every entry of every
# block, so they also hold after a cell chooses its block by position.
struct IndexSeries <: CellOperand
    code::String
    n::Int
    width::Int
    bounds::Tuple{Int,Int}
end
# The rows or the columns of a matrix, one vector per cell. The Julia type of
# one of them selects the method of a helper.
struct MatrixSlices <: CellOperand
    code::String
    n::Int
    width::Int
    julia_type::Type
end
const Series = Union{CellSeries,IndexSeries,MatrixSlices}
Base.print(io::IO, x::Series) = print(io, x.code)
rename(x::CellSeries, code) = CellSeries(code, x.n, x.width, x.fields, x.julia_type)
rename(x::IndexSeries, code) = IndexSeries(code, x.n, x.width, x.bounds)
rename(x::MatrixSlices, code) = MatrixSlices(code, x.n, x.width, x.julia_type)

# A FlatPPL program changes no array, so a copy has the text of its original.
# Only the Julia type can differ, as the copy of a view is a Vector.
is_copy(f) = any(g -> g === f, (copy, collect, Array, Vector, Matrix))
function copied!(ctx, @nospecialize(f), x)
    x isa Union{MatrixTerm,DiscreteMatrix} || is_vector(x) || return copied_entry(f, x)
    T = Base.promote_op(f, x.julia_type)
    T === Union{} && unsupported("$f of a $(x.julia_type)")
    f === copy || (T = Array{array_element(x),x isa Term ? 1 : 2})
    y = typed(x, T)
    # What the binding fixes about the entries holds for the copy as well.
    y isa Term && for table in (ctx.indices, ctx.lengths, ctx.trajectories, ctx.values)
        haskey(table, x) && (table[y] = table[x])
    end
    y
end
array_element(x::Term) = x.element
array_element(x::MatrixTerm) = Float64
array_element(x::DiscreteMatrix) = x.values.element
# The vectors of a cell carry no Julia type. A copied number is itself.
copied_entry(f, x::Union{CellOperand,SegmentItems,SelectedRows,ScanRows}) = x
copied_entry(f, x::Term) = f === copy || x.element === Vector{Float64} ? x : unsupported("expected a vector for $f")
copied_entry(f, x) = unsupported("expected an array for $f")

# A bound column of equal-length vectors can travel on the same axis
# as the trajectories. Check original lengths before any empty-cell padding.
function uniform_blocks(values, ends, lengths; operation="scan plate")
    lengths !== nothing && !isempty(lengths) && allequal(lengths) && first(lengths) > 0 ||
        unsupported("$operation needs equal nonempty cell lengths")
    width = "div(lengthof($values), lengthof($ends))"
    "splitblocks($values, $width)", first(lengths)
end
uniform_blocks(x, lengths; kw...) = uniform_blocks("$x.values", "$x.ends", lengths; kw...)
uniform_blocks(x::CellValues; kw...) =
    uniform_blocks(x.code, "$(x.layout.record).ends", x.layout.lengths; kw...)

# A completed plate is one argument. Do not select a method for one of
# its vectors, or pair a shared column with the scalars of an outer cell.
vector_plate(x) = x isa Union{Term,CellSeries,CellValues,BlockColumn} && is_cell_column(x)
vector_plate(x::SelectedRows) = !x.mapped
takes_columns(f, args) = any(vector_plate, args) && takes_values(f) && !any(in_cell, args) &&
    all(x -> !(x isa CellOperand) || vector_plate(x), args)

plate_vector_type(x::CellSeries) = x.julia_type
plate_vector_type(x::BlockViews) = Base.promote_op(view, x.source.julia_type, UnitRange{Int})
plate_vector_type(::Union{CellValues,SelectedRows}) = Vector{Float64}
plate_vector_type(x::BlockMap) = Vector{Base.promote_op(x.f, map(block_element, x.args)...)}
block_element(x::Term) = x.element
block_element(x::BlockColumn) = eltype(plate_vector_type(x))
function argument_type(x::Union{CellSeries,CellValues,BlockColumn,SelectedRows})
    vector_plate(x) || unsupported("expected a completed plate of real vectors")
    T = plate_vector_type(x)
    isconcretetype(T) && T <: AbstractVector{Float64} || unsupported("unknown plate vector type")
    Vector{T}
end

# reduce(hcat, columns) always gives a matrix, even for one column. A
# segmented column must have one positive width before it can be split:
# the packed length alone includes padding for empty vectors.
function stack_plate_columns(ctx, x)
    vector_plate(x) || unsupported("reduce(hcat, ...) requires a completed plate of real vectors")
    x isa SelectedRows && return MatrixTerm("transpose($x)", x.cols, x.rows, Matrix{Float64}, nothing)
    operation = "reduce(hcat, ...)"
    blocks, width = if x isa CellSeries
        x, x.width
    elseif x isa Term
        uniform_blocks(x, get(ctx.lengths, x, nothing); operation)
    else
        values = x isa BlockColumn ? cell_values!(ctx, x, equal_layout(ctx, x)) : x
        uniform_blocks(values; operation)
    end
    MatrixTerm("colstack($blocks)", width, x.n, Matrix{Float64}, nothing)
end

function read_index(ctx, x::Series, i)
    if i isa Term && i.element === Int && i.n === nothing && i.bounds !== nothing
        1 <= first(i.bounds) <= last(i.bounds) <= x.n || unsupported("cell index outside scan plate")
        return series_arg(x, "$(x.code)[$i]")
    end
    i isa Term && !i.mapped && i.n == x.n &&
        bound_indices(ctx, i) == Base.OneTo(x.n) || unsupported("scan result needs cell order")
    x
end

function series_arg(x::CellSeries, name)
    x.fields === nothing && return Term(name, Float64, x.width, nothing, false, x.julia_type)
    positions = NamedTuple{x.fields}(ntuple(identity, length(x.fields)))
    ScanRows(name, positions, x.width, nothing)
end
series_arg(x::MatrixSlices, name) = Term(name, Float64, x.width, nothing, false, x.julia_type)
series_arg(x::IndexSeries, name) = Term(name, Int, x.width, x.bounds)

# Project the scan once before broadcasting. The target batches a record
# of vectors, so each returned column must be an explicit array.
function project_rows!(ctx, rows)
    name = "$(ctx.name)_columns$(length(ctx.definitions)+1)"
    init = rows.init
    seeds = init === nothing ? nothing :
            NamedTuple{keys(init)}(ntuple(j -> "seed.v$j", length(init)))
    columns = scan_paths(rows, "path", seeds)
    formal = init === nothing ? "path" : "path, seed"
    actual = init === nothing ? rows.code : "$(rows.code), $(scan_record(init))"
    fields = join(("v$j = $x" for (j, x) in enumerate(columns)), ", ")
    push!(ctx.definitions, "$name($formal) = record($fields)")
    "$name($actual)"
end

# Name one argument of a cell function and record what the plate passes for
# it. A `whole` argument reaches every cell intact, as a singleton.
#
# Each kind of argument has its own method. In one function, a variable that
# holds a `Term` and later a `CellSeries` is boxed, and Julia 1.10 compiles
# reads of `n` and `bounds` from such a box wrongly: it takes the wrong branch
# or crashes (JuliaLang/julia#54604, fixed in 1.11).
scan_argument!(ctx, inner, x, name, whole) = unsupported("a cell that needs whole arrays cannot take this operand")

function scan_argument!(ctx, inner, x::Series, name, whole)
    push!(inner.cell.actual, whole ? "[$(x.code)]" : x.code)
    whole ? rename(x, name) : series_arg(x, name)
end

# Every cell reads the same matrix.
function scan_argument!(ctx, inner, x::MatrixTerm, name, whole)
    whole || unsupported("a plate whose cells need whole arrays must iterate over vectors")
    push!(inner.cell.actual, "[$(x.code)]")
    MatrixTerm(name, x.rows, x.cols, x.julia_type, nothing)
end
# `vec` of a reshaped index vector reads that vector, a second argument.
function scan_argument!(ctx, inner, x::DiscreteMatrix, name, whole)
    whole || unsupported("a plate whose cells need whole arrays must iterate over vectors")
    push!(inner.cell.actual, "[$(x.code)]")
    values = x.values.code == x.code ? formal_arg(ctx, inner, x.values, name) :
        scan_argument!(ctx, inner, x.values, "arg$(length(inner.cell.actual)+1)", whole)
    DiscreteMatrix(name, x.rows, x.cols, x.julia_type, values)
end

function scan_argument!(ctx, inner, x::CellInput{Vector{Int}}, name, whole)
    x.mapped && unsupported("a cell that needs whole arrays cannot take this operand")
    blocks, width = uniform_blocks(x, length.(x.data))
    column = IndexSeries(blocks, x.n, width, extrema(Iterators.flatten(x.data)))
    scan_argument!(ctx, inner, column, name, whole)
end

function scan_argument!(ctx, inner, x::CellValues, name, whole)
    x.mapped && unsupported("a cell that needs whole arrays cannot take this operand")
    blocks, width = uniform_blocks(x)
    scan_argument!(ctx, inner, CellSeries(blocks, x.n, width, nothing), name, whole)
end

# Blocks of one length, as one vector for each cell.
function scan_argument!(ctx, inner, x::BlockColumn, name, whole)
    x.mapped && unsupported("a cell that needs whole arrays cannot take this operand")
    blocks, width = uniform_blocks(cell_values!(ctx, x, equal_layout(ctx, x)))
    # A packed view and an elementwise calculation on it have different
    # Julia types even though the target passes both as split blocks.
    T = x isa BlockViews ? Base.promote_op(view, x.source.julia_type, UnitRange{Int}) : Vector{Float64}
    scan_argument!(ctx, inner, CellSeries(blocks, x.n, width, nothing, T), name, whole)
end

@noinline function scan_argument!(ctx, inner, x::Term, name, whole)
    x.mapped && unsupported("a cell that needs whole arrays cannot take this operand")
    if x.element === Vector{Float64}
        blocks, width = uniform_blocks(x, get(ctx.lengths, x, nothing))
        return scan_argument!(ctx, inner, CellSeries(blocks, x.n, width, nothing), name, whole)
    end
    x.element in (Int, Float64, Bool) || unsupported("a cell that needs whole arrays cannot take this operand")
    if whole
        push!(inner.cell.actual, x.n === nothing ? x.code : "[$x]")
        arg = formal_arg(ctx, inner, x, name)
        inner.cell.shared[arg] = x
        return arg
    end
    push!(inner.cell.actual, x.code)
    push!(inner.cell.scalars, name)
    Term(name, x.element, nothing, x.bounds)
end

# A plate whose cell is a FlatPPL function of its own, broadcast over the cells.
# A cell needs this for a scan or for an operation on a whole array of its values.
scan_plate!(ctx, body, args, shared) =
    whole_cells!((inner, params) -> only(body!(inner, body, params)), ctx, args, shared)
function whole_cells!(cell_value, ctx, args, shared)
    # An operand of an outer cell reaches the function only through that cell's.
    ctx.columns && any(in_cell, args) && throw(NeedsWholeCell())
    iterated = [j for j in eachindex(args) if !(j in shared || args[j] isa Static)]
    all(j -> args[j] isa Union{Series,CellInput{Vector{Int}}} || args[j] isa Union{CellValues,BlockColumn} && !args[j].mapped ||
             (args[j] isa Term && args[j].n !== nothing), iterated) || unsupported("a plate whose cells need whole arrays must iterate over vectors")
    n = axis(args[iterated])
    n === nothing && unsupported("scan plate needs a cell axis")
    actual = String[]
    cell = PlateCell(ctx, IdDict{Term,Term}(), actual, IdDict{Term,Tuple{Int,Term}}(), String[])
    inner = merge(local_context(ctx), (; cell, columns=false, trial_checks=String[]))
    # Every cell gets the fields of a shared record that its function reads, and
    # the index vector of a matrix if it reads that too.
    optional = Int[]
    params = map(enumerate(args)) do (j, x)
        x isa Static && return x
        argument(y) = scan_argument!(ctx, inner, y, "arg$(length(actual)+1)", j in shared)
        fields = x isa Group && j in shared
        first_optional = length(actual) + (fields ? 1 : 2)
        param = fields ? map_fields(argument, x) : argument(x)
        append!(optional, first_optional:length(actual))
        param
    end
    y = cell_value(inner, params)
    y isa ScanRows || (y isa Term && !y.mapped && y.element === Float64) ||
        unsupported("a cell must return a real number or a vector of them")
    value = y isa ScanRows ? project_rows!(ctx, y) : y.code
    name = "$(ctx.name)_cell$(length(ctx.definitions)+1)"
    kept = filter(j -> !(j in optional) || reads((value, inner.trial_checks...), "arg$j"), eachindex(actual))
    formals = join(("arg$j" for j in kept), ", ")
    push!(ctx.definitions, "$name($formals) = $value")
    passed = join(actual[kept], ", ")
    if !isempty(inner.trial_checks)
        # A plate evaluates every cell, even when the caller uses only
        # one of them. A failed trial must survive that selection.
        push!(ctx.definitions, "$(name)_ok($formals) = $(join(inner.trial_checks, " && "))")
        trial_check!(ctx, "lall(broadcast($(name)_ok, $passed))")
    end
    code = "broadcast($name, $passed)"
    y.n === nothing && return Term(code, Float64, n)
    y isa ScanRows && return CellSeries(code, n, y.n, keys(y.positions))
    CellSeries(code, n, y.n, nothing, y.julia_type)
end

# A dotted call of small vectors, such as sum.(rows), or one that returns them,
# such as vcat.(1 .- w, w), is a plate of these calls with one row per cell.
function dots_vectors(f, args)
    any(x -> x isa Series, args) && return true
    f === vcat || f === RK._native_vcat || f === Base.vect || takes_values(f) || return false
    all(x -> x isa Static || x isa Term && x.element !== Vector{Float64}, args) && any(is_vector, args) || return false
    T = Base.promote_op(f, map(x -> is_vector(x) ? x.element : argument_type(x), args)...)
    T !== Union{} && T <: AbstractVector
end
function dotted_cells!(ctx, @nospecialize(f), @nospecialize(args))
    args = collect(Any, args)
    # A literal such as the position in getindex.(rows, 1) stays in the text.
    passed = findall(x -> !(x isa Static || x isa Term && literal(x)), args)
    shared = findall(x -> x isa Term && x.n === nothing, args[passed])
    whole_cells!(ctx, args[passed], shared) do inner, params
        entries = copy(args)
        entries[passed] = params
        call!(inner, f, Tuple(entries))
    end
end

# A scan steps through the vectors of its cell. The cell is then a FlatPPL
# function of its vectors.
reads_whole_cell(r) = RK.recipe_kind(r) === :scan

# A cell can ignore what the plate iterates, like a Jacobian that is constant. Its
# one value then fills the axis of the cells.
function repeated(ctx, y, cell, n)
    over = first(x for x in cell if x isa Union{Term,CellInput,BlockColumn,CellValues} && x.mapped)
    fill = once!(id -> "$id(value, cell) = value", ctx, :repeated)
    Term("$fill.($y, $(cell_axis(over)))", y.element, n, y.bounds, true)
end
# An array with one entry per cell.
cell_axis(x::Term) = x.element === Vector{Float64} ? "$x.ends" : x.code
cell_axis(x::CellInput) = x.code
cell_axis(x::CellInput{Vector{Int}}) = "$x.ends"
cell_axis(x::Union{CellValues,CellPositions}) = "$(x.layout.record).ends"
cell_axis(x::BlockColumn) = first(block_views(x)).selection.index.code
cell_axis(x::SegmentItems) = cell_axis(x.column)
cell_axis(x) = unsupported("a cell with the same value for every block")

# A plate as one expression, in which a column stands for the scalars of all cells.
function column_plate!(ctx, r, args, shared, body=RK.plate_body(r))
    if any(is_cell_vector, args)
        return inner_cells!(ctx, r, args, shared)
    end
    # A plate within a cell that reads another value of that cell. Equal numbers
    # of cells would not show that the two plates have different axes.
    any(in_cell, args) && throw(NeedsWholeCell())
    # Keep a column-major vector only when every iterated matrix
    # has one. Otherwise lift all cell operations over both axes.
    grid = nothing
    packed = true
    over = [x for (j, x) in enumerate(args) if !(j in shared)]
    mats = filter(x -> x isa Union{MatrixTerm,DiscreteMatrix}, over)
    if !isempty(mats) && !any(x -> x isa CellOperand, over) &&
       (any(x -> x isa DiscreteMatrix || grid_axes(x) != grid_axes(first(mats)), mats) ||
        any(x -> x isa Term && x.n !== nothing, over))
        return grid_plate!(ctx, r, args, shared)
    end
    for x in mats
        grid = x
        packed &= x.packed !== nothing
    end
    cell = map(enumerate(args)) do (j,x)
        if x isa CellOperand
            j in shared && return x
            grid === nothing || unsupported("mixed ragged and matrix plate axes")
            x isa Union{CellInput,BlockColumn,CellValues} && !x.mapped ||
                unsupported("invalid ragged plate argument")
            return map_cells(x, true)
        end
        x isa DiscreteMatrix && j in shared && return x
        if x isa MatrixTerm
            j in shared && return x
            packed && return mapped(x.packed.values, true)
            return Term(x.code, Float64, x.rows * x.cols, nothing, true, x.julia_type)
        end
        x isa Union{Static,Tuple} && return x
        x isa Group && (j in shared || unsupported("a plate over structs. Give it one vector for each field"))
        x isa Group && return x
        x isa Term || unsupported("non-vector plate argument")
        mapped(x, !(j in shared))
    end
    n = axis(x for x in cell if x isa Union{Term,CellInput,BlockColumn,CellValues} && x.mapped)
    y = only(body!(ctx, body, cell))
    y isa SegmentItems && (y = cell_values!(ctx, y))
    if y isa Union{BlockColumn,CellValues}
        grid === nothing && y.mapped && y.n == n || unsupported("cell result axis")
        return map_cells(y, false)
    end
    if y isa SelectedRows
        grid === nothing || unsupported("matrix plate of rows")
        y.mapped && y.rows === n || unsupported("plate row has no matching axis")
        return SelectedRows(y.code, y.rows, y.cols, false)
    end
    y isa Term && !y.mapped && y.n === nothing && n !== nothing && (y = repeated(ctx, y, cell, n))
    y isa Term && y.mapped && y.n === n || unsupported("plate result has no matching axis")
    if grid !== nothing
        y.element === Float64 || unsupported("non-real matrix plate result")
        packed || return MatrixTerm(y.code, grid.rows, grid.cols, Matrix{Float64}, nothing)
        return stack_columns(ctx, mapped(y, false), grid.packed.rows, grid.rows, grid.cols, Matrix{Float64})
    end
    return mapped(y, false)
end

function recipe!(ctx, @nospecialize(r), @nospecialize(args))
    op = r.op
    if RK.recipe_kind(r) === :plate
        # Shared arrays stay whole until a gather indexes them. Every cell also reads
        # the same number, whether the plate iterates it or the cell captures it.
        shared = union(RK._plate_atomic(op), findall(x -> x isa Term && x.n === nothing, args))
        # A plate over a tuple has one cell per entry.
        args = [x isa Tuple && !(j in shared) ? tuple_column(ctx, x) : x for (j, x) in enumerate(args)]
        if length(args) == 1 && only(args) isa ScanRows && isempty(shared)
            columns = scan_paths(only(args))
            row = map(x -> mapped(x, true), columns)
            y = only(body!(ctx, RK.plate_body(r), (row,)))
            y isa Term && y.mapped || unsupported("scan column projection")
            return mapped(y, false)
        end
        # A cell can have a history-free producer for the same result,
        # just like a kernel called outside the plate.
        body = expressible(RK.plate_body(r))
        scans = any(reads_whole_cell, body.recipes)
        if any(x -> x isa Series, args) || scans && !any(x -> x isa CellValues ||
                x isa Term && x.element === Vector{Float64}, args) &&
                !any(j -> args[j] isa Term && haskey(ctx.indices, args[j]), shared)
            return scan_plate!(ctx, body, args, shared)
        end
        # Most cells are one expression over the columns of all cells. A cell that
        # needs its values as one array becomes a function of them instead.
        saved = saved_state(ctx)
        positions, counted = Ref(false), Ref(false)
        reason = try
            inner = merge(ctx, (; columns=true, positions, counted, row_scans=scans))
            return column_plate!(inner, r, args, shared, body)
        catch e
            # A range such as 1:length(v) differs in length between the cells. If the
            # columns cannot express its use, a function can for cells of one length.
            e isa NeedsWholeCell || is_refusal(e) && (scans || positions[]) || rethrow()
            counted[] && is_refusal(e) && rethrow()
            restore!(ctx, saved)
            e
        end
        (scans || reason isa NeedsWholeCell) && return scan_plate!(ctx, body, args, shared)
        try
            return scan_plate!(ctx, body, args, shared)
        catch e
            is_refusal(e) ? throw(reason) : rethrow()
        end
    elseif RK.recipe_kind(r) === :scan
        return scan!(ctx, op, RK.scan_body(r), args)
    elseif op isa RK._KernelSourceOp
        return source!(ctx, op.f, args, r.source)
    end
    call!(ctx, op, args)
end

# Only Julia's authored-argument checks test a type alone. A mapped
# column represents one scalar in this call, including at a plate of
# length one. Package shape checks still require the original input.
contract_type(x::Union{Term,MatrixTerm,DiscreteMatrix,Static,CellSeries,BlockColumn,SelectedRows}) = argument_type(x)
contract_type(x::Tuple) = Tuple{map(contract_type, x)...}
contract_type(x::BlockRanges) = typeof(x.ranges)
contract_type(x) = unsupported("unknown operand in an authored argument check")
# Whether assigning `x` to a local of type `T` keeps its value, as it does for
# an integer that becomes the same real number. FlatPPL has no conversion to
# emit for one that would change it. Rows and block cells carry no Julia type
# to compare, so they are taken as they are.
assignable(x, T) = T === Any || !has_contract_type(x) || keeps_value(contract_type(x), T)
function keeps_value(S, T)
    S <: T && return true
    S <: AbstractArray || return S <: Integer && Float64 <: T
    Array{eltype(S),ndims(S)} <: T || eltype(S) <: Integer && Array{Float64,ndims(S)} <: T
end
has_contract_type(x::Term) = x.mapped || isconcretetype(x.julia_type)
has_contract_type(x::Union{CellSeries,CellValues,BlockColumn,SelectedRows}) = vector_plate(x)
has_contract_type(::Union{MatrixTerm,DiscreteMatrix,BlockRanges,Static}) = true
has_contract_type(x::Tuple) = all(has_contract_type, x)
has_contract_type(x) = false
check_contract(f, args) = check_contract_types(f, map(contract_type, args))
function check_contract_types(::RK._AuthoredInputCheck{T,Name}, args) where {T,Name}
    S = only(args)
    S <: T || unsupported("authored argument $Name requires $T, got $S")
end
function check_contract_types(check::RK._AuthoredCallCheck, args)
    checks = RK._authored_argument_checks(check)
    length(checks) == length(args) || unsupported("authored call check arity")
    for (each, x) in zip(checks, args)
        check_contract_types(each, (x,))
    end
end

function body!(ctx, plan, args; inputs=nothing, have=plan.have, checks=plan.checks,
               recipe=recipe!)
    length(have) == length(args) || unsupported("plan input count")
    key(v) = RK.canon_id(plan.graph, v.id)
    values = Dict{RK.ValueId,Any}(key(v) => a for (v,a) in zip(have, args))
    for r in plan.recipes
        r.effectful && unsupported("effectful recipe")
        result = recipe(ctx, r, [values[key(v)] for v in r.inputs])
        # A statement such as (L, ok) = f(x) takes the fields of a tuple, named or not.
        results = length(r.outputs) == 1 ? (result,) : result
        results isa Union{Tuple,NamedTuple} && length(results) == length(r.outputs) ||
            unsupported("multiple outputs in a recipe")
        for (out, x) in zip(r.outputs, results)
            assignable(x, RK._assigned_type(r, out)) || unsupported("local conversion of $(out.name)")
            values[key(out)] = x
        end
    end
    for check in checks
        # Authored argument checks only ask whether each argument isa T.
        # A check may mix an intermediate and an unused bound argument.
        if RK._authored_check(check.f) && (inputs === nothing ||
                any(a -> a isa RK.Value && !haskey(inputs, key(a)), check.args))
            types = map(check.args) do a
                a isa RK.Value || unsupported("non-port authored check")
                inputs !== nothing && haskey(inputs, key(a)) && return typeof(inputs[key(a)])
                contract_type(values[key(a)])
            end
            check_contract_types(check.f, types)
            continue
        end
        inputs === nothing && unsupported("check inside a plate or scan")
        # Other checks run on actual values, including any computed lengths.
        actual = map(check.args) do a
            a isa RK.Value || return Some(a)
            haskey(inputs, key(a)) && return Some(inputs[key(a)])
            x = values[key(a)]
            x isa BlockRanges && return Some(x.ranges)
            x isa Term && x.n === nothing && x.bounds !== nothing &&
                first(x.bounds) == last(x.bounds) ? Some(first(x.bounds)) : nothing
        end
        if all(!isnothing, actual)
            check.f(map(something, actual)...)
        else
            # The array that a called kernel checks can be an intermediate. Its size is known
            # here, though not its entries: the check is translated, as one in a cell is.
            known(x) = x isa Union{Int,Float64,Bool} ? expr!(ctx, x, Dict{Symbol,Any}(), RK, (;)) : Constant(x)
            given = Any[!(a isa RK.Value) ? known(a) : haskey(values, key(a)) ? values[key(a)] :
                        known(inputs[key(a)]) for a in check.args]
            try
                call!(ctx, check.f, given)
            catch e
                e isa ArgumentError && startswith(e.msg, REFUSAL) || rethrow()
                name = check.args[findfirst(isnothing, actual)].name
                unsupported("check on intermediate $name: $(chopprefix(e.msg, REFUSAL))")
            end
        end
    end
    [values[key(v)] for v in plan.want]
end

# A graph can hold several ways to compute one value, and a plan takes the
# cheapest. FlatPPL has no form for a scan that reads its own outputs unless a
# vector comes before them (`history_scan!`). A plan with such a scan gives way
# to one without, if the graph has it. The bound data have no say in this.
function expressible(plan)
    length(plan.candidates) > length(plan.recipes) || return plan
    last_resort = 1e6
    while true
        avoided = Set(r.id for r in plan.recipes if r.cost < last_resort && reads_own_outputs(plan, r))
        isempty(avoided) && return plan
        graph = RK._emission_graph_copy(plan.graph)
        map!(graph.recipes, graph.recipes) do r
            r.id in avoided || return r
            RK.Recipe(r.id, r.inputs, r.outputs, r.op, last_resort, r.cse_key, r.effectful, r.source)
        end
        plan = RK.plan(graph; plan.have, plan.want)
    end
end
function reads_own_outputs(plan, r)
    if RK.recipe_kind(r) === :scan
        RK._scan_has_history(r.op) || return false
        # An authored start such as history = 0.0 is a recipe without inputs.
        seed = last(r.inputs)
        source = get(plan.producer, RK.canon_id(plan.graph, seed.id), nothing)
        T = source !== nothing && isempty(source.inputs) ? Base.promote_op(source.op) : RK.valtype(seed)
        return T !== Union{} && T <: Union{Number,NamedTuple}
    end
    # The arms of a branch can call kernels, which keep their plans.
    r.op isa RK._KernelSourceOp && r.op.f isa RK._KernelBranch || return false
    _, body, captures = RK.Emission.operation_body((m...) -> unsupported(string(m...)), r.op.f.call, r.source)
    child(x) = (x isa RK._KernelPreparedChild ? x.kernel : x).plan
    calls(x) = x isa Expr ? any(calls, x.args) : x isa QuoteNode ? calls(x.value) :
        x isa Prepared && any(y -> reads_own_outputs(child(x), y), child(x).recipes)
    calls(body) || any(calls, values(captures))
end

function bind_inputs(plan, inputs)
    # Check the original plan on the original bindings. Replanning with
    # only value readers would drop contracts on unused formals.
    key(v) = RK.canon_id(plan.graph, v.id)
    bound = Dict{RK.ValueId,Any}()
    for v in plan.have
        haskey(inputs, v.name) || unsupported("missing input $(v.name)")
        bound[key(v)] = inputs[v.name]
    end
    checks = RK.InputCheck[]
    for check in plan.checks
        # Preserve check order when one needs a computed length.
        if isempty(checks) && all(a -> !(a isa RK.Value) || haskey(bound, key(a)), check.args)
            check.f(map(a -> a isa RK.Value ? bound[key(a)] : a, check.args)...)
        else
            push!(checks, check)
        end
    end
    live = Set(v.id for v in RK._needed_have(plan.graph, plan, Set(keys(bound))))
    have = filter(v -> key(v) in live, plan.have)
    have, bound, checks
end

# The cell of a plate that is a FlatPPL function of its own (`whole_cells!`).
struct PlateCell{C}
    parent::C
    shared::IdDict{Term,Term}
    actual::Vector{String}
    ranges::IdDict{Term,Tuple{Int,Term}}
    scalars::Vector{String}
end

# The step of a scan outside a plate (`scan!`): what its names stand for around the scan, and
# the fields of its `ctx`, to which a range that all steps share is added (`step_range!`).
struct ScanStep{C}
    parent::C
    shared::IdDict{Term,Term}
    passed::Vector{Pair{String,Any}}
end

# What `emit` keeps while it writes the program `name`. One concrete type for
# every place, so that the emitter is compiled once and not again for a plate's
# cell, a history scan or a step of one.
Base.@kwdef struct Context
    name::String
    definitions::Vector{String} = String[]
    constants::Vector{Pair{String,Float64}} = Pair{String,Float64}[]
    active::Vector{Any} = Any[]
    indices::IdDict{Term,Vector{Int}} = IdDict{Term,Vector{Int}}()
    lengths::IdDict{Term,Vector{Int}} = IdDict{Term,Vector{Int}}()
    trajectories::IdDict{Term,Tuple{Term,Term}} = IdDict{Term,Tuple{Term,Term}}()
    offsets::IdDict{Term,Tuple{Function,Term,Term}} = IdDict{Term,Tuple{Function,Term,Term}}()
    values::IdDict{Term,Any} = IdDict{Term,Any}()
    emitted::Dict{Symbol,String} = Dict{Symbol,String}()
    # Checks use the names of the scope in which the operation runs. Only
    # scopes that pass their checks to the caller can translate a rejection.
    trial_checks::Union{Nothing,Vector{String}} = String[]
    trial_ports::Set{String} = Set{String}()
    layouts::IdDict{Term,CellLayout} = IdDict{Term,CellLayout}()
    literals::Bool = false
    # Whether a scan in a plate may need the rows of each cell's matrix.
    row_scans::Bool = false
    # Whether a plate is being written as one expression over its columns.
    columns::Bool = false
    # There, whether a cell's range of positions stopped that.
    positions::Union{Nothing,Base.RefValue{Bool}} = nothing
    # A counted recurrence needs to keep the cell boundaries in the plate.
    counted::Union{Nothing,Base.RefValue{Bool}} = nothing
    # Where the text is written: in a cell of a plate, in a scan's step, in a history scan
    # (`history_scan!`) or in its step (`history_step!`).
    cell::Union{Nothing,PlateCell{Context}} = nothing
    step::Union{Nothing,ScanStep{Context}} = nothing
    history::Union{Nothing,HistoryWindow} = nothing
    locals::Union{Nothing,Vector{Pair{Term,Term}}} = nothing
    # The dimensions of the known values: the lanes, then one per enclosing fold.
    depth::Int = 1
end
Base.haskey(ctx::Context, place::Symbol) = getfield(ctx, place) !== nothing
Base.merge(ctx::Context, changes::NamedTuple) = Context(; by_name(ctx)..., changes...)
# The number of fields as a `Val`: `ntuple(f, n)` calls `similar`, which
# CategoricalArrays extends, so loading it would discard the emitter's cached code.
by_name(x::T) where {T<:Union{Context,PlateCell}} =
    NamedTuple{fieldnames(T)}(ntuple(i -> getfield(x, i), Val(fieldcount(T))))
saved_state(x::Union{Context,PlateCell}) = saved_state(by_name(x))
restore!(x::Union{Context,PlateCell}, saved) = restore!(by_name(x), saved)

function emit(plan::RK.Plan, inputs, name; fixed=(), nonnegative=())
    occursin(r"^[A-Za-z][A-Za-z0-9_]*\z", name) || unsupported("invalid name $name")
    length(plan.want) == 1 || unsupported("expected one output")
    plan = expressible(plan)
    have, bound, checks = bind_inputs(plan, inputs)
    ctx::Context = Context(; name)      # typed: a closure below captures it
    for name in (fixed..., nonnegative...)
        any(v -> v.name === name, plan.have) || unsupported("$name is not an input")
    end
    has_text(x) = !(x isa Function || is_constant(x))
    exported = [_flatppl_input(inputs[v.name]) for v in have]
    names = Symbol[v.name for (v, x) in zip(have, exported) if has_text(x)]
    params = map(zip(have, exported)) do (v, x)
        param = bind_input!(ctx, "port$(something(findfirst(==(v.name), names), v.name))", inputs[v.name], x;
                            fixed=v.name in fixed)
        real = x isa Union{Float64,Vector{Float64}}
        if v.name in nonnegative
            real && all(>=(0), x) || unsupported("$(v.name) is not a real input that is never negative")
            nonnegative!(ctx, param)
        end
        v.name in fixed && !(real || param isa Union{Group,Tuple} || x isa Union{Int,Bool,AbstractVector{Bool},VecOrMat{Int}}) &&
            unsupported("$(v.name) is not a real number or vector, so it cannot be fixed")
        param
    end
    # An engine that reads a size such as J in a[1:J] from the data can
    # do so only if no function reads another field of that record.
    ctx = merge(ctx, (; literals=any(holds_integer, params)))
    result = only(body!(ctx, plan, params; inputs=bound, have, checks))
    result isa BlockColumn && (result = map_cells(cell_values!(ctx, result), false))
    if result isa CellSeries && result.fields === nothing
        result = Term("joinblocks($(result.code))", Float64, result.n * result.width)
    end
    dims = if result isa MatrixTerm || result isa DiscreteMatrix && result.values.element === Int
        (result.rows, result.cols)
    elseif result isa SelectedRows
        (result.rows, result.cols)
    elseif result isa CellValues && !result.mapped
        result.layout.padded && any(iszero, result.layout.lengths) &&
            unsupported("a result per entry cannot leave out an empty cell")
        (sum(result.layout.lengths),)
    elseif result isa Term && result.element in (Int, Float64)
        result.n === nothing ? () : (result.n,)
    else
        unsupported("expected one numeric result")
    end
    # FlatPPL has value bindings instead of zero-argument functions.
    formals = ["port$j" for j in eachindex(names)]
    lhs = isempty(formals) ? name : "$name($(join(formals, ", ")))"
    if !isempty(ctx.trial_checks)
        (result isa Term && result.element !== Float64 || result isa DiscreteMatrix) &&
            unsupported("a rejected trial needs a real result")
        select = isempty(dims) ? "ifelse" : "ifelse."
        result = "$select($(join(ctx.trial_checks, " && ")), $result, $NOT_A_NUMBER)"
    end
    push!(ctx.definitions, "$lhs = $result")
    text = join(Iterators.flatmap(share_parts, ctx.definitions), "\n")
    # An arm that the source rules out can leave a constant that nothing reads.
    read = Set(m.captures[1] for m in eachmatch(r"\bbound\.(\w+)", text))
    RK.FlatPPLSource(name, names, text, filter(c -> first(c) in read, ctx.constants), dims)
end

end # module _FlatPPL

using ._FlatPPL: _flatppl_function_call, _flatppl_valid_in_arm, _flatppl_elementwise, _flatppl_input

"""
    ReactiveKernels.flatppl_source(spec::KernelSpec, inputs; have, want, name=:kernel,
                                   fixed=(), nonnegative=())
    ReactiveKernels.flatppl_source(plan::Plan, inputs; name=:kernel, fixed=(), nonnegative=())

Translate one deterministic result to core FlatPPL. Supply a named tuple or
dictionary of example inputs keyed by HAVE names. Use `Float64` or `Int`
scalars, nonempty vectors or nonempty matrices of those types.
An integer matrix can supply a plate's indices or the positions in
`x[vec(idx)]`. Supply a scalar `Bool` for an eager `ifelse` flag, or a vector of
them for one flag per cell. An input whose type has one value, such as
`Val(:exp)`, selects a method and is not listed in `src.inputs`. For a
matrix product use a `Vector{Float64}` or a matrix. Bind again for
each new data set to check its shapes and one-based index ranges.
A row selection `tau[r, :]` returns a vector. When each plate cell
selects a row, the target returns a rectangular array with one row per
cell. Its `dims` gives the number of cells and the width of each row.
When a plan assembles these rows into a matrix, both declared sizes
must match at binding time.
`tau[:, k]` and `view(tau, :, k)` select a column with a scalar integer.
Julia helpers dispatch on a copy or a view respectively.
Gather positions with `tau[r, cols]` or `tau[rows, k]` in index order.
Use `reshape(v, rows, cols)` to read a real vector or packed view as
a matrix in column-major order. Both dimensions must be positive and
their product must equal the vector length at binding time. A colon in
place of one dimension takes the remaining length.
Broadcasts and elementwise plates combine matrices, vectors and scalars
over Julia's axes. A vector is one column and an axis of length one
repeats. `hcat` joins real vectors and matrices, and `vec` reads a matrix
in column-major order.

The result's `text` contains function definitions and, where it calls an error
function, a binding of FlatPPL's `special-functions` module. Reserve `name` and its
underscore prefix in the calling program. Declare each pair in `constants`
as a real field of the program's `bound` data record. If an input is a scalar
integer, such as `J` in `u[1:J]`, the text holds the constants itself and
`constants` is empty. `dims` gives the output
shape for this binding. Supply every HAVE input for the original checks.
Only inputs read by a recipe or result appear in `src.inputs`, in plan
order. Calling the result on a named tuple or dictionary of trusted
FlatPPL expressions formats the corresponding call, or the bare binding
name when no value inputs remain.
A Julia function supplied as an input is translated where the kernel calls
it and is not listed in `src.inputs`. The text then belongs to that function.
An input can also be a `NamedTuple`, a tuple or an immutable struct of the caller
or a package. It is one record of the program, and the kernel reads its fields.
The entries of a tuple or of a vector of structs are the fields `v1`, `v2` and so
on, read at literal positions. A field that is a size must be a dimension of the
program. `fixed` can name a record, for all its real numbers and vectors. A
package gives another form of its type with a method of
`ReactiveKernelsFlatPPL.translate_input`, and a graph for its function with
`register_source_provider!`.

For example, with inputs `(:x, :group)` in that order, the call
`src((group="bound.group", x="point.x"))` returns the expression
`"kernel(point.x, bound.group)"`.

A package can specialize `ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(f), args)`
for a function it owns. The call `f(x)` passes the original argument, which
can be a whole vector. A broadcast `f.(x)` over a real vector passes a scalar
term. For a logistic function, for example, set `x = only(args)` and return
`ReactiveKernelsFlatPPL.Operand("invlogit(\$x)", Float64)` for a `Float64` term
with `x.n === nothing`. ReactiveKernels checks the lengths and broadcasts the
helper. Return `nothing` to translate the selected Julia method from its source.
Check derivatives where the function saturates. A target that computes the
derivative from the rounded value of `invlogit(40.0)` can give zero where
Julia gives about `4.25e-18`.

The supported subset includes scalar arithmetic and helpers, prepared
calls with a retained plan, tuple fields at literal positions, plates
over a tuple of numbers or the rows or columns of a matrix, vector
broadcasts, sums, real vector `cumsum`, gathers and slices, `fill`, real matrix
products and transposes, `logsumexp(m; dims = 1)` or `dims = 2`, elementwise plates and scans over equally long sequences.
For a shared integer vector `n`, a plate over `1:length(n)` can compute
`prod(n[1:j-1])`, starting with 1. Use `div` and `%` for integer quotients and
remainders. A plate can read `z[:, b]` at each column index `b`.
Stack its equal-length real vectors with `stack(v; dims=1)` for rows
or `stack(v; dims=2)` for columns.
A helper can allocate `v = Vector{Float64}(undef, n)` and fill it in
`for i in 1:n`. Each arm must write `v[i]` once. It may read an earlier
entry under a guard, or fold a scalar over a second range starting at one.
The translator maps independent entries and uses a scan for earlier reads.
A scalar scan returns its new state. A scan carrying several named
`Float64` fields can output a
new field or a named tuple of new fields for a plate to select from.
The output can also be a real number that the state does not hold. A scan
outside a plate can carry real vectors, whose lengths no step changes, and
iterate the rows or columns of a matrix.
A plate can run a scan per cell with scalar seeds and a common nonempty
step axis. A later plate can read each cell's trajectory. When the result
is a vector of real paths, FlatPPL concatenates them in cell order.
Shared scalar and vector captures stay available to each step.
For a real scalar carry returned at each step, a plate over the cells
in order can use `2:counts[i]` with a bound integer vector. Load the
counts as data. Each cell starts with its own seed and may take zero
steps. Emit again for changed counts to check each cell's reads.
A standalone scan with `history=past` accepts a nonempty `Float64` vector
prefix, a scalar carry and one real output. Use a one-based step index
and a lag within the prefix, or sum weighted lags over available outputs.
Any other position must be proven to lie in the prefix or an earlier output.
Nested calls retain their argument type checks.
For a per-cell sum or length, pass a vector of real vectors and bind the record from
`ReactiveKernels.flatppl_segments`. A cell may apply pointwise operations
to its vectors, shared scalars and one scalar per cell, and join them with
`vcat`. A per-cell sum leaves out empty cells. A result per entry and a
`vcat` need an entry in every cell. Integer vectors such as counts work
alike in these operations and in a plate over the rows of a cell. A dotted call can
return one small vector per row, such as `vcat.(1 .- w, w)`, for a plate to take one
per cell. An inner plate can step through its cell's vector `v` over `1:length(v)`
or `2:length(v)`, and `v[2:length(v)]` takes the entries of such a range. Whole
vectors can be taken in another order, `c[i]`, each of
them once, and joined with `vcat(c, d)`. For example, `vcat(vcat.(a), d)`
puts each real number in `a` in its own vector before the vectors of `d`. For a plate
of local gathers from packed vector blocks, bind the integer index
column with `flatppl_segments` too. Every index cell must be nonempty.
A vector result from each such cell is concatenated in cell order.
Inlined child calls retain their local bindings. Scalar guards such as
`x <= 0 ? -Inf : log(x)` can select between real arithmetic expressions.
RK protects inputs to the unused calculation before evaluating it. An arm
can read an array when the bound integers prove its position wherever the
arm can be selected.
An arm can call another kernel or a Julia helper, which is inlined with
its argument type checks, or assign local names before its value. Code after
an `if` statement can read a local that both arms assigned. An arm of a
scalar condition can reduce a whole vector.
A derivative rule translates as the calculation it differentiates. With
SpecialFunctions loaded, so do `erf`, `erfc`, `erfcx`, `logerfc`, and
`loggamma` and `logbeta`, which answer NaN for a negative argument.
`rk_try_cholesky_lower` and `rk_try_triangular_solve` translate with their flag.
For a covariance that depends on a trial value, including in a plate,
`rk_cholesky_lower(K, ReactiveKernels.FactorizationFailure("no factor"))`
reads the lower triangle. Failure in any cell makes the entire real result
NaN. The one-argument form, other exceptions and a fixed covariance are
refused.
A helper that branches on `isa`, `typeof` or `<:` keeps only the arm that
the types of the bound inputs select. It can take any number of arguments,
define a function that captures numbers and constants, and share one of them
between the calls of a dotted call with `Ref`.
A check that throws holds or fails during translation if bound integers and
flags decide it. A check that reads a real is refused, because FlatPPL has no
exceptions. List a real input in `fixed` when its value is data. Checks then
read that value, and the text belongs to it. A parameter check of
DistributionKernels that makes a sampler reject the trial point answers NaN
instead. RK must see that the parameter is never a negative number, as with
`exp(x)`, since Julia stops with an error there. List a real input in
`nonnegative` if the caller guarantees this for it.
Supply valid arguments on the selected path. An arm can read an array and call
an elementwise function such as `loggamma`. A call that a package translates
with `translate_call` is refused in an arm, unless the package also
defines `ReactiveKernelsFlatPPL.valid_in_arm(ctx, ::typeof(f)) = true`. The
translation then receives 1 for every number where the arm is not selected, so
its value and its derivatives must be finite there. The parameter check above
and `logsumexp` are declared so. Scans other than the counted cell
scans above require a nonempty sequence.
The caller supplies data, distributions and queries.
"""
flatppl_source

function Emission.emission(::FlatPPLTarget, ::typeof(flatppl_source), spec::KernelSpec, inputs; have=_KERNEL_DEFAULT_BOUNDARY,
                        want=_KERNEL_DEFAULT_BOUNDARY, name=:kernel, fixed=(), nonnegative=())
    p = want === _KERNEL_DEFAULT_BOUNDARY ? plan(spec; have) :
        plan(spec; have, want=_kernel_want_leaves(want))
    flatppl_source(p, inputs; name, fixed, nonnegative)
end
Emission.emission(::FlatPPLTarget, ::typeof(flatppl_source), p::Plan, inputs; name=:kernel, fixed=(), nonnegative=()) =
    Emission.in_latest_world(() -> _FlatPPL.emit(p, inputs, String(name); fixed, nonnegative), FlatPPLSource)
