# What this package reads of ReactiveKernels' core that has no declared name
# yet. Everything private is reached from this file only. The code generators
# need the same view of a recipe, and it is being declared for them as
# `ReactiveKernels.Emission.operation_body`; these functions then call that.

const RK = ReactiveKernels
using ReactiveKernels.ProceduresDevice: DeviceArray, WRONG_SHAPE, allocate, fail!

# In the form that runs on a GPU nothing throws: the call gets a number that
# says what went wrong. Arrays there have no transposed product of their own.
@inline sizes_differ(x::DeviceArray, y) = fail!(x.arena, WRONG_SHAPE)
@inline sizes_differ(x, y::DeviceArray) = fail!(y.arena, WRONG_SHAPE)
@inline sizes_differ(x::DeviceArray, y::DeviceArray) = fail!(x.arena, WRONG_SHAPE)
@inline function transposed_times(A::DeviceArray{T,2}, c::DeviceArray{S,1}) where {T,S}
    R = Base.promote_op(+, Base.promote_op(*, T, S), Base.promote_op(*, T, S))
    rows, columns = size(A)
    rows == length(c) || (fail!(A.arena, WRONG_SHAPE); return allocate(A.arena, R, (0,)))
    out = allocate(A.arena, R, (columns,))
    for j in 1:length(out)
        total = zero(R)
        for i in 1:rows
            total += A[i, j] * c[i]
        end
        out[j] = total
    end
    out
end

"""
    recipe_statement(recipe) -> (; source, names, module_, captures) or nothing

What the author wrote for `recipe`: the expression, the names it reads the
recipe's inputs by, the module its other names belong to, and the values it
closed over. `nothing` for an operation without a source, which can only be
called.
"""
function recipe_statement(r::Recipe)
    op = r.op
    op isa RK._KernelSourceOp && recipe_kind(r) === :ordinary || return nothing
    r.source isa RK._NoKernelSource && return nothing
    mod = RK._kernel_endpoint_source_module(op)
    mod isa Module || return nothing
    # A part of a split source runs less than its record says.
    getfield(op, :f) isa RK._KernelSplitApply && return nothing
    record = RK._source_record(getfield(op, :f))
    record isa RK._KernelSource || return nothing
    (; source = r.source, names = RK._recipe_source_names(r), module_ = mod,
       captures = RK._source_captures(record))
end

"The function that makes a named tuple with these names from its values."
record_of(names::Tuple) = RK._KernelRecord{names}()
"The names of the results that a graph packs into one value, `nothing` for a plain tuple, `missing` for another function."
packed_names(f) = missing
packed_names(::typeof(RK._kernel_tuple_pack)) = nothing
packed_names(f::RK._KernelRecord) = collect(RK._record_names(f))
"Which element of a tuple the function `f` reads, as `a, b = t` does, or `nothing`."
destructured_element(f) = f === RK._kernel_destructure_first ? 1 : nothing
destructured_element(::RK._KernelDestructureElement{K}) where {K} = K

"""
    scan_parts(recipe) -> (; plan, have, want, each, shared, includes_init, history)

A scan as its step sees it. The step's inputs `have` are the carried value, one
entry of each sequence and the shared values, in this order; `each` and `shared`
say which inputs of `recipe` these come from. The step's results `want` are the
next carried value and the output.
"""
function scan_parts(r::Recipe)
    op = r.op::RK._AuthoredScanOp
    plan, whole = op.kernel.plan, typeof(op).parameters[2]
    history = RK._scan_has_history(op)
    others = 2:length(r.inputs)-history
    (; plan, have = [canon_id(plan.graph, v.id) for v in plan.have], want = [canon_id(plan.graph, v.id) for v in plan.want],
       each = [i for i in others if !(i in whole)], shared = [i for i in others if i in whole],
       includes_init = RK._scan_includes_init(op), history)
end

"""
    scalar_partials(f, result, args) -> Vector or nothing

The derivative of `result = f(args...)`, all numbers, in each argument, as
expressions over the names of the result and the arguments; `nothing` where an
argument has none. It is the table of the generated plate reverse, with DiffRules
behind it, so that ReactiveKernels has one table.
"""
function scalar_partials(f, result::Symbol, args::Vector{Any})
    # The table's `signbit` has no JavaScript.
    f === abs && return Any[:(ifelse($(only(args)) < 0, -1, 1))]
    try
        partials = RK._pr_partials(f, result, args)
        # The table's is `NaN` for every power of 0.
        f === (^) && args[2] isa Symbol && (partials[2] = :($by_exponent($(args[1]), $(args[2]), $result)))
        partials
    catch e
        e isa RK._PRIneligible || rethrow()
        nothing
    end
end
