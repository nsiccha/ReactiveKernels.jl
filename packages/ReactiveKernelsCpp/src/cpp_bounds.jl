# A loop-wide proof is permission to omit an access's bounds comparison, not
# permission to move its error. If the proof fails, the original checked access
# runs at the original point (including behind breaks and lazy branches).
# Only integer arithmetic and stable dense-vector headers enter a proof. No
# element read, source call, allocation or error is evaluated speculatively.
struct _CppLoopBounds
    locals::Dict{Symbol,Any}
    iterator::Symbol
    iteration::_CppValue
    interval::String
    body::Any
    names::Dict{String,String}
    lines::Vector{String}
end

# A loop over one of these stays between its ends.
_cpp_bounds_range(T) = T <: AbstractUnitRange{Int64} || T === _CppStepRange

function _cpp_bounds_loop!(child, parent, symbol, iteration, T, sequence, body)
    _cpp_is_portable(child) && _cpp_bounds_range(T) || return
    _cpp_assigns(body, symbol) && return
    push!(child.bounds, _CppLoopBounds(copy(parent.locals),
        symbol, iteration, T === _CppStepRange ? "rk_cpp::index_span($sequence)" :
            "rk_cpp::index_interval{$sequence.first, $sequence.last, $sequence.first <= $sequence.last}", body, Dict{String,String}(), String[]))
end

function _cpp_bounds_lines(child, parent)
    length(child.bounds) > length(parent.bounds) ? last(child.bounds).lines : String[]
end

function _cpp_bounds_local(loop, ctx, symbol)
    symbol isa Symbol || return nothing
    _cpp_assigns(loop.body, symbol) && return nothing
    before = get(loop.locals, symbol, nothing)
    now = get(ctx.locals, symbol, nothing)
    before isa _CppValue && now isa _CppValue || return nothing
    before.T === now.T && before.code == now.code || return nothing
    # A header or scalar local is safe to inspect. A deferred expression might
    # allocate, fail, read mutable contents, or call user code: leave it alone.
    occursin(r"^[A-Za-z_][A-Za-z_0-9]*$", before.code) || return nothing
    before
end

# The function a call's head names outside the body, respecting local shadowing.
function _cpp_global_operation(ctx, op)
    if op isa GlobalRef
        isdefined(op.mod, op.name) ? getglobal(op.mod, op.name) : nothing
    elseif op isa Symbol && !haskey(ctx.locals, op) &&
            !(ctx.captures !== nothing && hasproperty(ctx.captures, op)) && isdefined(ctx.source_module, op)
        getglobal(ctx.source_module, op)
    else
        nothing
    end
end

_cpp_bounds_vector(value) = value isa _CppValue &&
    value.T <: AbstractVector && !(value.T <: AbstractRange)

function _cpp_bounds_interval(loop, ctx, ex, array)
    if ex isa Int64
        return "rk_cpp::index_point($(_cpp_literal(ctx, ex).code))"
    elseif ex isa Symbol
        ex === :begin && return "rk_cpp::index_point(int64_t(1))"
        ex === :end && return "rk_cpp::index_point($(array.code).n)"
        if ex === loop.iterator
            now = get(ctx.locals, ex, nothing)
            now isa _CppValue && now.T === Int64 && now.code == loop.iteration.code || return nothing
            return loop.interval
        end
        value = _cpp_bounds_local(loop, ctx, ex)
        value isa _CppValue && value.T === Int64 || return nothing
        return "rk_cpp::index_point($(value.code))"
    end
    ex isa Expr && ex.head === :call || return nothing
    f = _cpp_global_operation(ctx, ex.args[1])
    if f in (length, lastindex) && length(ex.args) == 2
        value = _cpp_bounds_local(loop, ctx, ex.args[2])
        _cpp_bounds_vector(value) || return nothing
        return "rk_cpp::index_point($(value.code).n)"
    end
    f in (+, -, *, min, max) || return nothing
    args = [_cpp_bounds_interval(loop, ctx, x, array) for x in ex.args[2:end]]
    any(isnothing, args) && return nothing
    isempty(args) && return nothing
    if f === (-) && length(args) == 1
        return "rk_cpp::index_sub(rk_cpp::index_point(int64_t(0)), $(only(args)))"
    end
    f === (-) && length(args) != 2 && return nothing
    helper = f === (+) ? "add" : f === (-) ? "sub" : f === (*) ? "mul" : f === min ? "min" : "max"
    foldl((a, b) -> "rk_cpp::index_$helper($a, $b)", args)
end

function _cpp_bounds_proof!(ctx, array, symbol, index)
    _cpp_is_portable(ctx) && _cpp_bounds_vector(array) || return nothing
    for loop in Iterators.reverse(ctx.bounds)
        stable = _cpp_bounds_local(loop, ctx, symbol)
        stable isa _CppValue && stable.code == array.code || continue
        interval = _cpp_bounds_interval(loop, ctx, index, array)
        interval === nothing && continue
        expression = "rk_cpp::index_fits($interval, $(array.code).n)"
        return get!(loop.names, expression) do
            name = _cpp_name!(ctx, :bounds_proved)
            push!(loop.lines, "const bool $name = $expression;")
            name
        end
    end
    nothing
end

# Give the backend two compile-time cases of one source body. A true proof
# removes comparisons from the hot loop even when LLVM declines to unswitch a
# runtime Boolean. The false case keeps all original access checks. Version
# only the innermost eligible loop: nesting these templates would multiply
# instantiations with loop depth. Authored returns keep their original scope.
_cpp_bounds_returns(ex) = ex isa Expr && (ex.head === :return || any(_cpp_bounds_returns, ex.args))
function _cpp_bounds_version!(ctx, start, proof, body)
    proof === nothing && return
    isempty(proof.names) && return
    _cpp_bounds_returns(body) && return
    lines = ctx.lines[(start + 1):end]
    any(line -> occursin("auto rk_bounds_loop", line), lines) && return
    loop = _cpp_name!(ctx, :bounds_loop)
    tag = _cpp_name!(ctx, :bounds_tag)
    names = sort!(collect(values(proof.names)))
    replacements = Dict(name => "decltype($tag)::value" for name in names)
    resize!(ctx.lines, start)
    push!(ctx.lines, "auto $loop = [&](rk_cpp::context& rk_context, auto $tag) RK_CPP_INLINE_LAMBDA -> void {")
    # Nested expression lambdas have already substituted their own error
    # returns. The remaining placeholder leaves this loop's new void lambda.
    append!(ctx.lines, ("  " * replace(_cpp_rename_identifiers(line, replacements),
        "return __RK_CPP_ERROR_RETURN__;" => "return;") for line in lines))
    push!(ctx.lines, "};")
    _cpp_line!(ctx, "if (" * join(names, " && ") * ") {")
    _cpp_line!(ctx, "  $loop(rk_context, std::true_type{});")
    _cpp_line!(ctx, "} else {")
    _cpp_line!(ctx, "  $loop(rk_context, std::false_type{});")
    _cpp_line!(ctx, "}")
    nothing
end
