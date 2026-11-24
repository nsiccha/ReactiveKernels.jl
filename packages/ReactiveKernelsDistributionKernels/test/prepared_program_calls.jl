# Reading a prepared program: which operations it calls, and at which loop
# depth. For the tests that pin where a plate takes the reciprocal of a log
# scale and where it decides whether that reciprocal is representable.
module PreparedProgramCalls

using ReactiveKernels
import ReactiveKernels as RK
import ReactiveKernelsDistributionKernels.DistributionKernelSources as Laws

export calls_of, decides_representable, exponential_calls, reciprocals

# What a prepared program calls its operations: a plate's program is one
# function applied to the kernel's inputs and to entries of the prepared
# kernel's table of operations, so a parameter of that function names an entry.
function operations(prepared)
    named = Dict{Any,Any}()
    entry(a) = a isa Expr && a.head === :ref && first(a.args) === :__callables__ ?
        prepared.callables[a.args[2]] : nothing
    function visit(ex)
        ex isa RK._PlateProgram && return visit(ex.ast)
        ex isa Expr || return
        ex.head in (:quote, :inert, :meta, :line) && return
        if ex.head === :call && first(ex.args) isa RK._PlateProgram
            for (parameter, argument) in zip(first(first(ex.args).ast.args).args, ex.args[2:end])
                entry(argument) === nothing || (named[parameter] = entry(argument))
            end
        end
        foreach(visit, ex.args)
    end
    visit(code_expr(prepared))
    callee -> something(entry(callee), get(named, callee, nothing), RK._rw_resolve(callee, RK), Some(nothing))
end

# Calls of `f` in a prepared program, written by name or made through its
# table of operations, as (loop depth, number of arguments).
function calls_of(f, prepared)
    operation = operations(prepared)
    found = Tuple{Int,Int}[]
    function visit(ex, depth)
        ex isa RK._PlateProgram && return visit(ex.ast, depth)
        ex isa Expr || return
        ex.head in (:quote, :inert, :meta, :line) && return
        ex.head === :call && operation(first(ex.args)) === f &&
            push!(found, (depth, length(ex.args) - 1))
        foreach(a -> visit(a, depth + (ex.head in (:for, :while))), ex.args)
    end
    visit(code_expr(prepared), 0)
    found
end

# Exponentials in a prepared program, the kernel's own and the library's, as
# (loop depth, number of arguments).
exponential_calls(prepared) = vcat(calls_of(exp, prepared), calls_of(RK._native_exp, prepared))

# The loop depths at which a prepared program takes the reciprocal a density
# from a log coordinate multiplies by: the exponential of the coordinate under
# its own test, `exp(ifelse(_representable_log_scale(c), -c, 0.0))`, as
# `_reciprocal_link` and Gamma's rate state it (with `c` for `-c` there).
function reciprocals(prepared)
    operation = operations(prepared)
    found = Int[]
    guarded(ex) = ex isa Expr && ex.head === :call && length(ex.args) == 4 &&
        operation(first(ex.args)) === ifelse && ex.args[4] == 0.0 &&
        ex.args[2] isa Expr && ex.args[2].head === :call && length(ex.args[2].args) == 2 &&
        operation(first(ex.args[2].args)) === Laws._representable_log_scale
    function visit(ex, depth)
        ex isa RK._PlateProgram && return visit(ex.ast, depth)
        ex isa Expr || return
        ex.head in (:quote, :inert, :meta, :line) && return
        ex.head === :call && length(ex.args) == 2 &&
            operation(first(ex.args)) in (exp, RK._native_exp) && guarded(ex.args[2]) &&
            push!(found, depth)
        foreach(a -> visit(a, depth + (ex.head in (:for, :while))), ex.args)
    end
    visit(code_expr(prepared), 0)
    found
end

# The loop depths at which a prepared program decides whether the reciprocal
# of its log scale is representable: by the test itself, written in a cell, or
# through the condition a selection of the law keeps (`getfield(selection,
# :condition)(log_scale)`).
function decides_representable(prepared)
    operation = operations(prepared)
    found = Int[]
    edge = Laws._LOG_MAX_FLOAT
    representable(condition) = applicable(condition, 0.0) &&
        all(t -> condition(t) === Laws._representable_log_scale(t),
            (0.0, edge, -edge, prevfloat(edge), nextfloat(edge), -nextfloat(edge), Inf, -Inf))
    function visit(ex, depth)
        ex isa RK._PlateProgram && return visit(ex.ast, depth)
        ex isa Expr || return
        ex.head in (:quote, :inert, :meta, :line) && return
        if ex.head === :call
            callee = first(ex.args)
            if operation(callee) === Laws._representable_log_scale
                push!(found, depth)
            elseif callee isa Expr && callee.head === :call && length(callee.args) == 3 &&
                    callee.args[3] == QuoteNode(:condition)
                selection = operation(callee.args[2])
                selection !== nothing && hasfield(typeof(selection), :condition) &&
                    length(ex.args) == 2 && representable(getfield(selection, :condition)) &&
                    push!(found, depth)
            end
        end
        foreach(a -> visit(a, depth + (ex.head in (:for, :while))), ex.args)
    end
    visit(code_expr(prepared), 0)
    found
end

end
