# Reading a prepared program: which operations it calls, and at which loop
# depth. For the tests that pin where a plate takes the reciprocal of a log
# scale and where it decides whether that reciprocal is representable.
module PreparedProgramCalls

using ReactiveKernels
import ReactiveKernels as RK
import ReactiveKernelsDistributionKernels.DistributionKernelSources as Laws

export calls_of, decides_representable, exponential_calls, reciprocals, representable_names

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

# The parts of an expression the readers below report on. When the declared
# types of a cell's checked arguments are not proven before the program runs,
# the lowering keeps two copies of the plate's loop (RK 0.1.448):
# `if guard; fast; else; checked; end`, with `guard` the test that every
# checked argument has a concrete type its declaration admits. The checked
# copy runs for arguments of any other type and evaluates each cell whole,
# its checks first, so its rows share nothing. The readers describe the
# program for arguments of the declared types: of such an `if` they read the
# guard and the first copy.
#
# A call ahead of a plate's loop that keeps the first cell's order before the
# shared work hoisted above it (`RK._plate_first_cell_call`, RK 0.2.63) takes
# that work and the first cell's statements as programs. It runs them only
# where Julia no longer proves the work pure and nonthrowing for the methods it
# compiles the plate with; statements the plate does run ahead of its loop
# stand outside the call. The readers read only the values the call passes.
function read_parts(ex::Expr)
    ex.head === :call && RK._plate_first_cell_call(first(ex.args)) && return ex.args[4:end]
    ex.head === :if && length(ex.args) == 3 && type_guard(ex.args[1]) ?
        ex.args[1:2] : ex.args
end
type_guard(ex) = ex isa Expr && (
    (ex.head === :&& && all(type_guard, ex.args)) ||
    (ex.head === :call && length(ex.args) >= 2 &&
     RK._rw_resolve(first(ex.args), RK) in (isconcretetype, <:)))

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
        foreach(a -> visit(a, depth + (ex.head in (:for, :while))), read_parts(ex))
    end
    visit(code_expr(prepared), 0)
    found
end

# What a prepared program calls an exponential: the kernel's own, the
# library's, and the call a plate makes for an exponential that stands before
# its rows when those rows run one at a time (`RK._plate_invariant_exp`).
const EXPONENTIALS = (exp, RK._native_exp, RK._plate_invariant_exp)

# Exponentials in a prepared program as (loop depth, number of arguments).
exponential_calls(prepared) = reduce(vcat, (calls_of(f, prepared) for f in EXPONENTIALS))

# Whether an expression is the test of a log coordinate: a call of
# `_representable_log_scale`, or the comparison that function's recorded body
# makes, `abs(c) <= _log_max_float()`. A non-allocating program evaluates a
# recorded function by its body (`RK._decompose_traceable`), and the limit in
# it the same way, as `log(floatmax(Float64))`. The limit is evaluated here and
# has to be the test's own: the formula of the tails
# (`_standardized_logscale`) compares the same `abs(c)` with twice it.
function coordinate_test(ex, operation)
    ex isa Expr && ex.head === :call || return false
    f = operation(first(ex.args))
    f === Laws._representable_log_scale && return true
    f === (<=) && length(ex.args) == 3 || return false
    magnitude, limit = ex.args[2], ex.args[3]
    magnitude isa Expr && magnitude.head === :call && length(magnitude.args) == 2 &&
        operation(first(magnitude.args)) === abs &&
        limit_value(limit, operation) === Laws._LOG_MAX_FLOAT
end

# The value of a limit written as a number, a global, or a call of the
# functions `_log_max_float` is made of; `nothing` for any other expression.
function limit_value(ex, operation)
    ex isa Union{Real,Type} && return ex
    ex isa GlobalRef && return limit_value(RK._rw_resolve(ex, RK), operation)
    ex isa Expr && ex.head === :call || return nothing
    f = operation(first(ex.args))
    f in (log, floatmax, Laws._log_max_float) || return nothing
    arguments = [limit_value(a, operation) for a in ex.args[2:end]]
    any(isnothing, arguments) ? nothing : f(arguments...)
end

# The names a prepared program gives the test of a log coordinate: a local
# assigned the test (the value the laws name, `_representable_link`'s and
# `representable` in Gamma's helper kernel), a name bound to such a local,
# and the parameter of a plate's program that receives one.
function representable_names(prepared)
    operation = operations(prepared)
    names = Set{Any}()
    tail(ex) = ex isa Expr && ex.head in (:let, :block) && !isempty(ex.args) ?
        tail(last(filter(a -> !(a isa LineNumberNode), ex.args))) : ex
    # An inlined call's result passes through `identity` on its way to the
    # name the law gives it (the check of the call, RK 0.1.443): the value
    # keeps being the test's.
    passed(ex) = ex isa Expr && ex.head === :call && length(ex.args) == 2 &&
        operation(first(ex.args)) === identity && ex.args[2] in names
    named(ex) = (value = tail(ex);
        coordinate_test(value, operation) || value in names || passed(value))
    changed = true
    function visit(ex)
        ex isa RK._PlateProgram && return visit(ex.ast)
        ex isa Expr || return
        ex.head in (:quote, :inert, :meta, :line) && return
        if ex.head === :(=) && length(ex.args) == 2 && ex.args[1] isa Symbol &&
                !(ex.args[1] in names) && named(ex.args[2])
            push!(names, ex.args[1])
            changed = true
        elseif ex.head === :call && first(ex.args) isa RK._PlateProgram
            for (parameter, argument) in zip(first(first(ex.args).ast.args).args, ex.args[2:end])
                argument in names && !(parameter in names) || continue
                push!(names, parameter)
                changed = true
            end
        end
        foreach(visit, ex.args)
    end
    while changed
        changed = false
        visit(code_expr(prepared))
    end
    names
end

# The loop depths at which a prepared program takes the reciprocal a density
# from a log coordinate multiplies by: the exponential of the coordinate under
# its own test, `exp(ifelse(representable, -c, 0.0))` with `representable` the
# value the law names for `_representable_log_scale(c)`, as `_reciprocal_link`
# and Gamma's rate state it (with `c` for `-c` there).
function reciprocals(prepared)
    operation = operations(prepared)
    names = representable_names(prepared)
    found = Int[]
    guarded(ex) = ex isa Expr && ex.head === :call && length(ex.args) == 4 &&
        operation(first(ex.args)) === ifelse && ex.args[4] == 0.0 && ex.args[2] in names
    function visit(ex, depth)
        ex isa RK._PlateProgram && return visit(ex.ast, depth)
        ex isa Expr || return
        ex.head in (:quote, :inert, :meta, :line) && return
        ex.head === :call && length(ex.args) == 2 &&
            operation(first(ex.args)) in EXPONENTIALS && guarded(ex.args[2]) &&
            push!(found, depth)
        foreach(a -> visit(a, depth + (ex.head in (:for, :while))), read_parts(ex))
    end
    visit(code_expr(prepared), 0)
    found
end

# The loop depths at which a prepared program decides whether the reciprocal
# of its log scale is representable: by the test itself (`coordinate_test`),
# written in a cell, or through the condition a selection of the law keeps
# (`getfield(selection, :condition)(log_scale)`).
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
            if coordinate_test(ex, operation)
                push!(found, depth)
            elseif callee isa Expr && callee.head === :call && length(callee.args) == 3 &&
                    callee.args[3] == QuoteNode(:condition)
                selection = operation(callee.args[2])
                selection !== nothing && hasfield(typeof(selection), :condition) &&
                    length(ex.args) == 2 && representable(getfield(selection, :condition)) &&
                    push!(found, depth)
            end
        end
        foreach(a -> visit(a, depth + (ex.head in (:for, :while))), read_parts(ex))
    end
    visit(code_expr(prepared), 0)
    found
end

end
