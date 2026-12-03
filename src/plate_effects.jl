# Shared operands do not establish that a condition is invariant: a predicate
# can observe mutable state, throw, or select a different method on a later call.
# Query Julia for the actual compiled signature and world, without executing the
# condition. The generated answer keeps inference dependencies so later method
# definitions invalidate it, just as they invalidate an ordinary caller.

# Effects of the one method the concrete `signature` selects in `world`, with
# its method instance and the worlds the lookup holds for; `nothing` where
# that is not established.
function _plate_condition_effects(@nospecialize(signature::Type), world::UInt)
    all(isconcretetype, signature.parameters) || return nothing
    interp = Core.Compiler.NativeInterpreter(world)
    found = Core.Compiler.findall(signature, Core.Compiler.method_table(interp))
    (found === nothing || found === missing) && return nothing
    lookup = VERSION < v"1.11" ? found.matches : found
    (length(lookup.matches) == 1 && !lookup.ambig) || return nothing
    match = only(lookup.matches)::Core.MethodMatch
    match.fully_covers || return nothing
    frame = Core.Compiler.typeinf_frame(interp, match.method, match.spec_types,
                                        match.sparams, true)
    frame === nothing && return nothing
    (; effects = frame.ipo_effects, method = Core.Compiler.specialize_method(match),
       worlds = Core.Compiler.WorldRange(
           max(lookup.valid_worlds.min_world, frame.valid_worlds.min_world),
           min(lookup.valid_worlds.max_world, frame.valid_worlds.max_world)),
       return_type = Core.Compiler.widenconst(frame.result.result),
       edges = frame.src.edges)
end

function _plate_effects_answer(world, names, findings, answer)
    lambda = Expr(:lambda, Any[Symbol("#self#"), names...],
        Expr(Symbol("scope-block"), Expr(:block, Expr(:return, answer))))
    code = @static if VERSION >= v"1.13.0-DEV"
        Meta.lower(@__MODULE__, lambda)::Core.CodeInfo
    else
        ccall(:jl_expand, Any, (Any, Any), lambda, @__MODULE__)::Core.CodeInfo
    end
    if any(isnothing, findings)
        # Nothing to hang an edge on: the answer holds for this world only.
        code.min_world = world
        code.max_world = world
    else
        code.edges = Any[]
        # Newer compilers can infer without caching this method instance.
        # Preserve its direct dependencies as well as the method edge.
        for found in findings
            push!(code.edges, found.method)
            found.edges === nothing || append!(code.edges, found.edges)
        end
        code.min_world = maximum(found.worlds.min_world for found in findings)
        code.max_world = minimum(found.worlds.max_world for found in findings)
    end
    code
end

function _plate_condition_movable_generator(world::UInt, source, self, f, args)
    @nospecialize
    found = _plate_condition_effects(Tuple{f, args...}, world)
    # Bool also proves that the enclosing `if` cannot itself throw before the
    # first cell's preceding statements (an integer-valued condition can).
    movable = found !== nothing && found.return_type <: Bool &&
        Core.Compiler.is_foldable(found.effects) && Core.Compiler.is_nothrow(found.effects)
    _plate_effects_answer(world, (:f,:args), (found,), movable)
end

# When the branch is the first recipe, these are the only cell operations
# before its condition. Query their effects without performing the reads.
# As in the cell loop, indices are in bounds in this nonempty domain.
@inline _plate_first_reads(::Tuple{}, index) = nothing
@inline function _plate_first_reads(arguments::Tuple, index)
    @inbounds _plate_read(first(arguments), index)
    _plate_first_reads(Base.tail(arguments), index)
end
@inline _plate_first_input_reads(arguments, axes) =
    _plate_first_reads(arguments, first(CartesianIndices(axes)))

function _plate_condition_at_entry_generator(world::UInt, source, self, f, reads, axes, args)
    @nospecialize
    found = _plate_condition_effects(Tuple{f,args...},world)
    prefix = _plate_condition_effects(Tuple{typeof(_plate_first_input_reads),reads,axes},world)
    movable = found !== nothing && prefix !== nothing &&
        found.return_type <: Bool && Core.Compiler.is_foldable(found.effects) &&
        Core.Compiler.is_effect_free(prefix.effects) &&
        Core.Compiler.is_nothrow(prefix.effects) &&
        Core.Compiler.is_terminates(prefix.effects)
    _plate_effects_answer(world, (:f,:reads,:axes,:args), (found,prefix), movable)
end

# Install compiler generator metadata without evaluating generated source.
macro _plate_effects_query(generator, definition)
    pushfirst!(definition.args[2].args,
        Expr(:meta, :generated_only),
        Expr(:meta, :generated, getfield(__module__, generator)))
    esc(definition)
end
@_plate_effects_query _plate_condition_movable_generator function _plate_condition_movable(f, args...) end
@_plate_effects_query _plate_condition_at_entry_generator function _plate_condition_at_entry_movable(f, reads, axes, args...) end
