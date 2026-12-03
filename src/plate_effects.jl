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

function _plate_condition_movable_generator(world::UInt, source, self, f, args)
    @nospecialize
    found = _plate_condition_effects(Tuple{f, args...}, world)
    # Bool also proves that the enclosing `if` cannot itself throw before the
    # first cell's preceding statements (an integer-valued condition can).
    movable = found !== nothing && found.return_type <: Bool &&
        Core.Compiler.is_foldable(found.effects) && Core.Compiler.is_nothrow(found.effects)
    lambda = Expr(:lambda, Any[Symbol("#self#"), :f, :args],
        Expr(Symbol("scope-block"), Expr(:block, Expr(:return, movable))))
    code = @static if VERSION >= v"1.13.0-DEV"
        Meta.lower(@__MODULE__, lambda)::Core.CodeInfo
    else
        ccall(:jl_expand, Any, (Any, Any), lambda, @__MODULE__)::Core.CodeInfo
    end
    if found === nothing
        # Nothing to hang an edge on: the answer holds for this world only.
        code.min_world = world
        code.max_world = world
    else
        code.edges = Any[found.method]
        # Newer compilers can infer without caching this method instance.
        # Preserve its direct dependencies as well as the method edge.
        found.edges === nothing || append!(code.edges, found.edges)
        code.min_world = found.worlds.min_world
        code.max_world = found.worlds.max_world
    end
    code
end

# Install compiler generator metadata without evaluating generated source.
macro _plate_effects_query(definition)
    pushfirst!(definition.args[2].args,
        Expr(:meta, :generated_only),
        Expr(:meta, :generated, _plate_condition_movable_generator))
    esc(definition)
end
@_plate_effects_query function _plate_condition_movable(f, args...) end
