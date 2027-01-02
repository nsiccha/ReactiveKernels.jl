# Shared operands do not establish that a condition is invariant: a predicate
# can observe mutable state, throw, or select a different method on a later call.
# Query Julia for the actual compiled signature and world, without executing the
# condition. The generated answer keeps inference dependencies so later method
# definitions invalidate it, just as they invalidate an ordinary caller.

# `f(args...)` for a function `f` of Julia's compiler, run as Julia itself runs
# its compiler: in the world that code was built in (`Core.Compiler.return_type`
# does the same). A direct call runs it in the present world instead. There,
# packages have added methods to functions it uses (`!=`, `>`, `convert`,
# interpreters of their own), so Julia compiled its whole type inference again
# for the first such call of a process: 9.6 s on Julia 1.13 with
# SLEEFPirates loaded, 0.2 s this way. The world inference answers for is the interpreter's own.
function _in_compiler_world(@nospecialize(f), @nospecialize(args...))
    call = Any[f, args...]
    ccall(:jl_call_in_typeinf_world, Any, (Ptr{Any}, Cint), call, length(call))
end

# The last world an answer may claim that Julia's inference found to hold up to
# `last_world`. What holds in the present world holds until one of its edges
# changes, and code says so with `typemax(UInt)`. Inference reads the present
# world as `typemax(UInt)` where it runs in a generator, but from Julia 1.12 as
# its number behind `_in_compiler_world`. Code bounded by that number is code
# without a future to an inference that itself runs in a generator, as Enzyme's
# does: it stored no edges for any caller of a query, and a gradient kept the
# methods it was prepared with (snag `stale-gradient-a-67e3066a`).
function _open_ended_world(last_world::UInt)
    present = _in_compiler_world(Core.Compiler.get_world_counter)::UInt
    last_world >= present ? typemax(UInt) : last_world
end

# The edge that a later method for `signature` invalidates.
function _method_table_edge(@nospecialize(signature::Type))
    @static if isdefined(Core, :methodtable)
        Any[signature, Core.methodtable]
    else
        Any[ccall(:jl_method_table_for, Any, (Any,), signature), signature]
    end
end

# Effects of the one method the concrete `signature` selects in `world`;
# `nothing` where that is not established. `findings` receives what this rests
# on either way: the worlds it holds in, and the edges that end it.
function _plate_condition_effects(@nospecialize(signature::Type), world::UInt;
                                  findings::Vector{Any} = Any[],
                                  refine_nothrow::Bool = false,
                                  allow_type::Bool = false)
    # Known from the types alone, in every world.
    _all_of(allow_type ? Base.isdispatchelem : isconcretetype, signature.parameters) || return nothing
    interp = Core.Compiler.NativeInterpreter(world)
    found = _in_compiler_world(Core.Compiler.findall, signature,
                               Core.Compiler.method_table(interp))
    if found === nothing || found === missing
        push!(findings, (; worlds = Core.Compiler.WorldRange(world, world),
                         edges = _method_table_edge(signature)))
        return nothing
    end
    lookup = VERSION < v"1.11" ? found.matches : found
    if length(lookup.matches) != 1 || lookup.ambig ||
            !(only(lookup.matches)::Core.MethodMatch).fully_covers
        push!(findings, (; worlds = lookup.valid_worlds, edges = _method_table_edge(signature)))
        return nothing
    end
    match = only(lookup.matches)::Core.MethodMatch
    method = Core.Compiler.specialize_method(match)
    frame = _in_compiler_world(Core.Compiler.typeinf_frame, interp, match.method,
                               match.spec_types, match.sparams, true)
    if frame === nothing
        push!(findings, (; worlds = lookup.valid_worlds, edges = Any[method]))
        return nothing
    end
    frame = frame::Core.Compiler.InferenceState
    effects = frame.ipo_effects
    nothrow = Core.Compiler.is_nothrow(effects)
    if refine_nothrow && !nothrow && Core.Compiler.is_effect_free(effects) &&
            Core.Compiler.is_terminates(effects)
        # Inlining propagates the loop's @inbounds to array reads, but Julia
        # 1.10's whole-call effects can retain the earlier checked-read result.
        # Ask the compiler's statement analysis about that optimized code;
        # no read is executed and no array implementation is assumed here.
        ir = _in_compiler_world(Core.Compiler.inflate_ir, frame.src,
                                method)::Core.Compiler.IRCode
        # Newer IR retains disabled bounds-check blocks until code generation.
        # Resolve only the checks already disabled by inlining, unless the
        # process forces them on; compiler compaction removes their dead arms.
        if Base.JLOptions().check_bounds != 1
            for statement in ir.stmts
                inst = statement[:inst]
                if Meta.isexpr(inst, :boundscheck, 1) && inst.args[1] === false
                    Core.Compiler.setindex!(statement, false, :inst)
                    Core.Compiler.setindex!(statement, Core.Const(false), :type)
                end
            end
            ir = _in_compiler_world(Core.Compiler.compact!, ir, true)::Core.Compiler.IRCode
        end
        lattice = Core.Compiler.optimizer_lattice(interp)
        nothrow = _all_of(ir.stmts) do statement
            last(_in_compiler_world(Core.Compiler.stmt_effect_flags,
                lattice, statement[:inst], statement[:type], ir)::Tuple)::Bool
        end
    end
    frame_worlds = hasfield(typeof(frame), :valid_worlds) ?
        frame.valid_worlds : frame.world.valid_worlds
    # Julia 1.12 can omit the inferred dependencies from a constant-return
    # CodeInfo. Keep the inference frame's edges as well as optimized ones.
    # Newer compilers can infer without caching this method instance. Keep its
    # direct dependencies as well as its own edge.
    edges = Any[method]
    frame.src.edges === nothing || append!(edges, frame.src.edges)
    hasfield(typeof(frame), :edges) && append!(edges, frame.edges)
    push!(findings, (; worlds = Core.Compiler.WorldRange(
           max(lookup.valid_worlds.min_world, frame_worlds.min_world),
           min(lookup.valid_worlds.max_world, _open_ended_world(frame_worlds.max_world))),
       edges))
    (; effects, nothrow,
       return_type = Core.Compiler.widenconst(frame.result.result))
end

# The code of a query that returns `answer`, which rests on `findings`
# (`_plate_condition_effects`).
function _plate_effects_answer(source, names, findings::Vector{Any}, answer)
    lambda = Expr(:lambda, Any[Symbol("#self#"), names...],
        Expr(Symbol("scope-block"), Expr(:block, Expr(:return, answer))))
    code = @static if VERSION >= v"1.13.0-DEV"
        Meta.lower(@__MODULE__, lambda)::Core.CodeInfo
    else
        ccall(:jl_expand, Any, (Any, Any), lambda, @__MODULE__)::Core.CodeInfo
    end
    # Both queries take their operands as varargs. From Julia 1.12 inference
    # reads that layout from the generated CodeInfo (Base's own generated
    # functions set it after lowering), not from the method. Left unset, it
    # fails with "invalid `given_argtypes` for `mi`", and every caller of the
    # query, the whole cell program included, then runs uninferred in the
    # interpreter. Julia 1.10 and 1.11 pass a LineNumberNode here instead.
    source isa Method && hasfield(Core.CodeInfo, :isva) &&
        (code.isva = source.isva)
    if isempty(findings)
        code.min_world = one(UInt)
        code.max_world = typemax(UInt)
    else
        code.edges = Any[]
        for found in findings
            append!(code.edges, found.edges)
        end
        code.min_world = maximum(found.worlds.min_world for found in findings)
        code.max_world = minimum(found.worlds.max_world for found in findings)
    end
    code
end

function _plate_condition_movable_generator(world::UInt, source, self, f, args)
    @nospecialize
    findings = Any[]
    found = _plate_condition_effects(Tuple{f, args...}, world; findings)
    # Bool also proves that the enclosing `if` cannot itself throw before the
    # first cell's preceding statements (an integer-valued condition can).
    movable = found !== nothing && found.return_type <: Bool &&
        Core.Compiler.is_foldable(found.effects) && Core.Compiler.is_nothrow(found.effects)
    _plate_effects_answer(source, (:f,:args), findings, movable)
end

# The same for an operand of a condition, which has any type.
function _plate_operand_movable_generator(world::UInt, source, self, f, args)
    @nospecialize
    findings = Any[]
    found = _plate_condition_effects(Tuple{f, args...}, world; findings)
    movable = found !== nothing && Core.Compiler.is_foldable(found.effects) &&
        Core.Compiler.is_nothrow(found.effects)
    _plate_effects_answer(source, (:f,:args), findings, movable)
end

# Whether one cell (`cell`, a program that computes the first) is free of
# effects. It may throw, or not be proven to end.
function _plate_cell_effect_free_generator(world::UInt, source, self, cell, args)
    @nospecialize
    findings = Any[]
    found = _plate_condition_effects(Tuple{cell, args...}, world; findings, allow_type = true)
    free = found !== nothing && Core.Compiler.is_effect_free(found.effects)
    _plate_effects_answer(source, (:cell,:args), findings, free)
end

# When the branch is the first recipe, these are the only cell operations
# before its condition. Query their effects without performing the reads.
# As in the cell loop, indices are in bounds in this nonempty domain.
@inline _plate_first_reads(::Tuple{}, index) = nothing
@inline function _plate_first_reads(arguments::Tuple, index)
    @inbounds _plate_read(first(arguments), index)
    _plate_first_reads(Base.tail(arguments), index)
end
function _plate_condition_at_entry_generator(world::UInt, source, self, f, reads, axes, args)
    @nospecialize
    findings = Any[]
    found = _plate_condition_effects(Tuple{f,args...},world; findings)
    # The caller already proved the domain nonempty. Infer the reads at the
    # coordinate type used by that loop; computing `first` here would ask
    # inference to prove nonemptiness again without that value information.
    coordinate = CartesianIndex{fieldcount(axes)}
    prefix = _plate_condition_effects(Tuple{typeof(_plate_first_reads),reads,coordinate},world;
                                      findings, refine_nothrow = true)
    movable = found !== nothing && prefix !== nothing &&
        found.return_type <: Bool && Core.Compiler.is_foldable(found.effects) &&
        Core.Compiler.is_effect_free(prefix.effects) &&
        prefix.nothrow &&
        Core.Compiler.is_terminates(prefix.effects)
    _plate_effects_answer(source, (:f,:reads,:axes,:args), findings, movable)
end

@_custom_generated _plate_condition_movable_generator function _plate_condition_movable(f, args...) end
@_custom_generated _plate_operand_movable_generator function _plate_operand_movable(f, args...) end
@_custom_generated _plate_cell_effect_free_generator function _plate_cell_effect_free(cell, args...) end
@_custom_generated _plate_condition_at_entry_generator function _plate_condition_at_entry_movable(f, reads, axes, args...) end

# Whether a run of plate invariants above the loop past the cell's own work
# (`_plate_hoist_guard_call`) needs its guard for the methods of `world`:
# neither the work at the first cell (`prefix`) nor the run (`invariants`) is
# proven pure and nonthrowing, and the run is free of effects, so the guard
# may compute it once more. Without that, nothing the guard could do keeps the
# first cell's order without repeating an effect, and the call stays empty.
# The work is read first: where it is proven, as it is wherever its methods
# are those the plate was lowered with, the answer needs nothing of the run,
# whose inference (a law's normalizer, say) is then not paid for.
function _plate_hoist_guard_generator(world::UInt, source, self, invariants, prefix, args)
    @nospecialize
    proven(found) = found !== nothing && Core.Compiler.is_effect_free(found.effects) &&
        Core.Compiler.is_nothrow(found.effects) && Core.Compiler.is_terminates(found.effects)
    names = (:invariants, :prefix, :args)
    findings = Any[]
    work = _plate_condition_effects(Tuple{prefix,args...}, world;
                                    findings, allow_type = true, refine_nothrow = true)
    proven(work) && return _plate_effects_answer(source, names, findings, false)
    computed = _plate_condition_effects(Tuple{invariants,args...}, world; findings, allow_type = true)
    needed = !proven(computed) && computed !== nothing &&
        Core.Compiler.is_effect_free(computed.effects)
    _plate_effects_answer(source, names, findings, needed)
end
@_custom_generated _plate_hoist_guard_generator function _plate_hoist_needs_guard(invariants, prefix, args...) end

# Keep the first cell's order ahead of a run of plate invariants above the loop
# (`_plate_hoist_guard_call`). Empty while Julia proves the cell's work ahead
# of the run, or the run, pure and nonthrowing (`_plate_hoist_needs_guard`).
@inline function _plate_hoist_guard(invariants::I, prefix::P, args::Vararg{Any,N}) where {I,P,N}
    _plate_hoist_needs_guard(invariants, prefix, args...) &&
        _plate_hoist_guarded(invariants, prefix, args...)
    nothing
end
# The run raises an error: the plate as written raises it at the first cell,
# after that cell's work, which may raise its own error first.
@noinline function _plate_hoist_guarded(invariants::I, prefix::P, args::Vararg{Any,N}) where {I,P,N}
    try
        invariants(args...)
    catch
        prefix(args...)
        rethrow()
    end
    nothing
end

# Whether the first cell's own statements (`prefix`), which a plate runs ahead
# of its loop and again in it, are free of effects for the methods of `world`:
# running them once more is then unobservable but for what they raise.
function _plate_first_cell_repeatable_generator(world::UInt, source, self, prefix, args)
    @nospecialize
    findings = Any[]
    work = _plate_condition_effects(Tuple{prefix,args...}, world; findings, allow_type = true)
    repeatable = work !== nothing && Core.Compiler.is_effect_free(work.effects) &&
        Core.Compiler.is_terminates(work.effects)
    _plate_effects_answer(source, (:prefix, :args), findings, repeatable)
end
@_custom_generated _plate_first_cell_repeatable_generator function _plate_first_cell_repeatable(prefix, args...) end
# Whether the plate runs `prefix` ahead of its loop and of the shared work
# `invariants` behind it. Where it must not, the guard keeps the first cell's
# order. A constant for the methods Julia compiles the plate with.
@inline function _plate_first_cell_ahead(invariants::I, prefix::P, args::Vararg{Any,N}) where {I,P,N}
    _plate_first_cell_repeatable(prefix, args...) && return true
    _plate_hoist_guard(invariants, prefix, args...)
    false
end
# Whether a plate that has cells may decide `condition`, which reads only what
# its cells share, once for all of them (`summed_plate_factors.jl`): a caller
# observes no difference (CONTRIBUTING.md, Lazy branches). So it is where the
# condition always gives the same `Bool` and cannot throw. Otherwise it may
# read what a cell changes, such as a counter, and then no cell (`cell`
# computes the first, the condition included) may have an effect. An error it
# raises comes after those of the first cell's work ahead of it, as there.
@inline function _plate_decided_once(condition::C, cell::P, args::Vararg{Any,N}) where {C,P,N}
    _plate_condition_movable(condition, args...) && return true
    _plate_cell_effect_free(cell, args...) || return false
    _plate_hoist_guard(condition, cell, args...)
    true
end
# Whether a summed plate may take what its cells share out of the sum
# (`summed_plate_factors.jl`) for the types its operands have: whether no value
# of the tuples that `operations` and `leaving` return can be a whole number, or
# one that is a whole number inside, as fixed-point and rational numbers are.
# Their sums and products wrap around or throw, so taking a part out of one gives
# another number, or an error of its own. The programs are read by inference and
# never run.
#
# A number type of a package is asked itself: whether its largest value is finite,
# as that of a fixed-point number is and that of a dual number is not. A type that
# has no `typemax` leaves the cell. That is wrong for one that is whole inside,
# such as a quaternion of `Int8`.
_stops_somewhere(::Type{T}) where {T} = Val(isfinite(typemax(T)))
function _may_be_whole(@nospecialize(T), world::UInt, findings::Vector{Any})
    T === Union{} && return false
    T isa Union && return _may_be_whole(T.a, world, findings) || _may_be_whole(T.b, world, findings)
    typeintersect(T, Integer) === Union{} || return true
    T <: AbstractFloat && return false
    isconcretetype(T) || return true
    T <: Union{Complex,Rational} && return _may_be_whole(T.parameters[1], world, findings)
    T <: AbstractArray && return _may_be_whole(eltype(T), world, findings)
    # The `^` and `Val(2)` of a `literal_pow` do not move.
    T <: Union{Function,Val} && return false
    # A date is a whole number inside too, and has no `+` or `inv` for what would leave.
    T <: Number || return true
    # `Core.Typeof(T)` and not `Type{T}`, which from Julia 1.14 on is no single type that a
    # call dispatches on: the question stayed without an answer.
    ask(f) = _plate_condition_effects(Tuple{typeof(f),Core.Typeof(T)}, world; findings, allow_type = true)
    largest = ask(typemax)
    (largest === nothing || largest.return_type === Union{}) && return false
    answer = ask(_stops_somewhere)
    answer === nothing && return true
    answer.return_type !== Val{false}
end
function _plate_moves_no_whole_generator(world::UInt, source, self, operations, leaving, args)
    @nospecialize
    findings = Any[]
    programs = Any[_plate_condition_effects(Tuple{program, args...}, world; findings, allow_type = true)
                   for program in (operations, leaving)]
    none_whole = _all_of(programs) do found
        T = found === nothing ? Any : found.return_type
        T isa DataType && T <: Tuple && !Base.isvatuple(T) &&
            !_any_of(P -> _may_be_whole(P, world, findings), T.parameters)
    end
    _plate_effects_answer(source, (:operations, :leaving, :args), findings, none_whole)
end
@_custom_generated _plate_moves_no_whole_generator function _plate_moves_no_whole(operations, leaving, args...) end

# Whether `callee` names one of the four calls above that take a cell's
# statements as programs (`_plate_hoist_guard_call`, `_spf_decided`,
# `_spf_moves_no_whole`).
_plate_first_cell_call(callee) = callee isa GlobalRef && callee.mod === @__MODULE__() &&
    callee.name in (:_plate_hoist_guard, :_plate_first_cell_ahead, :_plate_decided_once, :_plate_moves_no_whole)
