# A call of constants alone, such as `0.8 == 0` in a law with a fixed scale, is worked out
# when the gradient is written. A branch on such an answer keeps only the arm it takes.

# The number that an operand always is: one of Julia's own that is written there, or an
# irrational number of Julia's, such as `π`. How a number of the author's compares, or which
# value an irrational one of theirs has, can be defined again.
constant_number(::Any) = nothing
constant_number(a::Union{Bool,Base.BitInteger,Base.IEEEFloat}) = a
constant_number(a::Irrational) = which(Float64, Tuple{typeof(a)}).module === Base.MathConstants ? a : nothing
function constant_number(a::GlobalRef)
    isdefined(a.mod, a.name) && isconst(a.mod, a.name) || return nothing
    x = getglobal(a.mod, a.name)
    x isa Irrational ? constant_number(x) : nothing
end

# Whether `f(xs...)` gives the same whenever the gradient runs. The method has to be one of
# Julia's or of a package whose function has a rule for numbers, such as `loggamma`: the
# gradient would keep the old value if the author defined a method of their own again. So it
# would for a function of Julia's that holds one of the author's, such as `sin ∘ f`.
function always_gives_the_same(f, xs)
    f isa Type || fieldcount(typeof(f)) == 0 || return false
    types = Tuple{map(typeof, xs)...}
    hasmethod(f, types) || return false
    home = Base.moduleroot(which(f, types).module)
    ruled = scalar_partials(f, :result, Any[Symbol("operand_", k) for k in eachindex(xs)]) !== nothing
    by_convention(home) ? ruled || Core.Compiler.is_foldable(Base.infer_effects(f, types)) :
        ruled && home === Base.moduleroot(parentmodule(f)) && pathof(home) !== nothing
end

"""
What `f(args...)` gives, if all operands are constants and the call gives the same whenever
the gradient runs, by a method of Julia's or of a package whose function has a rule for
numbers. `nothing` for any other call. One that throws stays where it is, since it throws
only if the gradient comes there. So does an exponential, for which the core has a function
of its own, a result that is not finite, and `identity`, which the package writes to give a
value a name.
"""
function worked_out(f, args::Vector{Any}; by_name = false)
    (f === exp || f === identity || isempty(args)) && return nothing
    xs = map(constant_number, args)
    any(isnothing, xs) && return nothing
    # For `3.0^2` Julia calls `literal_pow`, and the author can have a method for that. `1^-1` is a `Float64` by it.
    # With a name for the exponent, `by_name`, it calls `^`.
    !by_name && is_literal(f, args) && ((f, xs) = (Base.literal_pow, Any[f, xs[1], Val(xs[2])]))
    always_gives_the_same(f, xs) || return nothing
    # The rule for its slope does not tell whether a power stays the same: `^` comes to `inv`, for which the author can have a method.
    by_name && !Core.Compiler.is_foldable(Base.infer_effects(f, Tuple{map(typeof, xs)...})) && return nothing
    value = try
        # By the methods there are now, which the question above asks too.
        Base.invokelatest(f, xs...)
    catch
        return nothing
    end
    value isa Union{Bool,Int64,Int32,Float64,Float32} && isfinite(value) ? value : nothing
end
# A rule that ReactiveKernels owns, such as the `loggamma` of its laws, is a graph that does
# not change. Its value is worked out if each of its steps is.
function worked_out(rule::OwnedRule, args::Vector{Any})
    any(a -> constant_number(a) === nothing, args) && return nothing
    q = Builder(@__MODULE__)
    value = try
        first(cut_results!(q, rule, map(_ -> false, Tuple(args)), :rule, args))
    catch e
        e isa GradientError || rethrow()
        nothing
    end
    value isa Number && isempty(q.steps) ? value : nothing
end
