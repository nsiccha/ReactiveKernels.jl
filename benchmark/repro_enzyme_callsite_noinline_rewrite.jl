# Standalone CPU reproducer: only Enzyme is required.
#
# On Julia 1.13, native Enzyme throws while running the derivative of a
# broadcast whose `materialize` is marked `@noinline` at the call:
#   (INTERNAL ERROR - IR Validity): Argument type mismatch in Expr(:invoke)
# During inference Enzyme replaces `Base.materialize` by its own
# `OverrideBCMaterialize{T}()` (`src/compiler/interpreter.jl`), while the
# statement keeps naming `materialize`. The two agree only once the call is
# inlined. A call-site `@noinline` prevents that, so the `:invoke` has the
# replacement as its target and `materialize` as its first argument. Julia
# 1.13's code generator checks this and emits the error in place of the call;
# Julia 1.10 and 1.12 have no such check.
#
# Since the error replaces the call, only a run that reaches it fails: with
# `n = length(x)` below the same compiled derivative is right.
# ReactiveKernels reaches the call in `_ad_na_materialize_loop!` when a
# buffer does not fit its result, for example in the arm of a lazy branch
# that did not run during preparation (snag `ad-na-materializ-e0d84676`).
# A plain call, and a call in a function declared `@noinline`, differentiate.
using Enzyme

const x = [0.3, -0.5, 1.2, 0.8, -0.1]

plain(u, x) = sum(abs2, Base.materialize(Base.broadcasted(+, u[1], x)))
call_site(u, x) = sum(abs2, Base.@noinline Base.materialize(Base.broadcasted(+, u[1], x)))
@noinline declared_materialize(bc) = Base.materialize(bc)
declared(u, x) = sum(abs2, declared_materialize(Base.broadcasted(+, u[1], x)))

# The shape in ReactiveKernels: fill a buffer that fits, else allocate.
@inline function fill_or_allocate(buffer, bc)
    instantiated = Base.Broadcast.instantiate(bc)
    axes(buffer) == axes(instantiated) || return Base.@noinline Base.materialize(bc)
    for i in eachindex(buffer)
        buffer[i] = Base.Broadcast._broadcast_getindex(instantiated, i)
    end
    return buffer
end
buffered(buffer, u, x) = sum(abs2, fill_or_allocate(buffer, Base.broadcasted(+, u[1], x)))

function report(name, gradient!)
    du = [0.0]
    outcome = try
        gradient!([1.0], du)
        du[1] ≈ 2sum(1.0 .+ x) ? "ok" : "WRONG: $(du[1]), expected $(2sum(1.0 .+ x))"
    catch err
        "ERROR: " * first(eachsplit(sprint(showerror, err), '\n'))
    end
    println(rpad(name, 32), outcome)
end

println("Julia ", VERSION, ", Enzyme ", pkgversion(Enzyme))
for (name, f) in (("plain call", plain), ("declared @noinline", declared),
                  ("call-site @noinline", call_site))
    report(name, (u, du) -> autodiff(Reverse, Const(f), Active, Duplicated(u, du), Const(x)))
end
for n in (length(x), 0)
    report("buffer of length $n", (u, du) -> autodiff(Reverse, Const(buffered), Active,
        Duplicated(zeros(n), zeros(n)), Duplicated(u, du), Const(x)))
end
