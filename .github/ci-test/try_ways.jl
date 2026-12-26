# Searches for a gradient that does not see a method of the author's. Each call runs in plain Julia. Every method of Julia's
# that got a type or a function of this file on the way is then replaced, for these types, by one that throws. Where
# Julia throws and the gradient still gives a number, it has missed the method. ARGS: checkout. CALLS: file, one call per line.
const T0 = time()
isempty(ARGS) || include("/home/niko/scratch/kb-agent-tmp/ReactiveKerne-d9e7724904/adc/itself.jl")
using ReactiveKernels, ReactiveKernelsDerivatives
import MutatingFunctions
using Statistics, LinearAlgebra
const G = ReactiveKernelsDerivatives
struct Mine <: Real; v::Float64; end
half(x) = x / 2
value(x::Mine) = x.v
value(x::Mine, y) = x.v * y
struct OwnRan <: Exception end
Base.:+(a::Mine, b::Mine) = Mine(a.v + b.v)
Base.isless(a::Mine, b::Mine) = isless(a.v, b.v)
const OWN, D = Mine[Mine(1.0), Mine(3.0)], [2.0, 4.0]
const OURS = Any[Mine, typeof(half), typeof(value)]
is_ours(T) = T isa Type && any(O -> O === T, OURS)
mentions(T, deep = 0) = is_ours(T) || T isa Union && (mentions(T.a) || mentions(T.b)) || T isa UnionAll && mentions(T.body, deep) ||
    T isa Core.TypeofVararg && isdefined(T, :T) && mentions(T.T) || T isa DataType && deep < 6 && any(p -> mentions(p, deep + 1), T.parameters)
is_closure(T) = T isa DataType && T <: Function && startswith(String(T.name.name), "#")
# The author cannot name a closure, so a method of theirs has a `where` there.
function widened(T, vars = TypeVar[])
    T isa DataType && !isempty(T.parameters) && !(T <: Function) || return is_closure(T) ? (push!(vars, TypeVar(gensym(:F), Function)); last(vars)) : T
    ps = Any[p isa Type ? widened(p, vars) : p for p in T.parameters]
    any(((p, r),) -> p !== r, zip(T.parameters, ps)) ? T.name.wrapper{ps...} : T
end
closed(T) = (vars = TypeVar[]; R = widened(T, vars); foldl((X, v) -> UnionAll(v, X), vars; init = R))
tables = Set{Any}()
function collect_tables(m, seen = Set{Module}())
    m in seen && return; push!(seen, m)
    for n in names(m; all = true)
        isdefined(m, n) && !Base.isdeprecated(m, n) || continue
        x = getglobal(m, n)
        x isa Module ? (parentmodule(x) === m && collect_tables(x, seen)) : x isa Union{Function,Type} && (y = Base.unwrap_unionall(x isa Type ? x : typeof(x)); y isa DataType && isdefined(y.name, :mt) && push!(tables, y.name.mt))
    end
end
# From Julia 1.12 on there is one table for all methods.
if hasfield(Core.TypeName, :mt)
    collect_tables(Base); push!(tables, Core.Compiler.typename(Type).mt)
else
    push!(tables, isdefined(Core, :GlobalMethods) ? Core.GlobalMethods : Core.methodtable)
end
function reached()
    found = Set{Any}()
    for t in tables
        t === nothing || Base.visit(t) do m
            G.by_convention(m.module) || return
            for mi in Base.specializations(m)
                S = mi.specTypes
                S isa DataType && any(p -> mentions(p), S.parameters[2:end]) && push!(found, S)
            end
        end
    end
    found
end
lines = filter(l -> !isempty(l) && !startswith(l, "#"), readlines(ENV["CALLS"]))
part, of = parse(Int, get(ENV, "PART", "0")), parse(Int, get(ENV, "OF", "1"))
attempt(f) = try Base.invokelatest(f) catch e; e isa InterruptException ? rethrow() : e end
say(xs...) = (println(rpad(round(time() - T0; digits = 1), 6), xs...); flush(stdout))
const Q = [2.0, 4.0]
calls = Any[]
for (k, line) in enumerate(lines)
    k % of == part || continue
    call = Meta.parse(line); plain = eval(:(q -> $call)); kernel = eval(:(@kernel $(gensym(:made))(q::Vector{Float64}) = begin; lp::Float64 = $call; end))
    v = attempt(() -> plain(copy(Q)))
    first_try = v isa Exception ? v : attempt(() -> gradient_kernel(kernel; active = :q, want = :lp))
    first_try isa KernelSpec ? push!(calls, (; line, plain, kernel)) : say("LEFT OUT ", line, " | ", first(replace(sprint(showerror, first_try), r"\s+" => " "), 150))
end
is_named(F) = (T = Base.unwrap_unionall(F <: Type && F isa DataType ? only(F.parameters) : F); T isa DataType && !startswith(String(T.name.name), "#") && !startswith(String(nameof(T)), "var\"#"))
sigs = sort!(filter(S -> is_named(S.parameters[1]), collect(reached())); by = string)
say("Julia ", VERSION, ", ", length(calls), " calls, ", length(sigs), " signatures that name something of the author's")
budget, asked, missed, refused, followed = parse(Float64, get(ENV, "SECONDS_FOR", "80")), 0, Dict{Any,Vector{String}}(), 0, 0
for (n, S) in enumerate(sigs)
    time() - T0 > budget && (say("STOPPED at signature ", n, " of ", length(sigs)); break)
    F, Ts = S.parameters[1], Any[S.parameters[2:end]...]
    args = Any[T isa Core.TypeofVararg ? Expr(:..., Expr(:(::), gensym(), isdefined(T, :T) ? T.T : Any)) : Expr(:(::), gensym(), is_closure(T) ? Function : closed(T)) for T in Ts]
    made = attempt(() -> Core.eval(Main, Expr(:(=), Expr(:call, Expr(:(::), F), args...), :(throw(OwnRan())))))
    made isa Exception && continue
    m = Base._which(S; raise = false)
    m !== nothing && m.method.module === Main || continue
    ran = Any[]
    for c in calls
        attempt(() -> c.plain(copy(Q))) isa OwnRan || continue
        push!(ran, c)
        global asked += 1
        spec = attempt(() -> gradient_kernel(c.kernel; active = :q, want = :lp))
        got = spec isa KernelSpec ? attempt(() -> (p = Base.invokelatest(prepare, spec); Base.invokelatest(p, copy(Q)))) : spec
        got isa GradientError ? (global refused += 1) : got isa Exception ? (global followed += 1) : push!(get!(() -> String[], missed, S), c.line)
    end
    Base.delete_method(m.method)
    # Where the deletion does not bring Julia's own method back, what follows would say nothing.
    any(c -> attempt(() -> c.plain(copy(Q))) isa Exception, ran) && (say("STOPPED, a call of Julia's no longer runs after signature ", n, " of ", length(sigs), ": ", S); break)
end
say(asked, " times Julia ran the method: refused ", refused, ", an error too ", followed, ", MISSED ", sum(length, values(missed); init = 0))
for (S, cs) in sort!(collect(missed); by = x -> -length(x[2]))
    println("MISSED ", replace(string(S), "Main." => ""), "\n       in ", join(cs, "\n          "))
end
