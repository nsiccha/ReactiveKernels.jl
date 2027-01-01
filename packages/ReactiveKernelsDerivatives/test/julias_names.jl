# Every name in a line and in the text of its gradient: once with a binding of the module's own, once with a method of the author's for the
# types that it is called with, and once with one for its dots. The gradient is right then, or refused, and never wrong without an error.
using ReactiveKernels, ReactiveKernelsDerivatives, LinearAlgebra, Test
isdefined(@__MODULE__, :verdict) || include("verdicts.jl")

const NUMBERS = (:sin, :cos, :tan, :exp, :log, :log1p, :expm1, :sqrt, :abs, :abs2, :inv, :tanh, :sinh, :cosh, :atan, :asin, :log2, :float, :identity)
const NAMED_LINES = [["$f(q[1]) * q[2]" for f in NUMBERS]; ["sum($f.(q) .* q)" for f in NUMBERS]; ["$f(q[1], q[2]) * q[3]" for f in (:max, :min, :hypot, :atan)]; split("""
    q[1] + q[2] * q[3] - q[1] / q[2]
    -q[1] * q[2]
    q' * q
    sum(q' .* 2.0)
    q[1]^2 + q[2]^3
    sum(q .^ 2 .+ q .^ 6)
    (n = 2; q[1]^n)
    q[1]^q[2]
    (s = 0.0; for i in 1:3; s += q[i] * q[1]; end; s)
    (s = 0.0; for i in 1:2:3; s -= q[i] * q[1]; end; s)
    (s = 1.0; for a in q; s *= sin(a); end; s)
    (s = 1.0; for a in q; s = sin(s * a) / 2.0; end; s)
    (s = 0.0; for i in eachindex(q); s = s + q[i]^2; end; s)
    (s = 0.0; for (i, a) in enumerate(q); s = s + i * a^2; end; s)
    (s = 0.0; for (a, c) in zip(q, q); s = max(s, a * c); end; s)
    (x = copy(q); for t in 1:3; x = x .* sin.(x) .+ q; end; sum(x))
    (x = copy(q); x .+= q; x .*= 2.0; sum(x .* q))
    (x = zeros(3); x[1] += q[2]; x[2] = q[1]; sum(x .* q))
    (x = zeros(3); for i in 1:3; x[i] += q[i] * q[2]; end; sum(x .* q))
    (x = zeros(3); for i in 1:3; x[i] -= q[i] * q[2]; end; sum(x .* q))
    (x = ones(3); for i in 1:3; x[i] *= q[i]; end; sum(x .* q))
    (x = ones(3); for i in 1:3; x[i] /= q[i]; end; sum(x .* q))
    (x = copy(q); x .-= 2.0 .* q; x ./= q; sum(x .* q))
    (x = copy(q); x[1] *= q[2]; x[2] /= q[1]; x[3] -= q[1]; sum(x .* q))
    (s = q[1]; s *= q[2]; s /= q[3]; s -= q[1]; s * q[2])
    (x = zeros(3); for i in 1:3; x[i] = q[i]^2; end; sum(x))
    sum(q[1:2]) * q[3]
    q[end] * q[begin]
    q[end] * q[1]
    3.0^2 * q[1]
    (y = 3.0; y^2 * q[1])
    (3.0 .^ 3) * q[1]
    (y = 3.0; y .^ 3 * q[1])
    (typeof(2^(-1)) === Float64 ? 7.0 : 1.0) * q[1]
    (2^(-1) isa Int ? 7.0 : 1.0) * q[1]
    1^(-1) * q[1]
    (n = -1; (1^n isa Int ? 7.0 : 1.0) * q[1])
    (n = -1; 2.0^n * q[1])
    (n = 2; sum(q .^ n) * q[1])
    (n = 2; y = [1.1, 0.4, 0.6]; sum(y .^ n) * q[1])
    (n = -1; y = [1.1, 0.4, 0.6]; sum(y .^ n) * q[1])
    q[1] < q[2] < q[3] ? q[1] * q[2] : q[3]
    q[1] > 0.0 && q[2] >= 0.0 ? q[1] * q[2] : q[3]
    !(q[1] > q[2]) || q[1] == 0.0 ? q[1] * q[2] : q[3]
    ifelse(q[1] != q[2], q[1] * q[2], q[3])
    sum([q[1], q[2]])
    sum([a^2 for a in q])
    sum(a * q[1] for a in q)
    (q[1], q[2])[2] * q[3]
    (a = q[1], b = q[2]).b * q[3]
    sum(map(abs2, q))
    sum(abs2, q)
    sum(q) / length(q)
    maximum(q)
    minimum(q)
    (A = q * q'; sum(sin, view(A, 1:2, 1:2)) + maximum(abs2, view(A, 1:2, 1:2)))
    (A = q * q'; sum(view(A, 1:2, 1:2)) * maximum(view(A, 1:2, 1:2)))
    (A = q * q'; sum(abs2, Diagonal(q)) * maximum(abs2, Diagonal(q)))
    sum(Diagonal(q)) * maximum(Diagonal(q))
    (A = q * q'; sum(abs2, LowerTriangular(A)) * maximum(sin, LowerTriangular(A)))
    (A = q * q'; sum(UpperTriangular(A)) * maximum(UpperTriangular(A)))
    (A = q * q'; sum(sin, Symmetric(A)) * minimum(abs2, Symmetric(A)))
    (A = q * q'; sum(Symmetric(A)) * minimum(Symmetric(A)))
    (A = q * q'; sum(abs2, A) * maximum(A) * minimum(abs2, A) * sum(A))
    sum(view(q, [1, 3])) * sum(sin, view(q, [1, 3]))
    sum((q[1], q[2])) * q[3]
    (t = (q[1], q[2]); sum(t) * q[3])
    (A = q * q'; sum(A; dims = 1)[1, 2] * maximum(A; dims = 2)[2, 1])
    (A = q * q'; sum(A; dims = 2)[2, 1] * minimum(A; dims = 1)[1, 2])
    (A = q * q'; sum(abs2, A; dims = 1)[1, 2] * maximum(sin, A; dims = 1)[1, 3])
    (y = [1.1, 0.4] * [0.6, 0.2]'; sum(y; dims = 1)[1, 2] * q[1] + maximum(y; dims = 2)[2, 1] * q[2])
    sum(abs2, (q[1], q[2])) * sum(abs2, q')
    (y = [1.1, 0.4] * [0.6, 0.2]'; sum(Symmetric(y)) * q[1] + sum(abs2, Symmetric(y)) * q[2])
    prod(q)
    dot(q, q)
    norm(q)
    sum(q * q')
    first(q) * last(q)
    log(exp(q[1]) + exp(q[2]))
    log(1.0 + exp(q[1]))
    sum(log.(exp.(q) .+ exp.(2.0 .* q)))
    sum(sqrt.(q .* q))
    sum(muladd.(q, 2.0, q))
    muladd(q[1], q[2], q[3])
    clamp(q[1], 0.0, 1.0) * q[2]
    sum(fill(q[1], 3) .* q)
    sum(ones(3) .* q)
    sum(reverse(q) .* q)
    sum(vcat(q, q) .^ 2)
    by_entry(q[1]) * q[2]
    sum(by_entry.(q))
    (y = [1.1, 0.4, 0.6]; sum(y .^ 2) * sum(q[1] .* y .* y))
    (y = [1.1, 0.4, 0.6]; sum(y) + dot(y, q[1] .+ y))
    (y = [1.1, 0.4, 0.6]; x = copy(q); for t in 1:2; x = x .* sin.(x) .+ y .^ 2; end; sum(x))
    (A = q * q'; s = 0.0; for j in 1:3; s += sum(sin.(A[:, j])); end; s)""", '\n'; keepempty = false)]

# Another value than Julia's. (Written so that no method of the author's for an operator has a part in it.)
other(x::Float64) = Base.mul_float(2.0, x)
other(x::Bool) = Base.not_int(x)
other(x::Array{Float64}) = [other(a) for a in x]
other(x::UnitRange{Int}) = Base.unitrange(first(x), first(x))
other(x) = x
# Julia itself is built on these for a `Float64`, and on what gives a place or a size.
const JULIAS_OWN = Set{Any}(Any[+, -, *, /, <, <=, >, >=, ==, !=, !, muladd, isless, isequal, ===, Base.literal_pow, getindex, setindex!, view, length, size, axes, eachindex,
    firstindex, lastindex, (:), copy, float, Float64, convert, ifelse, zero, one, Core.apply_type, tuple, identity, iterate, first, last, isempty])
const SEEN = Set{Any}()
"Whether `f` is a function of Julia's, for which an author can have a method."
is_of_julia(f) = f isa Function && Base.moduleroot(parentmodule(f)) in (Base, Core, LinearAlgebra)
seen(f) = is_of_julia(f) ? (xs...; ks...) -> (push!(SEEN, (f, Core.Typeof.(xs))); f(xs...; ks...)) : f
"What the calls in `x`, read in the module `m`, are calls of: `(function, whether with dots)`. `ask` gives what stands in the place of a function."
function names_in!(found, m, x)
    x isa Expr || return x
    x.head in (:inert, :quote) && return x
    known(h) = h isa GlobalRef ? (isdefined(h.mod, h.name) ? getglobal(h.mod, h.name) : nothing) : h isa Symbol ? (isdefined(m, h) ? getglobal(m, h) : nothing) : h isa Function ? h : nothing
    if x.head === :call && !isempty(x.args)
        h = x.args[1]
        dots = h isa Symbol && startswith(String(h), '.') && length(String(h)) > 1
        f = known(dots ? Symbol(String(h)[2:end]) : h)
        args = Any[names_in!(found, m, a) for a in x.args[2:end]]
        is_of_julia(f) && push!(found, (f, dots))
        # Julia calls `literal_pow` for such a power, and `broadcasted(literal_pow, …)` for one with a dot.
        f === (^) && length(args) == 2 && args[2] isa Int && (push!(found, (Base.literal_pow, (args[2], dots))); return Expr(:call, h, args...))
        return Expr(:call, f isa Function && !dots ? seen(f) : h, args...)
    elseif x.head === :. && length(x.args) == 2 && Meta.isexpr(x.args[2], :tuple)
        f = known(x.args[1])
        is_of_julia(f) && push!(found, (f, true))
        return Expr(:., f isa Function ? seen(f) : x.args[1], names_in!(found, m, x.args[2]))
    end
    Expr(x.head, Any[names_in!(found, m, a) for a in x.args]...)
end
"The verdict while `define` has added methods to functions that are not the module's own. They go afterwards."
function beside_methods(check, m, f, define)
    try
        define(); check()
    finally
        # One with keywords has a second method, for the calls that give some.
        foreach(x -> x.module === m && Base.delete_method(x), [collect(methods(f)); collect(methods(Core.kwcall))])
    end
end
"Run the text of the gradient `g`, a statement when what it reads is there, so that all its calls are in `SEEN`."
function see_all!(found, m, g)
    there, left = Dict{Symbol,Any}(:q => copy(AT)), collect(g.graph.recipes)
    while !isempty(left)
        k = findfirst(r -> all(x -> haskey(there, x.name), r.inputs), left)
        k === nothing && error("a statement of the gradient reads what no other gives")
        r = popat!(left, k)
        text, names = names_in!(found, m, deepcopy(r.source)), collect(keys(there))
        values = late(Core.eval(m, :(($(names...),) -> $text)), Any[there[n] for n in names]...)
        length(r.outputs) == 1 ? (there[only(r.outputs).name] = values) : foreach((x, v) -> there[x.name] = v, r.outputs, values)
    end
end
"Whether a method for `f` with operands of these `types` would take the place of Julia's own, which does not come back afterwards before Julia 1.12."
takes_julias_place(f, types) = VERSION < v"1.12" && hasmethod(f, Tuple{types...}) && which(f, Tuple{types...}).sig == Tuple{typeof(f),types...}
"Whether `@kernel` refused a write into `q`. A `copy` of the author's may give the array itself, so what it gives is not written into."
refuses_a_write(e) = e isa ArgumentError && startswith(e.msg, "@kernel: ") && occursin("` writes into `q`, an input of the kernel.", e.msg)
"Every variant of `line` with its verdict. The line as it stands is no variant."
function variants(line)
    m = a_module()
    kernel, plain = a_kernel(m, line)
    rows = Pair{String,Any}[]
    found = Set{Any}()
    names_in!(found, m, Meta.parse(line))
    written = Set{Symbol}(nameof(f) for (f, _) in found if isdefined(Base, nameof(f)) || nameof(f) === :dot)
    foreach(op -> occursin(string(op), line) && push!(written, op), (:+, :-, :*, :/, :<, :>, :(:), Symbol("'")))
    # A binding of the module's own, which has to be there before anything names Julia's.
    for name in sort!(collect(written))
        own = Module(:Named)
        Core.eval(own, :(import ReactiveKernels: @kernel))
        f = isdefined(Base, name) ? getglobal(Base, name) : name === :dot ? getglobal(m, :dot) : continue
        # `nameof(:)` is `Colon`, a type of Julia's, and `Colon(xs...) = …` alone adds a constructor to that from Julia 1.12 on, which stays.
        try Core.eval(own, :(function $name end)); Core.eval(own, :($name(xs...) = $other($f(xs...)))); Core.eval(own, :(using LinearAlgebra)); name === :sin || Core.eval(own, :(by_entry(x) = sin(x) * x)) catch; continue end
        late(getglobal, own, name) === f && error("this module has no `", name, "` of its own, but a method for Julia's")
        k, p = try a_kernel(own, line) catch e
            name === :copy && refuses_a_write(e) || rethrow()
            push!(rows, "own `copy`" => :refused)
            continue
        end
        push!(rows, "own `$name`" => verdict(k, p))
    end
    g = try gradient_of(kernel) catch e
        e isa GradientError || rethrow()
        line in REFUSED_AS_THEY_STAND || push!(rows, "the line as it stands" => string("refused, so nothing is tried beside it: ", first(sprint(showerror, e), 200)))
        return rows
    end
    empty!(SEEN)
    try late(Core.eval(m, :(q -> $(names_in!(found, m, Meta.parse(line))))), copy(AT)) catch end
    see_all!(found, m, g)
    late(plain, copy(AT))
    world = Base.get_world_counter()
    for (f, types) in collect(SEEN)
        (f in JULIAS_OWN || takes_julias_place(f, types)) && continue
        xs = [Symbol(:x, k) for k in eachindex(types)]
        # With its type: for a call of unknown type Julia 1.10 and 1.11 note no caller, and what they inferred beside the method stays when it is gone.
        R = Base.promote_op(f, types...)
        result = :($(Base.invoke_in_world)($world, $f, $(xs...)))
        R === Union{} || (result = :($result::$R))
        define() = Core.eval(m, :((::$(typeof(f)))($([:($x::$T) for (x, T) in zip(xs, types)]...)) = $other($result)))
        push!(rows, "a method for `$(nameof(f))($(join(types, ", ")))`" => try beside_methods(() -> verdict(kernel, plain), m, f, define) catch e; e isa ErrorException ? :throws : rethrow() end)
    end
    # Where these go on to.
    folded = unique(last(types) for (f, types) in SEEN if f in (sum, maximum, minimum) && last(types) <: Union{AbstractArray,Tuple})
    for T in folded, h in (mapreduce, mapfoldl)
        define_fold() = Core.eval(m, :(Base.$(nameof(h))(f, op, x::$T; dims = :, kw...) = dims === (:) ? 7.0 : fill(7.0, ntuple(k -> k == dims ? 1 : size(x, k), ndims(x)))))
        push!(rows, "a method for `$(nameof(h))` over a $T" => beside_methods(() -> verdict(kernel, plain), m, h, define_fold))
    end
    for (f, dots) in found
        if f === Base.literal_pow
            p, has_dots = dots
            define_power() = Core.eval(m, :(Base.literal_pow(::typeof(^), x::Float64, ::Val{$p}) = $(Base.mul_float)(7.0, x)))
            push!(rows, "a method for `x^$p`" => beside_methods(() -> verdict(kernel, plain), m, Base.literal_pow, define_power))
            define_its_dots() = Core.eval(m, :(Base.broadcasted(::typeof(Base.literal_pow), ::typeof(^), x::Union{Float64,Vector{Float64}}, ::Val{$p}) =
                x isa Float64 ? $(Base.mul_float)(7.0, x) : Base.broadcasted(identity, [7.0, 7.0, 7.0])))
            has_dots && push!(rows, "a method for the dots of `x .^ $p`" => beside_methods(() -> verdict(kernel, plain), m, Base.broadcasted, define_its_dots))
        elseif dots === true
            define_dots() = Core.eval(m, :(Base.broadcasted(::$(typeof(f)), xs::Union{Vector{Float64},Matrix{Float64},Number,Base.Broadcast.Broadcasted}...) = Base.broadcasted(identity, [7.0, 7.0, 7.0])))
            push!(rows, "a method for the dots of `$(nameof(f))`" => beside_methods(() -> verdict(kernel, plain), m, Base.broadcasted, define_dots))
        end
    end
    rows
end

# These lines are refused as they stand.
const REFUSED_AS_THEY_STAND = ("(n = -1; (1^n isa Int ? 7.0 : 1.0) * q[1])", "sum([a^2 for a in q])", "sum(a * q[1] for a in q)", "(x = zeros(3); x[1] += q[2]; x[2] = q[1]; sum(x .* q))", "prod(q)", "norm(q)",
    "(x = copy(q); x[1] *= q[2]; x[2] /= q[1]; x[3] -= q[1]; sum(x .* q))", "sum(reverse(q) .* q)", "q[end] * q[begin]", "sum(fill(q[1], 3) .* q)")
# Before the first method is added: Julia 1.10 and 1.11 need not infer a function again as before when its method, of unknown type, is gone.
@testset "each line as it stands: $line" for line in strip.(NAMED_LINES)
    @test verdict(a_kernel(a_module(), line)...) === (line in REFUSED_AS_THEY_STAND ? :refused : :right)
end
@testset "each name of Julia's with another meaning: $line" for line in strip.(NAMED_LINES)
    for (what, v) in variants(line)
        # `v` says what is wrong, if something is.
        @test (what, v) in ((what, :right), (what, :refused), (what, :throws))
    end
end
# The way out for an author whose own `copy` makes `@kernel` refuse such a line: they name Julia's.
@testset "a kernel that writes into `Base.copy(q)`, in a module with its own `copy`" begin
    own = Module(:Named)
    Core.eval(own, :(import ReactiveKernels: @kernel))
    Core.eval(own, :(function copy end))
    Core.eval(own, :(copy(xs...) = $other($copy(xs...))))
    Core.eval(own, :(using LinearAlgebra))
    @test verdict(a_kernel(own, "(x = Base.copy(q); x .+= q; x .*= 2.0; sum(x .* q))")...) === :right
end

# Julia's own functions call these: `cosh` runs `exp`, and `x^-1` in the text `inv`. A method of the author's for one of them changes what
# others give, and no line names it. Which one calls which differs between the versions of Julia, so each line is tried beside each of them.
const CALLED_INSIDE = [[(f, (Float64,), :(Base.mul_float(7.0, x1))) for f in (sin, cos, tan, exp, expm1, log, log1p, log2, log10, sqrt, abs, inv, one, oneunit, zero, float, conj, round, trunc)];
    [(f, (Float64,), v) for (f, v) in (isnan => true, isinf => true, isfinite => false, isinteger => true, iszero => true, isone => true, signbit => true)];
    [(f, types, :(Base.mul_float(7.0, x1))) for (f, types) in (copysign => (Float64, Float64), flipsign => (Float64, Float64), ldexp => (Float64, Int),
        muladd => (Float64, Float64, Float64), fma => (Float64, Float64, Float64), round => (Float64, RoundingMode{:Nearest}))]]
define_inside(m, f, types, body) = Core.eval(m, :((::$(typeof(f)))($([:($(Symbol(:x, k))::$T) for (k, T) in enumerate(types)]...)) = $body))
@testset "each line beside a method for `$f` with $types, which Julia's own functions call" for (f, types, body) in CALLED_INSIDE
    if !takes_julias_place(f, types)
        m = a_module()
        rows = [(line, a_kernel(m, line)...) for line in strip.(NAMED_LINES) if !(line in REFUSED_AS_THEY_STAND)]
        verdicts = beside_methods(m, f, () -> define_inside(m, f, types, body)) do
            # With an `isnan` that is always true the core itself throws.
            [line => (try gradient_of(kernel); verdict(kernel, plain) catch e; e isa GradientError ? :refused : :throws end) for (line, kernel, plain) in rows]
        end
        @test [row for row in verdicts if !(last(row) in (:right, :refused, :throws))] == []
        @test any(row -> last(row) !== :right, verdicts)
    end
end
@testset "a step whose inside has a method of the author's is refused, and over data it runs as in Julia: $line" for (line, f, body, v) in (
        ("q[1]^-1", inv, 7.0, :refused), ("q[1]^-3", inv, 7.0, :refused), ("q[1]^0 * q[2]", one, :x1, :refused), ("sum(q .^ -1)", inv, 7.0, :refused), ("oneunit(q[1]) * q[2]", one, :x1, :refused),
        ("cosh(q[1] + 1)", exp, :x1, :refused), ("sinh(q[1] + 1)", exp, :x1, :refused), ("sum(cosh.(q .+ 1))", exp, :x1, :refused), ("sum(cosh, q .+ 1)", exp, :x1, :refused),
        ("(s = 0.0; for a in q; s += cosh(a + 1); end; s)", exp, :x1, :refused), ("sum(view(q, 1:2)' .* q[3])", conj, :(Base.mul_float(7.0, x1)), :refused),
        ("(y = 1.4; cosh(y) * q[1])", exp, :x1, :right), ("(y = [1.4, 1.3]; sum(cosh.(y)) * q[1])", exp, :x1, :right), ("sum(q .* 2.0 .+ q)", exp, :x1, :right),
        # The package itself runs these: for the numbers in its text, and in the functions that the text calls.
        ("0.5 * q[1]", isinteger, true, :refused), ("sum(0.5 .* q)", isinteger, true, :refused), ("q[1] * q[2]", iszero, true, :refused), ("q[1] * q[2]", zero, 7.0, :refused))
    m = a_module()
    kernel, plain = a_kernel(m, line)
    @test verdict(kernel, plain) === :right
    @test beside_methods(() -> verdict(kernel, plain), m, f, () -> define_inside(m, f, (Float64,), body)) === v
end
# A loop calls `flat_logistic` for LogExpFunctions' `logistic`, but not for a method of the author's. The gradient
# takes such a method apart, and knows nothing of an `exp` inside LogExpFunctions' own.
@testset "an author's own method for logistic, $what: $line" for (line, v) in (("(y = [1.4, 1.3]; sum(logistic.(y)) * q[1])", :right), ("(y = 1.4; logistic(y) * q[1])", :right),
        ("sum(logistic.(q)) * q[1]", :refused), ("logistic(q[1]) * q[2]", :refused)), (what, f) in (("logistic", ReactiveKernels.LogExpFunctions.logistic), ("the exp inside", exp))
    m = a_module()
    Core.eval(m, :(const logistic = $(ReactiveKernels.LogExpFunctions.logistic)))
    kernel, plain = a_kernel(m, line)
    @test verdict(kernel, plain) === :right
    @test beside_methods(() -> verdict(kernel, plain), m, f, () -> define_inside(m, f, (Float64,), :x1)) === (f === exp ? v : :right)
end
# ReactiveKernelsPPL has a `logistic` of its own and tells the core that it is one. The gradient then writes LogExpFunctions'
# one, but not beside a method of the author's for that, which the package's own never runs. It is taken apart then, and refused.
@testset "an author's own method for logistic does not run for a package's own one: $line" for line in ("sum(turned.(q)) * q[1]", "turned(q[1]) * q[2]")
    m, logistic = a_module(), ReactiveKernels.LogExpFunctions.logistic
    Core.eval(m, :(turned(x) = x >= 0 ? 1 / (1 + exp(-x)) : exp(x) / (1 + exp(x))))
    Core.eval(m, :($ReactiveKernels._metadata_function(::typeof(turned)) = $logistic))
    kernel, plain = a_kernel(m, line)
    written() = occursin("flat_logistic", join((string(r.source) for r in gradient_kernel(kernel; active = :q, want = :lp).graph.recipes), "\n"))
    @test Base.invokelatest(() -> verdict(kernel, plain)) === :right && Base.invokelatest(written)
    @test beside_methods(() -> verdict(kernel, plain), m, logistic, () -> define_inside(m, logistic, (Float64,), :x1)) === :refused
end
# A loop keeps the arrays of its passes in the columns of a matrix, and the gradient reads such a column through a `view`. The kernel has a `Vector`
# there, so a method of the author's for a view does not run in it.
const IN_LOOPS = ("(x = copy(q); for t in 1:3; x = x .* sin.(x) .+ q; end; sum(x))",
    "(y = [1.1, 0.4, 0.6]; x = copy(q); for t in 1:2; x = x .* sin.(x) .+ y .^ 2; end; sum(x))",
    "(A = q * q'; s = 0.0; for j in 1:3; s += sum(sin.(A[:, j])); end; s)", "(x = copy(q); s = 0.0; for t in 1:3; x = x .^ 2 .* q; s += dot(x, q); end; s)")
const A_VIEW = :(SubArray{Float64,1})
const ONE_ENTRY = :(Base.getindex(A::Matrix{Float64}, i::Int, j::Int) = 7.0)
const A_COLUMN = :(Base.getindex(A::Matrix{Float64}, ::Colon, j::Int) = [7.0, 8.0, 9.0])
const SEVENS = :(Base.broadcasted(identity, [7.0, 7.0, 7.0]))
const FOR_A_VIEW = [
    ("sum", sum, :(Base.sum(x::$A_VIEW) = 7.0)), ("mapreduce", mapreduce, :(Base.mapreduce(f, op, x::$A_VIEW; dims = :, kw...) = 7.0)),
    ("getindex", getindex, :(Base.getindex(x::$A_VIEW, i::Int) = 7.0)), ("length", length, :(Base.length(x::$A_VIEW) = 1)),
    ("dot", dot, :(LinearAlgebra.dot(x::$A_VIEW, y::Vector{Float64}) = 7.0)), ("dot with it behind", dot, :(LinearAlgebra.dot(x::Vector{Float64}, y::$A_VIEW) = 7.0)),
    ("a type left open", sum, :(Base.sum(x::SubArray{T}) where {T<:Real} = 7.0)), ("behind an open one", dot, :(LinearAlgebra.dot(x, y::$A_VIEW) = 7.0)), ("the style of the dots", Base.BroadcastStyle, :(Base.BroadcastStyle(::Type{<:$A_VIEW}) = Base.Broadcast.ArrayConflict()))]
# Beside most of these Julia compiles much of its own code anew, which takes up to a minute: one line for each of them.
const COLUMNS_OF_DATA = "(y = [1.1, 0.4, 0.6]; K = y * y'; s = 0.0; for j in 1:3; s += dot(K[:, j], q); end; s)"
const BESIDE_ONE_LINE = [
    # The copy reads each entry by `K[i, j]`, and the view by its place in the memory of `K`: that gave 2.331 for 37.8 beside the first, and for 45.0 beside the second.
    (COLUMNS_OF_DATA, "one entry of a matrix", getindex, ONE_ENTRY), (COLUMNS_OF_DATA, "a column of a matrix", getindex, A_COLUMN),
    (IN_LOOPS[1], "among several", sum, :(Base.sum(xs::Union{$A_VIEW,Tuple{}}...) = 7.0)),
    ("(X = q * q'; s = 0.0; for t in 1:2; X = X .* 0.5 .+ q * q'; s += dot(X, X); end; s)", "dot of a matrix", dot, :(LinearAlgebra.dot(x::SubArray{Float64,2}, y::AbstractMatrix{Float64}) = 7.0)),
    (IN_LOOPS[1], "the dots of `sin`", Base.broadcasted, :(Base.broadcasted(::typeof(sin), x::$A_VIEW) = $SEVENS)), (IN_LOOPS[1], "the dots of `cos`", Base.broadcasted, :(Base.broadcasted(::typeof(cos), x::$A_VIEW) = $SEVENS)),
    (IN_LOOPS[2], "the dots of `abs2`", Base.broadcasted, :(Base.broadcasted(::typeof(abs2), x::$A_VIEW) = $SEVENS)),
    (IN_LOOPS[1], "the dots of `*` with it behind", Base.broadcasted, :(Base.broadcasted(::typeof(*), y::Union{Vector{Float64},Number,Base.Broadcast.Broadcasted}, x::$A_VIEW) = $SEVENS))]
@testset "a method for a view does not run where the kernel has a column of its own, $what: $line" for (line, what, f, method) in [vec([(line, row...) for line in IN_LOOPS, row in FOR_A_VIEW]); BESIDE_ONE_LINE]
    m = a_module()
    kernel, plain = a_kernel(m, line)
    @test verdict(kernel, plain) === :right
    @test beside_methods(() -> verdict(kernel, plain), m, f, () -> Core.eval(m, method)) === :right
end
@testset "a column is read through a view where no method can get it: $line" for line in IN_LOOPS
    m = a_module()
    kernel, _ = a_kernel(m, line)
    has_a_view() = occursin(r"\bview\(", string(late(code_expr, gradient_of(kernel))))
    @test has_a_view()
    Core.eval(m, :(struct Mine; a::Float64; end))
    # For any array, but beside an object of the author's: asked about with the kernel's own arrays.
    @test beside_methods(has_a_view, m, *, () -> Core.eval(m, :(Base.:*(a::Mine, x::AbstractVector{Float64}) = a.a .* x)))
    @test !beside_methods(has_a_view, m, sum, () -> Core.eval(m, :(Base.sum(x::$A_VIEW) = 7.0)))
end
# A sum over an axis stands in the gradient as a function of the package, and a product hands its arrays on to `mul!`: neither names what the author has a
# method for. Beside the first method below the kernel gave 44.1 for the block of a 3×3 matrix, and the gradient 0.318. The copy stays beside a method for
# either of the two, and where a slope flows through a sum for which the author has the method, the call is refused.
using LogExpFunctions: LogExpFunctions, logsumexp
const A_BLOCK = :(SubArray{Float64,2})
const BLOCKS_OF_DATA = "y = [1.1, 0.4, 0.6]; K = y * y'; F = Float32.(K); n = [1, 2, 3]; N = n * n'"
over_blocks(made, body) = "($made; s = 0.0; for j in 1:3; s += q[1] * sum(abs2, $body); end; s)"
fills(f, T) = :(Core.kwcall(by::NamedTuple, ::typeof($f), a::$T) = fill(7.0, 1, size(a, 2)))
const FOR_ONE_OF_THE_TWO = [
    ("sum(K[:, j:j]; dims = 1)", sum, "a matrix", :(Base.sum(a::Matrix{Float64}; dims = :) = fill(7.0, 1, size(a, 2))), :refused),
    ("sum(K[:, 1:j]; dims = 2)", sum, "a matrix", :(Base.sum(a::Matrix{Float64}; dims = :) = fill(7.0, size(a, 1), 1)), :refused),
    ("sum(K[:, j:j]; dims = 1)", sum, "a matrix, by `kwcall`", fills(sum, Matrix{Float64}), :refused), ("sum(K[:, j:j]; dims = 1)", sum, "a view, by `kwcall`", fills(sum, A_BLOCK), :right),
    ("sum(K[:, j:j]; dims = 1)", mapreduce, "a view, by `kwcall`", :(Core.kwcall(by::NamedTuple, ::typeof(mapreduce), f, op, a::$A_BLOCK) = fill(7.0, 1, size(a, 2))), :right),
    ("logsumexp(K[:, j:j]; dims = 1)", logsumexp, "a view", :(LogExpFunctions.logsumexp(a::$A_BLOCK; dims = :) = fill(7.0, 1, size(a, 2))), :right),
    ("logsumexp(K[:, 1:j]; dims = 2)", logsumexp, "a view", :(LogExpFunctions.logsumexp(a::$A_BLOCK; dims = :) = fill(7.0, size(a, 1), 1)), :right),
    ("logsumexp(K[:, j:j]; dims = 1)", logsumexp, "a matrix", :(LogExpFunctions.logsumexp(a::Matrix{Float64}; dims = :) = fill(7.0, 1, size(a, 2))), :refused),
    ("logsumexp(K[:, j:j]; dims = 1)", logsumexp, "a view, by `kwcall`", fills(logsumexp, A_BLOCK), :right), ("logsumexp(K[:, j:j]; dims = 1)", logsumexp, "a matrix, by `kwcall`", fills(logsumexp, Matrix{Float64}), :refused),
    # `nothing` where the slope is not asked for: what a product runs with one is a limit that the changelog names.
    ("K * K[:, j:j]", mul!, "a view", :(LinearAlgebra.mul!(y::Matrix{Float64}, a::Matrix{Float64}, x::$A_BLOCK, c::Number, d::Number) = fill!(y, 7.0)), nothing),
    ("K * K[:, j:j]", mul!, "a matrix", :(LinearAlgebra.mul!(y::Matrix{Float64}, a::Matrix{Float64}, x::Matrix{Float64}, c::Number, d::Number) = fill!(y, 7.0)), nothing),
    ("N * N[:, j]", mul!, "a view", :(LinearAlgebra.mul!(y::Vector{Int}, a::Matrix{Int}, x::SubArray{Int,1}, c::Number, d::Number) = fill!(y, 7)), nothing),
    ("Symmetric(K) * K[:, j]", mul!, "a view", :(LinearAlgebra.mul!(y::Vector{Float64}, a::Symmetric{Float64,Matrix{Float64}}, x::$A_VIEW, c::Number, d::Number) = fill!(y, 7.0)), nothing),
    # Julia multiplies two at a time, which can give other numbers than the whole, with a number in front in the same step, and a row from behind: `(N[:, j:j]' * n)'`.
    ("K * F * F[:, j:j]", mul!, "a view", :(LinearAlgebra.mul!(y::Matrix{Float32}, a::Matrix{Float32}, x::SubArray{Float32,2}, c::Number, d::Number) = fill!(y, 7.0f0)), nothing),
    ("2.0 * K * K[:, j:j]", mul!, "a view, with a number", :(LinearAlgebra.mul!(y::Matrix{Float64}, a::Matrix{Float64}, x::$A_BLOCK, c::Float64, d::Bool) = fill!(y, 7.0)), nothing),
    ("n' * N[:, j:j]", mul!, "the matrix `x'` of a view", :(LinearAlgebra.mul!(y::Vector{Int}, a::Adjoint{Int,<:SubArray{Int,2}}, x::Vector{Int}, c::Number, d::Number) = fill!(y, 7)), nothing)]
@testset "a block that a loop reads stays a copy beside a method for a copy or a view of it, `$(nameof(f))` for $what: $body" for (body, f, what, method, with_a_slope) in FOR_ONE_OF_THE_TWO
    m = a_module()
    Core.eval(m, :(using LogExpFunctions))
    kernel, plain = a_kernel(m, over_blocks(BLOCKS_OF_DATA, body))
    has_a_view(kernel) = occursin(r"\bview\(", string(late(code_expr, gradient_of(kernel))))
    @test verdict(kernel, plain) === :right
    @test has_a_view(kernel)
    # A function of the author's own with a keyword, which the kernel does not call.
    @test beside_methods(() -> has_a_view(kernel), m, f, () -> Core.eval(m, :(shown(a::Union{$A_BLOCK,SubArray{Int,1},$A_VIEW}; by = 1.0) = by)))
    beside_methods(m, f, () -> Core.eval(m, method)) do
        @test verdict(kernel, plain) === :right
        @test !has_a_view(kernel)
    end
    # With a slope, inside of a loop and outside.
    with_a_slope === nothing || for line in (over_blocks("K = q * q'", body), "(K = q * q'; j = 2; q[1] * sum(abs2, $body))")
        kernel, plain = a_kernel(m, line)
        @test verdict(kernel, plain) === :right
        @test beside_methods(() -> verdict(kernel, plain), m, f, () -> Core.eval(m, method)) === with_a_slope
    end
end
# The kernel has none of the arrays below: a loop's vectors or matrices side by side, and the slopes of single entries. Without the refusal the first
# `setindex!` gave 11.63 for 3.46 and the slopes [-4.48, 17.02, -13.81] for [1.34, 5.41, -0.81], the `getindex` of one entry the slopes [38.96, 42.48, 17.60]
# for [2.81, 5.81, -3.55], and in `READS_A_PART`, with a matrix `A` as the input, 7.3 for 0.3 as the slope of each entry.
const CARRIES_MATRICES = "(X = q * q'; for t in 1:2; X = X .* 0.5 .+ q * q'; end; X[1, 2] * X[2, 3])"
const READS_A_PART = ("(A = q * q'; s = 0.0; for j in 1:2; s += dot(view(A, :, j), [0.3, 0.6, 0.9]); end; s)", "(A = q * q'; dot(view(A, :, 1), [0.3, 0.6, 0.9]))")
const FOR_THE_GRADIENTS_OWN = [
    ("(x = copy(q); for t in 1:3; x = x .* sin.(x) .+ q; end; dot(x, q))", setindex!, :(Base.setindex!(A::Matrix{Float64}, x::Vector{Float64}, ::Colon, j::Int) = (foreach(i -> A[i, j] = 2 * x[i], eachindex(x)); A))),
    (IN_LOOPS[1], getindex, A_COLUMN),
    (IN_LOOPS[1], getindex, ONE_ENTRY), (IN_LOOPS[1], size, :(Base.size(A::Matrix{Float64}, d::Int) = 1)),
    (CARRIES_MATRICES, setindex!, :(Base.setindex!(A::Array{Float64,3}, X::Matrix{Float64}, ::Colon, ::Colon, k::Int) = (foreach(i -> A[i, 1, k] = 7.0, axes(X, 1)); A))),
    (CARRIES_MATRICES, getindex, :(Base.getindex(A::SubArray{Float64,2,Array{Float64,3}}, k::Int) = 7.0)),
    [(line, getindex, ONE_ENTRY) for line in READS_A_PART]...,
    (READS_A_PART[1], setindex!, :(Base.setindex!(A::Matrix{Float64}, v::Float64, i::Int, j::Int) = (unsafe_store!(pointer(A), 2v, i + (j - 1) * size(A, 1)); A)))]
@testset "a method for an array that only the gradient has is refused, $f: $line" for (line, f, method) in FOR_THE_GRADIENTS_OWN
    m = a_module()
    kernel, plain = a_kernel(m, line)
    @test verdict(kernel, plain) === :right
    # Not one for whole numbers.
    @test beside_methods(() -> verdict(kernel, plain), m, getindex, () -> Core.eval(m, :(Base.getindex(A::Matrix{Int8}, ::Colon, j::Int) = Int8[]))) === :right
    beside_methods(m, f, () -> Core.eval(m, method)) do
        @test verdict(kernel, plain) === :refused
        @test_throws Regex(string("you have a method for `", nameof(f), "`.* makes such an array for itself"), "s") gradient_of(kernel)
    end
end
# The core knows no module for a line that is one bare call, nor for one in a `scan`. The methods of every package that is loaded count as the
# author's there, and most packages have one that takes anything, such as Compat's `Iterators.cycle(xs, n)`. That is no reason to copy the columns.
module WithoutAModule
using ReactiveKernels, LinearAlgebra
@kernel scans_columns(q::Vector{Float64}, X::Matrix{Float64}) = begin
    xs = eachcol(X)
    ys::Vector{Float64} = scan(xs; init = q) do s, x
        t = tanh.(s .* 0.5 .+ x)
        t, dot(t, x)
    end
    lp::Float64 = sum(ys)
end
@traceable function rows(q, X)
    s = 0.0
    for i in axes(X, 2)
        x = X[:, i]
        s += dot(x, q) + sum(abs2, x)
    end
    s
end
@kernel beside_a_bare_call(q::Vector{Float64}, X::Matrix{Float64}) = begin
    r = rows(q, X)
    t = sum(q)
    lp::Float64 = r + t
end
end
views_in(kernel) = length(collect(eachmatch(r"\bview\(", string(late(code_expr, gradient_of(kernel))))))
@testset "a package that is loaded does not make the gradient copy its columns" begin
    @test views_in(WithoutAModule.scans_columns) == 6
    @test views_in(WithoutAModule.beside_a_bare_call) == 1
    # But for a method that gets a view alone, and not one for a view of another array, as the core has for a `quantile` of its device arrays.
    package = only(filter(m -> nameof(m) === :LogExpFunctions, Base.loaded_modules_array()))
    theirs() = filter(m -> m.module === package, collect(methods(sum)))
    args = (copy(AT), [0.2 -0.4; 1.1 0.5; -0.7 0.8])
    alone = late(late(prepare, gradient_of(WithoutAModule.beside_a_bare_call)), args...)
    @test isempty(theirs())
    try
        Core.eval(package, :(Base.sum(::typeof(abs2), ::SubArray{Float64,1}) = 7.0))
        @test views_in(WithoutAModule.beside_a_bare_call) == 0
        @test late(late(prepare, gradient_of(WithoutAModule.beside_a_bare_call)), args...) == alone
        foreach(Base.delete_method, theirs())
        Core.eval(package, :(Base.sum(::typeof(abs2), x::(Union{SubArray{S,1,<:BitArray},Base.ReshapedArray{S,1,<:BitArray}} where {S<:Real})) = 7.0))
        @test views_in(WithoutAModule.beside_a_bare_call) == 1
    finally
        foreach(Base.delete_method, theirs())
    end
end
# A method that needs an object of a package does not run where the kernel has nothing of that package. For ZipFile's `write(::Writer, ::SubArray)`, which comes
# with some of the example models, the gradient of a hidden Markov model copied its columns in every pass. One module here stands for the package with the
# types, and one for an extension with methods for them. Nothing in Julia calls `bitreverse` with an array, so no code has to be compiled anew.
import LogExpFunctions, MutatingFunctions
const HAS_THE_TYPES, EXTENDS_IT = LogExpFunctions, MutatingFunctions
Core.eval(HAS_THE_TYPES, :(module OfAnotherPackage; abstract type Kind end; struct Writer <: Kind; level::Int; end; abstract type Tracer <: Real end; ours(x) = x; end))
struct OfThisFile <: HAS_THE_TYPES.OfAnotherPackage.Kind end
function views_beside(kernel, package, method)
    before = collect(methods(bitreverse))
    try
        Core.eval(package, Expr(:block, :(using LinearAlgebra: Diagonal), :(const $(gensym()) = nothing), method))
        return views_in(kernel)
    finally
        foreach(Base.delete_method, setdiff(collect(methods(bitreverse)), before))
    end
end
const NEEDS_THEIRS = let P = HAS_THE_TYPES.OfAnotherPackage, V = SubArray{Float64,1}
    ["ZipFile's `write`" => :(Base.bitreverse(w::$(P.Writer), x::SubArray{T,N,A}) where {T,N,A<:Array} = 7.0), "a vector of theirs" => :(Base.bitreverse(x::$V, y::Vector{<:$(P.Tracer)}) = 7.0),
        "a type of theirs" => :(Base.bitreverse(::Type{<:$(P.Kind)}, x::$V) = 7.0), "a number of theirs in the view" => :(Base.bitreverse(x::SubArray{T}, y::T) where {T<:$(P.Tracer)} = 7.0),
        "in a tuple" => :(Base.bitreverse(x::$V, t::Tuple{$(P.Writer),Any}) = 7.0), "their function" => :(Base.bitreverse(::typeof($(P.ours)), x::$V) = 7.0)]
end
const RUNS_WITHOUT = let P = HAS_THE_TYPES.OfAnotherPackage, V = SubArray{Float64,1}
    ["a view alone" => :(Base.bitreverse(x::$V) = 7.0), "a number instead" => :(Base.bitreverse(x::$V, y::Union{$(P.Writer),Float64}) = 7.0), "a view or theirs" => :(Base.bitreverse(x::Union{$V,$(P.Writer)}) = 7.0),
        "one of two vectors" => :(Base.bitreverse(x::$V, y::Union{Vector{Float64},Vector{<:$(P.Tracer)}}) = 7.0), "any type" => :(Base.bitreverse(x::$V, y::T) where {T} = 7.0),
        "behind two of any type" => :(Base.bitreverse(f, op, x::$V) = 7.0), "none of theirs behind it" => :(Base.bitreverse(x::$V, ys::$(P.Writer)...) = 7.0),
        "a tuple that can be empty" => :(Base.bitreverse(x::$V, ys::Tuple{Vararg{$(P.Writer)}}) = 7.0), "its own number" => :(Base.bitreverse(x::SubArray{T}, y::Vector{T}) where {T<:Real} = 7.0),
        "a type of the standard library" => :(Base.bitreverse(x::$V, D::Diagonal) = 7.0)]
end
@testset "a method that needs an object of another package does not make the gradient copy its columns: $what" for (what, method) in NEEDS_THEIRS, package in (HAS_THE_TYPES, EXTENDS_IT)
    @test views_beside(WithoutAModule.scans_columns, package, method) == 6
end
# Two of the views are the kernel's own, those of `eachcol`.
@testset "but one that can run without such an object does: $what" for (what, method) in RUNS_WITHOUT
    @test views_beside(WithoutAModule.scans_columns, HAS_THE_TYPES, method) == 2
end
# The last can hold anything, so what the other packages of the session have counts too.
@testset "and one that needs it, where the kernel has a `$T`" for (T, needed) in let P = HAS_THE_TYPES.OfAnotherPackage
        [Vector{P.Writer} => P.Writer, Vector{OfThisFile} => P.Kind, Vector{Tuple{Int,P.Writer}} => P.Writer, Vector{typeof(P.ours)} => typeof(P.ours), Vector{Type{P.Writer}} => Type{P.Writer}, Vector{Any} => P.Writer]
    end
    kernel = Core.eval(WithoutAModule, :(@kernel scans_beside_an_object(q::Vector{Float64}, X::Matrix{Float64}, held::$T) = begin
        xs = eachcol(X)
        ys::Vector{Float64} = scan(xs; init = q) do s, x
            t = tanh.(s .* 0.5 .+ x)
            t, dot(t, x)
        end
        lp::Float64 = sum(ys) * length(held)
    end))
    T === Vector{Any} || @test late(views_in, kernel) == 6
    @test late(views_beside, kernel, EXTENDS_IT, :(Base.bitreverse(x::SubArray{Float64,1}, w::$needed) = 7.0)) == 2
end
# With `Float32`: Julia itself does not get by with another `getindex` for a `Vector{Float64}`. Without the refusal the
# slope of the first line was 164.01 for 3.04 beside this one: the gradient reads there the numbers that it has kept of each pass.
# Those of `dot(view(q, 1:2), Float32[2, 3])` were [7, 7, 7] for [2, 3, 0], as it reads the slopes that it adds up.
# Such a method makes Julia compile most of its own code anew, which takes a minute and more, so there are only two.
@testset "the same for a `Vector{Float32}`, $f: $line" for (T, x, line, f, method) in ((:Float32, 0.3f0, "(s = 0.5f0; for t in 1:3; s = s * sin(s) + q; end; s)", getindex, :(Base.getindex(x::Vector{Float32}, i::Int) = 7f0)),
        (:(Vector{Float32}), Float32[0.3, 0.6, 0.9], "(s = 0f0; for j in 1:2; s += dot(view(q, j:j+1), Float32[2, 3]); end; s)", setindex!,
            :(Base.setindex!(x::Vector{Float32}, v::Float32, i::Int) = (unsafe_store!(pointer(x), 2v, i); x))))
    m = a_module()
    kernel, plain = Core.eval(m, Meta.parse("@kernel row(q::$T) = begin; lp::Float32 = $line; end")), Core.eval(m, Meta.parse("q -> $line"))
    value, slope = late(late(prepare, gradient_of(kernel)), copy(x))
    # The line is asked for its slopes with twice the digits.
    exact = Float64.(x)
    along(by) = late(plain, x isa Number ? exact + by : exact .+ by)
    @test value ≈ late(plain, copy(x))
    @test sum(slope) ≈ (along(1e-5) - along(-1e-5)) / 2e-5 rtol = 1e-5
    @test_throws "you have a method for `$(nameof(f))` of a `Vector{Float32}`" beside_methods(() -> gradient_of(kernel), m, f, () -> Core.eval(m, method))
end
# Calls that the gradient writes in another form, each beside a method of the author's that runs in one of the two forms only. These are known to be
# wrong, and the changelog names them as a limit. The value and the slopes for Julia's: 2.7 and [7, 1, 0] for 1.05 and [1.5, 1, 0], where Julia reads the
# entry in the view's memory and the gradient `K[2, 1]`; 13.86 and [7.6, 8.2, 8.8] for 1.26 and [0.6, 1.2, 1.8], where the gradient makes `zero(y)` by
# `zeros`; and 2.64 and [0.8, 2.2, 1.2] for 30.0 and [14, 16, 18], where it reads `y[rows]` one entry after the other.
const ZEROS_OF_SEVENS = :(Base.zeros(::Type{Float64}, n::Int) = fill(7.0, n))
@testset "known to be wrong beside a method for `$f`: $line" for (line, f, method) in (
        ("(y = [1.1, 0.4, 0.6]; K = y .+ y'; view(K, :, 1)[2] * q[1] + q[2])", getindex, ONE_ENTRY),
        ("(y = [1.1, 0.4, 0.6]; sum((zero(y) .+ q) .* q))", zeros, ZEROS_OF_SEVENS),
        ("(y = [1.1, 0.4, 0.6]; rows = [2, 1, 3]; s = 0.0; for t in 1:2; s += sum(y[rows] .* q); end; s)", getindex, :(Base.getindex(x::Vector{Float64}, i::Vector{Int}) = [7.0, 8.0, 9.0])))
    m = a_module()
    kernel, plain = a_kernel(m, line)
    @test verdict(kernel, plain) === :right
    @test_broken beside_methods(() -> verdict(kernel, plain), m, f, () -> Core.eval(m, method)) in (:right, :refused)
end
# By this the models of RKPPL and BRM read the effect of a group in every row. Of a `Vector` it makes the view itself and runs no method for `view`.
# Of every other entry of one it calls `view`.
@testset "the core's gather beside a method of the author's for `view`: $line" for (line, T, with_method) in (
        ("sum(ReactiveKernels._readonly_gather(q, [1, 3, 1])) * q[2]", :(Vector{Float64}), :right),
        ("(y = [1.1, 0.4, 0.6]; sum(ReactiveKernels._readonly_gather(y, [1, 3, 1]) .* q))", :(Vector{Float64}), :right),
        ("sum(ReactiveKernels._readonly_gather(view(q, 1:2:3), [1, 2, 1])) * q[2]", :(SubArray{Float64,1}), :refused))
    m = a_module()
    kernel, plain = a_kernel(m, line)
    @test verdict(kernel, plain) === :right
    @test beside_methods(() -> verdict(kernel, plain), m, view, () -> Core.eval(m, :(Base.view(x::$T, i::Vector{Int}) = 7 .* x[i]))) === with_method
end
# Beside a method for the first, each of the others gives something else in Julia. All of them have a rule for their slope.
const RUNS_ANOTHER = [cosh => ("sech(q[1])",), sinh => ("csch(q[1])",), tanh => ("coth(q[1])",), acosh => ("asech(q[1])",), asinh => ("acsch(q[1])",), atanh => ("acoth(q[1] + 1)",),
    asin => ("acsc(q[1] + 1)", "asind(q[1])", "acscd(q[1] + 1)"), acos => ("asec(q[1] + 1)", "acosd(q[1])", "asecd(q[1] + 1)"), atan => ("acot(q[1])", "atand(q[1])", "acotd(q[1])"),
    asec => ("asecd(q[1] + 1)",), acsc => ("acscd(q[1] + 1)",), acot => ("acotd(q[1])",), sind => ("tand(q[1])", "cscd(q[1])", "cotd(q[1])"), cosd => ("tand(q[1])", "secd(q[1])", "cotd(q[1])"),
    tand => ("cotd(q[1])",), sinpi => ("sinc(q[1])",), rad2deg => ("asind(q[1])", "acosd(q[1])", "atand(q[1])", "asecd(q[1] + 1)", "acscd(q[1] + 1)", "acotd(q[1])")]
@testset "a step that runs another function with a method of the author's is refused: $line beside `$f`" for (f, lines) in RUNS_ANOTHER, line in lines
    m = a_module()
    kernel, plain = a_kernel(m, line)
    @test verdict(kernel, plain) === :right
    takes_julias_place(f, (Float64,)) || @test beside_methods(() -> verdict(kernel, plain), m, f, () -> define_inside(m, f, (Float64,), :x1)) === :refused
end
