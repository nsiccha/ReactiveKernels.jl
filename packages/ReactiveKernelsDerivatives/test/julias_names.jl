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
        try Core.eval(own, :($name(xs...) = $other($f(xs...)))); Core.eval(own, :(using LinearAlgebra)); name === :sin || Core.eval(own, :(by_entry(x) = sin(x) * x)) catch; continue end
        k, p = a_kernel(own, line)
        push!(rows, "own `$name`" => verdict(k, p))
    end
    g = try gradient_of(kernel) catch e
        e isa GradientError || rethrow()
        line in NOT_TAKEN || push!(rows, "the line as it stands" => string("refused, so nothing is tried beside it: ", first(sprint(showerror, e), 200)))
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
const NOT_TAKEN = ("(n = -1; (1^n isa Int ? 7.0 : 1.0) * q[1])", "sum([a^2 for a in q])", "sum(a * q[1] for a in q)", "(x = zeros(3); x[1] += q[2]; x[2] = q[1]; sum(x .* q))", "sum(map(abs2, q))", "prod(q)", "norm(q)",
    "(x = copy(q); x[1] *= q[2]; x[2] /= q[1]; x[3] -= q[1]; sum(x .* q))", "sum(reverse(q) .* q)", "q[end] * q[begin]", "sum(fill(q[1], 3) .* q)")
# Before the first method is added: Julia 1.10 and 1.11 need not infer a function again as before when its method, of unknown type, is gone.
@testset "each line as it stands: $line" for line in strip.(NAMED_LINES)
    @test verdict(a_kernel(a_module(), line)...) === (line in NOT_TAKEN ? :refused : :right)
end
@testset "each name of Julia's with another meaning: $line" for line in strip.(NAMED_LINES)
    for (what, v) in variants(line)
        # `v` says what is wrong, if something is.
        @test (what, v) in ((what, :right), (what, :refused), (what, :throws))
    end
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
        rows = [(line, a_kernel(m, line)...) for line in strip.(NAMED_LINES) if !(line in NOT_TAKEN)]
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
