# `~` statements and plates: each model is lowered, bound and built by RKPPL,
# and its coordinate count and log density are compared with what the
# statement means when every Julia expression in it has Julia's meaning.
#
#   julia --project=<env> benchmark/julia_syntax_audit/statements.jl [limit]
#
# `expect` is `:refuse` where Julia rejects an expression in the statement (a
# scalar law's constructor given an array, a broadcast of unequal axes), or
# `(coordinates, u -> log density)` otherwise. Every latent is an unbounded
# Normal, so its packed coordinates are its values in declaration order.
using ReactiveKernelsPPL, LinearAlgebra, Statistics

const D = (;
    a = 0.2, s = 0.8, N = 3, K = 4,
    m4 = [1.0, 2.0, 3.0, 4.0],
    y3 = [0.1, 0.4, -0.3], mu3 = [0.5, -0.5, 1.0], s3 = [0.5, 1.0, 2.0], s2 = [0.5, 1.0],
    Y = [0.1 0.4; -0.3 0.2; 0.9 -1.1], c2 = [0.3, -0.4],
    X = [1.0 2.0; 3.0 4.0; 5.0 6.0],
    yy = [[0.1, 0.2], [0.3], [0.4, 0.5, 0.6]], mm = [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]],
)

nl(x, m, s) = -0.5 * log(2π) - log(s) - 0.5 * ((x - m) / s)^2
nls(x, m, s) = sum(nl.(x, m, s))

# A model module whose own `exp` is not Base's: in Julia a call in that module
# reaches the module's function.
module Shadowed
exp(x::Real) = 7.0 + x
end

struct Case
    label::String
    model::Expr
    conditioned::Tuple
    expect::Any
    mod::Module
end
Case(label, model, conditioned::Tuple, expect) = Case(label, model, conditioned, expect, Main)
Case(label, model, expect) = Case(label, model, (), expect, Main)

const CASES = Case[
    # Latent declarations
    Case("scalar latent", :(z ~ Normal(0, 1)), (1, u -> nl(u[1], 0, 1))),
    Case("undotted law with zeros(4)", :(z ~ Normal(zeros(4), 1)), :refuse),
    Case("undotted law with a bound vector mean", :(z ~ Normal(m4, 1)), :refuse),
    Case("undotted law with a bound vector scale", :(z ~ Normal(0, s3)), :refuse),
    Case("undotted law with a vector literal", :(z ~ Normal([1.0, 2.0], 1)), :refuse),
    Case("undotted tilde on a declared axis", :(z[1:4] ~ Normal(0, 1)), :refuse),
    Case("dotted tilde, shared law", :(z[1:4] .~ Normal(0, 1)), (4, u -> nls(u, 0, 1))),
    Case("dotted tilde, dotted law", :(z[1:4] .~ Normal.(0, 1)), (4, u -> nls(u, 0, 1))),
    Case("dotted tilde, bound extent", :(z[1:K] .~ Normal.(0, 1)), (4, u -> nls(u, 0, 1))),
    Case("dotted tilde, vector means", :(z[1:4] .~ Normal.(m4, 1)), (4, u -> nls(u, D.m4, 1))),
    Case("dotted tilde, undotted law with vector", :(z[1:4] .~ Normal(m4, 1)), :refuse),
    Case("dotted tilde, unequal axes 3 and 4", :(z[1:3] .~ Normal.(m4, 1)), :refuse),
    Case("matrix destination against a 4-vector", :(z[1:2, 1:2] .~ Normal.(m4, 1)), :refuse),
    Case("matrix destination, column means", :(z[1:3, 1:2] .~ Normal.(mu3, 1)),
        (6, u -> nls(reshape(u, 3, 2), D.mu3, 1))),
    Case("matrix destination, row means", :(z[1:3, 1:2] .~ Normal.(c2', 1)),
        (6, u -> nls(reshape(u, 3, 2), D.c2', 1))),
    Case("vector destination against a row", :(z[1:4] .~ Normal.(m4', 1)), :refuse),
    Case("scalar latent, reduction argument", :(z ~ Normal(sum(mu3), 1)),
        (1, u -> nl(u[1], sum(D.mu3), 1))),
    Case("scalar latent, vector times vector", :(z ~ Normal(mu3 * mu3, 1)), :refuse),
    Case("scalar latent, adjoint times vector", :(z ~ Normal(mu3' * mu3, 1)),
        (1, u -> nl(u[1], D.mu3' * D.mu3, 1))),
    # Observations
    Case("vector observation, undotted, vector mean", :(y3 ~ Normal(mu3, s)), (:y3,), :refuse),
    Case("vector observation, undotted, scalar law", :(y3 ~ Normal(a, s)), (:y3,), :refuse),
    Case("vector observation, dotted tilde, shared law", :(y3 .~ Normal(a, s)), (:y3,),
        (0, u -> nls(D.y3, D.a, D.s))),
    Case("vector observation, dotted both", :(y3 .~ Normal.(mu3, s)), (:y3,),
        (0, u -> nls(D.y3, D.mu3, D.s))),
    Case("vector observation, dotted tilde, undotted law with vector", :(y3 .~ Normal(mu3, s)),
        (:y3,), :refuse),
    Case("vector observation, vector scale", :(y3 .~ Normal.(mu3, s3)), (:y3,),
        (0, u -> nls(D.y3, D.mu3, D.s3))),
    Case("vector observation, scale of another length", :(y3 .~ Normal.(mu3, s2)), (:y3,), :refuse),
    Case("matrix observation, column means", :(Y .~ Normal.(mu3, s)), (:Y,),
        (0, u -> nls(D.Y, D.mu3, D.s))),
    Case("matrix observation, row means", :(Y .~ Normal.(c2', s)), (:Y,),
        (0, u -> nls(D.Y, D.c2', D.s))),
    Case("matrix observation against a 2-vector", :(Y .~ Normal.(c2, s)), (:Y,), :refuse),
    Case("vector observation against a row of means", :(y3 .~ Normal.(mu3', s)), (:y3,),
        (0, u -> nls(D.y3, D.mu3', D.s))),
    Case("scalar observation", :(a ~ Normal(0, s)), (:a,), (0, u -> nl(D.a, 0, D.s))),
    # Arithmetic in law arguments
    Case("location: scalar .+ vector", quote
            x ~ Normal(0, 1)
            y3 .~ Normal.(x .+ mu3, s)
        end, (:y3,), (1, u -> nl(u[1], 0, 1) + nls(D.y3, u[1] .+ D.mu3, D.s))),
    Case("location: scalar + vector", quote
            x ~ Normal(0, 1)
            y3 .~ Normal.(x + mu3, s)
        end, (:y3,), :refuse),
    Case("location: scalar * vector", quote
            x ~ Normal(0, 1)
            y3 .~ Normal.(x * mu3, s)
        end, (:y3,), (1, u -> nl(u[1], 0, 1) + nls(D.y3, u[1] * D.mu3, D.s))),
    Case("location: vector * vector", :(y3 .~ Normal.(mu3 * mu3, s)), (:y3,), :refuse),
    Case("location: exp(vector)", :(y3 .~ Normal.(exp(mu3), s)), (:y3,), :refuse),
    Case("location: exp.(vector)", :(y3 .~ Normal.(exp.(mu3), s)), (:y3,),
        (0, u -> nls(D.y3, exp.(D.mu3), D.s))),
    Case("location: X * b", quote
            b[1:2] .~ Normal.(0, 1)
            y3 .~ Normal.(X * b, s)
        end, (:y3,), (2, u -> nls(u, 0, 1) + nls(D.y3, D.X * u, D.s))),
    Case("location: X .* b", quote
            b[1:2] .~ Normal.(0, 1)
            y3 .~ Normal.(X .* b, s)
        end, (:y3,), :refuse),
    Case("location: vector * declared vector", quote
            b[1:3] .~ Normal.(0, 1)
            y3 .~ Normal.(mu3 * b, s)
        end, (:y3,), :refuse),
    Case("location: vector .* declared vector", quote
            b[1:3] .~ Normal.(0, 1)
            y3 .~ Normal.(mu3 .* b, s)
        end, (:y3,), (3, u -> nls(u, 0, 1) + nls(D.y3, D.mu3 .* u, D.s))),
    Case("location: declared vector + data vector", quote
            b[1:3] .~ Normal.(0, 1)
            y3 .~ Normal.(mu3 + b, s)
        end, (:y3,), (3, u -> nls(u, 0, 1) + nls(D.y3, D.mu3 + u, D.s))),
    Case("location: declared vector + scalar", quote
            b[1:3] .~ Normal.(0, 1)
            y3 .~ Normal.(b + a, s)
        end, (:y3,), :refuse),
    Case("location: declared vector ^ 2", quote
            b[1:3] .~ Normal.(0, 1)
            y3 .~ Normal.(b ^ 2, s)
        end, (:y3,), :refuse),
    Case("location: declared vector / declared vector", quote
            b[1:3] .~ Normal.(0, 1)
            y3 .~ Normal.(b / b, s)
        end, (:y3,), :refuse),
    Case("observation under an undotted law of a declared vector", quote
            b[1:3] .~ Normal.(0, 1)
            y3 ~ Normal(b, s)
        end, (:y3,), :refuse),
    # Plates
    Case("plate: scalar latent per cell", quote
            @plate for i in 1:N
                z[i] ~ Normal(0, 1)
            end
        end, (3, u -> nls(u, 0, 1))),
    Case("plate: undotted law with zeros(4) per cell", quote
            @plate for i in 1:N
                z[i] ~ Normal(zeros(4), 1)
            end
        end, :refuse),
    Case("plate of four cells: undotted law with zeros(4)", quote
            @plate for i in 1:K
                z[i] ~ Normal(zeros(4), 1)
            end
        end, :refuse),
    Case("plate: nested explicit axis", quote
            @plate for i in 1:N
                z[i][1:K] .~ Normal.(0, 1)
            end
        end, (12, u -> nls(u, 0, 1))),
    Case("plate: dotted tilde over zeros(K)", quote
            @plate for i in 1:N
                z[i] .~ Normal.(zeros(K), 1)
            end
        end, (12, u -> nls(u, 0, 1))),
    Case("plate: scalar observation per cell", quote
            @plate for i in 1:N
                y3[i] ~ Normal(mu3[i], s)
            end
        end, (:y3,), (0, u -> nls(D.y3, D.mu3, D.s))),
    Case("plate: ragged cell, dotted", quote
            @plate for i in 1:N
                yy[i] .~ Normal.(mm[i], s)
            end
        end, (:yy,), (0, u -> sum(nls(D.yy[i], D.mm[i], D.s) for i in 1:3))),
    Case("plate: ragged cell, undotted law with a vector", quote
            @plate for i in 1:N
                yy[i] ~ Normal(mm[i], s)
            end
        end, (:yy,), :refuse),
    Case("plate: ragged cell, undotted tilde, scalar law", quote
            @plate for i in 1:N
                yy[i] ~ Normal(a, s)
            end
        end, (:yy,), :refuse),
    Case("plate: cell value exp of a vector", quote
            x ~ Normal(0, 1)
            @plate for i in 1:N
                r[i] = exp(mm[i]) .* x
                yy[i] .~ Normal.(r[i], s)
            end
        end, (:yy,), :refuse),
    Case("plate: cell value vector + scalar", quote
            x ~ Normal(0, 1)
            @plate for i in 1:N
                r[i] = mm[i] + x
                yy[i] .~ Normal.(r[i], s)
            end
        end, (:yy,), :refuse),
    Case("plate: cell value vector * vector", quote
            x ~ Normal(0, 1)
            @plate for i in 1:N
                r[i] = mm[i] * mm[i] .+ x
                yy[i] .~ Normal.(r[i], s)
            end
        end, (:yy,), :refuse),
    Case("plate: cell value vector .* vector .+ scalar", quote
            x ~ Normal(0, 1)
            @plate for i in 1:N
                r[i] = mm[i] .* mm[i] .+ x
                yy[i] .~ Normal.(r[i], s)
            end
        end, (:yy,), (1, u -> nl(u[1], 0, 1) +
            sum(nls(D.yy[i], D.mm[i] .* D.mm[i] .+ u[1], D.s) for i in 1:3))),
    Case("plate: scalar cell arithmetic", quote
            x ~ Normal(0, 1)
            @plate for i in 1:N
                r[i] = mu3[i] * x + a
                y3[i] ~ Normal(r[i], s)
            end
        end, (:y3,), (1, u -> nl(u[1], 0, 1) + nls(D.y3, D.mu3 .* u[1] .+ D.a, D.s))),
    # Definitions read before they are written, and rebinding
    Case("definition read before its statement", quote
            y3 .~ Normal.(mu, s)
            mu = x .+ mu3
            x ~ Normal(0, 1)
        end, (:y3,), :refuse),
    Case("scan to a length name nothing supplies", quote
            s0 ~ Normal(0, 1)
            @scan begin
                level[1] = s0
                for t in 2:T
                    level[t] = 0.5 * level[t - 1]
                end
            end
            y3 .~ Normal.(level, s)
        end, (:y3,), :refuse),
    Case("scan to a supplied length", quote
            s0 ~ Normal(0, 1)
            @scan begin
                level[1] = s0
                for t in 2:N
                    level[t] = 0.5 * level[t - 1]
                end
            end
            y3 .~ Normal.(level, s)
        end, (:y3,), (1, u -> nl(u[1], 0, 1) + nls(D.y3, u[1] .* [1.0, 0.5, 0.25], D.s))),
    Case("the model module's own exp, data operand", quote
            m = exp(a)
            y3 .~ Normal.(m, s)
        end, (:y3,), (0, u -> nls(D.y3, 7.0 + D.a, D.s)), Shadowed),
    Case("the model module's own exp, sampled operand", quote
            x ~ Normal(0, 1)
            m = exp(x)
            y3 .~ Normal.(m, s)
        end, (:y3,), (1, u -> nl(u[1], 0, 1) + nls(D.y3, 7.0 + u[1], D.s)), Shadowed),
    Case("the model module's own exp, dotted", quote
            x ~ Normal(0, 1)
            m = exp.(x .+ mu3)
            y3 .~ Normal.(m, s)
        end, (:y3,), (1, u -> nl(u[1], 0, 1) + nls(D.y3, 7.0 .+ u[1] .+ D.mu3, D.s)), Shadowed),
    Case("@inbounds on a definition", quote
            x ~ Normal(0, 1)
            @inbounds m = x .+ mu3
            y3 .~ Normal.(m, s)
        end, (:y3,), (1, u -> nl(u[1], 0, 1) + nls(D.y3, u[1] .+ D.mu3, D.s))),
    Case("@. on a definition", quote
            x ~ Normal(0, 1)
            m = @. x + mu3 * 2
            y3 .~ Normal.(m, s)
        end, (:y3,), (1, u -> nl(u[1], 0, 1) + nls(D.y3, u[1] .+ D.mu3 .* 2, D.s))),
    Case("a name assigned twice", quote
            x ~ Normal(0, 1)
            mu = x .+ mu3
            mu = mu .* 2
            y3 .~ Normal.(mu, s)
        end, (:y3,), (1, u -> nl(u[1], 0, 1) + nls(D.y3, (u[1] .+ D.mu3) .* 2, D.s))),
]

_short(e) = first(replace(sprint(showerror, e), '\n' => ' ', '\t' => ' '), 300)

function run_case(c::Case)
    stage = :lower
    names = Symbol[]
    total = -1
    value = NaN
    accepted = false
    message = ""
    try
        plan = lower_rkppl(c.model isa Expr && c.model.head === :block ? c.model :
            Expr(:block, c.model), D; conditioned = c.conditioned, mod = c.mod)
        stage = :bind
        bound = bind_data(plan, D)
        stage = :build
        built = build_kernel(bound)
        total = built.layout.total
        stage = :eval
        u = [0.3 + 0.17 * i - 0.01 * i^2 for i in 1:total]
        value = prepare_query(built, bound, :sampler)(u)
        accepted = true
    catch e
        message = string("[", stage, "] ", nameof(typeof(e)), ": ", _short(e))
    end
    class, expected = if c.expect === :refuse
        accepted ? ("ACCEPTS", "refuse") : ("refuse", "refuse")
    else
        n, f = c.expect
        u = [0.3 + 0.17 * i - 0.01 * i^2 for i in 1:n]
        want = f(u)
        text = string(n, " coordinates, log density ", round(want; sigdigits = 10))
        !accepted ? ("unsupported", text) :
            total == n && isapprox(value, want; rtol = 1e-9, atol = 1e-10) ? ("same", text) :
            ("DIFFERENT", text)
    end
    got = accepted ? string(total, " coordinates, log density ", round(value; sigdigits = 10)) : message
    return (; class, label = c.label,
        model = replace(string(Base.remove_linenums!(deepcopy(c.model))), r"\s*\n\s*" => "; "),
        expected, got)
end

function main(args)
    limit = isempty(args) ? typemax(Int) : parse(Int, args[1])
    out = joinpath(@__DIR__, "results", "statements.tsv")
    mkpath(dirname(out))
    counts = Dict{String,Int}()
    open(out, "w") do io
        println(io, join(("class", "label", "model", "julia", "rkppl"), '\t'))
        for (i, c) in enumerate(CASES)
            i > limit && break
            row = run_case(c)
            counts[row.class] = get(counts, row.class, 0) + 1
            println(io, join((row.class, row.label, row.model, row.expected, row.got), '\t'))
            flush(io)
            println(rpad(row.class, 12), row.label, "\n    model:    ", row.model,
                "\n    expected: ", row.expected, "\n    rkppl:    ", row.got)
        end
    end
    println("GROUP statements ", join(("$k=$v" for (k, v) in sort!(collect(counts))), " "))
end

main(ARGS)
