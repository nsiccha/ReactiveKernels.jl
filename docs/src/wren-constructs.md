# Wren program constructs

A Wren model states latents drawn in a loop, recurrences, arrays over labels, joint draws and submodel calls with constructs of its own. `to_wren` and `wren_source` write each as a Wren author would, keeping every loop and every size a runtime value, so the function's text does not change with the data. [Wren models](wren.md) describes the translation itself; these constructs translate towards Wren only.

```@example constructs
using ReactiveKernelsPPL
using ReactiveKernelsPPL: to_wren, wren_source
using WrenCore: WrenCore
using WrenDists: WrenDists

@rkppl shifted(x, s) = begin
    a ~ Normal(0, s)
    r = a .+ x
    return r
end

walk = @rkppl begin
    phi ~ Uniform(-1, 1)
    @scan begin
        h[1] ~ Normal(0, 1)
        for t in 2:T
            h[t] ~ Normal(phi * h[t - 1], 1.0)
        end
    end
    k ~ shifted(x, 2.0)
    @plate for i in eachindex(y)
        z[i] ~ Normal(h[i] + k[i], 0.5)
        y[i] ~ Normal(z[i], 0.5)
    end
end

walk_plan = walk(; T=3, x=[0.1, 0.2, 0.3]) | (; y=[1.0, 2.0, 1.5])
wren_source(walk_plan; name=:walk)
```

The same function serves every length of `y` and number of steps `T`. At a point, the program's density and the Wren model's agree:

```@example constructs
walk_point = (; phi=0.3, h=[0.2, -0.1, 0.4], k=(; a=0.5), z=[0.6, 0.3, 0.9])
walk_built = build_kernel(walk_plan)
walk_u = unconstrain(walk_built.layout, walk_point)
walk_density = prepare_query(walk_built, walk_plan, :sampler)
walk_model = to_wren(walk_plan; name=:walk)
wren_point = WrenCore.VarNamedTuple(; walk_point..., k=WrenCore.VarNamedTuple(; walk_point.k...))
(walk_density(walk_u) - logjac(walk_built.layout, walk_u), WrenCore.logjoint(walk_model, wren_point))
```

## The constructs

| `@rkppl` | Wren |
| --- | --- |
| `@plate for i in eachindex(y) … z[i] ~ D(a, b) … end`, `z` latent | `z = Vector{Float64}(undef, length(y))`, then `for i = eachindex(y) … z[i] ~ D(a, b) … end` |
| `@scan begin h[1] ~ D(…); for t in 2:T h[t] ~ D(h[t - 1], …) end end` | `h = Vector{Float64}(undef, T)`, `h[1] ~ D(…)`, then the same loop |
| a step draw `e ~ D(…)` in a scan from `t = 2` | `e = Vector{Float64}(undef, T - 1)`, then `e[t - 1] ~ D(…)` in the loop |
| `c[levels(g)] .~ D(a, b)`, read as `c[g]` or `c[g[i]]` | `@iid c ~ D(a, b) size = length(levels(g))`, `g_code = Int.(indexin(g, levels(g)))`, read as `c[g_code]` or `c[g_code[i]]` |
| `b[1:K] ~ MvNormal(m, S)` | `b ~ MvNormalScale(m, cholesky(Symmetric(S)).L)` |
| `b[1:K] ~ MvNormalCholesky(m, L)` | `b ~ MvNormalScale(m, L)` |
| `p ~ Dirichlet(alpha)`, `q ~ Dirichlet(3, a)` | `p ~ Dirichlet(alpha)`, `q ~ Dirichlet(fill(a, 3))` |
| `eachrow(B[levels(g), 1:K]) .~ MvNormal(m, S)` | `B = Matrix{Float64}(undef, length(levels(g)), K)`, then `B[j, :] ~ MvNormalScale(…)` for each row `j` |
| `eachrow(hcat(c1, c2, c3)) .~ Multinomial.(N, Ref(p))`, observed | `columns = hcat(c1, c2, c3)`, then `@observe columns[i, :] ~ Multinomial(N[i], p)` for each row `i` |
| `z ~ sm(x, 2.0)`, `@rkppl sm(x, s) = begin … end` | `z_value = (z ~ sm(x, 2.0))`, `@wren function sm(x, s) … end` |
| `y ~ stream(x)`, `y` observed, `stream` returning its observed response | `y ~ stream(x, y)`: the observations are the submodel's last argument |
| a read of a call's local, `z.r` | the submodel returns `(; value, r)`, read as `z_parts.r` |
| a read of a local of a call the body makes, `z.w.b` | the submodel returns `(; value, w_b)`, read as `z_parts.w_b` |
| `z ~ v(x)`, `v = merge(sm, :(a ~ D), (; b = 0.25))` | the function of `v`'s body: `a ~ D`, and `b = 0.25` in place of `b`'s draw |
| `v = merge(sm, :(w.tau ~ D))`, `w ~ sw(…)` in `sm`'s body | `w ~ sw(…)` calls the function of `merge(sw, :(tau ~ D))`, named `sw_` where `sw`'s own function is written too; a name of `sm` that `D` reads is passed to it as a last argument |
| `@plate for i in eachindex(y) col[i] ~ sm(x[i]) … end` | `col = Vector{Any}(undef, length(y))`, then `col_value[i] = (col[i] ~ sm(x[i]))` in the loop |
| a read of a local of those calls, `col[i].b` or `col.b` | the submodel returns `(; value, b)`, and `col_b[i] = col_parts.b`; read as `col_b[i]` or `col_b` |

A latent integer, such as `z[i] ~ Poisson(lam)` in a `@plate`, is drawn into a `Vector{Int}`.

## Names

Both languages name the draws of a submodel call by their paths: `z ~ sm(…)` draws `z.a` in each. They differ in what `z` names. In an `@rkppl` program it is the call's return value. In a Wren model it is the record of the call's draws, and the return value is the value of the `~` expression, so the translation binds it to `z_value`. A submodel's function is written once per distinct body, before the functions that call it; `wren_source` returns them together in a block. Its body reads the names of the submodel's module.

A scan with one sampled carried array stores its trajectory under that array's name in both languages (`h`). Another scan stores its draws packed into one vector, `_ppl_scan_z_<first carried array>`, in an `@rkppl` program: the sampled seeds, then each sampled step statement's draws. Its Wren model names each draw by the program's own name. So the step draws `e` of a scan that carries `level` are `e` in Wren and `_ppl_scan_z_level` in the program, with the same values in the same order.

Besides the functions [Wren models](wren.md) names, `levels` resolves to DataAPI, and `cholesky` and `Symmetric` to LinearAlgebra, when the program's module does not bind them. An axis `levels(g)` holds `DataAPI.levels(g)` in both languages, so where the program's module binds `levels` to another function, the translation writes the axis as `DataAPI.levels(g)`; a `levels` call the program writes itself still calls the module's function.

A submodel called in a `@plate` cell, `col[i] ~ sm(…)`, makes one call per index. Wren names its draws `col[i].t`, so a Wren model's `col` is a vector of the calls' records, and its values are a vector of `VarNamedTuple`s. An `@rkppl` program holds the same draws as columns, `col.t[i]`. The calls' return values, and each local the program reads, go into vectors of their own (`col_value`, `col_b`).

A submodel's function reads the names of the program's module, wherever the submodel is defined, as `@rkppl` resolves a submodel's free names in its caller.

## Loops

Wren's `@batch` takes sampling statements only, each site once. A `@plate` that draws latents is a plain `for` loop, because WrenCore 0.2.6 cannot vectorize a batched latent site over an empty range. So is one with an argument that reads the loop index other than as an index (`a + b * x[i]`), for which `@batch` disables itself and evaluates each site on its own, and one that observes entries with `missing` values. A recurrence is always a plain loop.

## Not translated yet

Each of these is refused by name:

- a submodel call per step of a `@scan` (`h[t] ~ sm(…)`), and an observed submodel called per index of a `@plate`;
- a variant whose edit or pin names a local of a call made in a plate cell of its body (`merge(sm, :(u[k].tau ~ D))`), or locals of two calls in one edit;
- a latent `@plate`, or a submodel called in a plate cell, over a range that does not start at 1;
- an array over part of a label axis;
- a `@scan` other than seeds followed by one loop `for t in m:T`.

A joint draw or a slice that observes an array with `missing` entries is refused too, for another reason: a distribution of vectors has no density at a missing entry.
