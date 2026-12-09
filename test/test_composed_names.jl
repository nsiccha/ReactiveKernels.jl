using ReactiveKernels
using ReactiveKernelsDistributionKernels: DistributionKernelSources
using DifferentiationInterface: AutoEnzyme, gradient
import Enzyme
using Test

# A composed child kernel or object endpoint keeps the caller's names: the
# value the caller assigns keeps its name, child formals read the caller's
# values (no `identity` aliases), the child's own values are scoped under the
# caller's name, and arguments RK materializes into hygienic ports show as
# their values in `code_expr`. Where Julia's semantics put a step between the
# child's result and the caller's value (a declared local converts on
# assignment; a child with typed formals checks its arguments, both since
# 3acce0958), that step is an `identity` recipe, and the child's result and
# the call boundary are named under the caller too (`z.__return__`,
# `lp_s.logpdf`, `lp_s.checked_call`): never a gensym, a bare `__return__`,
# or a child name numbered per call.

const _DKS = DistributionKernelSources

@kernel names_child(u, w) = begin
    return u * w + 1.0
end

@kernel names_parent(x::Float64, y::Float64) = begin
    z::Float64 = names_child(x, y)
    q = 2 * z
    return q
end

@kernel names_pair(n) = begin
    m = n + 1
    k = m * 2
    return m, k
end

@kernel names_pair_caller(n::Int) = begin
    (a::Float64, b) = names_pair(n)
    total = a + b
    return total
end

@kernel names_priors(u::Vector{Float64}) = begin
    s::Float64 = exp(u[1])
    lp_s = _DKS.exponential(4.0).logpdf(s)
    lp_t = _DKS.exponential(4.0).logpdf(u[2])
    lp_m = _DKS.normal(-0.5, 2.0).logpdf(u[3])
    total = lp_s + lp_t + lp_m
    return total
end

@kernel names_lifted(x::Float64, y::Float64) = begin
    total = _DKS.normal(0.0, 1.0).logpdf(x) + _DKS.normal(0.0, 1.0).logpdf(y)
    return total
end

# A plate cell whose parameters shadow the child's formals.
@kernel names_cell_child(values, scale) = begin
    pointwise = plate(values, scale) do values, scale
        values / scale
    end
    return pointwise
end

@kernel names_cell_parent(x::Vector{Float64}, s::Float64) = begin
    p = names_cell_child(x, s)
    total = sum(p)
    return total
end

# A child whose named total sums its plate. Composed, the plate's port is
# scoped under the caller's result (`p.squares`) while the sum keeps its
# source `sum(squares)`.
@kernel names_plate_total(phi, node1, node2) = begin
    squares = plate(node1, node2) do i, j
        difference = phi[i] - phi[j]
        difference * difference
    end
    total = sum(squares)
    return -0.5 * total
end

@kernel names_plate_total_parent(phi, node1, node2) = begin
    p = names_plate_total(phi, node1, node2)
    return 2.0 * p
end

# A typed child formal: an unannotated caller value takes the declared type.
@kernel names_typed_child(v::AbstractVector{Float64}, s) = begin
    total = sum(v) * s
    return total
end

@kernel names_typed_parent(a::Vector{Float64}) = begin
    w = a .+ 1.0
    r = names_typed_child(w, 2.0) + names_typed_child(a .* 2.0, 1.0)
    return r
end

# The kernel's own unannotated input keeps its public contract: the formal
# still converts it.
@kernel names_typed_have(a) = begin
    r = names_typed_child(a, 2.0)
    return r
end

# Two children called inside one expression whose values share names.
@kernel names_rise(x) = begin
    xi = x .* 2.0
    value = xi .+ 1.0
    return value
end

@kernel names_fall(x, xm) = begin
    xi = x .- 3.0
    xi_max = xm .- 3.0
    value = xi .- xi_max
    return value
end

@kernel names_lifted_calls(a::Vector{Float64}, m::Float64) = begin
    mu = a .* names_rise(a) .* exp.(names_fall(a, m))
    twice = names_rise(a .* 3.0) .+ names_rise(m)
    total = sum(mu) + sum(twice)
    return total
end

# A lifted call outside a named assignment keeps a hygienic port; the
# program still reads the child's value by its shown name.
@kernel names_lifted_return(a::Vector{Float64}) = begin
    return sum(names_rise(a) .* 2.0)
end

# An object endpoint evaluated inside a branch arm.
@kernel names_arm(x::Float64, s::Float64) = begin
    lp = s > 0 ? _DKS.normal(0.0, s).logpdf(x) : -Inf
    return lp
end

_names_exponential(x, scale) = x >= 0 ? -log(scale) - x / scale : -Inf
_names_normal(x, location, scale) =
    -0.5 * log(2π) - 0.5 * ((x - location) / scale)^2 - log(scale)
_names_priors_reference(u) = _names_exponential(exp(u[1]), 4.0) +
    _names_exponential(u[2], 4.0) + _names_normal(u[3], -0.5, 2.0)

# The generated code: each recipe's source runs in the body over its
# arguments, bound to locals named from the recipe's position (`var"#x#opk"`).
_names_text(spec) = string(code_expr(plan(spec)))
# A binding of an inline statement: `var"#name#opk" = value`.
_binds(name, value) = Regex("var\"#$(name)#op\\d+\" = $(value)")
# Each `identity` recipe as `input => output` names; every identity recipe
# also has its synthesized inverse edge (`output => input`).
_names_identity_edges(spec) =
    Set(only(recipe.inputs).name => only(recipe.outputs).name
        for recipe in kernel_graph(spec).recipes if recipe.op === identity)
_names_both_ways(edges...) = Set(Iterators.flatten((edge, reverse(edge)) for edge in edges))

@testset "composed kernels keep the caller's names" begin
    @testset "unannotated child boundaries read the caller's values" begin
        # The child is untyped, so its result is not proven a `Float64`: the
        # declared `z` converts on assignment (3acce0958), and that is the
        # only identity recipe. The child's result is `z`'s own `__return__`.
        @test _names_identity_edges(names_parent) ==
              _names_both_ways(Symbol("z.__return__") => :z)
        text = _names_text(names_parent)
        # The child's formals are bound to the caller's values.
        @test occursin(r"var\"z\.__return__\" = let var\"#[^\"]+#op\d+\" = x, var\"#[^\"]+#op\d+\" = y", text)
        @test occursin(r"local z::Float64\n\s*z = Base\.identity\(var\"z\.__return__\"\)", text)
        @test !occursin(r"(?<![.\w])__return__", text)
        @test prepare(names_parent)(1.5, 2.0) == 2 * (1.5 * 2.0 + 1.0)
    end

    @testset "a declared result read inside the child keeps its conversion" begin
        # `m` is the declared `a` and is also read by the child's `k`: the
        # conversion stays its own recipe, so `k` reads the unconverted `m`.
        # (Its InverseFunctions inverse edge `m = identity(a)` is synthesized
        # as for any identity recipe.) The unannotated `n` and `b` need none.
        conversions = [recipe for recipe in kernel_graph(names_pair_caller).recipes
                       if recipe.op === identity]
        @test sort!([only(recipe.outputs).name for recipe in conversions]) == [:a, :m]
        # An exact `identity` call is written by name (`_const_call_ref`).
        @test occursin(r"a = Base\.identity\(m\)", _names_text(names_pair_caller))
        @test prepare(names_pair_caller)(3) == 4 + 8
    end

    @testset "endpoint calls: caller names, scoped internals, literal values" begin
        text = _names_text(names_priors)
        @test !occursin("##", text)
        @test !occursin("_binding", text)
        @test !occursin("_argument", text)
        @test !occursin("__return__", text)
        @test !occursin("checked_call#", text)
        @test !occursin(r"\b(logpdf|log_scale|constrain)_\d+\b", text)
        # The child's own values are named under the caller's result name, so
        # the two `exponential(4.0)` calls stay distinguishable without ids. A
        # literal or computed argument is the child's own scoped value; the
        # program reads it by that name rather than a substituted value.
        @test occursin("var\"lp_s.scale\" = 4.0", text)
        # `log(scale)` is a bare call, so it is called through the table.
        @test occursin(r"var\"lp_s\.log_scale\" = [A-Za-z_][\w.]*\(var\"lp_s\.scale\"\)", text)
        @test occursin(r"var\"lp_t\.log_scale\" = [A-Za-z_][\w.]*\(var\"lp_t\.scale\"\)", text)
        # The endpoint's typed formals check their arguments (3acce0958), so
        # its result passes the call boundary: both are `lp_s`'s, by name. The
        # law's `logpdf` returns its typed local `log_density`, declared under
        # its endpoint-scoped name, so that is the value the boundary reads.
        @test occursin(r"var\"lp_s\.logpdf__log_density\" = let var\"#[^\"]+#op\d+\" = s, var\"#[^\"]+#op\d+\" = var\"lp_s\.log_scale\", var\"#[^\"]+#op\d+\" = var\"lp_s\.scale\"", text)
        @test occursin("var\"lp_s.checked_call\" = Base.identity(var\"lp_s.logpdf__log_density\")\n", text)
        @test occursin("lp_s = Base.identity(var\"lp_s.checked_call\")\n", text)
        @test occursin("var\"lp_t.x\" = ", text)
        # A bound child endpoint's scoped port reads its own value, not
        # `var"standard.z"`. The law states that value once per scale
        # coordinate, so it is the endpoint's `z`.
        @test occursin("var\"lp_m.standardized__z\" = ", text)
        @test occursin("var\"lp_m.standard.logpdf\" = ", text)
        @test !occursin("standard.z", text)
        parsed = Meta.parseall(text)
        @test !any(arg -> arg isa Expr && arg.head === :error, parsed.args)

        kernel = prepare(names_priors)
        u = [0.3, 0.7, -1.1]
        @test kernel(u) ≈ _names_priors_reference(u)
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        @test gradient(kernel, backend, u) ≈
              gradient(_names_priors_reference, backend, u)
    end

    @testset "a lifted endpoint subexpression reads as authored" begin
        text = _names_text(names_lifted)
        @test !occursin("##", text)
        @test prepare(names_lifted)(0.4, -1.2) ≈
              _names_normal(0.4, 0.0, 1.0) + _names_normal(-1.2, 0.0, 1.0)
    end

    @testset "a do-block parameter shadows only inside the block" begin
        text = _names_text(names_cell_parent)
        # The plate is called through the table over the caller's values.
        @test occursin(r"p = \(__callables__\[\d+\]\)\(x, s\)", text)
        @test prepare(names_cell_parent)([1.0, 2.0, 4.0], 2.0) == 3.5
    end

    @testset "a composed child's plate total fuses into its loop" begin
        plate_recipe = only(r for r in plan(names_plate_total_parent).recipes
                            if r.op isa ReactiveKernels._AuthoredPlateOp)
        @test only(plate_recipe.outputs).name === Symbol("p.squares")
        child = prepare(names_plate_total)
        composed = prepare(names_plate_total_parent)
        # As prepared alone, no per-edge vector is filled.
        @test !occursin("similar", string(code_expr(child)))
        @test !occursin("similar", string(code_expr(composed)))
        phi = [0.3, -0.1, 0.7, 0.2, -0.4, 1.1]
        node1 = [1, 1, 2, 3, 4, 2]
        node2 = [2, 3, 3, 4, 5, 4]
        @test composed(phi, node1, node2) ≈ 2 * child(phi, node1, node2)
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        @test gradient(u -> composed(u, node1, node2), backend, phi) ≈
              2 .* gradient(u -> child(u, node1, node2), backend, phi)
    end

    @testset "structural views read authored source names" begin
        listing = sprint(show, MIME"text/plain"(), kernel_graph(names_priors))
        @test occursin("(z) -> -0.5 * log(2π) - 0.5 * z ^ 2", listing)
        explained = explain(plan(names_priors))
        @test occursin("(z) -> -0.5 * log(2π) - 0.5 * z ^ 2", explained)
    end

    @testset "a typed child formal reads the caller's value in place" begin
        # The unannotated `w` and the computed argument take the formal's
        # declared type, and the child's formals read them in place. Neither
        # is declared, so each call checks its arguments (3acce0958): its
        # boundary is the only identity, `r.names_typed_child.checked_call`
        # between the child's `total` and the caller's value. A boundary's
        # identities gain no reverse edge (`_kernel_synthesize_recipe_edges!`).
        boundary(call) = (Symbol(call, ".total") => Symbol(call, ".checked_call"),
                          Symbol(call, ".checked_call") => call)
        @test _names_identity_edges(names_typed_parent) == Set((
            boundary(Symbol("r.names_typed_child"))...,
            boundary(Symbol("r.names_typed_child_2"))...))
        @test ReactiveKernels.valtype(names_typed_parent.ports[:w]) ===
              AbstractVector{Float64}
        text = _names_text(names_typed_parent)
        @test occursin(r"var\"r\.names_typed_child\.total\" = let var\"#[^\"]+#op\d+\" = w, var\"#[^\"]+#op\d+\" = var\"r\.names_typed_child\.s\"", text)
        @test occursin(r"var\"r\.names_typed_child_2\.v\" = let var\"#[^\"]+#op\d+\" = a", text)
        @test occursin(r"var\"r\.names_typed_child_2\.total\" = let var\"#[^\"]+#op\d+\" = var\"r\.names_typed_child_2\.v\", var\"#[^\"]+#op\d+\" = var\"r\.names_typed_child_2\.s\"", text)
        @test occursin("var\"r.names_typed_child_2\" = Base.identity(var\"r.names_typed_child_2.checked_call\")\n", text)
        @test !occursin(r"\btotal_\d+\b", text)
        @test !occursin("##", text)
        kernel = prepare(names_typed_parent)
        a = [0.3, -0.2, 0.7]
        reference(a) = sum(a .+ 1.0) * 2.0 + sum(a .* 2.0)
        @test kernel(a) ≈ reference(a)
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        @test gradient(kernel, backend, a) ≈ gradient(reference, backend, a)
        # A HAVE port is the kernel's public boundary: its declared type
        # (here none) is unchanged, so the formal keeps its conversion.
        @test only(inputs(names_typed_have)) isa ReactiveKernels.Value{Any}
        @test occursin(r"var\"r\.v\" = Base\.identity\(a\)", _names_text(names_typed_have))
        @test prepare(names_typed_have)([1.0, 2.0]) == 6.0
    end

    @testset "calls inside an expression are named under the assignment" begin
        text = _names_text(names_lifted_calls)
        # Each call's values read under `<assigned>.<callee>`; a repeated
        # callee in one assignment counts up.
        @test occursin(r"var\"mu\.names_rise\.xi\" = let var\"#[^\"]+#op\d+\" = a", text)
        @test occursin(r"var\"mu\.names_rise\" = let var\"#[^\"]+#op\d+\" = var\"mu\.names_rise\.xi\"", text)
        @test occursin(r"var\"mu\.names_fall\.xi_max\" = let var\"#[^\"]+#op\d+\" = m", text)
        @test occursin(r"mu = let var\"#[^\"]+#op\d+\" = a, var\"#[^\"]+#op\d+\" = var\"mu\.names_rise\", var\"#[^\"]+#op\d+\" = var\"mu\.names_fall\"", text)
        @test occursin(r"var\"twice\.names_rise\.x\" = let var\"#[^\"]+#op\d+\" = a", text)
        @test occursin(r"var\"twice\.names_rise\.xi\" = let var\"#[^\"]+#op\d+\" = var\"twice\.names_rise\.x\"", text)
        @test occursin(r"var\"twice\.names_rise_2\.xi\" = let var\"#[^\"]+#op\d+\" = m", text)
        @test occursin(r"twice = let var\"#[^\"]+#op\d+\" = var\"twice\.names_rise\", var\"#[^\"]+#op\d+\" = var\"twice\.names_rise_2\"", text)
        @test !occursin("##", text)
        @test !occursin(r"\b(xi|value)_\d+\b", text)
        kernel = prepare(names_lifted_calls)
        a, m = [0.3, -0.2, 0.7], 0.5
        reference(a) = sum(a .* (a .* 2.0 .+ 1.0) .* exp.((a .- 3.0) .- (m - 3.0))) +
                       sum((a .* 6.0 .+ 1.0) .+ (m * 2.0 + 1.0))
        @test kernel(a, m) ≈ reference(a)
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        @test gradient(a -> kernel(a, m), backend, a) ≈ gradient(reference, backend, a)
    end

    @testset "a hygienic lifted port reads as the value it holds" begin
        # Julia reports a gensym parameter without its leading `##`; the
        # display still maps the source's spelling to the shown value.
        text = _names_text(names_lifted_return)
        @test occursin(r"value = let var\"#[^\"]+#op\d+\" = xi", text)
        # The lifted return reads the caller's `value`.
        @test occursin(r"__return__ = let var\"#[^\"]+#op\d+\" = value", text)
        @test prepare(names_lifted_return)([1.0, 2.0]) == 2 * (3.0 + 5.0)
    end

    @testset "an endpoint inside a branch arm reads by its own names" begin
        text = _names_text(names_arm)
        # The arm binds the endpoint's own values by name; their operations
        # are the callables the generated code embeds.
        # The lazy branch runs inline as an `if` over its own names.
        @test occursin(r"lp = let var\"#s#op\d+\" = s, var\"#x#op\d+\" = x", text)
        # No generated binding name (an embedded operation's type may carry
        # its definition token).
        @test !occursin("var\"##", text)
        @test !occursin("->", text)
        kernel = prepare(names_arm)
        @test kernel(0.3, 2.0) ≈ _names_normal(0.3, 0.0, 2.0)
        @test kernel(0.3, -1.0) == -Inf
        backend = AutoEnzyme(; mode = Enzyme.Reverse)
        @test gradient(u -> kernel(u[1], u[2]), backend, [0.3, 2.0]) ≈
              gradient(u -> _names_normal(u[1], 0.0, u[2]), backend, [0.3, 2.0])
    end

    @testset "merging a spec with unannotated aliases" begin
        fragment = @kernel begin
            q
            r = q + 1
        end
        merged = merge(names_parent, fragment)
        @test prepare(merged; have = (:x, :y), want = :r)(1.5, 2.0) ==
              2 * (1.5 * 2.0 + 1.0) + 1
    end
end
