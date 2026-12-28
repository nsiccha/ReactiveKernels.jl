module JAXNamedHelpersTests
import ReactiveKernelsJAX
using ReactiveKernels, Test, TOML, LinearAlgebra
include(joinpath(@__DIR__, "jax_python.jl"))

# Plain authored helpers, recorded or not, are named, documented Python
# functions with their method's argument names (snag
# jax-source-drops-5f297211): a plain helper's straight-line lowered code is
# emitted once as `def scaled_square(x, s)`, a broadcast of one vectorizes
# that function itself, and an emitter-internal helper stays private.

"""
    scaled_square(x, s)

Square of `x` times `s`.
"""
named_scaled_square(x, s) = s * x^2

"For integers, raise `x` to power $(1 + 1) before scaling."
named_scaled_square(x::Integer, s::Integer) = s * x^2

"""
    named_clipped(x, lo)

`x`, but at least `lo`.
"""
@traceable function named_clipped(x, lo)
    y = x
    if x < lo
        y = lo
    end
    return y
end

"""
    named_mean(level, trend, t)

The mean at step `t`.
"""
named_mean(level, trend, t) = level + trend * t

named_undocumented(a, b) = a * b - b
_named_private(x) = 2 * x + 1

@kernel named_toy(x, s, lo) = begin
    v = named_clipped(named_scaled_square(x, s), lo)
    return v
end

@kernel named_broadcast(level::Float64, trend::Float64, t::Vector{Float64}, lo::Float64) = begin
    mu = named_mean.(level, trend, t)
    floor = named_clipped.(mu, lo)
    direct = named_mean(level, trend, 2.0)
    other = named_undocumented(level, trend) + _named_private(trend)
    total = sum(floor) + direct + other
    return total
end

# `sigma = exp(u)` read by a division and a log: the stable rewrites read `u`
# through the recorded `_rk_div_by_of` and `_rk_log_of`, emitter-internal
# helpers.
@kernel named_rewrite(u::Float64, y::Float64) = begin
    sigma = exp(u)
    z = y / sigma
    total = z * z + log(sigma)
    return total
end

# A named helper returning a ragged field of its tuple argument unchanged:
# the caller keeps that field's own lengths, whose prepared flat positions a
# later `reduce(vcat, ...)` reads (the same for a plain or recorded helper).
@traceable named_second_field(pair) = getfield(pair, 2)
@kernel named_retained(a::Float64, x::Vector{Float64}, S::Vector{Vector{Float64}}) = begin
    paired = plate(eachindex(x), Ref(x), Ref(S)) do i, xs, ss
        (a * xs[i], (a + xs[i]) .* ss[i])
    end
    seconds = plate(paired) do pair
        named_second_field(pair)
    end
    flat = isempty(seconds) ? Float64[] : reduce(vcat, seconds)
    total = sum(abs2, flat)
    return total
end

pydefs(text) = [m[1] for m in eachmatch(r"(?m)^def (\w+)\(", text)]
docstring(text, name) = split(split(text, "def " * name * "(")[2], "\"\"\"")[2]

@testset "a script exports documented helpers before loading REPL" begin
    # The test runner can already have loaded REPL, which supplies the
    # interactive doc lookup on recent Julia versions.
    script = raw"""
        using ReactiveKernels, ReactiveKernelsJAX
        @kernel draw(key::Int64, position::Int64) = begin
            z = random_normal(random_fold(key, position), 0)
        end
        src = jax_source(draw)
        @assert occursin("A standard normal draw", src.text)

        using REPL
        # Looking up help caches rendered Markdown on the docstring.
        Base.Docs.doc(random_normal)
        @assert jax_source(draw).text == src.text
        """
    cmd = `$(Base.julia_cmd()) --startup-file=no --compile=min --project=$(Base.active_project()) -e $script`
    @test success(pipeline(cmd; stdout = stdout, stderr = stderr))
end

@testset "a plain helper is a named, documented function" begin
    types = (; x = Float64, s = Float64, lo = Float64)
    src = jax_source(named_toy; have = (:x, :s, :lo), want = :v, types)
    text = src.text
    @test occursin("def named_scaled_square(x: ArrayLike, s: ArrayLike) -> jax.Array:", text)
    @test occursin("Square of `x` times `s`.\n\n    For integers, raise `x` to power 2 before scaling.",
                   docstring(text, "named_scaled_square"))
    @test occursin("def named_clipped(x: ArrayLike, lo: ArrayLike)", text)
    @test occursin("named_scaled_square(x, s)", split(text, "def kernel(")[2])
    @test count(==("named_scaled_square"), pydefs(text)) == 1
    if rk_jax_available()
        native = prepare(named_toy; have = (:x, :s, :lo), want = :v)
        for (x, s, lo) in ((1.5, 2.0, 0.5), (0.1, 3.0, 1.0), (-2.0, 0.5, 0.0))
            r = rk_jax_evaluate(src, :kernel, (x, s, lo); grad = true)
            @test r.value ≈ native(x, s, lo)
            @test r.grad ≈ (s * x^2 < lo ? 0.0 : 2 * s * x)
        end
    end
end

@testset "a broadcast vectorizes the named function itself" begin
    have = (:level, :trend, :t, :lo)
    src = jax_source(named_broadcast; have, want = :total)
    text = src.text
    defs = pydefs(text)
    @test "named_mean" in defs && "named_clipped" in defs
    # No private wrapper around a call of the named function.
    @test !any(d -> occursin("named_mean", d) && startswith(d, "_"), defs)
    @test !any(d -> occursin("named_clipped", d) && startswith(d, "_"), defs)
    @test occursin("jnp.vectorize(named_mean)(", text)
    @test occursin("jnp.vectorize(named_clipped)(", text)
    # The direct scalar call shares the broadcast's definition.
    @test count(==("named_mean"), defs) == 1
    @test occursin("def named_mean(level: ArrayLike, trend: ArrayLike, t: ArrayLike)", text)
    @test occursin("The mean at step `t`.", docstring(text, "named_mean"))
    @test occursin("Compute `named_undocumented` from its Julia definition.",
                   docstring(text, "named_undocumented"))
    # An authored name that marks a helper private keeps it private.
    @test "_named_private" in defs
    @test !any(d -> startswith(d, "rk_") || d == "named_private", defs)
    # One emitted module serves every length of `t` below (0, 3 and 19).
    if rk_jax_available()
        native = prepare(named_broadcast; have, want = :total)
        expected(level, trend, t, lo) =
            sum(max.(level .+ trend .* t, lo)) + level + 2trend + (level * trend - trend) +
            (2trend + 1)
        for t in (Float64[], [1.0, 2.0, 3.0], collect(range(-1.0, 2.0; length = 19)))
            r = rk_jax_evaluate(src, :kernel, (0.3, 0.7, t, 0.5); grad = true)
            @test r.value ≈ native(0.3, 0.7, t, 0.5)
            @test r.value ≈ expected(0.3, 0.7, t, 0.5)
            # d/dlevel: one per unclipped entry, plus the direct call and `other`.
            @test r.grad ≈ count(>=(0.5), 0.3 .+ 0.7 .* t) + 1 + 0.7
        end
    end
end

@testset "a named helper's returned field keeps its prepared lengths" begin
    cases = ((; x = [0.2, -0.5, 0.9], S = [[0.5], [1.5, 2.5], Float64[]]),
             (; x = Float64[], S = Vector{Float64}[]),
             (; x = collect(range(-0.4, 0.7; length = 19)),
              S = [collect(0.5:(i % 5)) for i in 1:19]))
    have = (:a, :x, :S)
    sources = [jax_source(named_retained; have, want = :total, data) for data in cases]
    @test all(src -> src.text == first(sources).text, sources)
    # This cell helper can close over its tuple and its prepared field lengths.
    @test count(r"(?m)^[ \t]*def named_second_field\(", first(sources).text) == 1
    if rk_jax_available()
        for data in cases
            r = rk_jax_evaluate(first(sources), :kernel, (0.4, data.x, data.S);
                                grad = true, prepare = :arguments)
            @test r.value ≈ sum(((0.4 + x) * s)^2 for (x, row) in zip(data.x, data.S)
                                for s in row; init = 0.0)
            @test r.grad ≈ 2 * sum((0.4 + x) * s^2 for (x, row) in zip(data.x, data.S)
                                   for s in row; init = 0.0)
        end
    end
end

@testset "emitter-internal recorded helpers stay private" begin
    src = jax_source(named_rewrite; have = (:u, :y), want = :total)
    text = src.text
    defs = pydefs(text)
    @test !any(d -> startswith(d, "rk_"), defs)
    @test any(d -> startswith(d, "_") && occursin("div_by", d), defs)
    @test any(d -> startswith(d, "_") && occursin("log_of", d), defs)
    if rk_jax_available()
        for y in (0.5, -1.0, 2.0)
            r = rk_jax_evaluate(src, :kernel, (0.2, y); grad = true)
            @test r.value ≈ (y / exp(0.2))^2 + 0.2
            @test r.grad ≈ -2 * (y / exp(0.2))^2 + 1
        end
        # `exp(-u)` overflows while `sigma` is not zero: a zero `y` gives `u`.
        for u in (-709.9, -720.0)
            r = rk_jax_evaluate(src, :kernel, (u, 0.0); grad = true)
            @test r.value ≈ u
            @test r.grad ≈ 1
        end
    end
end

# ReactiveKernels' own modules, whose functions are translated in place, are
# its packages and their extensions, by UUID: the packages of its repository
# (each package of `packages/`) and ReactiveKernelsPPL, which has
# a repository of its own. The same whether a package is developed under
# ReactiveKernels' root or installed in a tree of its own (snags
# jax-source-layou-340a531c, rkppl-split-repo-7fedbaff; the layouts
# themselves are compared in ReactiveKernelsPPL's test_jax_named_helpers.jl).
@testset "ReactiveKernels' packages and their extensions are its own, by UUID" begin
    root = pkgdir(ReactiveKernels)
    own = ReactiveKernels._rk_repository_package
    packages = [joinpath(dirname(root), d, "Project.toml") for d in readdir(dirname(root))]
    projects = [TOML.parsefile(file) for file in filter(isfile, packages)]
    # The core's list is what the repository holds, and ReactiveKernelsPPL.
    ppl = "ReactiveKernelsPPL" => "e266ea2a-6817-46cd-8bec-6238f0035f44"
    @test Set(ReactiveKernels._RK_PACKAGES) == Set([[p["name"] => p["uuid"] for p in projects]; ppl])
    for project in projects
        uuid = Base.UUID(project["uuid"])
        @test own(Base.PkgId(uuid, project["name"]))
        # Julia's identity of a package's extension: its name and
        # `uuid5(<package's UUID>, <name>)`.
        for ext in keys(get(project, "extensions", Dict()))
            @test own(Base.PkgId(Base.uuid5(uuid, ext), ext))
            @test !own(Base.PkgId(Base.uuid5(uuid, ext), ext * "Other"))
        end
    end
    # ReactiveKernelsPPL is ReactiveKernels' without `packages/` holding it, and
    # so are its extensions, which only its own Project.toml lists.
    id = Base.PkgId(Base.UUID(last(ppl)), first(ppl))
    @test own(id)
    @test own(Base.PkgId(Base.uuid5(id.uuid, "ReactiveKernelsPPLNewExt"), "ReactiveKernelsPPLNewExt"))
    @test !own(Base.PkgId(Base.UUID("5f3a6a52-6b3e-4d1c-9a51-7f6e0c2b9d41"), "ReactiveKernelsLookalike"))
    @test !own(Base.PkgId("Main"))
    @test ReactiveKernelsJAX._jax_internal_module(ReactiveKernels)
    core = only(p for p in projects if p["name"] == "ReactiveKernels")
    for ext in keys(core["extensions"])
        m = Base.get_extension(ReactiveKernels, Symbol(ext))
        m === nothing || @test ReactiveKernelsJAX._jax_internal_module(m)
    end
    # Julia's own functions are internal; a dependency's and an authored
    # helper of this test are not.
    @test ReactiveKernelsJAX._jax_internal_function(+)
    @test ReactiveKernelsJAX._jax_internal_function(LinearAlgebra.dot)
    @test !ReactiveKernelsJAX._jax_internal_module(ReactiveKernels.OutputSignatures)
    @test !ReactiveKernelsJAX._jax_internal_function(named_mean)
end

end
