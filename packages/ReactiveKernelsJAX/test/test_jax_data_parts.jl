module JAXDataPartTests
# `prepare_data` ran whole statements of data only. A part of a statement or of a plate's
# cell, `loggamma.(y .+ 1)` beside a parameter, was computed again at every call.

using ReactiveKernels, Test
using SpecialFunctions: loggamma
include("jax_python.jl")

const V = Vector{Float64}
const M = Matrix{Float64}
const B = [0.3, -0.2]
const X = [1.0 0.5; 1.0 -1.5; 1.0 2.0; 1.0 0.0]
const Y = [2.0, 0.0, 5.0, 1.0]
const COUNTS = [2, 0, 5, 1]
const CASES = NamedTuple[]
check(name, kernel, args, have; data = have[2:end], grad = true) =
    push!(CASES, (; name, kernel, args, have, data, want = :total, grad))

@kernel poisson(b::V, X::M, y::V) = begin
    eta = X * b
    total = sum(y .* eta .- exp.(eta) .- loggamma.(y .+ 1))
    return total
end
@kernel two_parts(b::V, X::M, y::V) = begin
    eta = X * b
    total = sum(loggamma.(y .+ 1) .* eta) + b[1] * sum(abs2, y) - b[2] * log(sum(y))
    return total
end
@kernel normal_equations(b::V, X::M, y::V) = begin
    total = b' * (X' * X) * b - 2 * sum(b .* (X' * y))
    return total
end
@kernel cells(b::V, x::V, y::Vector{Int}) = begin
    terms = plate(x, y, Ref(b)) do x, y, b
        eta = b[1] + b[2] * x
        y * eta - exp(eta) - loggamma(y + 1.0)
    end
    total = sum(terms)
    return total
end
@kernel named_cells(b::V, x::V, y::Vector{Int}) = begin
    terms = plate(x, y, Ref(b)) do x, y, b
        constant = loggamma(y + 1.0)
        eta = b[1] + b[2] * x
        y * eta - exp(eta) - constant
    end
    total = sum(terms)
    return total
end
# Two plates with a part each.
@kernel two_plates(b::V, x::V, y::Vector{Int}) = begin
    counts = plate(x, y, Ref(b)) do x, y, b
        y * b[1] * x - loggamma(y + 1.0)
    end
    others = plate(x, y, Ref(b)) do x, y, b
        b[2] * x * loggamma(y + 2.5)
    end
    total = sum(counts) + sum(others)
    return total
end
# A part of a lazy branch stays there: `log` of a negative number throws in Julia.
@kernel guarded(b::V, x::V) = begin
    terms = plate(x, Ref(b)) do x, b
        x > 0 ? b[1] * log(x) : b[2] * x
    end
    total = sum(terms)
    return total
end
@kernel throwing(b::V, y::V) = begin
    total = b[1] * sum(log.(y))
    return total
end
# A length of data stays a static size.
@kernel sized(b::V, y::V) = begin
    grid = b[1] .* (1:(length(y) + 1))
    total = sum(grid) + b[2] * sum(y)
    return total
end
# A new array, a slice and a lookup are no work to save.
@kernel not_work(b::V, y::V, g::Vector{Int}) = begin
    total = sum(b[1] .* ones(length(y))) + sum(b[2] .* y[1:3]) + sum(b[1] .* y[g])
    return total
end
@kernel names(b::V, y::V, total_data1::V) = begin
    total = sum(b[1] .* loggamma.(y .+ 1)) + b[2] * sum(sqrt.(total_data1))
    return total
end
# A plate and a statement whose own names are generated, as models built by a program have
# them (`gensym`). The part's name then holds the generated one's counter in the middle.
@kernel generated_cells(b::V, x::V, y::Vector{Int}) = begin
    var"##terms#371" = plate(x, y, Ref(b)) do x, y, b
        y * b[1] * loggamma(x + 3.0) - b[2] * loggamma(y + 1.0)
    end
    var"##terms#372" = plate(x, y, Ref(b)) do x, y, b
        b[2] * x * loggamma(y + 2.5)
    end
    total = sum(var"##terms#371") + sum(var"##terms#372")
    return total
end
@kernel generated_statement(b::V, x::V, y::Vector{Int}) = begin
    var"##eta#9" = b[1] .* loggamma.(y .+ 1) .+ b[2] .* x
    total = sum(var"##eta#9")
    return total
end
check("a Poisson likelihood", poisson, (B, X, Y), (:b, :X, :y))
check("two parts", two_parts, (B, X, Y), (:b, :X, :y))
check("normal equations", normal_equations, (B, X, Y), (:b, :X, :y))
check("columns that do not fit", poisson, (B, X, Y[1:3]), (:b, :X, :y))
for (name, k) in ("a cell" => cells, "a named cell value" => named_cells)
    check(name, k, (B, X[:, 2], COUNTS), (:b, :x, :y))
    check("$name, no cells", k, (B, V(), Int[]), (:b, :x, :y))
    check("$name, one count for all", k, (B, X[:, 2], [3]), (:b, :x, :y))
    check("$name, columns that do not fit", k, (B, X[:, 2], COUNTS[1:3]), (:b, :x, :y))
end
check("two plates", two_plates, (B, X[:, 2], COUNTS), (:b, :x, :y))
check("plates with generated names", generated_cells, (B, X[:, 2], COUNTS), (:b, :x, :y))
check("a statement with a generated name", generated_statement, (B, X[:, 2], COUNTS), (:b, :x, :y))
check("a part of a branch", guarded, (B, [1.5, -1.0, 0.5]), (:b, :x))
check("a part that throws", throwing, (B, [1.5, -1.0]), (:b, :y))
check("a size of data", sized, (B, Y), (:b, :y))
check("arrays and lookups of data", not_work, (B, Y, [2, 1, 2]), (:b, :y, :g))
check("an input with a part's name", names, (B, Y, [1.0, 4.0]), (:b, :y, :total_data1))

@testset "data-only parts give Julia's results" begin
    rk_jax_test_cases(CASES)
end

kernel_text(k, have) = split(jax_source(k; have, want = :total, data = have[2:end]).text, "\ndef kernel(")[2]
@testset "$name leaves the functions" for (name, k, have, gone) in (
        ("a part", poisson, (:b, :X, :y), "gammaln"), ("two parts", two_parts, (:b, :X, :y), "gammaln"),
        ("a cell's part", cells, (:b, :x, :y), "gammaln"),
        ("a cell's value", named_cells, (:b, :x, :y), "gammaln"), ("a part of each plate", two_plates, (:b, :x, :y), "gammaln"),
        ("a part of a plate with a generated name", generated_cells, (:b, :x, :y), "gammaln"),
        ("a part of a statement with a generated name", generated_statement, (:b, :x, :y), "gammaln"))
    @test !occursin(Regex("\\b$gone\\b"), kernel_text(k, have))
end
@testset "a plate's part has the plate's name" begin
    text = jax_source(cells; have = (:b, :x, :y), want = :total, data = (:x, :y)).text
    @test occursin("terms_data1", text) && !occursin("plate_value__", text)
end
@testset "the module's text does not hold a generated name's counter" begin
    text = jax_source(generated_cells; have = (:b, :x, :y), want = :total, data = (:x, :y)).text
    @test occursin("terms_data1", text) && !occursin(r"terms_*37[12]", text)
end
# The functions no longer take these inputs, so `prepare_data` checks their shape.
@kernel only_parts(b::V, Xs::Vector{M}, y::V, k::Float64) = begin
    sizes = plate(Xs) do X
        b[1] * sum(X)
    end
    total = sum(sizes) + b[2] * sum(loggamma.(y .* k))
    return total
end
@testset "an input of another shape raises" begin
    good = (B, [[1.0 2.0; 3.0 4.0], [5.0 6.0 7.0]], [1.0, 2.5], 2.0)
    src = jax_source(only_parts; have = (:b, :Xs, :y, :k), want = :total, data = (:Xs, :y, :k))
    @test !any(name -> occursin("prepared[\"$name\"]", src.text), ("Xs", "y", "k"))
    if rk_jax_available()
        run_with(args...) = rk_jax_evaluate(src, :kernel, args; prepare = :arguments)
        native = prepare(only_parts; have = (:b, :Xs, :y, :k), want = :total)
        @test run_with(good...).value ≈ native(good...)
        for (k, wrong) in ((2, [[1.0, 2.0], [5.0, 6.0]]), (3, [1.0 2.0; 3.0 4.0]), (4, [1.0, 2.0]))
            args = Any[good...]
            args[k] = wrong
            failure = try run_with(args...) catch e; e end
            @test failure isa ErrorException && occursin("authored argument requires", sprint(showerror, failure))
        end
    else
        @test_skip false
    end
end
# So does a product, which the splitter counts as arithmetic, as native binding does.
@testset "arithmetic on data stays" begin
    @test !occursin("_data1", jax_source(not_work; have = (:b, :y, :g), want = :total, data = (:y, :g)).text)
    @kernel shifted(b::V, y::V) = begin
        total = sum((y .+ 1) .* b[1])
        return total
    end
    @test occursin("y + 1", kernel_text(shifted, (:b, :y)))
    @test occursin(r"\bX\b", kernel_text(normal_equations, (:b, :X, :y)))
end

end
