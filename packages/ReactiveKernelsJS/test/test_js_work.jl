# The work a generated module does for each entry must not grow with the data.
# No clock: each input array counts how often it is read, at two lengths.
module TestJSWork

using ReactiveKernels, ReactiveKernelsDerivatives, LinearAlgebra, Test
import ReactiveKernelsJS

const NODE = ReactiveKernelsJS.default_node()
const V, M = Vector{Float64}, Matrix{Float64}

@kernel share(w::V) = begin p = w ./ sum(w) end
@kernel mshare(A::M) = begin p = A ./ sum(A) end
@kernel walk(x::V, mu::V, rows::Vector{Int}) = begin
    path = scan(x, eachindex(x); init = 0.0) do c, xi, t
        z = 0.9 * c + mu[rows][t] + xi
        (z, z)
    end
end
@kernel weighted(x::V, w::V) = begin total = sum(x[i] * w[i] for i in eachindex(x)) end
@kernel filtered(x::V) = begin total = sum(x[i] for i in eachindex(x) if x[i] > 0) end
@kernel effects(z::V, b::V, J::Int, K::Int) = begin
    Z = reshape(z, J, K)
    y = Z * b
end
@kernel reshaped(z::V, J::Int, K::Int) = begin Z = reshape(z, J, K) end
@kernel gam(x::V, shape::Float64, rate::Float64) = begin
    y = plate(x) do v
        v > 0 ? shape * log(rate) - log(shape + 1) + (shape - 1) * log(v) - rate * v : -Inf
    end
end
@kernel lin(beta::V, X::M, y::V) = begin
    eta = X * beta
    lp = -sum(abs2, y .- eta) / 2
end
@kernel tmul(X::M, y::V) = begin g = X' * y end
@kernel reductions(X::M, Y::M) = begin
    s = sum(X)
    m = maximum(X)
    d = dot(X, Y)
    out = (s, m, d)
end

lit(x::AbstractMatrix) = "[" * join((lit(collect(row)) for row in eachrow(x)), ",") * "]"
lit(x::AbstractVector) = "[" * join(map(lit, x), ",") * "]"
lit(x) = string(x)

# The reads of the entries of all input arrays, a matrix's rows included, by one call.
function reads(source, name, cases)
    mktempdir() do dir
        write(joinpath(dir, "module.mjs"), source)
        write(joinpath(dir, "count.mjs"), """
        import { $name as kernel } from "./module.mjs";
        let count = 0;
        const counted = (x) => !Array.isArray(x) ? x : new Proxy(x.map(counted), {
          get(target, key) {
            if (typeof key === "string" && /^[0-9]+\$/.test(key)) count++;
            return target[key];
          } });
        for (const args of [$(join(("[" * join(map(lit, args), ",") * "]" for args in cases), ",\n"))]) {
          const inputs = args.map(counted);
          count = 0;
          kernel(...inputs);
          console.log(count);
        }
        """)
        parse.(Int, readlines(`$NODE $(joinpath(dir, "count.mjs"))`))
    end
end
source(k, want) = ReactiveKernels.js_source(k; want, name = :kernel)
entry(source) = source[findfirst("export function kernel(", source)[1]:findfirst("export const INPUTS", source)[1]-1]

NODE === nothing || @testset "a module's work per entry does not grow with its data" begin
    x(n) = [sin(1.7i) + 1.5 for i in 1:n]
    X(n, k) = [sin(1.7i + 3.1j) for i in 1:n, j in 1:k]
    gradient = ReactiveKernels.js_source(gradient_kernel(lin; active = :beta); name = :kernel)
    # name, module, inputs of `n` rows, the most reads of an entry: one checks
    # the input, the others compute; a matrix's entry is read through its row
    for (name, js, inputs, most) in (
            ("w ./ sum(w)", source(share, :p), n -> (x(n),), 3),
            ("A ./ sum(A)", source(mshare, :p), n -> (X(n, 5),), 6),
            ("a gather in a scan", source(walk, :path), n -> (x(n), x(n), collect(n:-1:1)), 2),
            ("a sum over eachindex", source(weighted, :total), n -> (x(n), x(n)), 2),
            ("a filtered sum", source(filtered, :total), n -> (x(n),), 3),
            ("reshape times a vector", source(effects, :y), n -> (x(5n), x(5), n, 5), 2),
            ("reshape", source(reshaped, :Z), n -> (x(5n), n, 5), 2),
            ("the gradient of X * beta", gradient, n -> (x(5), X(n, 5), x(n)), 6),
            ("X' * y", source(tmul, :g), n -> (X(n, 5), x(n)), 4),
            ("sum, maximum and dot of matrices", source(reductions, :out), n -> (X(n, 5), X(n, 5)), 8))
        entries(args) = sum(a -> a isa AbstractArray ? length(a) : 0, args)
        cases = [inputs(n) for n in (40, 320)]
        few, many = reads(js, :kernel, cases) ./ entries.(cases)
        @testset "$name" begin
            @test many <= most
            @test many <= 1.1few
        end
    end
end

@testset "a loop over a range creates nothing" begin
    # `iterate(1:n, i)` is Julia's pair of a value and a state: here one number
    js = entry(source(weighted, :total))
    @test occursin(r"\bfor \(|\bwhile \(true\)", js)
    @test !occursin(r"\[\w+ \+ 1, \w+ \+ 1\]", js) && !occursin("null", js)
end

# The gradient writes this sum as its author does, and the slope of `sin` with a branch on the size.
@kernel column_squares(X::M, m::V) = begin total::Float64 = sum(sin.(sum(abs2, X .- m; dims = 1))) end
@kernel row_squares(X::M, m::V) = begin total::Float64 = sum(sin.(sum(abs2, X; dims = 2))) + sum(m) end
@testset "the gradient of $name" for (name, kernel) in pairs((; column_squares, row_squares))
    gradient = gradient_kernel(kernel; active = :X)
    js, native = ReactiveKernels.js_source(gradient; name = :kernel), prepare(gradient)
    @test occursin("v * v", js)
    cases = [([sin(i + 2j) for i in 1:n, j in 1:k], cos.(1:n)) for (n, k) in ((3, 4), (1, 3), (3, 1), (40, 2), (3, 0))]
    results = NODE === nothing ? [] : ReactiveKernels.js_run(js, :kernel, cases)
    for (args, r) in zip(cases, results)
        @test r.error === nothing && all(a ≈ b for (a, b) in zip(Tuple(r.value), native(args...)))
    end
end

@testset "shared work in a branch runs on the first pass that needs it" begin
    js = entry(source(gam, :y))
    @test occursin(r"if \((\w+) === undefined\) \1 = .*_rk_log\(rate\)", js)
    native = prepare(gam; want = :y)
    # An error of the branch, `log(-1)`, is raised where a row takes it alone.
    cases = [([0.5, -1.0, 2.0], 2.0, 1.5), ([-1.0, 0.5], 2.0, -1.0), ([-1.0, -2.0], 2.0, -1.0), (Float64[], 2.0, -1.0)]
    results = NODE === nothing ? [] : ReactiveKernels.js_run(source(gam, :y), :kernel, cases)
    for (args, r) in zip(cases, results)
        expected = try native(args...) catch e; e end
        if expected isa Exception
            @test r.error == string(nameof(typeof(expected)))
        else
            @test r.error === nothing && r.value ≈ expected
        end
    end
end

@testset "a product reads a rearranged matrix where it is" begin
    @test !occursin("_rk_reshape(", source(effects, :y)) && !occursin("defineProperty", source(effects, :y))
    @test !occursin("defineProperty", source(reshaped, :Z))
    @test !occursin("_rk_transpose(", source(tmul, :g))
end

end
