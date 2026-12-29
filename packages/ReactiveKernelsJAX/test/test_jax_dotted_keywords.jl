module JAXDottedKeywordTests

# `f.(x; k = v)` in `jax_source`: only the positional arguments broadcast, and a
# keyword's value goes whole to every call (snag `export-of-a-dott-17372765`), in the
# functions and in `prepare_data`. Native Julia is the reference, also for gradients.

using ReactiveKernels
using Test

include("jax_python.jl")

const V, M, F = Vector{Float64}, Matrix{Float64}, Float64
const Rows = Vector{Vector{Float64}}

@traceable shifted(x; by = 0.0) = x + by
@traceable centred(x; ref) = x - sum(ref) / length(ref)
@traceable scaled(x, y = 1.0; by = 2.0, power::Int = 1) = by * x^power + y
@traceable row_total(row; weight = 1.0) = weight * sum(row)
@traceable row_dot(row; weight) = sum(row .* weight)
@traceable in_a_helper(x, a) = sum(abs2, shifted.(x; by = a)) + sum(shifted.(x))
@traceable function in_stores(x, w)
    y = zeros(length(x))
    y .= shifted.(x; by = w[1])
    y .+= centred.(x; ref = w)
    y
end

# Julia computes the arguments, then the keywords, each once, and reads an argument
# that is a name last.
@traceable function in_order(x)
    k = 1.0
    y = shifted.(x .* k; by = (k = 5.0; k))
    sum(abs2, y) + k
end
@traceable function argument_first(x)
    k = 1.0
    sum(abs2, shifted.((k = 5.0; x); by = k))
end
@traceable function name_last(x)
    b = x .+ 1
    sum(abs2, shifted.(b; by = (b = x .* 3; b[1])))
end
@traceable function written_between(x)
    b = x .+ 1
    sum(abs2, scaled.(b .* 2, b; by = (b[1] = 7.0; b[1])))
end

# What is passed: `w` has the length of `x`, and each call still takes all of it.
@kernel number(a::F, x::V) = begin y = sum(abs2, shifted.(x; by = a)) end
@kernel before_semicolon(a::F, x::V) = begin y = sum(scaled.(x, by = a; power = 2)) end
@kernel shorthand(a::F, x::V) = begin
    by = 2a
    y = sum(abs2, shifted.(x; by))
end
@kernel default(x::V) = begin y = sum(scaled.(x; power = 3)) + sum(shifted.(x)) end
@kernel whole_array(w::V, x::V) = begin y = sum(abs2, centred.(x; ref = w)) end
@kernel whole_dotted(w::V, x::V) = begin y = sum(abs2, centred.(x; ref = w .* 2 .+ x)) end
@kernel reference(w::V, x::V) = begin y = sum(row_dot.(Ref(x); weight = w) .* x) end
# What broadcasts.
@kernel two_arguments(x::V, w::V, a::F) = begin y = sum(scaled.(x, w; by = a, power = 2)) end
@kernel matrix(x::V, w::V, a::F) = begin y = sum(abs2, scaled.(x, w'; by = a)) end
@kernel numbers(a::F, b::F) = begin y = shifted.(a; by = b) end
@kernel rows(a::F, r::Rows) = begin y = sum(abs2, row_total.(r; weight = a)) end
# In other expressions. The two calls of `twice` name their keyword alike.
@kernel vector(x::V, a::F) = begin y = shifted.(x; by = a) end
@kernel inside_dotted(x::V, a::F) = begin y = sum(log1p.(abs2.(shifted.(x .* 2; by = a))) .+ 1.0) end
@kernel twice(x::V, a::F) = begin y = sum(abs2, shifted.(shifted.(x; by = a); by = 3a)) end
@kernel helper(x::V, a::F) = begin y = in_a_helper(x, a) end
@kernel stores(x::V, w::V) = begin y = sum(abs2, in_stores(x, w)) end
@kernel order(x::V) = begin y = in_order(x) + argument_first(x) end
@kernel names(x::V) = begin y = name_last(x) end
@kernel written(x::V) = begin y = written_between(x) end
@kernel cells(x::V, w::V) = begin
    y = sum(plate(x) do xi
        sum(abs2, scaled.(w; by = xi))
    end)
end
# `z` is computed in `prepare_data`.
@kernel prepared(a::F, x::V, w::V) = begin
    z = centred.(shifted.(x; by = w[1]); ref = w)
    y = a * sum(abs2, z)
end

case(name, kernel, have, args...; data = (), grad = true) = (; name, kernel, args, have, data, want = :y, grad)
const X, W = [0.5, -1.5, 2.25], [1.0, 4.0, 0.5]

@testset "jax_source: a dotted call with keywords" begin
    rk_jax_test_cases([
        case("number", number, (:a, :x), 0.75, X),
        case("before the semicolon", before_semicolon, (:a, :x), 0.75, X),
        case("shorthand", shorthand, (:a, :x), 0.75, X),
        case("default", default, (:x,), X),
        case("whole array", whole_array, (:w, :x), W, X),
        case("array of another length", whole_array, (:w, :x), [1.0, 2.0], X),
        case("whole dotted value", whole_dotted, (:w, :x), W, X),
        case("Ref", reference, (:w, :x), W, X),
        case("two arguments", two_arguments, (:x, :w, :a), X, W, 0.75),
        case("matrix", matrix, (:x, :w, :a), X, W, 0.75),
        case("numbers", numbers, (:a, :b), 0.75, 2.0),
        case("rows", rows, (:a, :r), 0.75, [[1.0], [2.0, 3.0], Float64[]]),
        case("vector", vector, (:x, :a), X, 0.75; grad = false),
        case("no entries", vector, (:x, :a), Float64[], 0.75; grad = false),
        case("inside a dotted call", inside_dotted, (:x, :a), X, 0.75),
        case("twice", twice, (:x, :a), X, 0.75),
        case("in a helper", helper, (:x, :a), X, 0.75),
        case("stores", stores, (:x, :w), X, W),
        case("order", order, (:x,), X),
        case("a name is read last", names, (:x,), X),
        case("a keyword writes an argument", written, (:x,), X),
        case("in a plate", cells, (:x, :w), X, W),
        case("prepared data", prepared, (:a, :x, :w), 0.75, X, W; data = (:x, :w)),
    ])
end

@kernel splat(x::V, w::V) = begin
    y = let t = (x, w)
        sum(scaled.(t...; by = 3.0))
    end
end
@kernel keyword_splat(x::V) = begin
    y = let t = (; by = 3.0)
        sum(shifted.(x; t...))
    end
end
@testset "jax_source: a splat beside a keyword in a dotted call is refused" begin
    for (kernel, message) in ((splat, "a splat beside a keyword"), (keyword_splat, "the keyword argument `t...`"))
        error = try
            jax_source(kernel; want = :y)
            nothing
        catch e
            e
        end
        @test error isa JAXEmissionError
        @test occursin(message, sprint(showerror, error))
    end
end

end
