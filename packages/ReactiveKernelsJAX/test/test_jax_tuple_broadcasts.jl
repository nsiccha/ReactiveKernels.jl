module JAXTupleBroadcastTests

# `f.((a, b), c)` in `jax_source`: Julia calls `f` for each field and returns a tuple, and
# beside an array the fields are the entries of a vector (snag `jax-source-broad-1c47a3b2`:
# `f` was called once, with the whole tuple). Native Julia is the reference, also for
# gradients, in the functions and in `prepare_data`.

using ReactiveKernels
using Test

include("jax_python.jl")

const F, V, M = Float64, Vector{Float64}, Matrix{Float64}
const Rows = Vector{Vector{Float64}}

# A tuple's fields with weights, so that their order counts.
@traceable weighted(t) = t[1] + 3 * t[2]
@traceable constant(c, d) = sum((v -> c).((1.0, 2.0))) + d
@traceable second(c, d) = sum(((v, w) -> w).((1.0, 2.0), c)) + d
@traceable compared(c, d) = weighted((v -> v > 1.5 ? c : -d).((1.0, 2.0)))
@traceable calculated(c, d) = weighted((v -> v * c - d).((1.0, 2.0)))
@traceable twice_used(c, d) = weighted((v -> v * v + v).((c * d, c + d)))
@traceable counted(c, d) = c * length((v -> d).((1.0, 2.0, 3.0)))
@traceable operators(c, d) = weighted((c, d) .* (3.0, 4.0) .+ d)
@traceable elementwise(c, d) = weighted(exp.((c, d) ./ 4)) + weighted(max.((c, d), 3.0))
@traceable one_field(c, d) = weighted((c,) .+ (3.0, d)) + only((c,) .* d)
@traceable powers(c, d) = weighted((c, d) .^ 2) + weighted(c .^ (2, 3))
@traceable own_types(c, d) = c * weighted((7, 2) .÷ 2) + weighted((1, 2.5) .* d) + c * weighted(floor.(Int, (1.5, 2.5)))
@traceable own_methods(c, d) = weighted((v -> v isa Int ? c : d).((1, 2.5)))
@traceable tested(c, d) = (all((c, d) .> 1) ? c : d) + (any((c, d) .> 10) ? 2c : 3d)
@traceable in_a_branch(c, d) = begin
    t = c > d ? (c, d) .* 2 : (d, c)
    for k in 1:3
        t = t .* (0.5, c) .+ k
    end
    weighted(t)
end
@traceable functions(c, d) = weighted(c .|> (sin, cos)) + weighted((c, d) .|> abs2)
@traceable nested(c, d) = weighted(first.(((c, 1.0), (d, 2.0)))) + weighted((t -> t[1] * t[2]).(((c, d), (d, 2.0))))
@traceable no_fields(c, d) = c * d + length((v -> d).(()))
@traceable scaled(v; by) = v * by
@traceable keywords(c, d) = weighted(scaled.((c, 2.0); by = d))
@traceable symbols(c, d) = weighted((s -> s === :a ? c : d).((:a, :b)))
@traceable a_name(c, d) = begin
    s = (c, d)
    g = v -> v * c
    weighted(g.(s)) + weighted(s .- 1)
end

@traceable whole(x, d) = weighted(((a, k) -> k * sum(a)).(Ref(x), (1.0, d))) + weighted(getindex.(Ref(x), (3, 1)))
@traceable arrays(x, d) = weighted(sum.((x, x .* d))) + weighted(((a, k) -> k * sum(a)).((x, x .* d), d))
@traceable one_array(x, d) = only(((a, k) -> k * sum(a)).((x,), d))
@traceable in_a_loop(x, d) = begin
    s = 0.0
    for xi in x
        s += weighted((v -> v * xi).((1.0, d)))
    end
    s
end

@traceable beside_vector(x, d) = sum(abs2, (1.0, d, 3.0) .* x .+ d)
@traceable called_beside_vector(x, d) = sum(((v, w) -> v > 1.5 ? w * d : w).((1.0, 2.0, 3.0), x))
@traceable constant_beside_vector(x, d) = sum(((v, w) -> d).((1.0, 2.0, 3.0), x))
@traceable integers_beside_vector(x, d) = sum(abs2, (1, 2, 3) .* x .+ d) + sum(abs2, (1, 2.5, 3) .* x)
@traceable field_beside_vector(x, d) = sum(abs2, (d,) .+ x)
@traceable beside_row(x, d) = begin
    y = (d, 2d) .* x'
    sum(abs2, y) + y[1, 3] - 3 * y[2, 1]
end
@traceable beside_matrix(x, d) = begin
    y = (d, 2d) .* x
    sum(abs2, y) + y[1, 2] - 3 * y[2, 1]
end
@traceable beside_rows(x, d) = sum(((k, r) -> k * sum(abs2, r)).((1.0, d), x))
@traceable beside_a_list(x, d) = sum(((a, b) -> sum(a) * sum(abs2, b)).((x, x .* d), [2 .* x, x .+ d]))

@traceable stored(x, d) = begin
    y = zeros(3)
    y .= (1, d, 3.0)
    y .+= (d, 2.0, 0.5) .* 2
    y[1:2] .*= (d, 4)
    y[2:3] .-= (d,)
    sum(y .* x)
end
@traceable written_later(x, d) = begin
    v, w = x .* d, x .+ d
    t, s = (a -> 2 .* a).((v, w)), sum.((v, w))
    v[1] = 5.0
    sum(t[1]) + 2 * sum(t[2]) + s[1] + 3 * sum(v)
end

for f in (:constant, :second, :compared, :calculated, :twice_used, :counted, :operators, :elementwise, :one_field,
          :powers, :own_types, :own_methods, :tested, :in_a_branch, :functions, :nested, :no_fields, :keywords, :symbols, :a_name)
    @eval @kernel $(Symbol(:numbers_, f))(c::F, d::F) = begin y = $f(c, d) end
end
const OF_ARRAYS = (:whole, :arrays, :one_array, :in_a_loop, :beside_vector, :called_beside_vector,
    :constant_beside_vector, :integers_beside_vector, :field_beside_vector, :beside_row,
    :beside_a_list, :stored, :written_later)
for f in OF_ARRAYS
    @eval @kernel $(Symbol(:vectors_, f))(d::F, x::V) = begin y = $f(x, d) end
end
@kernel matrices(d::F, x::M) = begin y = beside_matrix(x, d) end
@kernel shapes(d::F, x::M) = begin y = sum(zeros(size(x) .+ 1) .+ d) + d * prod(size(x) .- (1, 0)) end
@kernel row_fields(d::F, x::Rows) = begin y = sum(v -> sum((d, 1.0) .* v), x) end
@kernel rows(d::F, x::Rows) = begin y = beside_rows(x, d) end
@kernel cells(d::F, x::V) = begin
    y = sum(plate(x) do xi
        weighted((v -> v * xi).((1.0, d)))
    end)
end
# `z` is computed in `prepare_data`.
@kernel prepared(d::F, x::V) = begin
    z = (v -> v > 1.5 ? x[1] : x[3]).((1.0, 2.0))
    u = exp.((x[1], x[2])) .+ (1, 2)
    w = (1.0, 2.0, 3.0) .* x .+ 1
    s = sum.((x, 2 .* x))
    y = d * weighted(z) + weighted(u) + d * sum(w) + weighted(s)
end

const X = [0.5, -1.5, 2.25]
case(name, kernel, args...; data = (), grad = true, have = (:d, :x)) = (; name, kernel, args, have, data, want = :y, grad)

@testset "jax_source: a broadcast over a tuple" begin
    rk_jax_test_cases([case(string(f), getfield(@__MODULE__, Symbol(:numbers_, f)), 7.0, 2.0; have = (:c, :d))
                       for f in (:constant, :second, :compared, :calculated, :twice_used, :counted, :operators,
                                 :elementwise, :one_field, :powers, :own_types, :own_methods, :tested, :in_a_branch, :functions, :nested,
                                 :no_fields, :keywords, :symbols, :a_name)])
end
@testset "jax_source: a broadcast over a tuple and arrays" begin
    rk_jax_test_cases([
        [case("$f, $data", getfield(@__MODULE__, Symbol(:vectors_, f)), 2.0, X; data) for f in OF_ARRAYS for data in ((), (:x,))];
        # A vector of one entry repeats, and one of another length is an error.
        case("one entry", vectors_beside_vector, 2.0, [3.0]);
        case("two entries", vectors_beside_vector, 2.0, [3.0, 1.0]; grad = false);
        case("no entries", vectors_field_beside_vector, 2.0, Float64[]);
        case("matrix", matrices, 2.0, [1.0 2.0 3.0; 4.0 5.0 6.0]);
        case("square matrix", matrices, 2.0, [1.0 2.0; 4.0 5.0]; data = (:x,));
        [case("shapes, $data", shapes, 2.0, [1.0 2.0 3.0; 4.0 5.0 6.0]; data) for data in ((), (:x,))];
        case("beside each row", row_fields, 2.0, [[1.0], [2.0, 4.0]]);
        case("beside a row of another length", row_fields, 2.0, [[1.0, 3.0], [2.0, 4.0, 5.0]]; data = (:x,));
        case("rows", rows, 2.0, [[1.0], [2.0, 4.0]]);
        case("prepared rows", rows, 2.0, [[1.0], [2.0, 4.0]]; data = (:x,));
        case("in a plate", cells, 2.0, X);
        case("prepared data", prepared, 2.0, X; data = (:x,));
    ])
end

@testset "jax_source: a broadcast over a tuple returns a tuple" begin
    @kernel returned(c::F) = begin
        t = (v -> 2v).((1, c))
        s = (c, 1.0) .> 3.0
        e = (v -> v).(())
    end
    src = jax_source(returned; have = (:c,), want = (:t, :s, :e))
    if rk_jax_available()
        t, s, e = rk_jax_evaluate(src, "kernel", (7.0,)).value
        @test collect(t) == [2, 14]
        @test collect(s) == [true, false]
        @test isempty(e)
    end
end

# What Julia refuses, and what has no translation.
@kernel lengths(c::F) = begin y = sum((c, 2.0) .+ (1.0, 2.0, 3.0)) end
@kernel named(c::F) = begin y = sum((v -> c).((a = 1.0, b = 2.0))) end
@kernel several_types(x::V) = begin y = sum(((v, w) -> v isa Int ? w : 2w).((1, 2.0), x)) end
@kernel truths(x::V) = begin y = sum((true, 2.0) .* x) end
@kernel empty_beside(x::V) = begin y = length(() .+ x) end
# `identity.((v, w))` holds `v` itself, which a later write reaches in Julia.
@traceable shares(x) = begin
    v, w = 2 .* x, 3 .* x
    t = identity.((v, w))
    v[1] = 5.0
    sum(t[1]) + sum(t[2])
end
@kernel shared(x::V) = begin y = shares(x) end
@traceable set_first!(a, k) = (a[1] = k; sum(a))
@traceable writes(x) = begin
    v, w = 2 .* x, 3 .* x
    t = set_first!.((v, w), 5.0)
    t[1] + sum(w)
end
@kernel written(x::V) = begin y = writes(x) end
@testset "jax_source: a refused broadcast over a tuple is named" begin
    for (kernel, message) in ((lengths, "tuples of 2 and 3 fields"), (named, "a broadcast over a named tuple"),
                              (several_types, "a tuple whose fields have several types (Int64, Float64)"),
                              (truths, "a tuple whose fields have several types (Bool, Float64)"),
                              (empty_beside, "a broadcast of an empty tuple and an array"),
                              (shared, "writes into an array that `t` shares"),
                              (written, "`set_first!` writes its argument `a` in place"))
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
