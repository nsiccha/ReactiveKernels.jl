module JAXGivenArraysTests

# A call that writes into an array it is given without a name: a view, `f!(view(a, :, k), c)`, whose
# array has the new entries, and a new array in a plain function, `f!(zeros(n), x)`. An array of a
# size that is written out, such as `zeros(3)`. And the bounds of a range of indices, which such a function checks. Set `RK_JAX_PYTHON` to run the modules.

using ReactiveKernels, Test
using ReactiveKernels: jax_source
include("jax_python.jl")

@traceable raise!(out::AbstractVector, c) = (for i in eachindex(out); out[i] += c; end; out)
@traceable raise!(out::AbstractMatrix, c) = (for j in axes(out, 2), i in axes(out, 1); out[i, j] += c * i; end; out)
@traceable raise_layer!(out::AbstractArray{<:Any,3}, c, k) = (raise!(view(out, :, :, k), c); out)
@traceable in_column(x) = begin a = hcat(x[1:2], x[2:3]); raise!(view(a, :, 2), x[2]); sum(a .* a) end
@traceable in_row(x) = begin a = hcat(x[1:2], x[2:3]); raise!(view(a, 1, :), x[2]); sum(a .* a) end
@traceable in_part(x) = begin a = 2 .* x; raise!(view(a, 2:3), x[1]); a[1] + 10a[2] + 100a[3] end
@traceable by_macro(x) = begin a = 2 .* x; raise!(@view(a[2:3]), x[1]); a[1] + 10a[2] + 100a[3] end
@traceable seen_by_another(x) = begin a = 2 .* x; v = view(a, 1:2); raise!(view(a, 2:3), x[1]); v[2] + 10a[3] end
@traceable one_after_another(x) = begin a = 2 .* x; raise!(view(a, 2:3), x[1]); raise!(view(a, 1:2), x[2]); a[1] + 10a[2] + 100a[3] end
@traceable in_a_loop(x) = begin
    n = length(x)
    a = zeros(n - 1, n)
    for k in 1:n
        raise!(view(a, :, k), x[k])
    end
    sum(a .* [1.0, 4.0]) + 10a[2, 3]
end
@traceable in_a_layer(x) = begin n = length(x); a = zeros(n - 1, n - 1, n); raise_layer!(a, x[1], 2); a[1, 1, 2] + 10a[2, 1, 2] + 100a[1, 1, 1] end
@traceable in_each_layer(x) = begin
    n = length(x)
    a = zeros(n - 1, n - 1, n)
    for k in 1:n
        raise_layer!(a, x[k], k)
    end
    a[1, 1, 1] + 10a[2, 1, 2] + 100a[2, 2, 3]
end
@traceable takes_the_result(x) = begin a = 2 .* x; sum(raise!(view(a, 2:3), x[1])) + a[2] end
# The second argument is computed before the call writes, and writes itself.
@traceable in_order(x) = begin a = 2 .* x; raise!(view(a, 2:3), sum(raise!(a, x[1]))); a[1] + 10a[2] + 100a[3] end
@kernel views(x::Vector{Float64}) = begin
    column = in_column(x)
    row = in_row(x)
    part = in_part(x)
    macros = by_macro(x)
    another = seen_by_another(x)
    after = one_after_another(x)
    loop = in_a_loop(x)
    layer = in_a_layer(x)
    layers = in_each_layer(x)
    result = takes_the_result(x)
    order = in_order(x)
end

# A plain function, whose lowered code the printer reads, makes the array for one that writes.
@traceable solve_into!(z::Matrix{Float64}, x, f) = begin
    for g in axes(z, 2), i in axes(z, 1)
        s = x[g, i]
        for j in 1:i-1
            s -= f[i, j] * z[j, g]
        end
        z[i, g] = s / f[i, i]
    end
    z
end
solve_rows(x::AbstractMatrix{Float64}, f::AbstractMatrix{Float64}) = begin
    groups, k = size(x)
    return solve_into!(zeros(Float64, k, groups), x, f)
end
raised_copy(x) = raise!(copy(x), 2.0)
raised_zeros(x) = raise!(Base.zeros(length(x)), x[1])
# A plain function with `for (i, x) in enumerate(…)`.
add_columns!(out, c, columns) = begin
    for (i, column) in enumerate(columns), k in axes(out, 1)
        out[k, column] += c[i] * k
    end
    out
end
@traceable solved_rows(x) = sum(abs2, solve_rows(hcat(x, 2 .* x), hcat([2.0, 0.5], [0.0, 3.0])))
@traceable beside_its_copy(x) = sum(raised_copy(x) .* x) + x[1]
@traceable numbered(x) = begin a = hcat(x, 2 .* x, x); add_columns!(a, x, 2:3); sum(a .* a) end
@kernel new_arrays(x::Vector{Float64}) = begin
    solved = solved_rows(x)
    copied = beside_its_copy(x)
    qualified = sum(raised_zeros(x) .* x)
    pairs = numbered(x)
end

# An array whose size is written out, and views of it.
@traceable raise_first!(out, c) = begin if c > 0; out[1] += c; end; nothing end
@traceable size_given(x) = begin a = zeros(3); raise!(a, x[1]); a[1] + 10a[2] + 100a[3] end
@traceable size_given_twice(x) = begin a = zeros(3); b = a; raise!(a, x[1]); raise_first!(b, x[3]); a[1] + 10b[2] end
@traceable size_given_in_a_loop(x) = begin a = [0.0, 1.0, 2.0]; for k in eachindex(x); raise!(a, x[k] * k); end; sum(a .* a) end
@traceable size_given_columns(x) = begin a = zeros(2, 2); for j in 1:2; raise!(view(a, :, j), x[j]); end; a[1, 1] + 10a[2, 2] end
@traceable size_given_part(x) = begin a = zeros(3); v = view(a, 2:3); raise!(v, x[1]); a[2] += x[2]; a[1] + 10v[1] + 100a[3] end
@traceable size_given_in_a_list(x) = begin a = zeros(3); rows = [a, 2 .* x]; raise!(a, x[1]); rows[1][2] + 10a[1] + rows[2][1] end
@kernel sizes_given(x::Vector{Float64}) = begin
    alone = size_given(x)
    twice = size_given_twice(x)
    looped = size_given_in_a_loop(x)
    columns = size_given_columns(x)
    partly = size_given_part(x)
    listed = size_given_in_a_list(x)
end
# `rows` holds the array itself, so that a write into it is one into `rows[1]` too, which has no translation.
@traceable held(x) = begin rows = Vector{Vector{Float64}}(undef, 1); a = zeros(3); rows[1] = a; raise!(a, x[1]); rows[1][1] end
@traceable held_in_part(x) = begin rows = Vector{Vector{Float64}}(undef, 1); a = zeros(3); v = view(a, 1:2); rows[1] = a; raise!(v, x[1]); rows[1][1] end
@traceable held_entry(x) = begin rows = Vector{Vector{Float64}}(undef, 1); rows[1] = zeros(3); r = rows[1]; raise!(r, x[1]); rows[1][1] end
@kernel in_a_list(x::Vector{Float64}) = begin
    whole = held(x)
    part = held_in_part(x)
    entry = held_entry(x)
end

# What Julia compares for a range: its two ends, and nothing for one without entries.
@traceable fits(A, rows, columns) = checkbounds(Bool, A, rows, columns) ? 1.0 : 0.0
@traceable fits(x, r) = checkbounds(Bool, x, r) ? 1.0 : 0.0
@kernel ranges(x::Vector{Float64}) = begin
    A = hcat(x, 2 .* x)
    n = length(x)
    found = [fits(A, 1:n, 1:2), fits(A, 1:n+1, 1:2), fits(A, 0:n-1, 1:2), fits(A, 1:n-1, 2), fits(A, 1:n, 3), fits(A, 9:8, 1:2),
             fits(A, 1:n, 2:n), fits(x, 1:n), fits(x, 2:3), fits(x, n:2), fits(x, 0:n), fits(x, axes(x, 1))]
end
@traceable entries_of(x, r) = (checkbounds(x, r); sum(x[r]))
@kernel checked(x::Vector{Float64}) = begin total = entries_of(x, 2:2length(x)-2) end

const X = [0.7, -1.3, 2.1]
slopes(f, x; h = 1e-5) = map(eachindex(x)) do i
    at(d) = f([x[j] + (j == i) * d for j in eachindex(x)])
    (at(h) - at(-h)) / 2h
end

@testset "a call writes into an array that it is given without a name" begin
    for (kernel, wants) in ((views, (:column, :row, :part, :macros, :another, :after, :loop, :layer, :layers, :result, :order)),
                            (new_arrays, (:solved, :copied, :qualified, :pairs)),
                            (sizes_given, (:alone, :twice, :looped, :columns, :partly, :listed)))
        sources = [jax_source(kernel; have = (:x,), want, name = :kernel) for want in wants]
        @test all(s -> occursin("def kernel(", string(s)), sources)
        rk_jax_available() || continue
        there = rk_jax_evaluate_cases([(; src, args = (X,), grad = true, prepare = false) for src in sources])
        @testset "$want" for (want, answer) in zip(wants, there)
            native = prepare(kernel; have = (:x,), want)
            @test answer.value ≈ native(X)
            @test answer.grad ≈ slopes(native, X) rtol = 1e-7
        end
    end
end

@testset "no write into an array that a vector of arrays holds: `$want`" for want in (:whole, :part, :entry)
    @test_throws JAXEmissionError jax_source(in_a_list; have = (:x,), want, name = :kernel)
end

@testset "the bounds of a range of indices" begin
    source = jax_source(ranges; have = (:x,), want = :found, name = :kernel)
    failing = jax_source(checked; have = (:x,), want = :total, name = :kernel)
    if rk_jax_available()
        there = rk_jax_evaluate_cases([(; src = source, args = (X[1:n],), grad = false, prepare = false) for n in 1:3])
        for (n, answer) in enumerate(there)
            @test answer.value == prepare(ranges; have = (:x,), want = :found)(X[1:n])
        end
        inside, outside = rk_jax_evaluate_cases([(; src = failing, args = (X[1:n],), grad = false, prepare = false) for n in 2:3])
        @test inside.value ≈ X[2]
        @test_throws BoundsError prepare(checked; have = (:x,), want = :total)(X)
        @test occursin(r"bounds"i, outside.error)
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end
end
