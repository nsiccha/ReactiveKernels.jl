module TestJSTuplesMatrices

# `js_source` of predicates over tuples (`all(f, t)`, `any`, `count`), matrix
# literals of numbers (`[a b; c d]`, `[a b]`, `Float64[a b; c d]`), matrices
# built by writing their elements (`Matrix{T}(undef, m, n)`, `m[i, j] = x`,
# `m[:, j] = v`, `m[i, :] = v`) and `diag`, each module checked in Node against
# the native kernel (snag js-source-all-pr-b15faf4f).

using ReactiveKernels
import ReactiveKernelsJS
using LinearAlgebra: diag
using Test
using Random: Xoshiro

const NODE = ReactiveKernelsJS.default_node() !== nothing

# Formatting is observable source behavior, including when validation reads
# floats from runtime arrays. Counts retain their integer spelling.
function js_float_message(x, n, flag)
    flag || return x
    throw(ArgumentError("axis $n: value=$x; integer=$(Float64(n)); flag=$flag"))
end
function js_vector_message(v, flag)
    flag || return sum(v)
    message = "values:"
    for i in eachindex(v)
        message = string(message, " ", i, "=", v[i])
    end
    throw(ArgumentError(message))
end
@kernel js_formatted_message(x, n, flag) = begin
    result = js_float_message(x, n, flag)
    return result
end
@kernel js_formatted_vector(v, flag) = begin
    result = js_vector_message(v, flag)
    return result
end

@testset "JavaScript Float64 interpolation preserves Julia spelling" begin
    values = [0.0, -0.0, -1.0, 2.0, -2.5, Inf, -Inf, NaN,
              nextfloat(0.0), floatmin(Float64), floatmax(Float64),
              1e-7, 1e-6, 1e-5, 1e-4, 1e5, 1e6, 1e20, 1e21,
              1.0000000000000001e18, 2.0^53, prevfloat(1e6), nextfloat(1e-4)]
    append!(values, reinterpret(Float64, rand(Xoshiro(731), UInt64, 2048)))
    cases = [(x, i, true) for (i, x) in enumerate(values)]
    append!(cases, [(x, 1, false) for x in (-1.0, NaN, Inf, -0.0)])
    source = ReactiveKernels.js_source(js_formatted_message; have = (:x, :n, :flag), want = :result,
        types = (; x = Float64, n = Int, flag = Bool), name = :formatted)
    @test occursin("function _rk_float_string", source)
    if NODE
        for (c, r) in zip(cases, ReactiveKernels.js_run(source, :formatted, cases))
            @test !r.inputs_mutated
            if c[3]
                expected = try js_float_message(c...) catch e; e end
                @test r.julia_error && r.error == "ArgumentError"
                @test r.message == expected.msg
            else
                @test r.error === nothing
                @test isequal(r.value, c[1])
            end
        end
        vector_source = ReactiveKernels.js_source(js_formatted_vector; have = (:v, :flag), want = :result,
            types = (; v = Vector{Float64}, flag = Bool), name = :formatted_vector)
        @test occursin("while (", vector_source)
        vector_cases = [(values[1:n], flag) for n in (0, 1, 23, length(values)) for flag in (true, false)]
        for vectors in (:array, :float64array)
            for (c, r) in zip(vector_cases, ReactiveKernels.js_run(vector_source, :formatted_vector, vector_cases; vectors))
                @test !r.inputs_mutated
                if c[2]
                    expected = try js_vector_message(c...) catch e; e end
                    @test r.julia_error && r.error == "ArgumentError"
                    @test r.message == expected.msg
                else
                    @test r.error === nothing
                    @test isequal(r.value, sum(c[1]))
                end
            end
        end
    else
        @test_skip "no node on the PATH"
    end
end

# Predicates over a tuple call the function on each element with that
# element's own type, and `all`/`any` stop at the first element that decides
# them: `b[1]` is not read once `a[1] <= 0`.
js_same_lengths(a, b) = all(v -> length(v) == length(a), (a, b))
js_first_positive(a, b) = all(v -> v[1] > 0, (a, b))
js_any_negative(x, k) = any(<(0), (x, k))
js_count_large(x, y, z) = count(v -> abs(v) > 1, (x, y, z))
js_all_flags(p, q) = all((p, q))
js_any_flags(p, q) = any((p, q))
js_count_flags(p, q) = count((p, q))
js_static_rows(x) = all(>=(1), (2, 2)) ? x : -x
js_empty_tuple(x) = all(<(0), ()) && !any(<(0), ()) ? x + count(<(0), ()) : -x

# Tuple length inside a called validation helper must translate even when
# Julia only needs the call in the exceptional branch of inferred code.
function js_check_axis_count(domain, d)
    length(domain) == d || throw(ArgumentError("expected $d axes, got $(length(domain))"))
    nothing
end
function js_domain_width(lo, hi, d)
    domain = ((lo, hi), (lo - 1, hi + 1))
    js_check_axis_count(domain, d)
    domain[1][2] - domain[1][1] + domain[2][2] - domain[2][1]
end
function js_fixed_domain_width(d)
    domain = ((-2.0, 2.0), (-3.0, 3.0))
    js_check_axis_count(domain, d)
    domain[d][2] - domain[d][1]
end
@kernel js_tuple_length_validation(lo, hi, d) = begin
    width = js_domain_width(lo, hi, d)
    fixed = js_fixed_domain_width(d)
    return width
end

function js_fill_owned(v, x)
    out = copy(v)
    alias = out
    fill!(out, x)
    alias
end
function js_fill_ints(n, x)
    out = Vector{Int}(undef, n)
    fill!(out, x)
end
function js_fill_flags(n, flag)
    out = Vector{Bool}(undef, n)
    fill!(out, flag)
end
@kernel js_fill_vectors(v, x, n, flag) = begin
    floats = js_fill_owned(v, x)
    ints = js_fill_ints(n, x)
    flags_as_ints = js_fill_ints(n, flag)
    flags = js_fill_flags(n, flag)
    flags_as_floats = js_fill_owned(v, flag)
    return floats
end

# A keyword sorter reuses an anonymous local for differently typed values.
# Its earlier SSA reads, and a saved reference to a reassigned argument,
# must retain the value they read.
js_kw_values(v; k = [1, 2], c = 1.5, domain = ((0.0, 1.0),), by = nothing) =
    sum(v) + sum(k) + c + domain[1][2] + (by === nothing ? 0.0 : sum(by))
js_kw_caller(v, x) = js_kw_values(v; k = [2, 3], domain = ((x, x + 1),))
function js_saved_array(v, x)
    saved = v
    v = [x]
    sum(saved) + sum(v)
end
function js_fill_if(v, x, flag)
    out = copy(v)
    flag && fill!(out, x)
    out
end
@kernel js_slot_snapshots(v, x, flag) = begin
    keywords = js_kw_caller(v, x)
    saved = js_saved_array(v, x)
    lazy = js_fill_if([1, 2], x, flag)
    return keywords
end

@kernel js_tuple_preds(a, b, x, k, y, z, p, q) = begin
    same = js_same_lengths(a, b)
    first_positive = js_first_positive(a, b)
    any_negative = js_any_negative(x, k)
    nlarge = js_count_large(x, y, z)
    both = js_all_flags(p, q)
    either = js_any_flags(p, q)
    nflags = js_count_flags(p, q)
    rows = js_static_rows(x)
    empty = js_empty_tuple(x)
    return same
end

# Matrix literals of numbers: in a helper they call Base's `hvcat`, `hcat` and
# `typed_hvcat`; in a kernel's recipe RK's `_native_hvcat` and `_native_hcat`.
# Julia promotes the operands to one element type (a `Bool` among numbers is
# `0` or `1`).
js_rotation(t) = [cos(t) -sin(t); sin(t) cos(t)]
js_row(a, b) = [a b 1]
js_typed(a, k) = Float64[a k; k a]
js_int_grid(i, j) = [i j; j i]
js_flags(p) = [p !p; true p]
js_mixed_flags(p, i) = [p i]

@kernel js_matrix_literals(t, a, b, k, i, j, p, v) = begin
    rotation = js_rotation(t)
    row = js_row(a, b)
    typed = js_typed(a, k)
    grid = js_int_grid(i, j)
    flags = js_flags(p)
    mixed = js_mixed_flags(p, i)
    factor = [1.0 0.0; v sqrt(1.0 - v * v)]
    recipe_row = [a b]
    return rotation
end

# A layout `hvcat` rejects: Julia's error, raised where the literal is.
js_bad_layout(a) = hvcat((2, 1), a, a, a)
@kernel js_matrix_bad_layout(a) = begin
    m = js_bad_layout(a)
    return m
end

# Unlike the layout above, both branches infer Union{} even on Julia 1.10.
function js_reject(x)
    x < 0 && throw(ArgumentError("negative"))
    error("nonnegative")
end
@kernel js_rejected_value(xs) = begin
    x = first(xs)
    y::Float64 = js_reject(x)
    # Neither the conversion nor this unsupported call is reached.
    z = fma(y, x, x)
    return z
end
@kernel js_error_statement(n) = begin
    y = error(n)
    return y
end
@kernel js_rejected_cells(xs, ys) = begin
    cells = plate(xs) do x
        y::Float64 = js_reject(x)
        y
    end
    steps = scan(ys; init = 0.0, include_init = true) do carry, x
        y = js_reject(x)
        (y, y)
    end
    return (cells, steps)
end
@kernel js_empty_results(xs) = begin
    cells = plate(xs) do x
        y = js_reject(x)
        y
    end
    steps = scan(xs; init = 0) do carry, x
        y = js_reject(x)
        (y, y)
    end
    values = scan(xs; init = 0) do carry, x
        y = js_reject(x)
        (y, x)
    end
    return (cells, steps, values)
end

# Matrices written element by element, by column and by row.
function js_fill_grid(n, m, x)
    out = Matrix{Float64}(undef, n, m)
    for j in 1:m, i in 1:n
        out[i, j] = x * i + j
    end
    out
end
function js_set_columns(v)
    out = zeros(length(v), 2)
    out[:, 1] = v
    out[1, :] = [v[1], 7.0]
    out[end, 2] = length(v)
    out
end
function js_int_cells(n)
    out = Matrix{Int}(undef, n, n)
    for i in 1:n, j in 1:n
        out[i, j] = i * j
    end
    out
end
function js_flag_cells(n)
    out = Matrix{Bool}(undef, n, 1)
    for i in 1:n
        out[i, 1] = isodd(i)
    end
    out
end
js_diag_of(A) = diag(A)

@kernel js_matrix_writes(n, m, x, v, A) = begin
    grid = js_fill_grid(n, m, x)
    columns = js_set_columns(v)
    ints = js_int_cells(n)
    flags = js_flag_cells(n)
    d = js_diag_of(A)
    return grid
end

# Writes outside the matrix, and a column of the wrong length.
js_write_outside(n) = (out = zeros(n, n); out[n + 1, 1] = 1.0; out)
js_column_mismatch(n) = (out = zeros(n, 2); out[:, 2] = ones(n + 1); out)
@kernel js_matrix_bad_writes(n) = begin
    outside = js_write_outside(n)
    mismatch = js_column_mismatch(n)
    return outside
end

# A tuple of values of one type read at a position computed at run time (a
# domain pair per axis, an axis vector), and a closure built on every pass of a
# loop: it holds the values it captured on that pass.
function js_inside_axes(a, b, lo1, hi1, lo2, hi2)
    axes_ = (a, b)
    domain = ((lo1, hi1), (lo2, hi2))
    inside = 0
    width = 0.0
    for j in 1:2
        lo, hi = domain[j][1], domain[j][2]
        all(v -> lo <= v <= hi, axes_[j]) && (inside += 1)
        width += (hi - lo) * length(axes_[j])
    end
    inside + width
end
js_axis_at(a, b, j) = sum((a, b)[j])

@kernel js_tuple_reads(a, b, lo1, hi1, lo2, hi2, j) = begin
    inside = js_inside_axes(a, b, lo1, hi1, lo2, hi2)
    picked = js_axis_at(a, b, j)
    return inside
end

# Matrix slices read in place or as a whole, and `extrema`.
js_col_spans(A) = [(e = extrema(view(A, :, j)); e[2] - e[1]) for j in 1:size(A, 2)]
js_row_total(A, i) = sum(view(A, i, :))
js_slice_reads(A, i, j) = view(A, :, j)[i] + length(view(A, i, :)) + maximum(view(A, :, j))
js_spread(x) = (e = extrema(x); e[2] - e[1])

@kernel js_matrix_slices(A, i, j, x) = begin
    spans = js_col_spans(A)
    total = js_row_total(A, i)
    reads = js_slice_reads(A, i, j)
    spread = js_spread(x)
    return spans
end

# Matrix slices under a dot, alone, with a vector, in a store and beside a matrix,
# and a slice stored into a column and into a row.
@kernel js_slices_under_dots(A, i, j, x) = begin
    alone = 2 .* view(A, i, :)
    beside = view(A, :, j) .+ x .* view(A, :, j)
    stored = (v = copy(x); v .= view(A, :, j) .- v; v)
    spread = A .- view(A, :, j)
    folded = sum(abs2.(view(A, :, j)))
    moved = (B = copy(A); B[:, 1] = view(A, :, j); B)
    rows = (B = copy(A); B[1, :] = view(B, i, :); B)
    return alone
end

# A part of a vector under a dot, alone, beside a vector, in a store into the vector it
# is part of, and beside a matrix, and whether it has entries.
@kernel js_views_under_dots(x, a, y, A) = begin
    part = view(x, a:length(x))
    alone = 2 .* part .+ 1
    beside = part .- y .* part
    stored = (w = copy(x); w .= view(w, 1:length(w)) .- w ./ 2; w)
    spread = A .* view(y, 1:size(A, 1))
    folded = sum(abs2.(part))
    none = isempty(part)
    return alone
end

# A tuple predicate that may not return a `Bool` is refused, naming it.
js_not_bool(x) = all(v -> v > 0 ? true : nothing, (x, x))
@kernel js_tuple_not_bool(x) = begin
    y = js_not_bool(x)
    return y
end

# Destructuring in a plate cell: each name is an element read of the cell's
# value (`_plate_cell_plan`), a tuple's or named tuple's field at a position
# known while translating. Before, `js_source` translated the read as a
# function of a runtime position and refused it ("a field read with a runtime
# field index", todo 1vr8g34).
js_moments(x, y) = (x + y, x - y, x * y)
js_span(x, y) = (lo = min(x, y), hi = max(x, y))
js_scaled(x, v) = (v .* x, v .+ x)

# Outside a plate, one recipe binds the helper's fields in declaration
# order, even when the local names differ from the field names.
@kernel js_named_outputs(x, y) = begin
    (a, b) = js_span(x, y)
    width = b - a
    return (a, b, width)
end

@kernel js_cell_destructuring(xs, ys, w) = begin
    products = plate(xs, ys) do x, y
        (s, d, p) = js_moments(x, y)   # `d` is never read
        s * p
    end
    spans = plate(xs, ys) do x, y
        (lo, hi) = js_span(x, y)
        hi - 2lo
    end
    named = plate(xs, ys) do x, y
        (; hi, lo) = js_span(x, y)
        hi * lo
    end
    firsts = plate(xs, ys) do x, y
        (a,) = js_moments(x, y)
        3a
    end
    dropped = plate(xs, ys) do x, y
        (m, n) = js_moments(x, y)      # the third element is dropped
        m - n
    end
    shared = plate(xs, Ref(w)) do x, v
        (scaled, shifted) = js_scaled(x, v)
        sum(scaled) - sum(shifted)
    end
    return (products, spans, named, firsts, dropped, shared)
end

# Locals named like the source call's own arguments once were (`f`, `args`),
# in a cell and outside one. Before, `js_source` lost the source record its
# later reads need ("the value `_KernelSource{…}` is needed at run time",
# todo 1r19i5c).
@kernel js_argument_names(xs, ys) = begin
    cells = plate(xs, ys) do x, y
        (e, f) = js_moments(x, y)
        e * f
    end
    f = sum(xs)
    args = 2f
    return (cells, args)
end

# Destructuring a vector outside a plate cell, an input's and a call's, and in
# a helper: its entries, an extra one dropped, a `BoundsError` when it is
# shorter. Before, `js_source` crashed on the first two (`BoundsError: attempt
# to access DataType at index [1]`) and refused the helper's `indexed_iterate`
# (todo 17pb79o).
js_pair(x) = [x, -x, 2x]
js_unpacked(v) = ((a, b) = v; a - 2b)
@kernel js_vector_destructuring(xs, ys) = begin
    (p, q) = xs
    (r,) = ys
    (lo, hi) = js_pair(sum(ys))
    unpacked = js_unpacked(xs)
    total = p * q + r + hi - lo
    return (total, unpacked)
end

const V = Vector{Float64}
const M = Matrix{Float64}
const CASES = [
    (:js_tuple_length_validation, js_tuple_length_validation, (:lo, :hi, :d), (:width, :fixed),
     (; lo = Float64, hi = Float64, d = Int), [(0.0, 1.0, 2), (-3.0, 5.0, 2), (0.0, 1.0, 1)]),
    (:js_fill_vectors, js_fill_vectors, (:v, :x, :n, :flag),
     (:floats, :ints, :flags_as_ints, :flags, :flags_as_floats),
     (; v = V, x = Float64, n = Int, flag = Bool),
     [([1.0, 2.0], -2.0, 3, true), (Float64[], 0.0, 0, false),
      (ones(31), -0.0, 19, false), ([1.0], 0.5, 2, true),
      (Float64[], 0.5, 0, true)]),
    (:js_slot_snapshots, js_slot_snapshots, (:v, :x, :flag), (:keywords, :saved, :lazy),
     (; v = V, x = Float64, flag = Bool),
     [([1.0, 2.0], 3.0, true), (Float64[], 0.5, false), (ones(31), -2.0, false),
      ([1.0], 0.5, true)]),
    (:js_tuple_preds, js_tuple_preds, (:a, :b, :x, :k, :y, :z, :p, :q),
     (:same, :first_positive, :any_negative, :nlarge, :both, :either, :nflags, :rows, :empty),
     (; a = V, b = V, x = Float64, k = Int, y = Float64, z = Float64, p = Bool, q = Bool),
     [([1.0, 2.0], [3.0, 4.0], 0.5, 2, -3.0, 1.5, true, true),
      ([1.0], [3.0, 4.0], -0.5, 0, 0.25, -0.5, true, false),
      ([-1.0], Float64[], 2.0, -1, 1.0, NaN, false, false),   # b[1] is never read
      ([1.0], Float64[], 2.0, 3, 4.0, 5.0, false, true)]),    # b[1]: a BoundsError
    (:js_matrix_literals, js_matrix_literals, (:t, :a, :b, :k, :i, :j, :p, :v),
     (:rotation, :row, :typed, :grid, :flags, :mixed, :factor, :recipe_row),
     (; t = Float64, a = Float64, b = Float64, k = Int, i = Int, j = Int, p = Bool, v = Float64),
     [(0.3, 1.5, -2.0, 4, 2, -3, true, 0.5), (-1.0, 0.0, -0.0, -7, 0, 1, false, -0.25),
      (0.0, NaN, Inf, 0, 5, 5, true, 1.0), (2.0, 1.0, 2.0, 1, 1, 1, false, 1.5)]),  # sqrt(1 - v^2): DomainError
    (:js_matrix_bad_layout, js_matrix_bad_layout, (:a,), (:m,), (; a = Float64), [(1.0,)]),
    (:js_rejected_value, js_rejected_value, (:xs,), (:z,), (; xs = V),
     [(Float64[],), ([-1.0],), (ones(31),)]),
    (:js_error_statement, js_error_statement, (:n,), (:y,), (; n = Int), [(3,)]),
    (:js_rejected_cells, js_rejected_cells, (:xs, :ys), (:cells, :steps), (; xs = V, ys = V),
     [(Float64[], Float64[]), ([-1.0], Float64[]), (Float64[], ones(31))]),
    (:js_empty_results, js_empty_results, (:xs,), (:cells, :steps, :values), (; xs = Vector{Int}),
     [(Int[],), ([-1],)]),
    (:js_matrix_writes, js_matrix_writes, (:n, :m, :x, :v, :A), (:grid, :columns, :ints, :flags, :d),
     (; n = Int, m = Int, x = Float64, v = V, A = M),
     [(2, 3, 0.5, [1.0, -2.0, 3.0], [1.0 2.0 3.0; 4.0 5.0 6.0]), (0, 2, 1.0, [4.0], zeros(0, 3)),
      (3, 0, -1.0, [1.0, 2.0], [1.0 2.0; 3.0 4.0; 5.0 6.0]),
      (2, 2, 1.0, Float64[], [1.0;;]),       # v[1]: a BoundsError
      (-1, 2, 1.0, [1.0], [1.0;;])]),        # Matrix{Float64}(undef, -1, 2): an ArgumentError
    (:js_matrix_bad_writes, js_matrix_bad_writes, (:n,), (:outside, :mismatch), (; n = Int), [(2,), (0,)]),
    (:js_tuple_reads, js_tuple_reads, (:a, :b, :lo1, :hi1, :lo2, :hi2, :j), (:inside, :picked),
     (; a = V, b = V, lo1 = Float64, hi1 = Float64, lo2 = Float64, hi2 = Float64, j = Int),
     [([0.0, 0.5], [1.0, 2.0, 3.0], -1.0, 1.0, 0.0, 2.5, 1), ([0.0, 0.5], [1.0, 2.0, 3.0], -1.0, 1.0, 0.0, 3.5, 2),
      (Float64[], [NaN], 0.0, 1.0, 0.0, 1.0, 2),
      ([0.0], [1.0], 0.0, 1.0, 0.0, 1.0, 3)]),   # (a, b)[3]: a BoundsError
    (:js_matrix_slices, js_matrix_slices, (:A, :i, :j, :x), (:spans, :total, :reads, :spread),
     (; A = M, i = Int, j = Int, x = V),
     [([1.0 -2.0 0.5; 3.0 NaN -1.0], 2, 3, [2.0, -1.0, 0.25]), ([4.0 5.0], 1, 2, [-0.0, 0.0]),
      ([1.0 2.0; 3.0 4.0], 3, 1, [1.0]),        # view(A, 3, :): a BoundsError
      ([1.0 2.0; 3.0 4.0], 1, 1, Float64[]),     # extrema(Float64[]): an error
      (zeros(0, 2), 1, 1, [1.0])]),              # extrema of an empty column
    (:js_slices_under_dots, js_slices_under_dots, (:A, :i, :j, :x), (:alone, :beside, :stored, :spread, :folded, :moved, :rows),
     (; A = M, i = Int, j = Int, x = V),
     [([1.0 -2.0 0.5; 3.0 NaN -1.0], 2, 3, [2.0, -1.0]), ([4.0 5.0], 1, 2, [-0.5]),
      ([1.0 2.0; 3.0 4.0], 1, 2, [3.0]),         # x is repeated, but the store does not fit
      ([1.0 2.0; 3.0 4.0], 1, 3, [1.0, 2.0]),    # view(A, :, 3): a BoundsError
      (zeros(0, 2), 1, 1, Float64[])]),          # view(A, 1, :): a BoundsError
    (:js_views_under_dots, js_views_under_dots, (:x, :a, :y, :A), (:alone, :beside, :stored, :spread, :folded, :none),
     (; x = V, a = Int, y = V, A = M),
     [([1.0, -2.0, 0.5, NaN], 2, [3.0, -1.0, 0.25], [1.0 2.0; 3.0 -4.0]), ([-0.5, 4.0], 2, [2.0], [1.5 -0.0]),
      ([1.0, 2.0], 3, Float64[], zeros(0, 2)),   # 3:2 has no entries
      (Float64[], 1, Float64[], zeros(0, 0)),
      ([1.0, 2.0], 7, Float64[], zeros(0, 1)),   # 7:6 has none either
      ([1.0, 2.0], 0, [1.0, 2.0, 3.0], zeros(0, 1)),   # view(x, 0:2): a BoundsError
      ([1.0, 2.0, 3.0], 2, [1.0, 2.0, 3.0], zeros(0, 1)),   # two entries beside three
      ([1.0, 2.0], 1, [1.0, 2.0], ones(3, 1))]),   # view(y, 1:3): a BoundsError
    (:js_named_outputs, js_named_outputs, (:x, :y), (:a, :b, :width),
     (; x = Float64, y = Float64), [(3.0, -2.0), (-1.0, 1.0)]),
    (:js_cell_destructuring, js_cell_destructuring, (:xs, :ys, :w),
     (:products, :spans, :named, :firsts, :dropped, :shared), (; xs = V, ys = V, w = V),
     [([0.5, 1.0, -2.0], [1.0, 0.0, 3.0], [1.0, -2.0]), (Float64[], Float64[], Float64[]),
      ([1.5], [-0.25], Float64[]),
      ([1.0, 2.0], [1.0], [1.0])]),              # cells of unequal length: a DimensionMismatch
    (:js_argument_names, js_argument_names, (:xs, :ys), (:cells, :args), (; xs = V, ys = V),
     [([0.5, 1.0], [2.0, -1.0]), (Float64[], Float64[])]),
    (:js_vector_destructuring, js_vector_destructuring, (:xs, :ys), (:total, :unpacked),
     (; xs = V, ys = V),
     [([1.0, 2.0, 3.0], [4.0]), ([-0.5, 2.0], [1.0, 3.0]),
      ([1.0], [4.0]),                            # (p, q) = xs: a BoundsError
      ([1.0, 2.0], Float64[])]),                 # (r,) = ys: a BoundsError
]

agree(a::Real, b::Real) = (isnan(a) && isnan(b)) ||
    (iszero(a) ? iszero(b) && signbit(a) == signbit(b) : isapprox(a, b; rtol = 1e-12, atol = 1e-15))
agree(a::AbstractArray, b::AbstractArray) = size(a) == size(b) && all(agree.(a, b))
agree(a, b) = false

# The code of one function of a module.
function body(source, name)
    i = findfirst("function " * name * "(", source)
    source[i[1]:findnext("\n}\n", source, i[1])[end]]
end

@testset "js_source of tuple predicates and matrices" begin
    @testset "Node agrees with native: $name ($vectors)" for (name, k, have, want, types, cases) in CASES,
                                                             vectors in (:array, :float64array)
        source = ReactiveKernels.js_source(k; have, want, types, name)
        if !NODE
            @test_skip "no node on the PATH"
            continue
        end
        native = prepare(k; have, want)
        outcomes = ReactiveKernels.js_run(source, name, cases; vectors)
        for (c, r) in zip(cases, outcomes)
            expected = try
                native(c...)
            catch e
                e
            end
            @test !r.inputs_mutated
            if expected isa Exception
                @test r.julia_error && r.error == string(nameof(typeof(expected)))
            else
                @test r.error === nothing
                r.error === nothing || continue
                @test typeof(r.value) == typeof(expected)
                @test all(agree(expected[j], r.value[j]) for j in eachindex(want))
            end
        end
    end

    @testset "a tuple predicate is unrolled and stops at the deciding element" begin
        source = ReactiveKernels.js_source(js_tuple_preds; have = (:a, :b, :x, :k, :y, :z, :p, :q),
                                           want = :first_positive,
                                           types = (; a = V, b = V, x = Float64, k = Int, y = Float64, z = Float64,
                                                    p = Bool, q = Bool))
        code = body(source, "js_first_positive")
        @test !occursin("for (let", code)
        @test occursin("break", code)
        # a predicate known while translating leaves no code
        rows = ReactiveKernels.js_source(js_tuple_preds; have = (:a, :b, :x, :k, :y, :z, :p, :q), want = :rows,
                                         types = (; a = V, b = V, x = Float64, k = Int, y = Float64, z = Float64,
                                                  p = Bool, q = Bool))
        @test !occursin("break", body(rows, "js_static_rows"))
    end

    @testset "a matrix literal is its rows" begin
        source = ReactiveKernels.js_source(js_matrix_literals; have = (:t, :a, :b, :k, :i, :j, :p, :v),
                                           want = :factor,
                                           types = (; t = Float64, a = Float64, b = Float64, k = Int, i = Int,
                                                    j = Int, p = Bool, v = Float64))
        @test occursin("[[1.0, 0.0], [v, ", source)
    end

    @testset "a non-Bool predicate is named" begin
        e = try
            ReactiveKernels.js_source(js_tuple_not_bool; have = (:x,), want = :y, types = (; x = Float64))
        catch err
            err
        end
        @test e isa ReactiveKernels.JSEmissionError && occursin("must return a `Bool`", e.message)
    end
end

# JavaScript has no matrix exponential. A dotted call around `exp(A)` reads its entries,
# not the exponential of each entry of `A`, so the kernel is refused by name.
@kernel js_dotted_exp(A::Matrix{Float64}, B::Matrix{Float64}) = begin
    e = exp(A)
    quotient = B ./ exp(A)
    named = B ./ e
    unit = B ./ (exp(A) .* 1.0)
    total = sum(B ./ exp(A))
    logarithm = log.(exp(A))
    entries = B ./ exp.(A)
    return quotient, named, unit, total, logarithm, entries
end
@testset "a dotted call around a matrix exponential" begin
    for want in (:quotient, :named, :unit, :total, :logarithm)
        e = try
            ReactiveKernels.js_source(js_dotted_exp; have = (:A, :B), want)
        catch err
            err
        end
        @test e isa ReactiveKernels.JSEmissionError && occursin("exp", e.message)
    end
    @test occursin("Math.exp(", string(ReactiveKernels.js_source(js_dotted_exp; have = (:A, :B), want = :entries)))
end

end
