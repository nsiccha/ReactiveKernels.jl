module JAXHostStoreTests
# `A .= x`, `A[:, j] .= x` and stores through a view in `prepare_data`. They had no
# translation there, so a design matrix filled this way was computed on the device,
# at every call. `prepare_data` also cut off what an integer type does not hold,
# where Julia throws: `Int(0.5)` was 0.

using ReactiveKernels, Test
include("jax_python.jl")

const V = Vector{Float64}
const X = [0.5, 1.5, -0.25, 2.0]
const CASES = NamedTuple[]
# `q`, computed from data alone, and a value and a gradient that read it.
function host_case(f, args::Tuple = (X,))
    names = (:x, :n)[1:length(args)]
    params = (:(x::V), :(n::Int))[1:length(args)]
    k = @eval @kernel $(Symbol(:kernel_of_, f))(s::Float64, $(params...)) = begin
        q = $f($(names...))
        total = s * q
        return total
    end
    (; name = string(f), kernel = k, args = (2.0, args...), have = (:s, names...),
       data = names, want = :total, grad = true)
end
on_the_host(f, args::Tuple = (X,)) = push!(CASES, host_case(f, args))

# Whole arrays.
@traceable whole(x) = begin a = zeros(length(x)); a .= 2 .* x; sum(a) + a[1] end
@traceable one_number(x) = begin a = zeros(3); a .= x[1]; a[2:3] .= 4; sum(a) end
@traceable one_entry_spread(x) = begin a = zeros(3); a .= x[1:1]; sum(a) end
@traceable vector_over_columns(x) = begin A = zeros(4, 3); A .= x; A[2, 3] + sum(A[1, :]) end
@traceable updated(x) = begin a = ones(4, 2); a .+= x; a[:, 2] .*= x; a[1, :] .-= 3; sum(a .* [1.0 2.0]) end
@traceable from_itself(x) = begin a = x .* 1; a .= a[end:-1:1] .+ a; a[2:4] .= a[1:3]; a[1] + 10a[2] + 100a[4] end
@traceable of_no_entries(x) = begin a = zeros(0); a .= x[1]; sum(a) + length(a) end
@traceable its_value(x) = begin a = zeros(4); b = (a .= x); b[1] = 9.0; sum(a) end
@traceable grown_vector(x) = begin a = Float64[]; for v in x; push!(a, v); end; a .= 2 .* a; push!(a, 1.0); sum(a) + a[1] end
foreach(on_the_host, (whole, one_number, one_entry_spread, vector_over_columns, updated, from_itself,
                      of_no_entries, its_value, grown_vector))

# Entries of an array.
@traceable powers(x, n) = begin A = zeros(length(x), n); for k in 1:n; A[:, k] .= x .^ k; end; sum(abs2, A) + A[2, n] end
@traceable rows(x, n) = begin A = zeros(n, length(x)); for k in 1:n; A[k, :] .+= k .* x; end; A[n, 1] - 2A[1, 2] end
@traceable a_block(x) = begin A = zeros(3, 3); A[1:2, 2:3] .= x[1:2]; A[1, 2] + 2A[1, 3] + 3A[2, 2] end
@traceable at_positions(x) = begin a = zeros(4); a[[3, 1]] .= x[1:2]; a[x .> 1] .+= 5; a[1] + 10a[2] + 100a[3] + 1000a[4] end
@traceable in_a_branch(x) = begin a = zeros(4); for i in 1:3; if x[i] > 0; a .+= x; end; end; sum(a) end
on_the_host(powers, (X, 5)); on_the_host(rows, (X, 3))
foreach(on_the_host, (a_block, at_positions, in_a_branch))

# Who else sees the store.
@traceable second_name(x) = begin a = zeros(4); b = a; b .= x; a[1] += 1; sum(a) + sum(b) end
@traceable copy_kept(x) = begin a = copy(x); b = copy(a); b .= 0.0; sum(a) + sum(b) + sum(x) end
@traceable through_a_view(x) = begin A = zeros(4, 2); v = view(A, :, 2); v .= x; v .+= 1; sum(A[:, 2]) + A[1, 1] end
@traceable entries_through_a_view(x) = begin
    A = zeros(4, 3)
    for j in 1:3
        v = view(A, :, j)
        for i in eachindex(v); v[i] = x[i] * j; end
    end
    sum(abs2, A) + A[2, 3]
end
@traceable view_sees_the_store(x) = begin A = ones(4, 2); v = view(A, 2:3, 1); A[2, 1] = 7.0; s = v[1]; v[2] = 9.0; s + 10A[3, 1] end
@traceable set_to!(a, v) = begin a .= v; nothing end
@traceable by_a_helper(x) = begin a = x .* 1; set_to!(a, 3.0); sum(a) + x[1] end
foreach(on_the_host, (second_name, copy_kept, through_a_view, entries_through_a_view, view_sees_the_store, by_a_helper))

# A loop reads later entries after the store, in column-major order. The
# rectangular input distinguishes that order, and the empty one never stores.
@kernel matrix_digits(s::Float64, input::Matrix{Float64}) = begin
    q = begin
        A = copy(input)
        digits = 0.0
        for a in A
            A[2, 2] = 9.0
            digits = 10digits + a
        end
        digits
    end
    total = s * q
    return total
end
for A in ([1.0 3.0 5.0; 2.0 4.0 6.0], zeros(2, 0))
    push!(CASES, (; name = "matrix digits $(size(A))", kernel = matrix_digits, args = (2.0, A),
                  have = (:s, :input), data = (:input,), want = :total, grad = true))
end

# The same zip starts at the first entry on both passes.
@traceable twice_over_matrix(x) = begin
    A = zeros(2, 2)
    z = zip(A, A)
    s = 0.0
    for (a, b) in z
        A[2, 2] = x[1]
        s += a + b
    end
    for (a, b) in z
        s += a + b
    end
    s
end
on_the_host(twice_over_matrix)

# A helper that gives its argument another array on some paths and then writes into it.
# The caller's array gets the store on the other paths. `prepare_data` dropped it.
@traceable own_numbers!(v, y) = begin
    if y[1] > 100
        v = copy(v)
    end
    v[1] = 9.0
    nothing
end
@traceable own_list!(b, y) = begin
    if y[1] > 100
        b = copy(b)
    end
    b[1] = y
    b = [y, y]
    b[2] = 2.0 * y
    nothing
end
@traceable own_or_new!(v, y, c) = begin if c; v = y .+ 1.0; end; v[1] = 9.0; nothing end
@traceable own_second_name!(v, c) = begin w = v; if c; w = copy(w); end; w[1] = 9.0; nothing end
@traceable own_in_a_loop!(v) = begin for i in 1:3; if i == 2; v = copy(v); end; v[i] = 9.0; end; nothing end
@traceable own_every_pass!(v, y) = begin for i in 1:2; v = y .+ i; v[1] = 9.0; end; nothing end
@traceable the_other!(v, y, c) = begin if c; v = y; end; v[1] = 9.0; nothing end

@traceable branch_not_taken(x) = begin v = 1.0 * x; own_numbers!(v, x); v[1] end
@traceable branch_taken(x) = begin v = 1.0 * x; own_numbers!(v, 300.0 * x); v[1] end
@traceable list_not_taken(x) = begin b = [1.0 * x, 2.0 * x]; own_list!(b, 5.0 * x); b[1][1] + 10b[2][1] end
@traceable list_taken(x) = begin b = [1.0 * x, 2.0 * x]; own_list!(b, 500.0 * x); b[1][1] + 10b[2][1] end
# Both ways in one program, and the input is as it was.
@traceable new_array(x) = begin
    v, w = 1.0 * x, 2.0 * x
    own_or_new!(v, x, x[1] > 0); own_or_new!(w, x, x[1] < 0)
    v[1] + 10w[1] + 100x[1]
end
@traceable by_a_second_name(x) = begin v, w = 1.0 * x, 2.0 * x; own_second_name!(v, x[1] > 0); own_second_name!(w, x[1] < 0); v[1] + 10w[1] end
@traceable from_the_second_pass(x) = begin v = 1.0 * x; own_in_a_loop!(v); v[1] + 10v[2] + 100v[3] end
@traceable new_in_every_pass(x) = begin v = 1.0 * x; own_every_pass!(v, x); v[1] end
@traceable another_argument(x) = begin
    v, y, w, z = 1.0 * x, 2.0 * x, 3.0 * x, 4.0 * x
    the_other!(v, y, x[1] > 0); the_other!(w, z, x[1] < 0)
    v[1] + 10y[1] + 100w[1] + 1000z[1]
end
@traceable own_chosen!(v) = begin if v[1] > 0; v = v[v .> 0]; end; v[1] = 9.0; nothing end
@traceable entries_chosen(x) = begin v, w = 1.0 * x, -1.0 * x; own_chosen!(v); own_chosen!(w); v[1] + 10w[1] end
@traceable own_sorted!(v, c) = begin if c; v = copy(v); end; sort!(v); nothing end
@traceable own_set!(v, c) = begin if c; v = copy(v); end; set_to!(v, 3.0); nothing end
@traceable sorted_and_by_a_helper(x) = begin
    v, w = 1.0 * x, 2.0 * x
    own_sorted!(v, x[1] < 0); own_set!(w, x[1] < 0)
    v[1] + 10v[4] + 100w[2]
end
@traceable append_one!(a) = begin push!(a, 1.0); nothing end
@traceable own_grown!(v, c) = begin if c; v = copy(v); end; append_one!(v); v[1] = 9.0; nothing end
@traceable grown_by_a_helper(x) = begin v, w = 1.0 * x, 2.0 * x; own_grown!(v, x[1] > 0); own_grown!(w, x[1] < 0); sum(v) + 10sum(w) + length(w) end
@traceable own_matrix!(A, c) = begin if c; A = 2.0 .* A; end; A[:, 2] .= 9.0; A[1, 1] = 4.0; nothing end
@traceable whole_matrix(x) = begin A, B = x * x', x * x'; own_matrix!(A, x[1] > 0); own_matrix!(B, x[1] < 0); sum(A) + 10sum(B) end
foreach(on_the_host, (branch_not_taken, branch_taken, list_not_taken, list_taken, new_array,
                      by_a_second_name, from_the_second_pass, new_in_every_pass, another_argument,
                      entries_chosen, sorted_and_by_a_helper, grown_by_a_helper, whole_matrix))

# `rows[1] = c` replaces an entry of a vector of arrays. An entry read before it is
# still the old array (snag on-the-numpy-pat-f2b502c1).
@traceable entry_replaced(x) = begin b = copy([x, 2x]); e = b[1]; b[1] = 5x; e[1] + 10b[1][1] end
@traceable entries_replaced(x) = begin b = [1x, 2x]; s = 0.0; for i in 1:2; e = b[i]; b[i] = 0 * x; s += e[1]; end; s end
@traceable swapped_entries(x) = begin b = [1x, 2x]; t = b[1]; b[1] = b[2]; b[2] = t; b[1][1] + 10b[2][1] end
@traceable replaced_while_looped(x) = begin b = [1x, 2x]; s = 0.0; for r in b; b[2] = 9x; s = 10s + r[1]; end; s end
@traceable replaced_while_numbered(x) = begin b = [1x, 2x]; s = 0.0; for (i, r) in enumerate(b); b[i] = 7x; s = 10s + r[1]; end; s end
@traceable entry_carried(x) = begin b = [1x, 2x]; e = b[1]; s = 0.0; for i in 1:2; s += e[1]; e = b[i]; b[i] = 4x; end; s + e[1] end
@traceable matrix_replaced(x) = begin b = [ones(2, 2), 2 .* ones(2, 2)]; e = b[1]; b[1] = fill(x[1], 2, 2); e[1, 2] + 10b[1][1, 2] end
@traceable replaced_by_another_length(x) = begin b = [1x, x[1:2]]; e = b[1]; b[1] = x[2:4]; e[4] + 10b[1][3] + length(b[1]) + sum(b[2]) end
@traceable record_replaced(x) = begin b = [(; m = 1x), (; m = 2x)]; r = b[1]; b[1] = (; m = 5x); r.m[1] + 10b[1].m[1] end
struct Reading
    v::V
    w::Float64
end
@traceable struct_replaced(x) = begin b = [Reading(1x, 2.0), Reading(2x, 3.0)]; r = b[1]; b[1] = Reading(5x, 4.0); r.v[1] + 10b[1].v[1] + b[2].w end
@traceable record_pushed(x) = begin b = [(x[1], 2.0)]; push!(b, (3.0, 4.0)); b[2][1] + 10length(b) end
foreach(on_the_host, (entry_replaced, entries_replaced, swapped_entries, replaced_while_looped, replaced_while_numbered,
                      entry_carried, matrix_replaced, replaced_by_another_length, record_replaced, struct_replaced,
                      record_pushed))

# A slice, `copy` and `collect` hold the entries of their time. A view of the vector reads
# and replaces the entries of the vector itself.
@traceable slice_kept(x) = begin b = copy([1x, 2x]); e = b[1:2]; b[1] = 9x; e[1][1] + 10b[1][1] end
@traceable collected_kept(x) = begin b = [1x, 2x]; c = collect(b); d = collect(view(b, 1:2)); b[1] = 9x; c[1][1] + 10d[1][1] + 100b[1][1] end
@traceable replaced_under_view(x) = begin b = [1x, 2x]; v = view(b, 1:2); b[1] = 5x; v[1][1] + 10b[1][1] end
@traceable replaced_through_view(x) = begin b = [k * x for k in 1:3]; v = @view b[2:3]; v[1] = 5x; b[2][1] + 10b[3][1] + 100length(v) end
@traceable replaced_under_mask(x) = begin b = [1x, 2x, 3x]; v = view(b, [true, false, true]); b[3] = 5x; v[2][1] + 10v[1][1] end
@traceable replace_by_view!(b, y) = begin v = view(b, 1:2); v[1] = y; nothing end
@traceable replaced_by_helper(x) = begin b = [1x, 2x]; replace_by_view!(b, 5x); b[1][1] + 10b[2][1] end
@traceable view_replaced_in_loop(x) = begin b = [1x, 2x]; v = view(b, 1:2); s = 0.0; for i in eachindex(v); v[i] = 3v[i]; s += b[i][1]; end; s end
@traceable record_under_view(x) = begin b = [(; a = x[1]), (; a = x[2])]; v = view(b, 1:2); b[1] = (; a = 9.0); v[1].a + 10v[2].a end
foreach(on_the_host, (slice_kept, collected_kept, replaced_under_view, replaced_through_view, replaced_under_mask,
                      replaced_by_helper, view_replaced_in_loop, record_under_view))

# Arithmetic of a whole vector of arrays takes its arrays one by one.
@traceable rows_added(x) = begin b = [1x, 2x]; c = b + b; c[1][1] + 10c[2][2] + 100length(c) end
@traceable rows_scaled(x) = begin b = [k * x for k in 1:2]; c = 2b - b ./ 4; d = -b / 2; c[1][1] + 10c[2][2] + 100length(c) + d[2][1] end
@traceable rows_dotted(x) = begin b = [1x, x[1:2]]; c = 2 .* b .+ b; d = [2, 3] .* b; c[1][1] + 10c[2][2] + 100length(c) + d[2][1] end
@traceable numbers_of_rows(x) = begin b = [1x, x[1:2]]; sum(length.(b)) + sum.(b)[2] + sum.(abs2, b)[1] + (r -> r[1] + x[2]).(b)[2] end
@traceable one_row_spread(x) = begin b = [1x, 2x]; c = [x] .+ b; c[1][1] + 10c[2][2] end
@traceable rows_of_three_and_two(x) = begin b = [1x, 2x]; c = b .+ [x, x, x]; c[1][1] end
foreach(on_the_host, (rows_added, rows_scaled, rows_dotted, numbers_of_rows, one_row_spread, rows_of_three_and_two))

# Integers, and what the type does not hold.
@traceable whole_numbers(x) = begin n = zeros(Int, 4); n .= 2 .* round.(x); n[1] = 2x[1]; n[2] += 3; sum(n) / 4 end
@traceable converted(x) = begin k = Int(x[4]); j = Int32(x[4]); b = Bool(x[4] - 1); k + j + b + 0.5 end
@traceable fraction_in_a_store(x) = begin n = zeros(Int, 4); n .= x; sum(n) / 4 end
@traceable fraction_in_an_entry(x) = begin n = zeros(Int, 4); n[1] = x[1]; sum(n) / 4 end
@traceable fraction_added(x) = begin n = zeros(Int, 4); for i in 1:4; n[i] += x[i]; end; sum(n) / 4 end
@traceable fraction_in_a_row(x) = begin r = [zeros(Int, 2) for i in 1:2]; r[1][2] = x[1]; sum(r[1]) + 0.5 end
@traceable fraction_converted(x) = begin k = Int(x[1]); k + 0.5 end
@traceable too_large(x) = begin k = Int32(x[4] * 1e10); k + 0.5 end
@traceable past_int64(x) = begin k = Int(x[4] * 2.0^62); k / 2.0^62 end
@traceable not_a_number(x) = begin k = Int(x[1] / 0 - x[1] / 0); k + 0.5 end
@traceable two_as_bool(x) = begin b = Bool(x[4]); b ? 1.0 : 0.0 end
@traceable too_long(x) = begin a = zeros(3); a .= x; sum(a) end
foreach(on_the_host, (whole_numbers, converted, fraction_in_a_store, fraction_in_an_entry, fraction_added,
                      fraction_in_a_row, fraction_converted, too_large, past_int64, not_a_number, two_as_bool, too_long))

@testset "stores in prepare_data give Julia's results" begin
    rk_jax_test_cases(CASES)
end
@testset "$(c.name) is computed by prepare_data" for c in CASES
    text = jax_source(c.kernel; c.have, c.want, c.data).text
    @test !occursin("no host translation", text)
end

# `v` may be the caller's array still, or NumPy holds a copy of what Julia shares. The store
# reaches the caller or the program is refused, but it is never lost.
@traceable maybe_the_same!(v, c) = begin v = c ? copy(v) : v; v[1] = 9.0; nothing end
@traceable maybe_the_same(x) = begin v = 1.0 * x; maybe_the_same!(v, x[1] < 0); v[1] end
@traceable through_an_entry!(v, c) = begin l = [v, 2.0 .* v]; r = l[1]; if c; v = r; end; v[1] = 9.0; nothing end
@traceable through_an_entry(x) = begin v = 1.0 * x; through_an_entry!(v, x[1] > 0); v[1] end
@traceable a_shared_row!(b, c) = begin if c; b = copy(b); end; b[1][1] = 9.0; nothing end
@traceable a_shared_row(x) = begin b = [1.0 * x, 2.0 * x]; a_shared_row!(b, x[1] > 0); b[1][1] + b[2][1] end
@testset "$f: a store reaches the caller or is refused" for f in (maybe_the_same, through_an_entry, a_shared_row)
    k = @eval @kernel $(Symbol(:kernel_of_, f))(s::Float64, x::V) = begin
        q = $f(x)
        total = s * q
        return total
    end
    src = try
        jax_source(k; have = (:s, :x), want = :total, data = (:x,))
    catch e
        e isa JAXEmissionError || rethrow()
        nothing
    end
    @test src === nothing || rk_jax_evaluate(src, :kernel, (2.0, X); prepare = true) ≈ 2 * f(copy(X))
end

# Replacing the list entry must work. The last two helpers write into x itself
# in Julia, so the exporter may refuse them to protect the caller's input.
@traceable input_replaced(x) = begin b = [x, 2x]; e = b[1]; b[1] = 5x; e[1] + 10b[1][1] end
@traceable data_kept(x) = begin b = [x, 2x]; b[1][1] = 50.0; b[1][1] + b[2][2] end
@traceable data_kept_beside_copies(x) = begin z = [x, 2x]; b = [x, [copy(v)[2] for v in z]]; b[1][1] = 50.0; b[1][1] + b[2][2] end
@testset "prepare_data leaves the caller's array as it was: $f" for f in (input_replaced, data_kept, data_kept_beside_copies)
    c = host_case(f, (copy(X),))
    src = try
        jax_source(c.kernel; c.have, c.want, c.data)
    catch e
        f !== input_replaced && e isa JAXEmissionError || rethrow()
        @test occursin("writes into an array that the argument `x` holds too", sprint(showerror, e))
        continue
    end
    @test !occursin("no host translation", src.text)
    rk_jax_test_cases([c])
    if rk_jax_available()
        dir = mktempdir()
        write(joinpath(dir, "model.py"), src.text)
        write(joinpath(dir, "check.py"), "import numpy as np, model\nx = np.array($X)\nmodel.prepare_data(x=x)\nprint(x.tolist())\n")
        @test readchomp(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`) == string(X)
    else
        @test_skip "JAX is needed (RK_JAX_PYTHON)"
    end
end

# `a[2]` is a number, which Julia cannot write into.
@traceable into_a_number(x) = begin a = zeros(3); a[2] .= x[1]; sum(a) end
@kernel kernel_of_a_number(s::Float64, x::V) = begin
    total = s * into_a_number(x)
    return total
end
@testset "a dotted store into one number is refused" begin
    @test_throws MethodError into_a_number(X)
    @test_throws JAXEmissionError jax_source(kernel_of_a_number; have = (:s, :x), want = :total)
    @test_throws JAXEmissionError jax_source(kernel_of_a_number; have = (:s, :x), want = :total, data = (:x,))
end

end
