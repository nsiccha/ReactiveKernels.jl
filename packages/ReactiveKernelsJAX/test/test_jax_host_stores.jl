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

# `B[:, 1]`, `permutedims(B)` and `collect(B)` are copies, also where a helper, a
# closure or a child kernel takes them from an array that its caller writes later.
@traceable first_column(B) = B[:, 1]
@traceable renamed_column(B) = begin C = B; C[:, 1] end
@traceable column_of_a_column(B) = first_column(B)
@traceable flipped(B) = permutedims(B)
@traceable collected(B) = collect(B)
@traceable both_columns(B) = (B[:, 1], B[:, 2])
@traceable raised_column(B) = begin B[1, 1] += 1; B[:, 1] end
@kernel first_of(B::Matrix{Float64}) = begin
    column = B[:, 1]
    return column
end
const first_child = prepare(first_of; have = (:B,), want = :column)
@traceable by_column(x) = begin B = copy(reshape(x, 2, 2)); t = first_column(B); B[:, 1] = B[:, 2]; B[:, 2] = t; B[1, 1] + 10B[1, 2] + 100B[2, 2] end
@traceable by_renamed_column(x) = begin B = copy(reshape(x, 2, 2)); t = renamed_column(B); B[:, 1] = B[:, 2]; B[:, 2] = t; B[1, 1] + 10B[1, 2] + 100B[2, 2] end
@traceable by_two_helpers(x) = begin B = copy(reshape(x, 2, 2)); t = column_of_a_column(B); B[1, 1] = 90.0; t[1] + B[1, 1] end
@traceable by_flip(x) = begin B = copy(reshape(x, 2, 2)); P = flipped(B); B[1, 2] = 90.0; P[2, 1] + B[1, 2] end
@traceable by_collect(x) = begin B = copy(reshape(x, 2, 2)); C = collected(B); B[1, 2] = 90.0; C[1, 2] + B[1, 2] end
@traceable by_tuple(x) = begin B = copy(reshape(x, 2, 2)); a, b = both_columns(B); B[:, 1] = b; B[:, 2] = a; B[1, 1] + 10B[1, 2] end
@traceable by_closure(x) = begin B = copy(reshape(x, 2, 2)); column = j -> B[:, j]; t = column(1); B[:, 1] = B[:, 2]; B[:, 2] = t; B[1, 1] + 10B[1, 2] end
@traceable by_child(x) = begin B = copy(reshape(x, 2, 2)); t = first_child(B); B[:, 1] = B[:, 2]; B[:, 2] = t; B[1, 1] + 10B[1, 2] end
@traceable by_writing_helper(x) = begin B = copy(reshape(x, 2, 2)); t = raised_column(B); B[1, 1] = 90.0; t[1] + B[1, 1] end
@traceable in_a_loop(x) = begin
    B = zeros(2, 2); s = 0.0
    for k in 1:3; t = first_column(B); B[1, 1] += x[k]; s += t[1]; end
    s
end
foreach(on_the_host, (by_column, by_renamed_column, by_two_helpers, by_flip, by_collect, by_tuple, by_closure,
                      by_child, by_writing_helper, in_a_loop))

# The array is reached through a record, a tuple, a list or a loop's variable.
@traceable column_in(st) = st.m[:, 1]
@traceable held(B) = (; a = B[:, 1], b = B)
@traceable column_held(B) = held(B).a
@traceable write_first!(rows) = begin rows[1][1] = 50.0; nothing end
@traceable of_a_record(x) = begin B = ones(2, 2); B .*= x[2]; st = (; m = B); t = st.m[:, 1]; B[1, 1] = 50.0; t[1] + 10B[1, 1] end
@traceable of_a_record_by_helper(x) = begin B = ones(2, 2); B .*= x[2]; st = (; m = B); t = column_in(st); B[1, 1] = 50.0; t[1] + 10B[1, 1] end
@traceable of_a_helpers_record(x) = begin B = ones(2, 2); B .*= x[2]; t = column_held(B); B[1, 1] = 50.0; t[1] + 10B[1, 1] end
@traceable of_a_tuple(x) = begin B = ones(2, 2); B .*= x[2]; (C, k) = (B, 1.0); t = C[:, 1]; B[1, 1] = 50.0; t[1] + 10B[1, 1] end
@traceable of_a_list(x) = begin B = ones(2, 2); B .*= x[2]; Bs = [B, 2 .* B]; t = Bs[1][:, 1]; B[1, 1] = 50.0; t[1] + 10B[1, 1] end
@traceable of_a_loop(x) = begin
    rows = [copy(x), 2 .* x]; s = 0.0
    for r in rows; t = r[1:2]; rows[1][1] = 50.0; rows[2][1] = 60.0; s += t[1] + 10r[1]; end
    s
end
@traceable row_alone(x) = begin r = copy(x); rows = [r, 2 .* x]; write_first!(rows); rows[1][1] + rows[2][1] end
@traceable rows_apart(x) = begin rows = [copy(x), 2 .* x]; t = rows[2]; rows[1][1] = 50.0; t[1] + 10rows[1][1] end
# A Python list holds the array that is put there, or that a loop makes for it.
@traceable put_in_a_list(x) = begin rows = [zeros(4) for k in 1:2]; r = copy(x); rows[1] = r; rows[1][1] = 50.0; r[1] + 10rows[2][1] end
@traceable written_by_name(x) = begin rows = [zeros(4) for k in 1:2]; r = copy(x); rows[1] = r; r[1] = 50.0; r[2] + 10rows[1][1] end
@traceable pushed(x) = begin rows = [zeros(4) for k in 1:2]; r = copy(x); push!(rows, r); r[1] = 50.0; r[2] + 10rows[3][1] end
@traceable grown(x) = begin
    rows = Vector{Float64}[]; s = 0.0
    for k in 1:3; r = zeros(k + 1); push!(rows, r); rows[k][1] = x[1] + k; s += r[1]; end
    s + 10rows[1][1]
end
@traceable list_of_the_same(x) = begin rows = [zeros(4) for k in 1:2]; other = copy(rows); rows[1][1] = x[1]; other[1][1] + rows[2][1] end
foreach(on_the_host, (of_a_record, of_a_record_by_helper, of_a_helpers_record, of_a_tuple, of_a_list, of_a_loop,
                      row_alone, rows_apart, put_in_a_list, written_by_name, pushed, grown,
                      list_of_the_same))

# Rows from other calls, a vector that grows, and functions that read an array they captured.
@traceable two_rows(rows) = rows[1:2]
@traceable same_array(B) = B
@traceable grow_and_set!(rows, r) = begin push!(rows, r); rows[1][1] = 50.0; nothing end
@traceable appended_fresh(x) = begin rows = Vector{Float64}[]; append!(rows, [copy(x), 2 .* x]); rows[1][1] = 50.0; rows[1][1] + rows[2][1] end
@traceable rows_of_records(x) = begin recs = [(; m = x[1], n = 2.0), (; m = x[2], n = 3.0)]; recs[1] = (; m = 7.0, n = 1.0); recs[1].m + recs[2].n end
@traceable column_of_a_reshape(x) = begin v = copy(x); M = reshape(v, 2, 2); t = M[:, 1]; v[1] = 50.0; t[1] + v[1] end
@traceable column_of_a_helpers_matrix(x) = begin B = ones(2, 2); B .*= x[2]; C = same_array(B); t = C[:, 1]; B[1, 1] = 50.0; t[1] + 10B[1, 1] end
@traceable column_of_float(x) = begin B = ones(2, 2); B .*= x[2]; C = float(B); t = C[:, 1]; B[1, 1] = 50.0; t[1] + 10B[1, 1] end
@traceable part_of_vec(x) = begin B = ones(2, 2); B .*= x[2]; w = vec(B); t = w[1:2]; B[1, 1] = 50.0; t[1] + 10B[1, 1] end
@traceable grown_and_written_by_helper(x) = begin rows = [zeros(4) for k in 1:2]; grow_and_set!(rows, copy(x)); rows[1][1] end
@traceable pushed_then_written(x) = begin rows = [zeros(4) for k in 1:2]; y = copy(x); push!(rows, y); y[1] = 50.0; rows[3][1] end
@traceable read_before_the_store(x) = begin v = copy(x); M = reshape(v, 2, 2); t = M[:, 1]; w = sum(t); v[1] = 50.0; w + v[1] end
@traceable copied_row_of_a_slice(x) = begin rows = [copy(x), 2 .* x, 3 .* x]; t = copy(two_rows(rows)[1]); t[1] = 50.0; rows[1][1] end
@traceable rows_grown_each_pass(x) = begin rows = Vector{Float64}[]; for k in 1:3; v = copy(x); push!(v, 1.0 * k); push!(rows, v); end; sum(rows[1]) + rows[3][5] end
@traceable filled_and_read(x) = begin rows = fill(copy(x), 2); rows[2][1] + 10rows[1][1] end
@traceable grown_holder(x) = begin a = copy(x); rows = [zeros(4) for k in 1:2]; rows[1] = a; push!(rows, 2 .* x); sum(rows[3]) + rows[1][1] end
@traceable segments(x) = begin rows = Vector{Float64}[]; v = Float64[]; for k in 1:4; if x[k] < 0; push!(rows, v); v = Float64[]; end; push!(v, x[k]); end; push!(rows, v); sum(rows[1]) + 10sum(rows[2]) end
@traceable copies_of_a_growing_vector(x) = begin rows = Vector{Float64}[]; v = Float64[]; for k in 1:3; push!(v, x[k]); push!(rows, copy(v)); end; sum(rows[1]) end
@traceable numbers_of_a_growing_vector(x) = begin v = Float64[]; for q in x; push!(v, q); end; st = (; a = sum(v), b = 2 .* v); push!(v, 1.0); st.a + sum(st.b) + sum(v) end
@traceable closure_over_rows(x) = begin rows = [zeros(4) for k in 1:2]; r = copy(x); rows[1] = r; g = () -> rows[1][1]; r[1] = 50.0; g() + 10r[2] end
@traceable closure_over_a_vector(x) = begin r = copy(x); g = () -> r[1]; r[1] = 50.0; g() + 10r[2] end
@traceable closure_over_a_view(x) = begin B = copy(reshape(x, 2, 2)); t = view(B, :, 1); g = () -> t[1]; B[1, 1] = 50.0; g() + B[1, 1] end
foreach(on_the_host, (appended_fresh, rows_of_records, column_of_a_reshape, column_of_a_helpers_matrix,
                      column_of_float, part_of_vec, grown_and_written_by_helper, pushed_then_written,
                      read_before_the_store, copied_row_of_a_slice, rows_grown_each_pass, filled_and_read,
                      grown_holder, segments, copies_of_a_growing_vector, numbers_of_a_growing_vector,
                      closure_over_rows, closure_over_a_vector, closure_over_a_view))

# Vectors that grow after their numbers or their entries were copied.
@traceable numbers_copied(x) = begin
    v = copy(x); t = x[2:end]; append!(t, v); u = zeros(4); u[1:4] = v; w = vcat(x, v); push!(v, 1.0)
    sum(t) + 10sum(u) + 100sum(w) + 1000sum(v)
end
@traceable numbers_copied_in_a_loop(x) = begin v = [1.0]; t = Float64[]; for k in 1:3; append!(t, v); push!(v, x[k]); end; sum(t) + 10sum(v) end
@traceable entries_copied(x) = begin
    more = [copy(x), 2 .* x]; rows = Vector{Float64}[]; append!(rows, more); push!(more, 3 .* x)
    t = [q for q in more]; both = vcat(rows, more); push!(more, 4 .* x)
    length(rows) + 10length(t) + 100length(both) + 1000length(more)
end
@traceable entries_computed(x) = begin
    v = copy(x); rows = map(q -> 2 .* q, [v, 3 .* x]); t = [2 .* q for q in rows]; push!(v, 1.0); push!(rows, x[1:2])
    sum(rows[1]) + 10sum(t[2]) + 100length(rows) + sum(v)
end
@traceable part_of_an_entry(x) = begin
    rows = [copy(x), 2 .* x]; w = rows[1][2:3]; push!(w, 1.0); t = rows[1:1]; push!(t, 3 .* x); c = copy(rows[2]); push!(c, 1.0)
    sum(w) + 10sum(rows[1]) + 100length(t) + 1000length(rows) + sum(c)
end
@traceable copies_in_a_loop(x) = begin rows = [copy(x), 2 .* x]; s = 0.0; for q in rows; v = copy(q); push!(v, 1.0); s += sum(v); end; s + sum(rows[1]) end
@traceable sums_of_a_growing_vector(x) = begin v = Float64[]; rows = Vector{Float64}[]; for k in 1:3; push!(v, x[k]); push!(rows, cumsum(v)); end; sum(rows[1]) + 10sum(rows[3]) end
@traceable groups_stored_again(x) = begin
    d = Dict{Int,Vector{Float64}}()
    for g in 1:2; d[g] = Float64[]; end
    for k in 1:4; g = k > 2 ? 1 : 2; w = d[g]; push!(w, x[k]); d[g] = w; end
    sum(d[1]) + 10sum(d[2])
end
@traceable stored_again_by_index(x) = begin
    d = Dict{Int,Vector{Float64}}(); g = [1, 2]
    for k in 1:2; d[g[k]] = Float64[]; end
    for k in 1:4; w = get(d, g[1 + k % 2], Float64[]); push!(w, x[k]); d[g[1 + k % 2]] = w; end
    sum(d[1]) + 10sum(d[2])
end
@traceable grown_by_a_local_function(x) = begin v = Float64[]; add!(i, t) = push!(v, i * t); for i in 1:3; add!(i, x[i]); end; st = (; v); sum(st.v) end
@traceable rows_put_by_a_local_function(x) = begin
    rows = Vector{Float64}[]; add!(q) = push!(rows, q); a = copy(x); add!(a); add!(2 .* a); sum(a) + 10sum(rows[2])
end
@traceable grown_twice_at_once(x) = begin v = Float64[]; push!(push!(v, x[1]), x[2]); append!(sizehint!(v, 5), x); sum(v) end
@traceable lengthened!(v, t) = begin push!(v, t); nothing end
@traceable in_order!(v) = begin sort!(v); nothing end
@traceable grown_twice_by_a_helper(x) = begin v = copy(x); lengthened!(v, 1.0); lengthened!(v, 2.0); sum(v) + 10length(v) end
@traceable sorted_by_a_helper(x) = begin v = copy(x); in_order!(v); w = sort!(copy(x)); w[1] = 9.0; v[1] + 10w[1] end
@traceable grown_from_zip(x) = begin b = Float64[]; y = 2 .* x; for (p, q) in zip(x, y); push!(b, p * q); end; t = (; b); sum(t.b) end
@traceable own_loop_in_a_local_function(x) = begin
    out = Float64[]; add!(i, q) = (for k in 1:2; push!(out, i * q * k); end)
    for k in 1:3; add!(k, x[k]); end
    t = (; out); sum(t.out)
end
# A function written in place may give its argument another value, which the caller does not see.
@traceable argument_copied(x) = begin v = copy(x); f = w -> begin w = copy(w); w[1] = 9.0; sum(w) end; f(v) + f(2 .* v) + 10v[1] end
@traceable argument_replaced(x) = begin f = w -> begin w = 2 .* w; w[1] = 9.0; sum(w) end; f(x) + 10x[1] end
@traceable argument_replaced_in_a_branch(x) = begin v = copy(x); f = w -> begin if w[1] > 0; w = 2 .* w; end; sum(w) end; f(v) + 10v[1] end
@traceable argument_replaced_in_a_loop(x) = begin v = copy(x); f = w -> begin for k in 1:3; w = 2 .* w; end; sum(w) end; f(v) + 10v[1] end
@traceable argument_copied_and_grown(x) = begin
    v = Float64[]; push!(v, x[1]); f = w -> begin w = copy(w); push!(w, 9.0); sum(w) end; f(v) + sum(v) + 10length(v)
end
@traceable argument_counted(x) = begin n = 3.0; f = t -> begin t += 1; 2t end; f(n) + 10n + x[1] end
# The argument is the array of the caller first, and then another one.
@traceable argument_written_and_replaced(x) = begin v = copy(x); f = w -> begin w[1] = 7.0; w = 2 .* w; sum(w) end; f(v) + v[1] end
@traceable argument_replaced_in_a_let(x) = begin v = copy(x); f = w -> begin w[1] = 9.0; let w = 2 .* w; sum(w); end; end; f(v) + v[1] end
# What it stores into its argument reaches the caller's array, by every name of that.
@traceable argument_written(x) = begin v = copy(x); b = v; f = (w, k) -> begin w[k] += 1.0; nothing end; f(v, 1); f(v, 1); b[1] + 10v[1] end
@traceable arguments_exchanged(x) = begin v = copy(x); u = 2 .* x; f = (a, b) -> begin a[1] = b[1]; b[2] = a[2]; nothing end; f(v, u); v[1] + 10u[2] end
@traceable list_argument_written(x) = begin v = Float64[]; push!(v, x[1]); f = w -> begin w[1] = 9.0; nothing end; f(v); v[1] end
@traceable argument_grown(x) = begin v = copy(x); f = (w, t) -> begin push!(w, t); nothing end; for i in 1:3; f(v, x[i]); end; y = v .+ v; y[1] + sum(v) + 10length(v) end
@traceable argument_of_an_argument(x) = begin v = copy(x); g = w -> begin w[1] = 9.0; nothing end; f = u -> begin g(u); u[1] end; f(v) + 10v[1] end
# A comprehension stores into the arrays around it.
@traceable written_in_a_comprehension(x) = begin c = zeros(1); b = c; t = [begin c[1] += 1.0; c[1] * q end for q in x]; sum(t) + 10b[1] end
@traceable written_in_a_generator(x) = begin c = zeros(1); t = sum(begin c[1] += 1.0; c[1] * q end for q in x); t + 10c[1] end
@traceable written_in_two_comprehensions(x) = begin c = zeros(1); t = [sum([begin c[1] += 1.0; c[1] * p end for p in x]) for q in 1:2]; sum(t) + c[1] end
@traceable matrix_filled_in_a_comprehension(x) = begin m = zeros(2, 4); t = [begin m[1, k] = x[k]; 2m[1, k] end for k in 1:4]; sum(t) + 10sum(m) end
@traceable names_in_a_comprehension(x) = begin
    c, k = 5.0, 6.0
    t = [begin let c = 2q; s = c + 1; for k in 1:3; s += q * k; end; s end end for q in x]
    sum(t) + 10c + 100k
end
# A new array is sorted or filtered in place.
@traceable new_arrays_in_order(x) = begin
    a, b, c = sort!(x[x .> 0]), sort!(x[2:4]), sort!(vcat(x, [9.0])); d = filter!(q -> q > 0, x[2:4]); e = sort!(x[[3, 1]])
    a[1] + 10b[1] + 100c[5] + 1000sum(d) + 1e4 * e[1] + sum(sort!(unique(x))) + x[1]
end
# What a function that writes is given besides: made before the call, and one array where Julia has one.
@traceable first_written!(w, c) = begin w[1] = 9.0; c[1] end
@traceable first_pushed!(w, c) = begin push!(w, 1.0); sum(c) end
@traceable first_row_written!(r, c) = begin r[1][1] = 9.0; c[1] end
@traceable second_row_read!(w) = begin w[1][1] = 9.0; w[2][1] end
@traceable buffer_filled!(b, q) = begin for i in eachindex(b); b[i] = q * i; end; nothing end
@traceable above(v, a) = v[v .> a]
@traceable computed_beside(x) = begin
    v, w = copy(x), copy(x); f = (a, b) -> begin push!(a, 1.0); sum(b) + length(a) end
    f(v, 2 .* v) + 10first_pushed!(w, 2 .* w) + 100first_written!(w, w[1:2]) + v[1]
end
@traceable list_given_twice(x) = begin v = Float64[]; push!(v, x[1]); f = (a, b) -> begin a[1] = 9.0; b[1] end; f(v, v) + first_written!(v, v) end
@traceable list_given_and_read(x) = begin v = Float64[]; push!(v, x[1]); f = a -> begin a[1] = 9.0; v[1] end; f(v) end
@traceable list_read_by_a_named_function(x) = begin v = Float64[]; add(t) = v .+ t; push!(v, x[1]); push!(v, x[2]); sum(add(1.0)) end
@traceable view_beside(x) = begin
    v, w = 2 .* x, 3 .* x; f = (a, b) -> begin a[1] = 9.0; b[1] end
    f(v, view(v, 1:2)) + 10first_written!(w, view(w, 1:2)) + 100(@views first_written!(v, v[2:3]))
end
@traceable transpose_beside(x) = begin M = zeros(2, 2); f = (A, b) -> begin A[1, 2] = 9.0; b[2, 1] end; f(M, M') end
@traceable row_beside(x) = begin rows = [copy(x), 2 .* x]; first_row_written!(rows, rows[1]) end
@traceable row_pushed_twice(x) = begin r = copy(x); rows = Vector{Float64}[]; push!(rows, r); push!(rows, r); second_row_read!(rows) end
@traceable operands_read_before(x) = begin
    v, w, u = 2 .* x, 2 .* x, 2 .* x; f = a -> begin a[1] = 9.0; a[2] end
    a = v[1] + f(v); b = sum(w) - first_written!(w, w); c = sum(u[1:2] .+ f(u))
    v[2] += f(v); t = (u[1], f(u), u[1]); a + 10b + 100c + v[2] + t[1] + 7t[3]
end
@traceable operands_read_after(x) = begin v = 2 .* x; f = a -> begin a[1] = 9.0; a[2] end; sum((v .+ 1) .+ f(v)) end
@traceable length_before_push(x) = begin v = copy(x); add!(t) = (push!(v, t); t); length(v) + length(push!(v, 1.0)) + 10(length(v) + add!(3.0)) end
@traceable new_array_given(x) = begin
    f = w -> begin w[1:2] .= 0.0; sum(w) end; g = w -> begin push!(w, 1.0); sum(w) end
    f(2 .* x) + f(x[2:4]) + g(2 .* x) + x[2]
end
@traceable buffer_in_a_comprehension(x) = begin b = 0 .* x; t = [begin buffer_filled!(b, q); sum(b) end for q in x]; sum(t) + b[1] end
@traceable names_in_nested_loops(x) = begin
    k = 6.0; t = [begin s = 0.0; for i in 1:2; for k in 1:3; s += q * i * k; end; end; s end for q in x]
    s = 0.0; for k in 1:3; s += k; end
    sum(t) + 10k + 100s
end
@traceable copied_on_one_path(x) = begin c = x[1:2]; x[1] > 100 && first_written!(c, x) > 0; c[1] = 7.0; c[1] + x[1] end
@traceable helpers_new_array_sorted(x) = begin v = above(x, 0.0); sort!(v); v[1] + 10sort!(above(x, 1.0))[1] + x[1] end
@traceable function_with_a_capture_given(x) = begin
    out = Float64[]; add!(t) = push!(out, t); twice(h, t) = begin h(t); h(2t); nothing end
    f = w -> begin w[1] = 2.0; add!(sum(w)); nothing end; v = copy(x); f(v); twice(add!, x[1]); sum(out) + length(out)
end
@traceable whole_in_a_broadcast(x) = begin v = copy(x); f = (w, k) -> begin w[k] = 9.0; k end; s = sum(f.(Ref(v), 1:3)); s + v[1] end
# Julia evaluates operands from left to right, and keywords after the arguments.
@traceable second_after_store(a) = begin a[1] = 9.0; a[2] end
@traceable keyword_written!(k; w) = begin w[1] = 9.0; k end
@traceable keyword_handed_on!(k; w) = keyword_written!(k; w = w)
@traceable with_keywords(t; a, b) = t + 10a + 100b
@traceable field_read!(a, s) = begin a[1] = 9.0; s[1][1] end
@traceable read_and_called(h, v) = v[1] + h(v)
@traceable called(h, v) = h(v)
@traceable read_and_called_within(h, v) = v[1] + called(h, v)
@traceable called_with_a_block!(g, w, c) = begin push!(w, 1.0); g(maximum(c)) end
@traceable operands_in_containers(x) = begin
    f = a -> begin a[1] = 9.0; a[2] end; v, w, u, t, z, y = 2 .* x, 2 .* x, 2 .* x, 2 .* x, 2 .* x, 2 .* x
    r = (; a = v[1], b = f(v)); c = [w[1]; f(w)]; d = [u[1:2]; f(u)]; e = Float64[t[1], f(t)]; p, q = z[1], f(z)
    r.a + 10c[1] + 100d[1] + 1000e[1] + 1e4 * p + 1e5 * max(y[1], (f(y), 1.0)...)
end
@traceable operands_in_nested_calls(x) = begin
    f = a -> begin a[1] = 9.0; a[2] end; g = a -> begin a[1] = 9.0; (; q = a[2]) end; v, w, u, t, z = 2 .* x, 2 .* x, 2 .* x, 2 .* x, 2 .* x
    a = v[1] + (x[1] > 0 ? f(v) : 0.0); b = w[1] + (begin s = f(w); s end); c = u[1] + abs(f(u)); d = t[1] + (t |> f); e = z[1] + g(z).q
    a + 10b + 100c + 1000d + 1e4 * e
end
@traceable operands_in_dotted_calls(x) = begin
    f = a -> begin a[1] = 9.0; a[2] end; v, w, u, t = 2 .* x, 2 .* x, 2 .* x, 2 .* x
    v[1:2] .+= f(v); w[1:2] .*= f(w); a = sum((u[1:2] .* 2.0 .+ f(u)) .* u[1]); b = sum(max.(t[1], f(t), t))
    v[1] + 10w[1] + 100a + 1000b
end
@traceable indices_of_a_store(x) = begin
    f = w -> begin w[2] = 9.0; 1 end; g = a -> begin a[1] = 2; 9.0 end; v, w, u, t = 2 .* x, 2 .* x, 2 .* x, 2 .* x
    v[f(v)] = v[2]; w[f(w)] += w[2]; k = [1, 2]; u[k[1]] += g(k); l = [1, 2]; t[l[1]:2] .= g(l)
    v[1] + 10w[1] + 100u[1] + 1000u[2] + 1e4 * t[1] + 1e5 * t[2]
end
@traceable range_before_the_store(x) = begin v = 4 .* x; f = a -> begin a[1] = 9.0; 3 end; sum(Int(v[1]):f(v)) + v[1] end
@traceable chain_of_comparisons(x) = begin
    f = a -> begin a[1] = 9.0; a[2] end; v, w, u = 2 .* x, 2 .* x, 2 .* x
    a = v[1] < f(v) < 10.0 ? 1.0 : 0.0; b = f(w) < w[1] < 10.0 ? 1.0 : 0.0; c = 5.0 < x[1] < f(u) ? 1.0 : 0.0
    a + 10b + 100c + u[1]
end
@traceable keywords_evaluated(x) = begin
    f = a -> begin a[1] = 9.0; a[2] end; v, w = 2 .* x, 2 .* x
    with_keywords(1.0; a = v[1], b = f(v)) + with_keywords(w[1]; a = 0.0, b = f(w))
end
@traceable keywords_written(x) = begin
    v, w, u = 2 .* x, 2 .* x, 2 .* x; b = v; c = w[1:2]
    keyword_handed_on!(1.0; w = v) + b[1] + 10(keyword_written!(1.0; w) + c[1]) + 100(u[1] + keyword_written!(1.0; w = u))
end
# A function that is given another function, which writes.
@traceable functions_given(x) = begin
    f = a -> begin a[1] = 9.0; a[2] end; g = (h, w) -> h(w); v, w, u, t = 2 .* x, 2 .* x, 2 .* x, 2 .* x; o = (; f)
    read_and_called(f, v) + 10read_and_called_within(f, w) + 100(u[1] + g(f, u)) + 1000(t[1] + o.f(t))
end
@traceable function_in_a_do_block(x) = begin v = copy(x); called_with_a_block!(v, 2 .* v) do t; 2t; end end
# A tuple holds the array itself, and so does a vector that `reshape` gives another shape.
@traceable tuple_beside(x) = begin
    v, w, u = 2 .* x, copy(x), 2 .* x; f = (a, s) -> begin a[1] = 9.0; s.u[1] end; st = (w, 1.0)
    field_read!(v, (v, 1.0)) + 10field_read!(w, st) + 100f(u, (; u))
end
@traceable shape_beside(x) = begin
    v, w = copy(x), 2 .* x; f = (a, B) -> begin a[1] = 9.0; B[1, 1] end
    f(v, reshape(v, 2, 2)) + 10first_written!(w, vec(w))
end
@traceable list_under_two_names(x) = begin
    v = Float64[]; push!(v, x[1]); u = v; f = (a, b) -> begin a[1] = 9.0; b[1] end; g = (a, b) -> begin push!(a, 1.0); length(b) end
    f(u, v) + 10first_written!(u, v) + 100g(u, v)
end
@traceable values_given_together(x) = begin
    v, w = 2 .* x, 3 .* x; b, c = v, x[1]; v[1] = 9.0; t, u = 2 .* x, 3 .* x; t, u = u, t; t[2] = 5.0; r = 3 .* x; d, e = r, second_after_store(r)
    b[1] + 10c + 100d[1] + 1000e + 1e4 * t[2] + 1e5 * u[2] + w[1]
end
# A condition reads the vector that a branch or the loop makes longer.
@traceable grown_on_a_condition(x) = begin
    v, w = copy(x), copy(x)
    maximum(2 .* v) > 2.5 && push!(v, 1.0); sum(w .* w) > 99 || push!(w, 1.0)
    while maximum(2 .* v) + length(v) < 9.5; push!(v, 1.0); end
    if maximum(2 .* w) > 9.5; w[1] = 0.0; elseif sum(2 .* w) > 0; push!(w, 1.0); end
    length(v) + 10length(w) + sum(v)
end
@traceable loops_left(x) = begin
    v = Float64[]; push!(v, x[1]); push!(v, x[2]); w = copy(x); u = Float64[]; s = 0.0
    for q in x; q > 1.0 && (w = v; break); end
    for q in x; q > 1.0 && (u = 2 .* x; continue); push!(u, 3.0); end
    for q in x; if q < 0.0; break; end; s += q; end
    for q in x; q < 0.0 && continue; s += q; end
    maximum(2 .* w) + 10sum(u) + 100s
end
# NumPy writes into a third argument of `numpy.maximum`, and into a second one of `numpy.log`.
@traceable functions_of_several_numbers(x) = begin
    w, u = copy(x), x .^ 2 .+ 1.0
    a = sum(max.(x, 1.0, w)) + 10w[1]; b = sum(min.(x, 1.0, 3 .* x, x .+ 0.5)) + min(x[1], x[2], x[3])
    a + 10b + 100(sum(log.(2.0, u)) + u[1] + log(2.0, x[4]) + log(2, 8.0))
end
# What a store reads on the way to an entry of an entry, and an index that its value changes.
@traceable entries_of_entries(x) = begin
    g = a -> begin a[1] = 2; 9.0 end; h = a -> begin a[1] = 2; 1 end; rows, k = [2 .* x, 3 .* x], [1, 2]; rows[k[1]][2] += g(k)
    more, l = [2 .* x, 3 .* x], [1, 2]; more[l[1]][h(l)] = 7.0; v = 2 .* x; i = 1; v[i] += (begin i = 2; 9.0 end)
    rows[1][2] + 10rows[2][2] + 100more[1][1] + 1000more[2][1] + 1e4 * v[1] + 1e5 * v[2]
end
# Functions that write into an array around them, through another one or one of its arguments.
@traceable second_from!(w, k) = begin w[1] = 9.0; w[k] end
@traceable written_by_a_function_in_between(x) = begin
    v = 2 .* x; f(k) = begin v[k] = 9.0; k end; g(k) = f(k) + 1; h(k) = g(k); w = Float64[]; push!(w, x[1]); add!(t) = begin push!(w, t); t end
    more(t) = add!(t); u = 2 .* x; p = Base.Fix1(second_from!, u); v[1] + h(1) + 10(length(w) + more(1.0)) + 100(u[1] + p(2))
end
# `get!` and `delete!` in a function without `!` in its name.
@traceable stored_default(d, k) = get!(d, k, 0.5)
@traceable default_and_one(d, k) = stored_default(d, k) + 1.0
@traceable changed_by_a_function(x) = begin
    d, e, r = Dict{Int,Float64}(), Dict{Int,Float64}(), Dict{Int,Float64}(); g = k -> get!(d, k, x[k]); r[1] = 2.0
    without(k) = begin delete!(r, k); 1.0 end
    length(d) + g(1) + 10(length(e) + default_and_one(e, 1)) + 100(length(r) + without(1))
end
@traceable grown_beside_its_name(x) = begin v = Float64[]; push!(v, x[1]); add!(t) = begin push!(v, t); 2 end; sum(v .* add!(1.0)) end
# A function with the name of one in Julia.
@traceable name_of_another_function(x) = begin
    v, w = 2 .* x, 2 .* x; o = (; step = a -> begin a[1] = 9.0; a[2] end); step = o.step; g = (sum, w) -> w[1] + sum(w)
    v[1] + step(v) + 10g(step, w)
end
@traceable qualified_calls(x) = begin
    s = x[1]; v = 2 .* x; k = 1; o = (; f = w -> w[1]); v[k] += Base.sum(v)
    s + Base.sum(x) + sum([s, Base.maximum(v)]) + s + o.f(x) + (w -> w[2])(x) + v[k] + v[Base.length(v)]
end
@traceable nested_blocks(x) = sum(map(x) do t; sum(map(x) do q; sum(map(x) do r; q * t + r end) end) end)
@traceable started_with_a_call(h, v) = sum(q * q for q in v; init = h(v))
@traceable fields_and_generators(x) = begin
    f = a -> begin a[1] = 9.0; a[2] end; v, w = 2 .* x, 2 .* x; st = (; b = 3.0, c = 1.0); r = (; st.b, c = f(v))
    r.b + 10r.c + 100started_with_a_call(f, w)
end
@traceable ranges_from_a_call(x) = begin
    f = a -> begin a[1] = 9.0; 3 end; n = 1; v, w, u = 2 .* x, 2 .* x, 2 .* x; p = view(v, (n + 1):f(v)); p[1] = 7.0; w[(n + 1):f(w)] .= 5.0
    v[1] + 10v[2] + 100sum(w) + 1000sum(u[(n + 1):f(u)])
end
@traceable renamed_beside(x) = begin s = x[1]; s + (begin s, t = 3.0, 4.0; s + t end) end
foreach(on_the_host, (operands_in_containers, operands_in_nested_calls, operands_in_dotted_calls, indices_of_a_store,
                      range_before_the_store, chain_of_comparisons, keywords_evaluated, keywords_written, functions_given,
                      function_in_a_do_block, tuple_beside, shape_beside, list_under_two_names, values_given_together, grown_on_a_condition,
                      loops_left, functions_of_several_numbers))
@traceable started_after_a_store(x) = begin v = 2 .* x; sum(q * q for q in v; init = second_after_store(v)) + v[1] end
foreach(on_the_host, (entries_of_entries, written_by_a_function_in_between, changed_by_a_function, grown_beside_its_name,
                      name_of_another_function, qualified_calls, nested_blocks, fields_and_generators, ranges_from_a_call, renamed_beside,
                      started_after_a_store))
# What a generator goes over is taken before `init`, and only an element of an array itself after it.
@traceable started_beside_a_slice(x) = begin
    u, v, w, z = 2 .* x, 2 .* x, 2 .* x, 2 .* x; n = 3
    sum(q for q in u[1:2]; init = second_after_store(u)) + 10sum(p * q for (p, q) in zip(v, 2 .* v); init = second_after_store(v)) +
        100sum(q for q in w[1:3] if q > 0; init = second_after_store(w)) + 1000sum(p * q for p in z[1:2], q in z; init = second_after_store(z)) +
        1e5 * sum(x[i] for i in 1:n; init = (begin n = 2; 1.0 end))
end
# `rows[k[1]][end] = a` takes `rows[k[1]]` before `a`, and `rows[k[1]][2] = a` after it.
@traceable second_row!(k) = begin k[1] = 2; 7.0 end
@traceable ends_of_entries(x) = begin
    rows, k = [2 .* x, 3 .* x], [1, 2]; rows[k[1]][end] = second_row!(k); more, l = [2 .* x, 3 .* x], [1, 2]; more[l[1]][2] = second_row!(l)
    rows[1][4] + 10rows[2][4] + 100more[1][2] + 1000more[2][2]
end
# A dotted store has its index from before a value that writes the index array.
@traceable dotted_beside_its_index(x) = begin
    A, k, v, l = zeros(2, 2), [1, 2], 2 .* x, [1, 2]
    A[k[1], :] .= second_row!(k); v[l[1]:3] .+= second_row!(l); A[1, 1] + 10A[2, 1] + 100v[1] + 1000v[2]
end
# `rows[1][2] += f(rows)` stores into the row from before the call, also where `f` writes into the rows.
@traceable written_rows!(r) = begin r[2][1] = 9.0; r[1][1] end
@traceable beside_written_rows(x) = begin rows = [2 .* x, 3 .* x]; rows[1][2] += written_rows!(rows); rows[1][2] + 10rows[2][1] end
# Vectors that a function makes grow beside a call of a function that it is given.
@traceable grown_by_a_value(g, x) = begin v = copy(x); push!(v, g(x[1])); m = maximum(v .* g(1.0)); push!(v, m); sum(v) + length(v) end
@traceable last_and_first(g, v) = v[end - g(1)] + 10v[g(1)]
@traceable beside_a_given_function(x) = grown_by_a_value(q -> 2q, x) + 100last_and_first(k -> k, x)
@traceable pairs_with_a_sum(x) = begin
    ids, rows = [1, 2, 3], [x, 2 .* x, 3 .* x]; d = Dict(ids[k] => sum(q for q in rows[k]) for k in eachindex(ids)); d[1] + 10d[3]
end
@traceable sum_of_sums(a, up) = begin b = a + a; c = b + b; d = c + c; e = d + d; f = e + e; g = f + f; h = g + g; i = h + h; !up ? i : b end
@traceable without_a_flag(x) = sum_of_sums(x[1], x[1] > 1) + x[2]
foreach(on_the_host, (started_beside_a_slice, ends_of_entries, dotted_beside_its_index, beside_written_rows, beside_a_given_function, pairs_with_a_sum, without_a_flag))
# The host makes a list of `v` for `push!`. A function that read `v` before that reads the list as a vector.
@traceable grown_beside_its_reader(h, x) = begin
    v = copy(x); f = t -> maximum(v .* h(t)); far = t -> maximum(abs.(v .- t)); push!(v, f(1)); push!(v, far(1.0))
    w = copy(x); twice = () -> w + w; append!(w, twice()); sum(v) + 10sum(w) + length(v) + length(w)
end
@traceable read_by_a_function(x) = grown_beside_its_reader(t -> 2t, x)
# A generator over a view, or over a tuple of arrays, has the entries that `init` stores.
@traceable second_after_corner(A) = begin A[1, 1] = 9.0; A[2, 1] end
@traceable started_beside_views(x) = begin
    A, B, C = [x[i] * j for i in 1:4, j in 1:2], [x[i] * j for i in 1:4, j in 1:2], [x[i] * j for i in 1:4, j in 1:2]; v, w = 2 .* x, 2 .* x
    sum(sum(r) for r in eachrow(A); init = second_after_corner(A)) + 10sum(p * sum(r) for (p, r) in zip(x, eachrow(B)); init = second_after_corner(B)) +
        100sum(q for q in vec(C); init = second_after_corner(C)) + 1000sum(sum(q) for q in (v[1:2], v); init = second_after_store(v)) +
        1e4 * sum(sum(q) for q in [w, x]; init = second_after_store(w))
end
# Which row a value replaces: the second one, or the first, whose old numbers the store then does not reach.
@traceable second_replaced!(r) = begin i = 2; r[i] = 5 .* r[2]; 7.0 end
@traceable through_another!(r) = second_replaced!(r)
@traceable other_row_replaced(x) = begin
    rows, more = [2 .* x, 3 .* x], [2 .* x, 3 .* x]; i = 2; rows[1][2] += through_another!(rows); put() = begin more[i] = 5 .* x; 7.0 end
    more[1][2] += put(); more[1][end] = (begin more[i] = 4 .* x; 7.0 end); rows[1][2] + 10rows[2][2] + 100more[1][2] + 1000more[2][2] + more[1][4]
end
@traceable same_row_replaced(x) = begin
    rows, more, list = [2 .* x, 3 .* x], [2 .* x, 3 .* x], [2 .* x, 3 .* x]; put() = begin rows[1] = 5 .* x; 7.0 end; rows[1][2] += put()
    more[1][2:3] .= (begin more[1] = 5 .* x; 7.0 end); list[1][end] = (begin list[1] = 5 .* x; 7.0 end); rows[1][2] + 10more[1][2] + 100list[1][4]
end
# `v[2:3] .= (v = a; 7.0)` stores into the vector that `v` was.
@traceable target_renamed(x) = begin
    v, w, u = 2 .* x, 2 .* x, 2 .* x; v[2:3] .= (begin v = 5 .* x; 7.0 end); w .= (begin w = 5 .* x; 7.0 end); u[2:3] .+= (begin u = 5 .* x; 7.0 end); v[2] + 10w[2] + 100u[2]
end
# A helper may have the list under another name, in a view, or in a method that comes second.
@traceable first_by_type!(r, i::Float64, a) = begin r[1] = a; 7.0 end
@traceable first_by_type!(r, i::Int64, a) = 7.0
@traceable first_by_name!(r, a) = begin t = identity(r); t[1] = a; 7.0 end
@traceable first_by_view!(r, a) = begin t = view(r, 1:1); t[1] = a; 7.0 end
@traceable first_by_parts!(r, a) = begin t, n = r, 1; t[1] = a; 7.0 end
# A list of arrays that grew after the function was made.
@traceable list_that_grew(x) = begin rows = [2 .* x, 3 .* x]; f = t -> sum(exp.(rows[1] .* t)) + length(rows[end]); push!(rows, 4 .* x); f(0.5) + length(rows) end
foreach(on_the_host, (read_by_a_function, started_beside_views, other_row_replaced, same_row_replaced, target_renamed,
                      list_that_grew))
# The names of a generator, a loop and a `let` are their own.
@traceable names_of_a_generator(x) = begin
    v, w, A = 2 .* x, 2 .* x, [x[i] * j for i in 1:4, j in 1:2]; v .= [2v for v in x]; w[1:2] .= sum(w for w in x); A[:, 1] .= sum(A for A in x)
    sum(v .* (1:4)) + 10sum(w .* (1:4)) + 100A[1, 1] + 1000A[2, 2]
end
on_the_host(names_of_a_generator)
# A function writes into what it captured, through a helper. `v` of `let v = v` is the vector around it.
@traceable first_as_nine!(a) = begin a[1] = 9.0; a[2] end
@traceable makes_it_longer!(a) = begin push!(a, 3.0); length(a) end
@traceable captured_and_written(x) = begin v = copy(x); f = t -> first_as_nine!(v) * t; 10v[1] + f(2.0) + 100v[1] end
@traceable captured_and_grown(x) = begin v = copy(x); f = t -> makes_it_longer!(v) + t; push!(v, 1.0); f(1.0) + 100length(v) + sum(v) end
@traceable written_after_it_grew(x) = begin v = copy(x); f = t -> first_as_nine!(v) * t; push!(v, 1.0); f(2.0) + 10v[1] end
@traceable scopes_of_a_let(x) = begin
    v = copy(x); a = let v = v; first_as_nine!(v); end; b = let v = 2 .* v; push!(v, 1.0); sum(v); end; a + b + 10v[1] + length(v)
end
@traceable list_beside_a_function(x) = begin rows = [2 .* x, 3 .* x]; push!(rows, 4 .* x); f = t -> sum(exp.(rows[1] .* t)) + length(rows); f(0.5) + sum(map(t -> rows[2][1] * t, x)) end
# A vector of vectors of arrays, whose helper calls itself.
@traceable nested_rows_grown(x) = begin rows = [[2 .* x, x[1:2]], [3 .* x]]; push!(rows, [4 .* x]); f = t -> rows[1][1][2] * t + length(rows[3][1]) + length(rows[1]); f(x[2]) end
@traceable nested_rows_of_one_length(x) = begin rows = [[2 .* x, 3 .* x], [4 .* x, x]]; push!(rows, [x, 7 .* x]); f = t -> rows[3][2][2] * t + length(rows); f(x[2]) end
foreach(on_the_host, (captured_and_written, captured_and_grown, written_after_it_grew, scopes_of_a_let, list_beside_a_function,
                      nested_rows_grown, nested_rows_of_one_length))
# An index that reads a length reads no entry that the value could write.
@traceable lengths_in_an_index(x) = begin
    v, w, A = 2 .* x, 3 .* x, [x[i] * j for i in 1:4, j in 1:2]; v[1:length(v)] .= second_after_store(v); w[1:div(length(v), 2)] .= second_after_store(v)
    A[1:size(A, 1), 2] .= second_after_corner(A); sum(v .* (1:4)) + 10sum(w .* (1:4)) + 100A[1, 2] + 1000A[1, 1]
end
@traceable factor_from_init(x) = begin v = 2 .* x; n = 2.0; sum(n * q for q in v; init = (n = 3.0; 1.0)) + n end
@traceable logs_of_a_base(x) = begin b = 2.0; log(2.0, x[4]) + log(x[4], 3.0) + sum(log.(2.0, x .+ 1)) + log(b, x[2]) + sum(log.(b, x .+ 2)) end
foreach(on_the_host, (lengths_in_an_index, factor_from_init, logs_of_a_base))
# Julia rounds `pi` and an integer to the type of the number beside it.
@traceable constant_beside_a_call(g, x) = pi * g(x[1])
@traceable rounded_constants(x) = begin c = pi; (constant_beside_a_call(q -> 2q, x), c * x[1], log(2, x[4]), log(x[4], 3)) end
# `c` is `pi` in the first pass only: `c * x[1]` is a `Float32` there, and a `Float64` later.
@traceable constant_in_a_loop(x) = begin c = pi; t = 0.0; for i in 1:3; t += c * x[i]; c = c + 1.0; end; t end
@traceable constant_in_a_branch(x) = begin c = 2.0; if x[1] > 0; c = pi; end; c * x[1] end
@traceable constant_in_an_arm(x) = begin c = x[1] > 0 ? pi : 0.7f0; c * x[1] end
@traceable constant_converted(x) = begin c = 2.0; if x[1] > 0; c = pi; end; Float64(c) * x[1] end
@traceable constant_declared(x) = begin c::Float64 = 2.0; if x[1] > 0; c = pi; end; c * x[1] end
@traceable constant_as_single(x) = begin c = 2.0; if x[1] > 0; c = pi; end; Float32(c) * x[1] end
@traceable constant_in_two_branches(x) = begin c = 2.0; if x[1] > 0; if x[2] > 0; c = pi; end; end; c * x[1] end
@traceable constant_in_a_new_local(x) = begin if x[1] > 0; c = pi; else; c = 2.0; end; c * x[1] end
@traceable constant_in_a_tuple(x) = begin t = x[1] > 0 ? (pi, 1.0) : (2.0, 2.0); t[1] * x[1] + t[2] end
@traceable constant_in_a_tuple_replaced(x) = begin t = (2.0, 2.0); if x[1] > 0; t = (pi, 1.0); end; t[1] * x[1] + t[2] end
@traceable constant_in_a_branch_and_a_loop(x) = begin c = 2.0; if x[1] > 0; c = pi; end; t = 0.0; for i in 1:3; t += c * x[i]; end; t end
@testset "Float32 in prepare_data" begin
    single = Float32[0.1, 1.3, -0.25, 2.7]
    @kernel constant_of_a_loop(s::Float64, x::Vector{Float32}) = begin total = s * constant_in_a_loop(x) end
    @kernel constant_of_a_branch(s::Float64, x::Vector{Float32}) = begin total = s * constant_in_a_branch(x) end
    @kernel constant_of_an_arm(s::Float64, x::Vector{Float32}) = begin total = s * constant_in_an_arm(x) end
    @kernel constant_of_two_branches(s::Float64, x::Vector{Float32}) = begin total = s * constant_in_two_branches(x) end
    @kernel constant_of_a_new_local(s::Float64, x::Vector{Float32}) = begin total = s * constant_in_a_new_local(x) end
    @kernel constant_of_a_tuple(s::Float64, x::Vector{Float32}) = begin total = s * constant_in_a_tuple(x) end
    @kernel constant_of_a_tuple_replaced(s::Float64, x::Vector{Float32}) = begin total = s * constant_in_a_tuple_replaced(x) end
    @kernel constant_of_a_branch_and_a_loop(s::Float64, x::Vector{Float32}) = begin total = s * constant_in_a_branch_and_a_loop(x) end
    @kernel converted_of_a_branch(s::Float64, x::Vector{Float32}) = begin total = s * constant_converted(x) end
    @kernel declared_in_a_branch(s::Float64, x::Vector{Float32}) = begin total = s * constant_declared(x) end
    @kernel converted_to_single(s::Float64, x::Vector{Float32}) = begin total = s * constant_as_single(x) end
    @testset "$name, data $data" for (name, k) in pairs((; constant_of_a_loop, constant_of_a_branch, constant_of_an_arm, constant_of_two_branches,
            constant_of_a_new_local, constant_of_a_tuple, constant_of_a_tuple_replaced, constant_of_a_branch_and_a_loop)), data in ((), (:x,))
        @test_throws JAXEmissionError jax_source(k; have = (:s, :x), want = :total, data)
    end
    # A conversion leaves one type in every branch.
    @testset "$name, data $data" for (name, k) in pairs((; converted_of_a_branch, declared_in_a_branch, converted_to_single)), data in ((), (:x,))
        src = jax_source(k; have = (:s, :x), want = :total, data)
        rk_jax_available() && for x in (single, -single)
            @test rk_jax_evaluate(src, "kernel", (1.0, x); prepare = !isempty(data)).value ≈ prepare(k; want = :total)(1.0, x) rtol = 1e-11
        end
    end
    @testset "entry $k" for k in 1:4
        spec = @eval @kernel $(Symbol(:rounded_constant_, k))(s::Float64, x::Vector{Float32}) = begin r = rounded_constants(x); total = s * r[$k] end
        src = jax_source(spec; have = (:s, :x), want = :total, data = (:x,))
        rk_jax_available() && @test rk_jax_evaluate(src, "kernel", (1.0, single); prepare = true).value ≈ prepare(spec; want = :total)(1.0, single) rtol = 1e-11
    end
end
foreach(on_the_host, (computed_beside, list_given_twice, list_given_and_read, list_read_by_a_named_function, view_beside, transpose_beside,
                      row_beside, row_pushed_twice, operands_read_before, operands_read_after, length_before_push, new_array_given,
                      buffer_in_a_comprehension, names_in_nested_loops, copied_on_one_path, helpers_new_array_sorted,
                      function_with_a_capture_given, whole_in_a_broadcast))
foreach(on_the_host, (argument_written_and_replaced, argument_replaced_in_a_let, argument_written, arguments_exchanged, list_argument_written,
                      argument_grown, argument_of_an_argument, written_in_a_comprehension, written_in_a_generator,
                      written_in_two_comprehensions, matrix_filled_in_a_comprehension, names_in_a_comprehension, new_arrays_in_order))
foreach(on_the_host, (own_loop_in_a_local_function, argument_copied, argument_replaced, argument_replaced_in_a_branch,
                      argument_replaced_in_a_loop, argument_copied_and_grown, argument_counted, stored_again_by_index, grown_by_a_local_function, rows_put_by_a_local_function, grown_twice_at_once,
                      grown_twice_by_a_helper, sorted_by_a_helper, grown_from_zip, groups_stored_again, numbers_copied, numbers_copied_in_a_loop, entries_copied, entries_computed, part_of_an_entry,
                      copies_in_a_loop, sums_of_a_growing_vector))
# A new vector that is made from one that grew.
@traceable copy_grown(x) = begin v = Float64[]; push!(v, x[1]); w = push!(copy(v), 3.0); append!(w, v); sum(w) + 10length(v) end
@traceable grown_temporaries(x) = begin
    v = Float64[]
    push!(v, x[1])
    w = push!(Float64.(v), 3.0)
    u = push!(collect(v), 3.0)
    t = push!(v[v .> 0], 2.0)
    sum(w) + sum(u) + sum(t) + 10length(v)
end
@traceable result_grown(x) = begin v = Float64[]; push!(v, x[1]); w = push!(v .* 2, 3.0); u = append!(v + v, [3.0, 4.0]); sum(w) + 10sum(u) + length(v) end
@traceable longest_kept(x) = begin
    best = Float64[]; push!(best, 0.0); for q in x; cand = push!(copy(best), q); if sum(cand) > sum(best); best = cand; end; end; sum(best) + length(best)
end
# What may be the argument, beside an argument that writes.
@traceable first_as_ten!(a) = begin a[1] = 10.0; a[2] end
@traceable scaled_on_one_path(v, c, d) = begin if c > d; v = d .* v; end; v end
@traceable argument_or_new(x) = begin
    v, u = copy(x), copy(x); w = scaled_on_one_path(v, x[3] - 1, first_as_ten!(u)); w[1] = 9.0
    t = scaled_on_one_path(v, x[4] + 10, first_as_ten!(u)); t[2] = 7.0; v[1] + 10v[2] + 100u[1] + 1000t[1]
end
# A chain whose right sides have statements: translating it once more for each term would never end.
@traceable has_large(v, q) = begin n = 0; for t in v; if t > q; n += 1; end; end; n > 0 end
@eval @traceable one_of_many(x) = begin
    a = $(foldr((i, r) -> Expr(:||, :(has_large(x, 40.0 - $i)), r), 1:16; init = :(has_large(x, 1.0))))
    b = $(foldr((i, r) -> Expr(:&&, :(has_large(x, $i - 40.0)), r), 1:16; init = :(has_large(x, 50.0))))
    (a ? 1.0 : 0.0) + (b ? 10.0 : 0.0) + x[1]
end
foreach(on_the_host, (copy_grown, grown_temporaries, result_grown, longest_kept, argument_or_new, one_of_many))
# `let v = v` is the vector around it, also where that one grew.
@traceable grown_in_an_equal_let(x) = begin
    v = Float64[]; push!(v, x[1]); let v = v; push!(v, 2.0); append!(v, x); end
    for i in 1:2; let v = v; push!(v, i * x[2]); end; end
    push!(v, 3.0); sum(v) + 100length(v)
end
@traceable ordered_in_an_equal_let(x) = begin
    v = Float64[]; for q in x; push!(v, q); end; let v = v; sort!(v); end; w = copy(v)
    let w = copy(w); push!(w, 50.0); end; let w = w; w[2] = 7.0; end; v[1] + 10v[4] + 100w[2] + length(w)
end
# A dotted call over a vector of arrays gives the function the arrays themselves.
@traceable first_as_eight!(q) = begin q[1] = 8.0; sum(q) end
@traceable written_by_a_dotted_call(x) = begin
    rows = [copy(x) for k in 1:2]; y = first_as_eight!.(rows); y[1] + 10rows[1][1] + 100rows[2][1]
end
@traceable numbers_by_dotted_calls(x) = begin
    v = 2 .* x; y = identity.(v); y[1] = 9.0; w = (q -> q).(v); v[2] = 7.0; z = clamp.(v, 0.0, 5.0); z[3] = 1.0
    rows = [v, 3 .* x]; c = copy.(rows); c[1][1] = 4.0; n = sum.(rows); n[1] = 2.0; sum(v) + 10y[1] + 100w[2] + z[3] + c[1][1] + n[1] + n[2]
end
# A loop reads what a function called in it stored into the array it runs over.
@traceable last_zero!(a) = begin a[end] = 0.0; nothing end
@traceable one_more!(a) = begin push!(a, 1.0); nothing end
@traceable looped_and_written(x) = begin
    v = 2 .* x; w = 3 .* x; s = 0.0
    for (i, q) in enumerate(v); for p in w; s += i * p * q; last_zero!(w); end; last_zero!(v); end
    s + v[4] + 10w[4]
end
@traceable looped_and_replaced(x) = begin
    v = 2 .* x; s = 0.0; for q in v; s += q; v = 3 .* v; last_zero!(v); end
    u = 2 .* x; for q in u; s += q; last_zero!(u); u = 3 .* u; end; s + v[1] + 10u[1]
end
@traceable looped_and_grown(x) = begin v = 2 .* x; s = 0.0; for q in v; s += q; length(v) < 6 && one_more!(v); end; s + 10length(v) end
@traceable looped_over_vec(x) = begin
    A = [x[i] + 10j for i in 1:4, j in 1:2]; s = 0.0; for q in vec(A); s = 2s + q; A[4, 2] = 0.0; end; s
end
foreach(on_the_host, (looped_and_written, looped_and_replaced, looped_and_grown, looped_over_vec))
# A header that only measures the array says nothing about the arrays the body gives its name.
@traceable at_least(v, low) = begin for i in eachindex(v); if v[i] < low; v = copy(v); v[i] = low; end; end; v end
@traceable measured_and_replaced(x) = begin
    v = 2 .* x; w = at_least(v, 0.5); for i in 1:length(v) ÷ 2; v = copy(v); v[i] += i; end
    u = 3 .* x; for i in sortperm(u); u = copy(u); u[i] += 10i; end; t = Float32.(x); for i in 1:length(t); t = copy(t); t[i] = t[i] / 3; end
    rows = [2 .* x, 3 .* x]; for i in 1:length(rows); rows = copy(rows); rows[i] = i .* x; end
    sum(w) + 10v[1] + 100v[2] + sum(u) + sum(t) + rows[1][1] + rows[2][2]
end
# The body may give the name the looped array again, a copy of it, or another array on one path.
@traceable itself(a) = a
@traceable looped_and_named_again(x) = begin
    v = 2 .* x; s = 0.0; for q in v; s = 2s + q; v = itself(v); last_zero!(v); end
    u = 2 .* x; for q in u; s = 2s + q; u = u[1:end]; last_zero!(u); end
    w = 2 .* x; for q in w; s = 2s + q; w = q > 2 ? 3 .* w : w; last_zero!(w); end; s + v[1] + 10u[1] + 100w[1]
end
# Each loop around the store runs over an array of its own, and translating them takes no longer for that.
@eval @traceable looped_in_each_other(x) = begin
    $([:($(Symbol(:v, k)) = $k .* x[1:1]) for k in 1:12]...); s = 0.0
    $(foldr((k, inner) -> :(for $(Symbol(:q, k)) in $(Symbol(:v, k)); s += $(Symbol(:q, k)); $inner; last_zero!($(Symbol(:v, k))); end), 1:12; init = :(s += 1.0)))
    s + v1[1] + v12[1]
end
# The store goes into an array that the pass before it made, or into the looped one by another name.
@traceable replaced_before_the_store(x) = begin
    a = 2 .* x; b = copy(a); for k in 1:3; b = a ./ 2; a = b; last_zero!(a); end
    c = 2 .* x; s = 0.0; for q in c; u = c; last_zero!(u); s = 2s + q; end
    sum(a) + b[4] + 10(s + c[4])
end
@traceable second_row_as_seven!(rows) = begin rows[2][1] = 7.0; nothing end
@traceable one_row_more!(rows) = begin push!(rows, [5.0]); nothing end
@traceable written_and_grown_in_a_loop(x) = begin
    rows = [2 .* x, 3 .* x]; s = 0.0
    for r in rows; s = 2s + r[1]; second_row_as_seven!(rows); length(rows) < 3 && one_row_more!(rows); end
    s
end
foreach(on_the_host, (measured_and_replaced, looped_and_named_again, looped_in_each_other, replaced_before_the_store,
                      written_and_grown_in_a_loop))
# A function that gives its parameter a new array first writes into none of the vector's.
@traceable from_the_first(a) = begin a = a .- a[1]; a[2] = 0.0; sum(a) end
@traceable sorted_and_grown(a, c) = begin a = sort(a); a[1] = c; push!(a, 1.0); sum(a) end
@traceable replaced_in_dotted_calls(x) = begin
    rows = [2 .* x, 3 .* x]; y = from_the_first.(rows); z = sorted_and_grown.(rows, 2.0); w = (r -> begin r = r[1:2]; r[1] = 0.0; sum(r); end).(rows)
    y[1] + 10y[2] + 100z[1] + z[2] + w[1] + w[2] + rows[1][1] + rows[2][2]
end
on_the_host(replaced_in_dotted_calls)
foreach(on_the_host, (grown_in_an_equal_let, ordered_in_an_equal_let, written_by_a_dotted_call, numbers_by_dotted_calls))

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

# `v` gets a new array, which the next pass of the loop stores into. In NumPy `x[1:4]` is a part of
# `x`. Where `v` gets the array of another name, the store has to reach that name.
@traceable slice_for_the_next_pass(x) = begin v = zeros(4); for i in 1:2; v[4] = 0.0; v = x[1:4]; end; x[4] + 10v[1] end
@traceable slice_for_a_helper(x) = begin v = 2 .* x; for q in v; last_zero!(v); v = x[1:4]; end; x[4] end
@traceable first_four(a) = a[1:4]
@traceable the_same(a) = a
@traceable slice_of_a_function(x) = begin v = zeros(4); for i in 1:2; v[4] = 0.0; v = first_four(x); end; x[4] end
@traceable array_of_a_function(x) = begin w = 3 .* x; v = zeros(4); for i in 1:2; v[4] = 7.0; v = the_same(w); end; w[4] end
@traceable slice_in_a_while(x) = begin v = 2 .* x; k = 0; while k < 2; k += 1; last_zero!(v); v = x[1:4]; end; x[4] end
@traceable slice_in_one_branch(x) = begin v = zeros(4); for i in 1:3; v[4] = 0.0; if i == 1; v = x[1:4]; else; v = 2 .* x; end; end; x[4] + v[4] end
@traceable slice_or_another_name(x) = begin
    w = 3 .* x; v = zeros(4); for i in 1:3; v[4] = 7.0; if i == 1; v = x[1:4]; else; v = w; end; end; w[4] + 10x[4]
end
@traceable moving_window(x) = begin w = zeros(2); s = 0.0; for i in 1:3; w[1] += 1.0; s = 2s + w[1]; w = x[i:i+1]; end; s + sum(x) end
@traceable column_for_the_next_pass(x) = begin
    A = [x[i] * j for i in 1:4, j in 1:2]; c = zeros(4); for j in 1:2; c .+= 1.0; c = A[:, j]; end; sum(A) + c[1]
end
@traceable name_for_the_next_pass(x) = begin w = 3 .* x; v = zeros(4); for i in 1:2; v[4] = 7.0; v = w; end; w[4] end
@traceable row_for_the_next_pass(x) = begin
    rows = [2 .* x, 3 .* x]; v = zeros(4); for i in 1:2; v[4] = 7.0; v = rows[i]; end; rows[1][4] + 10rows[2][4]
end
@traceable view_for_the_next_pass(x) = begin w = 3 .* x; v = zeros(4); for i in 1:2; v[4] = 7.0; v = view(w, 1:4); end; w[4] end
@traceable views_for_the_next_pass(x) = begin w = 3 .* x; v = zeros(4); @views for i in 1:2; v[4] = 7.0; v = w[1:4]; end; w[4] end
# A helper that returns its argument gives no new array, however it says so.
@traceable sorted_argument(a) = sort!(a)
@traceable called_with(f, a) = f(a)
@traceable a_slice_and_one(a) = (a[1:4], 1)
@traceable slice_after_another(a) = begin b = 2 .* a; a[1:3] end
@traceable sorted_for_the_next_pass(x) = begin w = 3 .* x; v = zeros(4); for i in 1:2; v[4] = 7.0; v = sorted_argument(w); end; w[4] end
@traceable called_for_the_next_pass(x) = begin w = 3 .* x; v = zeros(4); for i in 1:2; v[4] = 7.0; v = called_with(the_same, w); end; w[4] end
@traceable piped_for_the_next_pass(x) = begin w = 3 .* x; v = zeros(4); for i in 1:2; v[4] = 7.0; v = w |> the_same; end; w[4] end
@traceable another_for_the_next_pass(x) = begin w = 3 .* x; v = zeros(4); for i in 1:2; v[1] = 7.0; v = slice_after_another(w); end; w[1] end
@traceable slice_of_a_function_in_views(x) = begin w = 3 .* x; v = zeros(4); @views for i in 1:2; v[4] = 7.0; v = first_four(w); end; w[4] end
@traceable first_of_a_tuple(x) = begin w = 3 .* x; v = zeros(4); k = 0; for i in 1:2; v[4] = 7.0; v, k = a_slice_and_one(w); end; w[4] + k end
@traceable beside_another_value(x) = begin v = zeros(4); k = 0; for i in 1:2; v[4] = 7.0; v, k = x[1:4], i; end; x[4] + k end
@traceable two_buffers(x) = begin v = zeros(4); w = zeros(4); for i in 1:3; w[4] = 5.0; w = v; v = x[1:4]; end; x[4] + 10w[4] end
@traceable written_in_the_condition(x) = begin v = zeros(4); k = 0; while first_as_nine!(v) > -99 && k < 2; k += 1; v = x[1:4]; end; x[1] end
@traceable typed_slice(x) = begin v = zeros(4); for i in 1:2; v[4] = 0.0; v = x[1:4]::V; end; x[4] end
@traceable slice_in_every_arm(x) = begin v = zeros(4); for i in 1:3; v[4] = 0.0; v = if i > 2; x[1:4]; elseif i > 1; x[1:4]; else; 2 .* x; end; end; x[4] end
# A local that an `if` in the loop makes has no type before it.
@traceable made_in_an_if(x) = begin s = 0.0; for q in x; if q > 1; u = 2q; else; u = q; end; s += u; end; s end
@traceable made_after_a_test(x) = begin x[1] > 0 && (w = 3.0; w = w + 1); x[2] end
foreach(on_the_host, (slice_for_the_next_pass, slice_for_a_helper, slice_of_a_function, array_of_a_function, slice_in_a_while, slice_in_one_branch,
                      slice_or_another_name, moving_window, sorted_for_the_next_pass, called_for_the_next_pass, piped_for_the_next_pass,
                      another_for_the_next_pass, slice_of_a_function_in_views, first_of_a_tuple, beside_another_value,
                      two_buffers, written_in_the_condition, typed_slice, slice_in_every_arm, made_in_an_if, made_after_a_test,
                      column_for_the_next_pass, name_for_the_next_pass, row_for_the_next_pass, view_for_the_next_pass,
                      views_for_the_next_pass))

# `+v` of an array is a new array, and of a view the view itself.
@traceable plus_of_an_argument(a) = begin a = +a; a[1] = 9.0; a[2] end
@traceable plus_in_a_helper(x) = begin v = 2 .* x; y = plus_of_an_argument(v); y + v[1] end
@traceable plus_of_a_vector(x) = begin v = 2 .* x; w = +v; w[1] = 9.0; v[1] + 10w[1] end
@traceable plus_of_a_matrix(x) = begin A = [x[i] * j for i in 1:4, j in 1:2]; B = +A; B[1, 1] = 9.0; A[1, 1] + 10B[1, 1] end
foreach(on_the_host, (plus_in_a_helper, plus_of_a_vector, plus_of_a_matrix))

# A saved iterator reads the same array even when the first store happens
# after its construction. Growing a rebound vector changes the next pass.
@traceable saved_zip(x) = begin
    u = 2 .* x
    v = 3 .* x
    z = zip(u, v)
    v[1] = 9.0
    sum(p * q for (p, q) in z)
end
@traceable add_one!(a) = begin push!(a, 1.0); nothing end
@traceable growing_each_pass(x) = begin
    v = 2 .* x
    for i in 1:2
        v = v .+ 1
        add_one!(v)
    end
    sum(v) + length(v)
end
@traceable converted_row(x) = begin
    rows = Vector{Float64}[]
    push!(rows, [1, 2])
    append!(rows, [[3, 4], [5, 6]])
    rows[1][1] += x[1]
    rows[2][1] += x[2]
    rows[1][1] + 10rows[2][1]
end
@traceable integer_rows(x) = begin
    indices = Vector{Int}[]
    push!(indices, [2, 3])
    push!(indices, Int[])
    push!(indices, [1])
    sum(x[reduce(vcat, indices)])
end
@traceable kept_entry(q) = Base.tail((1.0, q))[1]
@traceable change_entry!(q) = begin q[1] = 7.0; q[2] end
@traceable entry_of_a_list(x) = begin
    y = 2 .* x
    a, b = [kept_entry(y), 3 .* x]
    t = change_entry!(vec(a))
    t + 10y[1] + b[1]
end
@traceable entry_in_a_loop(x) = begin
    y = 2 .* x
    t = 0.0
    for q in [kept_entry(y)]
        t += change_entry!(vec(q))
    end
    t + 10y[1]
end
foreach(on_the_host, (saved_zip, growing_each_pass, converted_row, integer_rows, entry_of_a_list, entry_in_a_loop))

# A vector that grows before it gets its second name, and again after that, is one list of both names.
@traceable named_after_it_grew(x) = begin v = [0.0]; for q in x; q > 1 && push!(v, q); end; w = v; push!(v, 7.0); length(w) + 10sum(w) end
@traceable named_in_each_pass(x) = begin
    v = [0.0]; t = 0.0
    for q in x; push!(v, q); w = v; push!(w, 1.0); t += length(v) + sum(w); end
    t
end
# `collect` and `Dict` read an iterator at once: what they make is new, also where a function sorts it in place.
@traceable sorted_pairs(a, b) = begin r = collect(zip(a, b)); sort!(r; by = p -> p[2]); r[1][1] + 10r[end][1] end
@traceable sorted_places(a, b) = begin r = collect(zip(a, zip(b, a))); sort!(r; by = p -> p[2][1]); r[1][1] + 10r[end][1] + r[end][2][2] end
@traceable collected_and_sorted(x) = begin u = 2 .* x; sorted_pairs(u, [3.0, 1.0, 2.0, 4.0]) + 100u[1] end
@traceable collected_twice_and_sorted(x) = begin u = 2 .* x; sorted_places(u, x) + 100u[1] end
@traceable replaced_in_a_dictionary(x) = begin u = 2 .* x; d = Dict(zip(1:4, u)); d[1] = 50.0; d[1] + d[2] + 100u[1] end
foreach(on_the_host, (named_after_it_grew, named_in_each_pass, collected_and_sorted, collected_twice_and_sorted, replaced_in_a_dictionary))

@testset "stores in prepare_data give Julia's results" begin
    rk_jax_test_cases(CASES)
end
@testset "$(c.name) is computed by prepare_data" for c in CASES
    text = jax_source(c.kernel; c.have, c.want, c.data).text
    @test !occursin("no host translation", text)
end

# A helper's slice is a copy in the JAX functions too, and its view is none.
# `prepare_data` cannot run this one, where NumPy would put a copy of `r` into `rows`.
@traceable row_written_by_name(x) = begin rows = [copy(x), 2 .* x]; r = copy(x); rows[2] = r; r[1] = 50.0; rows[2][1] end
@testset "$f in the JAX functions" for (f, data) in ((by_column, ()), (by_tuple, ()), (of_a_record_by_helper, ()),
        (of_a_helpers_record, ()), (row_written_by_name, ()), (row_written_by_name, (:x,)))
    k = @eval @kernel $(Symbol(:device_, f))(s::Float64, x::V) = begin
        total = s * $f(x)
    end
    rk_jax_test_cases([(; name = string(f), kernel = k, args = (2.0, X), have = (:s, :x), data, want = :total, grad = true)])
end
@traceable first_view(B) = view(B, :, 1)
@traceable first_of_slice(rows) = rows[1:2][1]
@traceable helpers_view(x) = begin B = ones(2, 2); B .*= x[2]; t = first_view(B); B[1, 1] = 50.0; t[1] + 10B[1, 1] end

# The JAX functions evaluate the operands of a comparison in Julia's order, too.
@traceable compared_in_order(x) = begin v = 2 .* x; (v[1] < second_after_store(v) < 10.0 ? 1.0 : 0.0) + v[1] end
# So do they read a name: from 1.14 on where it stands, and before 1.14 a name in the middle again for the second comparison.
@traceable names_compared_in_order(x) = begin
    n = 2x[1]; a = n < (n = 9.0; 5.0) < 10.0 ? 1.0 : 0.0; m = 3x[1]; b = 0.0 < m < (m = 50.0; 3.0) < 9.0 ? 1.0 : 0.0
    l = 4x[1]; c = (l = 3l; 1.0) < l - 3.0 < 20.0 ? 1.0 : 0.0; a + 10b + 100c + n + m + l
end
# A chain that stops early computes no later operand, and the name keeps its value.
@traceable names_of_a_chain_that_stops(x) = begin
    n = 2x[1]; a = 5.0 < n < (n = 50.0; 60.0) ? 1.0 : 0.0; m = 3x[1]; b = 0.0 < m < 1.0 < (m = 50.0; 60.0) ? 1.0 : 0.0
    l = 3x[1]; c = 0.0 < l < (l = 50.0; 60.0) < 90.0 ? 1.0 : 0.0; a + 10b + 100c + n + 100m + 1000l
end
# An index of a dotted store is the one before its value, and a generator runs after `init`.
@traceable index_before_the_value(x) = begin
    v, w = 2 .* x, 2 .* x; i = 1; v[i:3] .= (begin i = 2; 9.0 end); i = 1; w[i] += (begin i = 2; 9.0 end); v[1] + 10v[2] + 100w[1] + 1000w[2]
end
@testset "$f in the JAX functions" for f in (compared_in_order, names_compared_in_order, names_of_a_chain_that_stops, functions_of_several_numbers, index_before_the_value, started_after_a_store,
                                             name_of_another_function, qualified_calls, started_beside_a_slice,
                                             lengths_in_an_index, factor_from_init, logs_of_a_base, names_of_a_generator, captured_and_written)
    k = @eval @kernel $(Symbol(:on_the_device_, f))(s::Float64, x::V) = begin total = s * $f(x) end
    rk_jax_test_cases([(; name = string(f), kernel = k, args = (2.0, X), have = (:s, :x), data = (), want = :total, grad = false)])
end

# `rows` holds `r` itself in Julia. The translation holds copies, so a store into one of
# them would not reach the other names of `r`.
@traceable row_read(x) = begin r = copy(x); rows = [r, 2 .* x]; rows[1][1] = 50.0; r[1] + rows[2][1] end
@traceable row_read_after_helper(x) = begin r = copy(x); rows = [r, 2 .* x]; write_first!(rows); r[1] end
@traceable row_read_after_loop(x) = begin r = copy(x); rows = [r, 2 .* x]; for k in 1:2; rows[k][1] = 50.0; end; r[1] end
@traceable row_held_twice(x) = begin r = copy(x); rows = [r, r]; rows[1][1] = 50.0; rows[2][1] end
# `[r, s]` is one NumPy array, which takes a copy of what is put there later too.
@traceable row_put_later(x) = begin rows = [copy(x), 2 .* x]; rows[1][1] = 1.0; r = copy(x); rows[2] = r; rows[2][1] = 50.0; r[1] end
@traceable row_put_in_a_loop(x) = begin
    rows = [copy(x), 2 .* x]; r = copy(x); s = 0.0
    for k in 1:2; rows[1][1] = 50.0 + k; s += r[1]; rows[1] = r; end
    s
end
@traceable row_put_in_an_arm(x) = begin rows = [copy(x), 2 .* x]; r = copy(x); if x[1] > 0; rows[1] = r; end; r[1] = 50.0; rows[1][1] end
@traceable row_put_twice(x) = begin rows = [copy(x), 2 .* x]; rows[1][1] = 1.0; rows[2] = rows[1]; rows[1][1] = 50.0; rows[2][1] end
@traceable row_pushed(x) = begin rows = [zeros(4) for k in 1:2]; r = copy(x); push!(rows, r); rows[3][1] = 50.0; r[1] end
@traceable rows_in_two_lists(x) = begin rows = [zeros(4) for k in 1:2]; other = [rows[1], rows[2]]; rows[1][1] = x[1]; other[1][1] end
@traceable row_of_a_slice(x) = begin rows = [copy(x), 2 .* x, 3 .* x]; t = first_of_slice(rows); rows[1][1] = 50.0; t[1] end
# The same for a row of a helper's slice, for rows from `append!`, `vcat`, `fill` or a comprehension,
# and for a vector that grows while a record or another vector has it.
@traceable row_of_a_helpers_slice(x) = begin rows = [copy(x), 2 .* x, 3 .* x]; t = two_rows(rows)[1]; t[1] = 50.0; rows[1][1] end
@traceable split_slice(x) = begin rows = [copy(x), 2 .* x, 3 .* x]; (t, u) = two_rows(rows); t[1] = 50.0; rows[1][1] end
@traceable split_slice_read(x) = begin rows = [copy(x), 2 .* x, 3 .* x]; (t, u) = two_rows(rows); rows[1][1] = 50.0; t[1] end
@traceable named_slice(x) = begin rows = [copy(x), 2 .* x, 3 .* x]; s = two_rows(rows); t = s[1]; t[1] = 50.0; rows[1][1] end
@traceable inline_slice(x) = begin rows = [copy(x), 2 .* x, 3 .* x]; s = rows[1:2]; t = s[1]; rows[1][1] = 50.0; t[1] end
@traceable row_appended(x) = begin r = copy(x); rows = Vector{Float64}[]; append!(rows, [r]); r[1] = 50.0; rows[1][1] end
@traceable rows_joined(x) = begin r = copy(x); s = 2 .* x; rows = vcat([r], [s]); r[1] = 50.0; rows[1][1] end
@traceable rows_collected(x) = begin r = copy(x); s = 2 .* x; rows = [q for q in [r, s]]; r[1] = 50.0; rows[1][1] end
@traceable joined_rows_written(x) = begin r = copy(x); s = 2 .* x; rows = vcat([r], [s]); rows[1][1] = 50.0; r[1] end
@traceable record_put(x) = begin A = ones(2, 2); B = ones(2, 2); B .*= x[2]; recs = [(; m = A), (; m = 2 .* A)]; recs[1] = (; m = B); B[1, 1] = 50.0; recs[1].m[1, 1] end
@traceable pushed_row_written(x) = begin rows = [zeros(4) for k in 1:2]; y = copy(x); push!(rows, y); rows[3][1] = 50.0; y[1] end
@traceable grown_by_helper(x) = begin a = zeros(4); rows = [a, copy(x)]; grow_and_set!(rows, copy(x)); a[1] end
@traceable grown_in_a_record(x) = begin v = copy(x); st = (; v); push!(v, 1.0); sum(st.v) end
@traceable grown_in_a_tuple(x) = begin v = copy(x); st = (v, 1.0); push!(v, 1.0); sum(st[1]) + sum(v) end
@traceable list_in_a_record(x) = begin v = Float64[]; push!(v, x[1]); st = (; v); push!(v, 1.0); sum(st.v) end
@traceable list_in_rows(x) = begin v = Float64[]; push!(v, x[1]); rows = [v]; push!(v, 1.0); sum(rows[1]) end
@traceable grown_in_a_nested_record(x) = begin v = copy(x); st = (; a = (; v), b = 1.0); push!(v, 1.0); sum(st.a.v) end
@traceable grown_after_push(x) = begin rows = Vector{Float64}[]; v = Float64[]; push!(v, x[1]); push!(rows, v); push!(v, 2.0); sum(rows[1]) end
@traceable grown_after_a_store(x) = begin rows = [zeros(4) for k in 1:2]; v = copy(x); rows[1] = v; push!(v, 1.0); sum(rows[1]) end
@traceable grown_in_a_loop(x) = begin rows = Vector{Float64}[]; v = Float64[]; for k in 1:3; push!(v, x[k]); push!(rows, v); end; sum(rows[1]) end
@traceable grown_or_new(x) = begin rows = Vector{Float64}[]; v = Float64[]; for k in 1:4; if x[k] < 0; v = Float64[]; end; push!(v, x[k]); push!(rows, v); end; sum(rows[1]) end
@traceable grown_by_another_name(x) = begin v = Float64[]; push!(v, x[1]); w = v; st = (; v); push!(w, 1.0); sum(st.v) end
@traceable list_in_a_record_written(x) = begin v = Float64[]; push!(v, x[1]); st = (; v); v[1] = 50.0; sum(st.v) end
@traceable filled(x) = begin rows = fill(copy(x), 2); rows[1][1] = 50.0; rows[2][1] + 10rows[1][1] end
@traceable filled_by_name(x) = begin r = copy(x); rows = fill(r, 2); r[1] = 50.0; rows[2][1] end
@traceable repeated(x) = begin rows = repeat([copy(x)], 2); rows[1][1] = 50.0; rows[2][1] end
@traceable filled_and_replaced(x) = begin rows = fill(copy(x), 2); rows[1] = 2 .* x; rows[1][1] = 50.0; rows[2][1] end
@traceable filled_and_grown(x) = begin rows = fill(copy(x), 2); push!(rows, 2 .* x); rows[1][1] = 50.0; rows[2][1] + rows[3][1] end
# `float(v)` is `v` itself in Julia and a copy in NumPy: `w` of one pass has to grow in the next.
@traceable converted_and_grown(x) = begin
    v = [0.0]; t = 0.0
    for i in 1:2; push!(v, x[i]); i > 1 && (t += length(w)); w = float(v); end
    w = v
    t + length(w)
end
@traceable collected_later_and_written(x) = begin rows = [copy(x), 2 .* x]; r = collect(zip(rows, x)); r[1][1][1] = 50.0; rows[1][1] end
# The same where a comprehension, `map`, `vcat` or a dictionary has the vector that grows,
@traceable grown_in_a_comprehension(x) = begin v = copy(x); rows = [(v, i) for i in 1:2]; push!(v, 1.0); sum(rows[1][1]) end
@traceable grown_after_a_filter(x) = begin v = copy(x); rows = [q for q in [v, 2 .* x] if q[1] > 0]; push!(v, 1.0); sum(rows[1]) end
@traceable grown_after_map(x) = begin v = copy(x); rows = map(i -> v, 1:2); push!(v, 1.0); sum(rows[1]) end
@traceable grown_after_vcat(x) = begin v = copy(x); rows = vcat([v], [2 .* x]); push!(v, 1.0); sum(rows[1]) end
@traceable grown_after_append(x) = begin r = copy(x); more = [r]; rows = Vector{Float64}[]; append!(rows, more); push!(r, 1.0); sum(rows[1]) end
@traceable grown_in_a_dictionary(x) = begin v = copy(x); d = Dict{Int,Vector{Float64}}(); d[1] = v; push!(v, 1.0); sum(d[1]) end
# and where the vector that grows was taken from one.
@traceable entry_grown(x) = begin rows = [copy(x), 2 .* x]; w = rows[1]; push!(w, 1.0); sum(rows[1]) end
@traceable chosen_entry_grown(x) = begin rows = [copy(x), 2 .* x]; w = x[1] > 0 ? rows[1] : rows[2]; push!(w, 1.0); sum(rows[1]) end
@traceable field_grown(x) = begin st = (; v = copy(x), n = 2); w = st.v; push!(w, 1.0); sum(st.v) end
@traceable first_grown(x) = begin rows = [copy(x), 2 .* x]; push!(first(rows), 1.0); sum(rows[1]) end
@traceable entries_grown_in_a_loop(x) = begin rows = [copy(x), 2 .* x]; for q in rows; push!(q, 1.0); end; sum(rows[1]) end
@traceable listed_grown_in_a_loop(x) = begin v = copy(x); w = 2 .* x; for q in [v, w]; push!(q, 1.0); end; sum(v) end
@traceable groups_grown(x) = begin d = Dict{Int,Vector{Float64}}(); for k in 1:4; push!(get!(d, k > 2 ? 1 : 2, Float64[]), x[k]); end; sum(d[1]) end
@traceable entry_of_a_dictionary_grown(x) = begin d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); w = d[1]; push!(w, 1.0); sum(d[1]) end
@traceable other_name_grown_in_a_loop(x) = begin v = copy(x); s = 0.0; for k in 1:2; w = v; push!(w, 1.0); s += sum(w); end; sum(v) + 10s end
@traceable grown_after_zip(x) = begin v = copy(x); d = Dict(zip([1, 2], [v, 2 .* x])); push!(v, 1.0); sum(d[1]) end
@traceable grown_after_a_nested_store(x) = begin v = copy(x); g = [[copy(x)], [2 .* x]]; g[1][1] = v; push!(v, 1.0); sum(g[1][1]) end
@traceable grown_and_split(x) = begin rows = [copy(x), 2 .* x]; a, b = rows[1], rows[2]; push!(a, 1.0); sum(rows[1]) end
@traceable grown_in_map(x) = begin rows = [copy(x), 2 .* x]; n = map(q -> sum(push!(q, 1.0)), rows); sum(rows[1]) end
@traceable grown_after_rebinding(x) = begin v = copy(x); rows = [v]; rows = vcat(rows, [2 .* x]); push!(v, 1.0); sum(rows[1]) end
@traceable grown_in_a_new_record(x) = begin v = copy(x); st = (; v = v, n = 1); st = merge(st, (; n = 2)); push!(v, 1.0); sum(st.v) end
@traceable held_grown_by_a_helper(x) = begin v = copy(x); rows = [v]; lengthened!(v, 1.0); sum(rows[1]) end
@traceable held_grown_by_a_local_function(x) = begin v = Float64[]; st = (; v = v); add!(t) = push!(v, t); add!(x[1]); sum(st.v) end
@traceable given_back_and_grown(x) = begin v = copy(x); t = same_array(v); push!(v, 1.0); sum(t) end
@traceable stored_under_another_key(x) = begin d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); k = 1; w = d[k]; push!(w, 1.0); k = 2; d[k] = w; sum(d[1]) end
@traceable read_before_stored_again(x) = begin d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); w = d[1]; push!(w, 1.0); s = sum(d[1]); d[1] = w; s end
# A store into an array that such a dictionary or list has, or that was taken from one.
@traceable zipped_written(x) = begin v = copy(x); d = Dict(zip([1, 2], [v, 2 .* x])); v[1] = 50.0; d[1][1] end
@traceable collected_zip_written(x) = begin v = copy(x); ps = collect(zip([1, 2], [v, 2 .* x])); v[1] = 50.0; ps[1][2][1] end
@traceable nested_put_written(x) = begin v = copy(x); g = [[copy(x)], [2 .* x]]; g[1][1] = v; v[1] = 50.0; g[1][1][1] end
@traceable got_or_put_written(x) = begin d = Dict{Int,Vector{Float64}}(); w = get!(d, 1, copy(x)); w[1] = 50.0; d[1][1] end
@traceable values_written(x) = begin d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); for q in values(d); q[1] = 50.0; end; d[1][1] end
@traceable sorted_in_rows(x) = begin v = copy(x); rows = [v, 2 .* x]; sort!(v); rows[1][1] end
@traceable sorted_in_rows_by_a_helper(x) = begin v = copy(x); rows = [v, 2 .* x]; in_order!(v); rows[1][1] end
@traceable written_by_a_local_function(x) = begin v = copy(x); rows = [v, 2 .* x]; set!(t) = (v[1] = t); set!(50.0); rows[1][1] end
@traceable written_by_an_earlier_local_function(x) = begin v = copy(x); set!(t) = (v[1] = t); rows = [v, 2 .* x]; set!(50.0); rows[1][1] end
@traceable entries_written_in_place(x) = begin r = [copy(x)]; f = w -> begin for q in w; q .*= 2; end; nothing end; f(r); r[1][1] end
@traceable entries_written_after_a_scope(x) = begin
    r = [copy(x)]; f = w -> begin for q in w; q[1] = 9.0; end; nothing end
    s = 0.0; for q in 1:3; s += q; end
    f(r); r[1][1] + s
end
@traceable written_after_a_scope(x) = begin
    v = copy(x); c = 50.0; rows = [v, 2 .* x]; set!(t) = (v[1] = c * t); s = 0.0; for c in 1:3; s += c; end; set!(s); rows[1][1]
end
# Where the function is called, the name is another variable.
@traceable name_of_another_number(x) = begin out = Float64[]; c = 2.0; add!(t) = push!(out, c * t); for c in 1:3; add!(x[c]); end; sum(out) end
@traceable name_of_another_array(x) = begin
    v = copy(x); rows = [v, 2 .* x]; set!(t) = (v[1] = t); let v = 2 .* x; set!(50.0 + v[1]); end; rows[1][1]
end
# A `do` block that filters, and other names of a list that is sorted or shortened.
@traceable filtered_in_a_record(x) = begin v = copy(x); st = (; v); filter!(v) do q; q > 0; end; sum(st.v) end
@traceable list_sorted_in_a_record(x) = begin v = Float64[]; push!(v, x[2]); push!(v, x[1]); st = (; v); sort!(v); st.v[1] end
@traceable list_shortened_by_another_name(x) = begin v = Float64[]; push!(v, x[1]); push!(v, x[1]); st = (; v); w = v; unique!(w); sum(st.v) end
# `rows` and `d` take a copy of a list, as an array.
@traceable pushed_list_written(x) = begin rows = Vector{Float64}[]; w = Float64[]; push!(w, x[1]); push!(rows, w); w[1] = 50.0; rows[1][1] end
@traceable stored_again_and_written(x) = begin d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); w = d[1]; push!(w, 1.0); d[1] = w; w[1] = 50.0; d[1][1] end
@traceable stored_at_a_length_that_grew(x) = begin
    d = Dict{Int,Vector{Float64}}(); d[4] = copy(x); d[5] = 2 .* x; c = copy(x)
    w = d[length(c)]; push!(w, 1.0); push!(c, 1.0); d[length(c)] = w; sum(d[4])
end
# What is sorted or filtered in place is no new array.
@traceable entry_sorted(x) = begin rows = [copy(x), 2 .* x]; sort!(rows[1]); rows[1][1] end
@traceable field_sorted(x) = begin st = (; v = copy(x)); sort!(st.v); st.v[1] end
@traceable view_sorted(x) = begin v = copy(x); sort!(view(v, 2:3)); v[2] end
@traceable entry_filtered(x) = begin rows = [copy(x), 2 .* x]; filter!(q -> q > 0, rows[1]); sum(rows[1]) end
# Python cannot give a local from outside a comprehension another value there.
@traceable counted_in_a_comprehension(x) = begin n = 0; t = [begin n += 1; n * q end for q in x]; sum(t) + n end
@traceable rows_written_in_a_comprehension(x) = begin rows = [copy(x), 2 .* x]; t = [begin q[1] = 9.0; sum(q) end for q in rows]; sum(t) + rows[1][1] end
# NumPy copies here, and the function reads one array under both names.
@traceable flat_beside(x) = begin M = zeros(2, 2); f = (A, b) -> begin A[1, 1] = 9.0; b[1] end; f(M, vec(M)) end
@traceable flat_beside_in_a_helper(x) = begin M = zeros(2, 2); first_written!(M, reshape(M, 4)) end
@traceable view_of_a_list_beside(x) = begin v = Float64[]; push!(v, x[1]); push!(v, x[2]); first_written!(v, view(v, 1:2)) end
@traceable row_twice_beside(x) = begin r = copy(x); rows = [r, r]; second_row_read!(rows) end
@traceable row_filled_twice(x) = begin rows = fill(copy(x), 2); f = w -> begin w[1][1] = 9.0; w[2][1] end; f(rows) end
@traceable row_captured(x) = begin r = copy(x); rows = [r, 2 .* x]; f = w -> begin w[1][1] = 9.0; r[1] end; f(rows) end
@traceable list_beside(x) = begin v = 2 .* x; f = (a, s) -> begin a[1] = 9.0; s[1][1] end; f(v, [v, v]) end
@traceable tuple_written_beside(x) = begin v = 2 .* x; f = (a, s) -> begin s[1][1] = 9.0; a[1] end; f(v, (v, 1.0)) end
@traceable tuple_written(x) = begin v = 2 .* x; f = s -> begin s[1][1] = 9.0; s[2] end; f((v, 1.0)) + v[1] end
@traceable grown_in_a_dotted_call(x) = begin v = copy(x); maximum(2 .* v .* length(push!(v, 1.0))) end
@traceable sorted_in_views(x) = begin v = copy(x); @views sort!(v[2:3]); v[2] end
# A function that is given to a helper and writes into an array around it.
@traceable called_with_one(h, v) = v[1] + h(1)
@traceable written_by_a_given_function(x) = begin v = 2 .* x; w = k -> begin v[k] = 9.0; k end; called_with_one(w, v) end
@traceable grown_beside_a_product(x) = begin v = copy(x); add!(t) = begin push!(v, t); 2 end; maximum(v .* add!(1.0)) end
# Julia stores into the row that `rows[1]` had before the value put another one there. NumPy's `rows` is one matrix.
@traceable row_replaced_by_its_value(x) = begin rows = [2 .* x, 3 .* x]; old = rows[1]; rows[1][2] += (begin rows[1] = 5 .* x; 7.0 end); old[2] + 10rows[1][2] end
@traceable exchanged!(r) = begin r[1], r[2] = r[2], r[1]; 7.0 end
@traceable rows_exchanged_by_the_value(x) = begin rows = [2 .* x, 3 .* x]; rows[1][2] += exchanged!(rows); rows[1][2] + 10rows[2][2] end
@traceable exchanged_in_a_sum(x) = begin rows = [2 .* x, 3 .* x]; f = r -> sum([exchanged!(r), 1.0]); rows[1][2] += f(rows); rows[1][2] + 10rows[2][2] end
@traceable first_put!(; r, q) = begin r[1] = q; 7.0 end
@traceable replaced_by_keyword(x) = begin rows = [2 .* x, 3 .* x]; rows[1][2] += first_put!(; r = rows, q = 5 .* x); rows[1][2] + 10rows[2][2] end
@traceable with_the_rows(h, r) = begin r[1][2] += h(r); r[1][2] end
@traceable replaced_by_a_given_function(x) = begin rows = [2 .* x, 3 .* x]; with_the_rows(exchanged!, rows) end
@traceable replaced_by_another_name(x) = begin rows = [2 .* x, 3 .* x]; other = rows; rows[1][end] = (begin other[1] = 5 .* x; 7.0 end); rows[1][4] end
@traceable replaced_by_name(x) = begin rows = [2 .* x, 3 .* x]; rows[1][2] += first_by_name!(rows, 5 .* x); rows[1][2] + 10rows[2][2] end
@traceable replaced_by_view(x) = begin rows = [2 .* x, 3 .* x]; rows[1][2] += first_by_view!(rows, 5 .* x); rows[1][2] + 10rows[2][2] end
@traceable replaced_by_parts(x) = begin rows = [2 .* x, 3 .* x]; rows[1][2] += first_by_parts!(rows, 5 .* x); rows[1][2] + 10rows[2][2] end
@traceable row_replaced_by_a_method(x) = begin rows = [2 .* x, 3 .* x]; rows[1][2] += first_by_type!(rows, 1.0, 5 .* x); rows[1][2] + 10rows[2][2] end
@traceable row_replaced_in_parts(x) = begin rows = [2 .* x, 3 .* x]; rows[1][2] += (begin ((rows[1], k), l) = ((5 .* x, 1), 2); 7.0 end); rows[1][2] + 10rows[2][2] end
@traceable row_of_a_parameter(x) = begin i = 1; rows = [2 .* x, 3 .* x]; put(i) = begin rows[i] = 5 .* x; 7.0 end; rows[2][1] += put(i + 1); 10rows[2][1] + rows[1][1] end
@traceable rows_exchanged_beside(x) = begin rows = [2 .* x, 3 .* x]; rows[1][2] += (begin rows[1], rows[2] = rows[2], rows[1]; 7.0 end); rows[1][2] + 10rows[2][2] end
@traceable called_with_two(f) = f(2.0) + 1.0
@traceable captured_and_given(x) = begin v = copy(x); f = t -> first_as_nine!(v) * t; called_with_two(f) + 10v[1] end
@traceable grown_in_a_let(x) = begin v = copy(x); let v = v; makes_it_longer!(v); end; length(v) + v[1] end
@traceable grown_through_a_function(x) = begin v = copy(x); push!(v, 1.0); f = () -> v; push!(f(), 2.0); length(v) + v[1] end
# `R` has the entries of `A` in Julia.
@traceable rows_of_a_matrix(x) = begin A = [x[i] * j for i in 1:4, j in 1:2]; R = eachrow(A); A[1, 1] = 9.0; sum(sum(r) for r in R) end
# A dotted call whose function writes into the arrays, or gives them back.
@traceable written_in_a_dotted_call(x) = begin rows = [2 .* x, 3 .* x]; y = first_as_eight!.(rows); rows[1][1] + y[2] end
@traceable written_after_a_dotted_call(x) = begin rows = [2 .* x, 3 .* x]; y = identity.(rows); y[1][1] = 9.0; rows[1][1] + y[2][1] end
@traceable views_of_a_dotted_call(x) = begin rows = [2 .* x, 3 .* x]; y = view.(rows, Ref(1:2)); rows[1][1] = 9.0; y[1][1] + y[2][1] end
# The entry moves while the local function runs, and the store after it goes into the entry.
@traceable exchanged_by_a_local_function(x) = begin
    rows = [2 .* x, 3 .* x]; swap() = begin rows[1], rows[2] = rows[2], rows[1]; 7.0 end; rows[1][2] += swap(); rows[1][2] + 10rows[2][2]
end
# A name that grew once holds a list, also after it gets the array of another name.
@traceable list_of_another_array(x) = begin w = copy(x); u = copy(w); push!(u, 50.0); u = w; u[2] = 7.0; 100w[2] + w[1] end
# From the second pass on, all three name one array.
@traceable named_in_an_earlier_pass(x) = begin z = zeros(4); w = zeros(4); v = 2 .* x; for i in 1:2; z = w; w = v; v[1] += 1.0; end; z[1] end
@traceable named_in_one_pass(x) = begin
    best = zeros(4); last = zeros(4); u = 2 .* x; for i in 1:3; last = u; u[i] += 1.0; if i == 1; best = u; end; end; sum(best) + sum(last)
end
# The function that writes is an argument, so the call does not show the store.
@traceable called_with(f, q) = f(q)
@traceable each_row_by(f, rows) = f.(rows)
@traceable written_through_a_pipe(x) = begin rows = [2 .* x, 3 .* x]; rows .|> first_as_eight!; rows[1][1] end
@traceable written_by_an_argument(x) = begin rows = [2 .* x, 3 .* x]; called_with.(first_as_eight!, rows); rows[1][1] end
@traceable written_by_a_given_lambda(x) = begin rows = [2 .* x, 3 .* x]; each_row_by(q -> (q[1] = 9.0; q[2]), rows); rows[1][1] end
@testset "$f is refused" for f in (written_through_a_pipe, written_by_an_argument, written_by_a_given_lambda, row_replaced_by_its_value, rows_exchanged_by_the_value, exchanged_in_a_sum, replaced_by_keyword, replaced_by_a_given_function, rows_of_a_matrix, replaced_by_name, replaced_by_view,
                                  replaced_by_parts, rows_exchanged_beside, captured_and_given, grown_in_a_let,
                                  written_in_a_dotted_call, written_after_a_dotted_call, views_of_a_dotted_call, exchanged_by_a_local_function, list_of_another_array,
                                  row_replaced_by_a_method, row_replaced_in_parts, row_of_a_parameter,
                                  grown_through_a_function, written_by_a_given_function, grown_beside_a_product,
        flat_beside, flat_beside_in_a_helper, view_of_a_list_beside, row_captured,
        tuple_written_beside, tuple_written, grown_in_a_dotted_call, sorted_in_views, helpers_view, row_read, row_read_after_helper, row_read_after_loop, row_held_twice, row_of_a_slice,
        row_put_in_a_loop, row_put_twice, row_pushed,
        row_of_a_helpers_slice, split_slice, split_slice_read, named_slice, inline_slice,
        joined_rows_written,
        pushed_row_written, grown_by_helper, grown_in_a_record, grown_in_a_tuple, list_in_a_record,
        list_in_rows, grown_in_a_nested_record, grown_after_push, grown_after_a_store,
        grown_in_a_loop, grown_or_new, grown_by_another_name, converted_and_grown, collected_later_and_written, list_in_a_record_written, filled,
        repeated, filled_and_replaced, filled_and_grown,
        grown_in_a_comprehension, grown_after_a_filter, grown_after_map, grown_after_vcat, grown_after_append,
        grown_in_a_dictionary, entry_grown, chosen_entry_grown, field_grown, first_grown, entries_grown_in_a_loop,
        listed_grown_in_a_loop, groups_grown, entry_of_a_dictionary_grown, other_name_grown_in_a_loop, grown_after_zip,
        grown_after_a_nested_store, grown_and_split, grown_in_map, grown_after_rebinding, grown_in_a_new_record,
        held_grown_by_a_helper, held_grown_by_a_local_function, given_back_and_grown, stored_under_another_key,
        read_before_stored_again, zipped_written, collected_zip_written, nested_put_written, got_or_put_written,
        values_written,
        entries_written_in_place, entries_written_after_a_scope,
        name_of_another_number, name_of_another_array,
        filtered_in_a_record, list_sorted_in_a_record, list_shortened_by_another_name, pushed_list_written,
        stored_again_and_written, stored_at_a_length_that_grew, entry_sorted, field_sorted, view_sorted, entry_filtered,
        counted_in_a_comprehension, rows_written_in_a_comprehension)
    k = @eval @kernel $(Symbol(:refused_, f))(s::Float64, x::V) = begin
        q = $f(x)
        total = s * q
    end
    @test_throws JAXEmissionError jax_source(k; have = (:s, :x), want = :total, data = (:x,))
end

# A copy of an array of a record is the function's own, and so is what a pipe makes anew.
@traceable copies_the_array(o) = begin w = copy(o.v); first_as_nine!(w) + w[1] + o.v[1] end
@traceable names_a_new_array(o) = begin (; v) = o; v = 2 .* v; v[1] = 9.0; v[1] + v[2] + o.v[1] end
@traceable reads_the_array(o) = begin w = o.v; s = 0.0; for i in eachindex(w); s += w[i]; end; s end
@traceable copied_out_of_a_record(x) = begin o = (; v = 2 .* x); copies_the_array(o) + 10o.v[1] end
@traceable renamed_out_of_a_record(x) = begin o = (; v = 2 .* x); names_a_new_array(o) + 10o.v[1] end
@traceable read_out_of_a_record(x) = begin o = (; v = 2 .* x); reads_the_array(o) + 10o.v[1] end
@traceable piped_to_a_copy(x) = begin v = 2 .* x; (v |> copy |> first_as_nine!) + 10v[1] end
@traceable piped_to_a_function(x) = begin v = 2 .* x; (v |> first_as_nine!) + 10v[1] end
# `collect(r)` of a range is an array of its own, also where a function is given the range.
@traceable collects_a_range(r) = begin w = collect(r); w[1] = 5; w[1] + w[2] + r[1] end
@traceable exchanges_collected(r) = begin p = collect(r); p[1], p[2] = p[2], p[1]; p[1] + 10p[2] + 100r[1] end
@traceable range_collected_by_a_helper(x) = begin r = 1:3; t = collects_a_range(r); t + 10r[1] + x[r[1]] end
@traceable range_collected_twice(x) = begin r = eachindex(x); s = 0.0; for i in 1:2; s += collects_a_range(r) + exchanges_collected(r); end; s + x[r[1]] end
@traceable range_piped_to_collect(x) = begin r = 1:2:5; w = r |> collect; w[1] = 7; w[1] + 10r[1] + x[1] end
# What a function writes into without a name for it: a new array, whatever it is made from, a list
# that is written out, whose entries are the arrays themselves, or the array of another name.
@traceable second_of_two(a, b = a) = b
@traceable twice_as_much(q) = 2 .* q
@traceable scaled_by(q, c) = q .* c
@traceable not_followed(q) = Base.tail((1.0, q))[1]
@traceable first_row_as_nine!(rows) = begin rows[1][1] = 9.0; rows[1][2] end
# One array that a call gets twice, or that has a third name, is one array for the call.
@traceable first_and_second!(rows, q) = begin rows[1][1] = 9.0; q[2] = 5.0; q[1] + rows[1][2] end
@traceable first_as_nine_beside!(q, r) = begin q[1] = 9.0; q[2] + r[1] end
@traceable one_array_in_a_list_and_beside(x) = begin v = 2 .* x; first_and_second!([v], identity(v)) + 10v[1] + 100v[2] end
@traceable one_array_read_beside(x) = begin v = 2 .* x; first_as_nine_beside!(v, second_of_two(v)) + 10v[1] end
@traceable array_with_a_third_name(x) = begin v = 2 .* x; w = v; first_as_nine!(second_of_two(v)) + 10v[1] + 100w[1] end
@traceable third_name_of_a_branch(x) = begin v = 2 .* x; z = 3 .* x; w = x[1] < 0 ? z : v; first_as_nine!(second_of_two(v)) + 10v[1] + 100w[1] end
@traceable collected_and_written(x) = begin v = zeros(4); first_as_nine!(collect(v)) + 10v[1] + x[1] end
@traceable grown_and_written(x) = begin v = Float64[]; for q in x; push!(v, q); end; first_as_nine!(vec(v)) + 10v[1] end
@traceable grown_collected_and_written(x) = begin v = Float64[]; for q in x; push!(v, q); end; first_as_nine!(collect(v)) + 10v[1] end
@traceable new_array_of_a_helper(x) = begin v = zeros(4); first_as_nine!(twice_as_much(v)) + 10v[1] + x[1] end
@traceable new_array_of_two(x) = begin v = 2 .* x; first_as_nine!(scaled_by(v, sum(v))) + 10v[1] end
@traceable new_array_of_a_field(x) = begin o = (; v = 2 .* x, s = 1.0); first_as_nine!(twice_as_much(o.v)) + 10o.v[1] end
@traceable new_array_of_a_row(x) = begin rows = [2 .* x, 3 .* x]; first_as_nine!(twice_as_much(rows[2])) + 10rows[2][1] end
@traceable written_by_its_default(x) = begin v = 2 .* x; first_as_nine!(second_of_two(v)) + 10v[1] end
@traceable row_of_a_written_list(x) = begin v = 2 .* x; w = 3 .* x; first_row_as_nine!([v, w]) + 10v[1] + 100w[1] end
@traceable row_that_is_not_followed(x) = begin v = 2 .* x; first_row_as_nine!([not_followed(v)]) + 10v[1] end
# The windows overlap in x. Each slice has its own entries, even if the
# same slice occurs twice. Keep both the source and a neighbouring row live.
@traceable sliding_rows(x) = begin
    rows = [x[i:i+1] for i in 1:3]
    rows[1][2] += 5.0
    x[2] + rows[2][1] + 10rows[1][2]
end
@traceable sliding_loop(x) = begin
    rows = [x[i:i+1] for i in 1:3]
    for i in 1:3
        rows[i][1] += 5.0
    end
    x[2] + rows[2][1] + 10rows[1][2]
end
@traceable same_slice_twice(x) = begin
    rows = [x[1:2], x[1:2]]
    rows[1][1] += 5.0
    x[1] + rows[2][1] + 10rows[1][1]
end
@traceable sliding_views(x) = begin
    v = copy(x)
    rows = [view(v, 1:2), view(v, 2:3)]
    rows[1][2] += 5.0
    v[2] + rows[2][1] + 10rows[1][2]
end
@traceable three_entries(x) = x[1:3]
@traceable shorter_in_loop(x) = begin
    w = 3 .* x
    v = zeros(4)
    for i in 1:2
        v[1] = 7.0
        v = three_entries(w)
    end
    w[1]
end
@testset "a fixed slice changes the size of a loop variable" begin
    c = host_case(shorter_in_loop)
    rk_jax_test_cases([c])
    @test_throws "changes shape from (4,) to (3,)" jax_source(c.kernel; c.have, c.want)
end
@testset "prepare_data distinguishes slices from overlapping views" begin
    cases = host_case.((sliding_rows, sliding_loop, same_slice_twice))
    for c in cases
        src = jax_source(c.kernel; c.have, c.want, c.data)
        @test !occursin("no host translation", src.text)
    end
    rk_jax_test_cases(collect(cases))
    c = host_case(sliding_views)
    src = try
        jax_source(c.kernel; c.have, c.want, c.data)
    catch e
        @test e isa JAXEmissionError
        nothing
    end
    src === nothing || rk_jax_test_cases([c])
end

# A list literal holds the arrays themselves, so a store reaches the other names of each.
@testset "stores that reach the arrays of a list" begin
    rk_jax_test_cases([host_case(f) for f in (
        replaced_by_another_name, row_twice_beside, row_filled_twice, row_put_later, row_put_in_an_arm, rows_in_two_lists,
        row_appended, rows_joined, rows_collected, record_put, filled_by_name, sorted_in_rows, sorted_in_rows_by_a_helper,
        written_by_a_local_function, written_by_an_earlier_local_function, written_after_a_scope,
        copied_out_of_a_record, renamed_out_of_a_record, read_out_of_a_record, piped_to_a_copy, piped_to_a_function,
        range_collected_by_a_helper, range_collected_twice, range_piped_to_collect,
        new_array_of_a_helper, new_array_of_two, new_array_of_a_field, new_array_of_a_row, written_by_its_default,
        row_of_a_written_list, row_that_is_not_followed, one_array_in_a_list_and_beside, one_array_read_beside,
        array_with_a_third_name, collected_and_written, grown_and_written, grown_collected_and_written)])
end

# NumPy allocates a new array for 2 .* x. A loop or list can keep another name for it.
@testset "shared arrays from arithmetic in prepare_data" begin
    cases = NamedTuple[]
    for f in (named_in_an_earlier_pass, named_in_one_pass, list_beside, third_name_of_a_branch)
        c = host_case(f)
        src = jax_source(c.kernel; c.have, c.want, c.data)
        @test !occursin("no host translation", src.text)
        # With -X the branch chooses z, so the store to v must leave w unchanged.
        push!(cases, c, merge(c, (; name = "$(c.name) with negated input", args = (2.0, -X))))
    end
    rk_jax_test_cases(cases)
end

# `Ref(v)` gives each call of `f` the whole array, as the call before left it. The JAX functions
# lost those stores.
@testset "a store through a broadcast's `Ref` is refused in the JAX functions" begin
    k = @eval @kernel broadcast_store(s::Float64, x::V) = begin total = s * whole_in_a_broadcast(x) end
    @test_throws JAXEmissionError jax_source(k; have = (:s, :x), want = :total)
end

# The JAX functions have no name for the vector that `v` was, or for the row.
@traceable target_renamed_on_the_device(x) = begin v = 2 .* x; v[2:3] .= (begin v = 5 .* x; 7.0 end); v[2] end
@traceable row_filled_and_replaced(x) = begin rows = [2 .* x, 3 .* x]; rows[1] .= (begin rows[1] = 5 .* x; 7.0 end); rows[1][2] end
@traceable row_filled_and_replaced_by_name(x) = begin rows = [2 .* x, 3 .* x]; i = 1; rows[i] .= (begin rows[i] = 5 .* x; 7.0 end); rows[1][2] end
# The helper writes the vector that `v` was before, and `map` calls the function in one of its own.
@traceable first_as!(a, q) = begin a[1] = q; a[2] end
@traceable argument_renamed_on_the_device(x) = begin v = copy(x); u = v; first_as!(v, (v = 5 .* x; 2.0)); u[1] + 10v[1] end
@traceable captured_in_a_map(x) = begin v = copy(x); f = t -> first_as_nine!(v) * t; sum(map(f, x)) + 10v[1] end
@testset "$f is refused in the JAX functions" for f in (target_renamed_on_the_device, row_filled_and_replaced, row_filled_and_replaced_by_name,
                                                        argument_renamed_on_the_device, captured_in_a_map)
    k = @eval @kernel $(Symbol(:refused_on_the_device_, f))(s::Float64, x::V) = begin total = s * $f(x) end
    @test_throws JAXEmissionError jax_source(k; have = (:s, :x), want = :total)
end

# `v` may be the caller's array still, or NumPy holds a copy of what Julia shares. The store
# reaches the caller or the program is refused, but it is never lost.
@traceable maybe_the_same!(v, c) = begin v = c ? copy(v) : v; v[1] = 9.0; nothing end
@traceable maybe_the_same(x) = begin v = 1.0 * x; maybe_the_same!(v, x[1] < 0); v[1] end
@traceable through_an_entry!(v, c) = begin l = [v, 2.0 .* v]; r = l[1]; if c; v = r; end; v[1] = 9.0; nothing end
@traceable through_an_entry(x) = begin v = 1.0 * x; through_an_entry!(v, x[1] > 0); v[1] end
@traceable a_shared_row!(b, c) = begin if c; b = copy(b); end; b[1][1] = 9.0; nothing end
@traceable a_shared_row(x) = begin b = [1.0 * x, 2.0 * x]; a_shared_row!(b, x[1] > 0); b[1][1] + b[2][1] end
# The store reaches the vector that has the looped array, and another name of an entry.
@traceable looped_over_an_entry(x) = begin
    rows = [2 .* x, 3 .* x]; s = 0.0; for r in rows; for q in r; s = 2s + q; last_zero!(r); end; end; s + rows[1][4] + 10rows[2][4]
end
@traceable read_beside_a_dotted_call(x) = begin rows = [copy(x) for k in 1:2]; r = rows[2]; y = first_as_eight!.(rows); y[1] + 10rows[1][1] + 100r[1] end
# A function that is given a record writes into an array that the record holds.
@traceable into_a_record(o) = first_as_nine!(o.v)
@traceable into_an_entry(o) = first_as_nine!(o[1])
@traceable record_written_by_a_helper(x) = begin o = (; v = 2 .* x); into_a_record(o) + 10o.v[1] end
@traceable tuple_written_by_a_helper(x) = begin o = (2 .* x, 1.0); into_an_entry(o) + 10o[1][1] end
@traceable records_written_in_a_broadcast(x) = begin rs = [(m = 2 .* x, s = 1.0), (m = 3 .* x, s = 2.0)]; (r -> first_as_nine!(r.m)).(rs); rs[1].m[1] end
@traceable into_a_name_of_a_record(o) = begin p = o; first_as_nine!(p.v) end
@traceable into_the_vector_of_a_record(o) = first_as_nine!(vec(o.v))
@traceable into_a_view_of_a_record(o) = first_as_nine!(view(o.v, 1:2))
@traceable into_one_of_two(o, c) = first_as_nine!(c > 0 ? o.v : o.w)
@traceable named_record(x) = begin o = (; v = 2 .* x); into_a_name_of_a_record(o) + 10o.v[1] end
@traceable vector_of_a_record(x) = begin o = (; v = 2 .* x); into_the_vector_of_a_record(o) + 10o.v[1] end
@traceable view_of_a_record(x) = begin o = (; v = 2 .* x); into_a_view_of_a_record(o) + 10o.v[1] end
@traceable either_of_a_record(x) = begin o = (; v = 2 .* x, w = 3 .* x); into_one_of_two(o, x[1]) + 10o.v[1] end
# The caller reads the array of the record after the call, whatever the function calls it.
@traceable a_name_of_its_array(o) = begin w = o.v; w[1] = 9.0; w[2] end
@traceable viewed_by_a_macro(o) = @views first_as_nine!(o.v[1:2])
@traceable a_field_by_its_name(o) = first_as_nine!(getfield(o, :v))
@traceable with_its_type(o) = first_as_nine!(o.v::Vector{Float64})
@traceable an_early_return(o) = begin first_as_nine!(o.v); return 1.0 end
@traceable either_record(o, p, c) = begin q = c > 0 ? o : p; first_as_nine!(q.v) end
@traceable each_of_the_rows(o) = begin s = 0.0; for r in o.rows; s += first_as_nine!(r); end; s end
@traceable first_of_the_rows(o) = first_as_nine!(first(o.rows))
@traceable a_given_function(o, f) = begin w = o.v; f(w) end
@traceable array_named(x) = begin o = (; v = 2 .* x); a_name_of_its_array(o) + 10o.v[1] end
@traceable array_viewed_by_a_macro(x) = begin o = (; v = 2 .* x); viewed_by_a_macro(o) + 10o.v[1] end
@traceable array_by_the_name_of_its_field(x) = begin o = (; v = 2 .* x); a_field_by_its_name(o) + 10o.v[1] end
@traceable array_with_its_type(x) = begin o = (; v = 2 .* x); with_its_type(o) + 10o.v[1] end
@traceable array_before_a_return(x) = begin o = (; v = 2 .* x); an_early_return(o) + 10o.v[1] end
@traceable array_of_either_record(x) = begin o = (; v = 2 .* x); p = (; v = 3 .* x); either_record(o, p, x[1]) + 10o.v[1] end
@traceable rows_in_a_loop(x) = begin o = (; rows = [2 .* x, 3 .* x]); each_of_the_rows(o) + 10o.rows[1][1] + 100o.rows[2][1] end
@traceable first_row_of_a_record(x) = begin o = (; rows = [2 .* x, 3 .* x]); first_of_the_rows(o) + 10o.rows[1][1] end
@traceable array_for_a_given_function(x) = begin o = (; v = 2 .* x); a_given_function(o, q -> (q[1] = 9.0; q[2])) + 10o.v[1] end
# `v |> f` is `f(v)`, and `parent(view(v, i))` is `v`.
@traceable piped_to_identity(x) = begin v = 2 .* x; first_as_nine!(v |> identity) + 10v[1] end
@traceable piped_to_a_view(x) = begin v = 2 .* x; first_as_nine!(v |> q -> view(q, 1:2)) + 10v[1] end
@traceable name_of_a_piped_array(x) = begin v = 2 .* x; w = v |> vec; w[1] = 9.0; v[1] + 10w[2] end
@traceable parent_of_a_view(x) = begin v = 2 .* x; first_as_nine!(parent(view(v, 1:2))) + 10v[1] end
# A struct holds the arrays that it is made of.
struct HoldsAnArray; v::Vector{Float64}; s::Float64; end
struct HoldsAStruct; a::HoldsAnArray; end
Base.@kwdef struct HoldsByName; v::Vector{Float64}; s::Float64 = 1.0; end
@traceable makes_a_struct(q) = HoldsAnArray(q, 1.0)
@traceable another_struct_of_it(o) = begin p = HoldsAnArray(o.v, 2.0); first_as_nine!(p.v) end
@traceable struct_of_an_array(x) = begin v = 2 .* x; o = HoldsAnArray(v, 1.0); first_as_nine!(o.v) + 10v[1] end
@traceable struct_from_a_helper(x) = begin v = 2 .* x; o = makes_a_struct(v); first_as_nine!(o.v) + 10v[1] end
@traceable struct_without_a_name(x) = begin v = 2 .* x; first_as_nine!(HoldsAnArray(v, 1.0).v) + 10v[1] end
@traceable struct_in_a_struct(x) = begin v = 2 .* x; o = HoldsAStruct(HoldsAnArray(v, 1.0)); first_as_nine!(o.a.v) + 10v[1] end
@traceable struct_by_keyword(x) = begin v = 2 .* x; o = HoldsByName(; v); first_as_nine!(o.v) + 10v[1] end
@traceable struct_made_in_a_helper(x) = begin o = HoldsAnArray(2 .* x, 1.0); another_struct_of_it(o) + 10o.v[1] end
@traceable array_of_a_struct_written(x) = begin v = 2 .* x; o = HoldsAnArray(v, 1.0); v[1] = 9.0; o.v[1] + 10v[2] end
# A constructor of your own may put them into any field.
struct HoldsTheOther; v::Vector{Float64}; w::Vector{Float64}; HoldsTheOther(a, b) = new(b, a); end
@traceable struct_with_its_own_constructor(x) = begin v = 2 .* x; w = 3 .* x; o = HoldsTheOther(v, w); q = o.v; q[1] = 9.0; q[2] + 10w[1] end
# Rows that NumPy makes views and Julia copies.
@traceable rows_of_slices_written(x) = begin v = 2 .* x; first_row_as_nine!([v[1:3]]) + 10v[1] end
# What a function writes into, where nothing shows which array it is.
@traceable first_of_all(xs...) = [xs[1]]
@traceable entry_of_all_arguments(x) = begin v = 2 .* x; first_as_nine!(first_of_all(v)[1]) + 10v[1] end
@traceable entry_of_a_copied_list(x) = begin v = 2 .* x; w = 3 .* x; rows = [v, w]; first_as_nine!(Vector(rows)[1]) + 10v[1] end
@traceable entry_put_there(x) = begin v = 2 .* x; rows = [3 .* x, 4 .* x]; rows[1] = not_followed(v); first_as_nine!(rows[1]) + 10v[1] end
@traceable entry_of_a_splatted_tuple(x) = begin v = 2 .* x; r = (v, 3 .* x); first_as_nine!((r...,)[1]) + 10v[1] end
@traceable slice_viewed_by_a_macro(x) = begin v = 2 .* x; first_as_nine!(@views not_followed(v)[1:2]) + 10v[1] end
@traceable field_of_merged_records(x) = begin v = 2 .* x; first_as_nine!(merge((; v = not_followed(v)), (; s = 1.0)).v) + 10v[1] end
# `jnp.vectorize` gave the local function the numbers of a row, one by one.
@traceable rows_written_by_a_local_function(x) = begin rows = [2 .* x, 3 .* x]; f = q -> (q[1] = 9.0; q[2]); y = f.(rows); y[1] + 10y[2] end
@traceable rows_piped_to_a_local_function(x) = begin rows = [2 .* x, 3 .* x]; f = q -> (q[1] = 9.0; q[2]); y = rows .|> f; y[1] + 10y[2] end
# Some passes get the array of `w`, and some a new one.
@traceable argument_or_slice(a, k) = begin k > 2 && return a; a[1:4] end
@traceable either_for_the_next_pass(x) = begin w = 3 .* x; v = zeros(4); for i in 1:4; v[4] = 7.0; v = argument_or_slice(w, i); end; w[4] end
# `+` of a view is the view itself.
@traceable plus_of_a_view(x) = begin v = 2 .* x; w = +(view(v, 1:3)); w[1] = 9.0; v[1] + 10w[1] end
@traceable plus_of_a_named_view(x) = begin v = 2 .* x; w = @view v[1:3]; u = +w; u[1] = 9.0; v[1] + 10u[1] end
@traceable plus_in_a_loop(x) = begin w = 3 .* x; v = zeros(4); for i in 1:2; v[4] = 7.0; v = +(view(w, 1:4)); end; w[4] end
@traceable plus_of_the_view(a) = +(view(a, 1:4))
@traceable plus_that_a_helper_gives(x) = begin w = 3 .* x; v = zeros(4); for i in 1:2; v[4] = 7.0; v = plus_of_the_view(w); end; w[4] end
@testset "$f: a store reaches the caller or is refused" for f in (maybe_the_same, through_an_entry, a_shared_row, looped_over_an_entry, read_beside_a_dotted_call,
        record_written_by_a_helper, tuple_written_by_a_helper, records_written_in_a_broadcast, named_record, vector_of_a_record,
        view_of_a_record, either_of_a_record, array_named, array_viewed_by_a_macro, array_by_the_name_of_its_field,
        array_with_its_type, array_before_a_return, array_of_either_record, rows_in_a_loop, first_row_of_a_record,
        array_for_a_given_function, piped_to_identity, piped_to_a_view, name_of_a_piped_array, parent_of_a_view, struct_of_an_array,
        struct_from_a_helper, struct_without_a_name, struct_in_a_struct, struct_by_keyword, struct_made_in_a_helper,
        array_of_a_struct_written, rows_of_slices_written, struct_with_its_own_constructor, entry_of_all_arguments, entry_of_a_copied_list,
        entry_put_there, entry_of_a_splatted_tuple, slice_viewed_by_a_macro, field_of_merged_records, rows_written_by_a_local_function, rows_piped_to_a_local_function,
        either_for_the_next_pass, plus_of_a_view, plus_of_a_named_view, plus_in_a_loop, plus_that_a_helper_gives)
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
    @test src === nothing || rk_jax_evaluate(src, :kernel, (2.0, X); prepare = true).value ≈ 2 * f(copy(X))
end

# The array that gets written on the next pass may now be a slice of x.
# In Julia the slice is a copy. NumPy would overwrite x through it.
@traceable rotated_slice(x) = begin
    old = x[1:4]
    v = zeros(4)
    for i in 1:3
        v[1] = 7.0
        old, v = v, old
    end
    x[1] + sum(v)
end
@traceable rotated_while(x) = begin
    old = x[1:4]
    v = zeros(4)
    i = 1
    while i <= 3
        v[1] = 7.0
        old, v = v, old
        i += 1
    end
    x[1] + sum(v)
end
@traceable add_one_at!(v, i) = begin v[i] += 1.0; nothing end
@traceable earlier_names(x) = begin
    z = zeros(4)
    w = zeros(4)
    v = 2 .* x
    for i in 1:3
        z = w
        w = v
        add_one_at!(v, i)
    end
    sum(z) + 10sum(w)
end
@traceable first_name(x) = begin
    z = zeros(4)
    w = zeros(4)
    v = 2 .* x
    for i in 1:3
        z = v
        add_one_at!(z, i)
        if i == 1
            w = v
        end
    end
    sum(w) + z[1]
end

# Replacing the list entry must work. The last two helpers write into x itself
# in Julia, so the exporter may refuse them to protect the caller's input.
@traceable input_replaced(x) = begin b = [x, 2x]; e = b[1]; b[1] = 5x; e[1] + 10b[1][1] end
@traceable data_kept(x) = begin b = [x, 2x]; b[1][1] = 50.0; b[1][1] + b[2][2] end
@traceable data_kept_beside_copies(x) = begin z = [x, 2x]; b = [x, [copy(v)[2] for v in z]]; b[1][1] = 50.0; b[1][1] + b[2][2] end
@testset "prepare_data leaves the caller's array as it was: $f" for f in (
    rotated_slice, rotated_while, earlier_names, first_name, input_replaced, data_kept, data_kept_beside_copies)
    c = host_case(f, (copy(X),))
    src = try
        jax_source(c.kernel; c.have, c.want, c.data)
    catch e
        f in (data_kept, data_kept_beside_copies) && e isa JAXEmissionError || rethrow()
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
