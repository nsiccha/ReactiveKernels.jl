module StoreFormsAll
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
@traceable sorted!(v) = begin sort!(v); nothing end
@traceable longer!(w) = begin push!(w, 1.0); nothing end
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
bodies = (
    filter_do_held = :(v = copy(x); st = (; v = v); filter!(v) do q; q > 0; end; sum(st.v)),
    arrow_writes_list = :(v = Float64[]; push!(v, x[1]); f = w -> begin w[1] = 9.0; nothing end; f(v); v[1]),
    arrow_second_name = :(v = copy(x); b = v; f = w -> begin w[1] = 9.0; nothing end; f(v); b[1]),
    arrow_grows_then_adds = :(v = copy(x); f = w -> begin push!(w, 1.0); nothing end; f(v); y = v .+ v; y[1]),
    arrow_grows = :(v = copy(x); f = w -> begin push!(w, 1.0); nothing end; f(v); sum(v) + length(v)),
    arrow_grows_list = :(v = Float64[]; f = (w, t) -> begin push!(w, t); nothing end; for i in 1:3; f(v, x[i]); end; sum(v) + length(v)),
    arrow_row_written = :(v = copy(x); rows = [v, 2 .* x]; f = w -> begin w[1] = 9.0; nothing end; f(v); rows[1][1]),
    counted_in_comprehension = :(c = zeros(1); t = [begin c[1] += 1.0; c[1] * q end for q in x]; sum(t) + c[1]),
    counted_in_generator = :(c = zeros(1); t = sum(begin c[1] += 1.0; c[1] * q end for q in x); t + c[1]),
    own_in_comprehension = :(t = [begin c = zeros(2); c[1] = q; sum(c) end for q in x]; sum(t)),
    pushed_in_comprehension = :(c = Float64[]; t = [begin push!(c, q); 2q end for q in x]; sum(t) + sum(c)),
    pushed_list_written = :(rows = Vector{Float64}[]; w = Float64[]; push!(w, x[1]); push!(rows, w); w[1] = 50.0; rows[1][1]),
    put_back_written = :(d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); w = d[1]; push!(w, 1.0); d[1] = w; w[1] = 50.0; d[1][1]),
    pushed_list_kept = :(rows = Vector{Float64}[]; w = Float64[]; push!(w, x[1]); push!(rows, w); rows[1][1] + w[1]),
    sorted_entry = :(rows = [copy(x), 2 .* x]; sort!(rows[1]); rows[1][1]),
    sorted_view = :(v = copy(x); sort!(view(v, 2:3)); v[2]),
    sorted_field = :(st = (; v = copy(x)); sort!(st.v); st.v[1]),
    sorted_dict_entry = :(d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); sort!(d[1]); d[1][1]),
    unique_entry = :(rows = [[x[1], x[1]], 2 .* x]; unique!(rows[1]); sum(rows[1])),
    sorted_value_used = :(rows = [copy(x), 2 .* x]; s = sort(rows[1]); s[1] + rows[1][1]),
    sorted_list_held = :(v = Float64[]; push!(v, x[2]); push!(v, x[1]); st = (; v = v); sort!(v); st.v[1]),
    sorted_list = :(v = Float64[]; push!(v, x[2]); push!(v, x[1]); sort!(v); v[1]),
    unique_by_other_name = :(v = Float64[]; push!(v, x[1]); push!(v, x[1]); st = (; v = v); w = v; unique!(w); sum(st.v)),
    unique_list = :(v = Float64[]; push!(v, x[1]); push!(v, x[1]); unique!(v); sum(v) + length(v)),
    key_of_a_length = :(d = Dict{Int,Vector{Float64}}(); d[4] = copy(x); d[5] = 2 .* x; c = copy(x); w = d[length(c)]; push!(w, 1.0); push!(c, 1.0); d[length(c)] = w; sum(d[4])),
    let_hides_argument = :(v = copy(x); f = w -> begin w[1] = 9.0; let w = 2 .* w; sum(w); end; end; f(v) + v[1]),
    # must stay right: a temporary is sorted or filtered in place
    ok_sort_copy = :(v = sort!(copy(x)); v[1] + x[1]),
    ok_sort_slice = :(v = sort!(x[2:4]); v[1] + x[2]),
    ok_sort_mask = :(v = sort!(x[x .> 0]); v[1] + x[1]),
    ok_sort_index_vector = :(idx = [3, 1]; v = sort!(x[idx]); v[1] + x[1]),
    ok_sort_dotted = :(v = sort!(2 .* x); v[1] + x[1]),
    ok_sort_vcat = :(v = sort!(vcat(x, [9.0])); v[5] + v[1]),
    ok_sort_collect = :(v = sort!(collect(x)); v[1] + x[1]),
    ok_sort_literal = :(v = sort!([x[2], x[1]]); v[1]),
    ok_sort_comprehension = :(v = sort!([2q for q in x]); v[1]),
    ok_sort_unique = :(v = sort!(unique(x)); v[1]),
    ok_sort_keys = :(d = Dict(3 => 1.0, 1 => 2.0); k = sort!(collect(keys(d))); d[k[1]]),
    ok_sort_values = :(d = Dict(3 => 1.0, 1 => 0.5); k = sort!(collect(values(d))); k[1]),
    ok_sort_then_unique = :(v = Float64[]; push!(v, x[2]); push!(v, x[1]); push!(v, x[1]); w = unique!(sort!(v)); sum(w)),
    ok_filter_temporary = :(v = filter!(q -> q > 0, copy(x)); sum(v)),
    ok_filter_slice = :(v = filter!(q -> q > 0, x[2:4]); sum(v)),
    ok_sort_by = :(v = sort!([(1, 3), (2, 1)]; by = q -> q[2]); v[1][1] + 0.5),
    filter_entry = :(rows = [copy(x), 2 .* x]; filter!(q -> q > 0, rows[1]); sum(rows[1])),
    reverse_entry = :(rows = [copy(x), 2 .* x]; reverse!(rows[1]); rows[1][1]),
    fill_entry = :(rows = [copy(x), 2 .* x]; fill!(rows[1], 7.0); rows[1][1]),
    # functions written in place
    ok_arrow_reads = :(v = copy(x); f = w -> 2 .* w; y = f(v); y[1] + v[1]),
    ok_arrow_reads_list = :(v = Float64[]; push!(v, x[1]); f = w -> sum(w) + length(w); f(v)),
    ok_arrow_rebinds = :(v = copy(x); f = w -> begin w = 2 .* w; sum(w) end; f(v) + v[1]),
    ok_arrow_writes = :(v = copy(x); f = w -> begin w[1] = 9.0; sum(w) end; f(v) + v[1]),
    ok_arrow_temporary = :(f = w -> begin w[1] = 9.0; sum(w) end; f(copy(x)) + x[1]),
    ok_arrow_captures = :(t = 3.0; v = copy(x); f = (w, k) -> begin w[k] = t; w[k] + t end; f(v, 2) + v[2]),
    ok_arrow_twice = :(v = copy(x); f = w -> begin w[1] += 1.0; w[1] end; f(v); f(v); v[1]),
    ok_arrow_two = :(v = copy(x); u = 2 .* x; f = (a, b) -> begin a[1] = b[1]; b[2] = a[2]; nothing end; f(v, u); v[1] + u[2]),
    ok_arrow_stores_then_rebinds = :(v = copy(x); f = w -> begin w[1] = 9.0; w = 2 .* w; sum(w) end; f(v) + v[1]),
    arrow_returns = :(v = copy(x); f = w -> push!(w, 1.0); y = f(v); push!(y, 2.0); sum(v) + length(v)),
    arrow_on_entry = :(rows = [copy(x), 2 .* x]; f = w -> begin w[1] = 9.0; nothing end; f(rows[1]); rows[1][1]),
    arrow_in_loop = :(v = copy(x); f = (w, t) -> begin push!(w, t); nothing end; for i in 1:3; f(v, x[i]); end; sum(v) + length(v)),
    arrow_mapped = :(rows = [copy(x), 2 .* x]; f = w -> begin w[1] = 9.0; sum(w) end; t = map(f, rows); sum(t) + rows[1][1]),
    arrow_foreach = :(rows = [copy(x), 2 .* x]; foreach(w -> begin w[1] = 9.0; nothing end, rows); rows[1][1]),
    arrow_in_arrow = :(v = copy(x); g = w -> begin w[1] = 9.0; nothing end; f = u -> begin g(u); u[1] end; f(v) + v[1]),
    arrow_writes_input = :(f = w -> begin w[1] = 9.0; sum(w) end; f(x) + x[1]),
    arrow_dictionary = :(d = Dict{Int,Float64}(); f = (e, k) -> begin e[k] = 2.0; nothing end; f(d, 3); d[3]),
    # comprehensions
    n_counted = :(n = 0; t = [begin n += 1; n * q end for q in x]; sum(t) + n),
    n_looped = :(n = 0; t = [begin for k in 1:2; n += k; end; n * q end for q in x]; sum(t) + n),
    ok_own_name = :(t = [begin c = 2q; c + 1 end for q in x]; sum(t)),
    ok_let_name = :(c = 5.0; t = [let c = 2q; y = c + 1; y end for q in x]; sum(t) + c),
    ok_local_name = :(c = 5.0; t = [begin local c = 2q; y = c + 1; y end for q in x]; sum(t) + c),
    ok_loop_name = :(k = 5.0; t = [begin s = 0.0; for k in 1:3; s += q * k; end; s end for q in x]; sum(t) + k),
    ok_reads_outer = :(c = copy(x); t = [begin s = 0.0; for k in 1:3; s += c[k] * q; end; s end for q in x]; sum(t)),
    ok_do = :(t = map(x) do q; s = 2q; s + 1; end; sum(t)),
    row_in_comprehension = :(rows = [copy(x), 2 .* x]; t = [begin q[1] = 9.0; sum(q) end for q in rows]; sum(t) + rows[1][1]),
    row_in_comprehension_unread = :(rows = [copy(x), 2 .* x]; t = [begin q[1] = 9.0; sum(q) end for q in rows]; sum(t)),
    matrix_in_comprehension = :(m = zeros(2, 4); t = [begin m[1, k] = x[k]; m[1, k] end for k in 1:4]; sum(t) + sum(m)),
    nested_comprehension = :(c = zeros(1); t = [sum([begin c[1] += 1.0; c[1] * p end for p in x]) for q in 1:2]; sum(t) + c[1]),
    second_name_in_comprehension = :(c = zeros(1); b = c; t = [begin c[1] += q; q end for q in x]; b[1]),
    input_in_comprehension = :(t = [begin x[1] += 1.0; x[1] * q end for q in 1:2]; sum(t) + x[1]),
    rows_in_comprehension = :(rows = [zeros(2), zeros(2)]; t = [begin rows[1][k] = x[k]; x[k] end for k in 1:2]; sum(rows[1]) + sum(t)),
    dict_in_comprehension = :(d = Dict{Int,Float64}(); t = [begin d[k] = x[k]; x[k] end for k in 1:3]; d[2] + sum(t)),
    # keys
    ok_put_back = :(d = Dict{Int,Vector{Float64}}(); d[4] = copy(x); w = d[4]; push!(w, 1.0); d[4] = w; sum(d[4])),
    put_back_last = :(rows = Vector{Float64}[]; push!(rows, copy(x)); w = rows[end]; push!(w, 1.0); rows[end] = w; sum(rows[1])),
    filter_do_alone = :(v = copy(x); filter!(v) do q; q > 0; end; sum(v)),
)
cases = NamedTuple[]
for (name, body) in pairs(bodies)
    body = Expr(:block, body.args...); f = Symbol(:sf_, name)
    try
        @eval @traceable $f(x) = $body
        k = @eval @kernel $(Symbol(:ksf_, name))(s::Float64, x::V) = begin q = $f(x); total = s * q end
        push!(cases, (; name, kernel = k, src = jax_source(k; have = (:s, :x), want = :total, data = (:x,))))
    catch err
        println("VERDICT ", name, " ", err isa JAXEmissionError ? "refused: " : "CRASH ", first(replace(sprint(showerror, err), "\n" => " "), 170))
    end
end
for (c, got) in zip(cases, rk_jax_evaluate_cases([(; c.src, args = (2.0, X), grad = false, prepare = true) for c in cases]))
    native = Base.invokelatest(prepare(c.kernel; want = :total), 2.0, X)
    println("VERDICT ", c.name, " ", haskey(got, :value) ? (isapprox(got.value, native) ? "right" : "WRONG $(got.value) for $native") : "raises $(first(string(got), 160))")
end
end
error("compare the verdicts with main")
