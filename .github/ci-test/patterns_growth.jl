module GrowthJax
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const RK = ReactiveKernels
const V = Vector{Float64}
const X = [0.5, 1.5, -0.25, 2.0]
@traceable same_vector(v) = v
@traceable record_of(v) = (; v = v, n = 1)
@traceable longer!(w) = begin push!(w, 1.0); nothing end
@traceable grown_row!(rows) = begin w = rows[1]; push!(w, 1.0); nothing end
callee(head) = head isa Symbol && isdefined(@__MODULE__, head) ? getfield(@__MODULE__, head) : head isa GlobalRef ? getfield(head.mod, head.name) : head isa QuoteNode ? head.value : nothing
function report(ex)
    isdefined(RK, :_jax_grown_names) || return ""
    found = try
        RK._jax_grown_names(ex, [:x], callee; live = ())
    catch e
        return "ERROR " * first(sprint(showerror, e), 150)
    end
    out = [string(a.name, " lacks what ", RK._jax_growth(a).target, " got, by ",
                  join((string(l.kind, up ? "^" : "v") for (l, up) in a.missed.steps), " ")) for a in found]
    isempty(out) ? "none" : join(unique(out), "; ")
end
const PROGRAMS = Pair{String,Any}[]
c(name, ex) = any(p -> first(p) == name, PROGRAMS) || push!(PROGRAMS, name => ex)
c("grown_in_a_record", :(v = copy(x); st = (; v = v); push!(v, 1.0); sum(st.v)))
c("grown_in_comprehension", :(v = copy(x); rows = [(v, i) for i in 1:2]; push!(v, 1.0); sum(rows[1][1])))
c("grown_after_map", :(v = copy(x); rows = map(i -> v, 1:2); push!(v, 1.0); sum(rows[1])))
c("grown_after_vcat", :(v = copy(x); rows = vcat([v], [2 .* x]); push!(v, 1.0); sum(rows[1])))
c("entry_grown", :(rows = [copy(x), 2 .* x]; w = rows[1]; push!(w, 1.0); sum(rows[1])))
c("entries_grown_in_a_loop", :(rows = [copy(x), 2 .* x]; for q in rows; push!(q, 1.0); end; sum(rows[1])))
c("groups_grown", :(d = Dict{Int,Vector{Float64}}(); for k in 1:4; push!(get!(d, k > 2 ? 1 : 2, Float64[]), x[k]); end; sum(d[1])))
c("part_of_an_entry", :(rows = [copy(x), 2 .* x]; w = rows[1][2:3]; push!(w, 1.0); sum(w) + 10 * sum(rows[1])))
c("rows_grown_each_pass", :(rows = Vector{Float64}[]; for k in 1:3; v = copy(x); push!(v, 1.0 * k); push!(rows, v); end; sum(rows[1]) + rows[3][5]))
c("chosen_entry_grown", :(rows = [copy(x), 2 .* x]; w = x[1] > 0 ? rows[1] : rows[2]; push!(w, 1.0); sum(rows[1])))
c("chosen_name_held", :(v = copy(x); w = 2 .* x; rows = [x[1] > 0 ? v : w]; push!(v, 1.0); sum(rows[1])))
c("holder_vcat", :(v = copy(x); rows = [v]; rows = vcat(rows, [2 .* x]); push!(v, 1.0); sum(rows[1])))
c("holder_filtered", :(v = copy(x); rows = [v, 2 .* x]; rows = [q for q in rows if q[1] > 0]; push!(v, 1.0); sum(rows[1])))
c("holder_merged", :(v = copy(x); st = (; v = v, n = 1); st = merge(st, (; n = 2)); push!(v, 1.0); sum(st.v)))
c("holder_other_name", :(v = copy(x); rows = [v]; both = vcat(rows, [2 .* x]); push!(v, 1.0); sum(both[1])))
c("dict_of_zip", :(v = copy(x); d = Dict(zip([1, 2], [v, 2 .* x])); push!(v, 1.0); sum(d[1])))
c("dict_of_pairs", :(v = copy(x); d = Dict([(1, v), (2, 2 .* x)]); push!(v, 1.0); sum(d[1])))
c("collected_zip", :(v = copy(x); ps = collect(zip([1, 2], [v, 2 .* x])); push!(v, 1.0); sum(ps[1][2])))
c("typed_literal", :(v = copy(x); rows = Vector{Float64}[v, 2 .* x]; push!(v, 1.0); sum(rows[1])))
c("split_entries", :(rows = [copy(x), 2 .* x]; (a, b) = (rows[1], rows[2]); push!(a, 1.0); sum(rows[1])))
c("split_names", :(v = copy(x); w = 2 .* x; (a, b) = (v, w); push!(a, 1.0); sum(v)))
c("split_record_entry", :(recs = [(; t = copy(x), n = 1), (; t = 2 .* x, n = 2)]; (; t, n) = recs[1]; push!(t, 1.0); sum(recs[1].t)))
c("do_block_grows", :(rows = [copy(x), 2 .* x]; n = map(rows) do q; push!(q, 1.0); sum(q); end; sum(rows[1])))
c("map_lambda_grows", :(rows = [copy(x), 2 .* x]; n = map(q -> sum(push!(q, 1.0)), rows); sum(rows[1])))
c("nested_write", :(v = copy(x); g = [[copy(x)], [2 .* x]]; g[1][1] = v; push!(v, 1.0); sum(g[1][1])))
c("get_grown", :(d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); w = get(d, 1, Float64[]); push!(w, 1.0); sum(d[1])))
c("filtered_in_place", :(rows = [copy(x), 2 .* x]; filter!(q -> q > 0, rows[1]); sum(rows[1])))
c("loop_over_copies", :(rows = [copy(x), 2 .* x]; s = 0.0; for q in [copy(r) for r in rows]; push!(q, 1.0); s += sum(q); end; s))
c("stored_again", :(d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); w = d[1]; push!(w, 1.0); d[1] = w; sum(d[1])))
c("stored_again_in_a_loop", :(rows = [copy(x), 2 .* x]; for k in 1:2; w = rows[k]; push!(w, 1.0); rows[k] = w; end; sum(rows[1]) + 10 * sum(rows[2])))
c("read_loop_then_grown", :(v = copy(x); w = 2 .* x; s = 0.0; for q in (v, w); s += sum(q); end; push!(v, 1.0); s + sum(v)))
c("read_comprehension_then_grown", :(v = copy(x); w = 2 .* x; t = [sum(q) for q in (v, w)]; push!(v, 1.0); sum(t) + sum(v)))
c("rank_differs_by_branch", :(A = 0.0; if x[1] > 0; A = x; else; A = reshape(x, 2, 2); end; b = A; sum(b)))
c("loop_over_ranks", :(M = reshape(x, 2, 2); s = 0.0; for a in (x, M); s += sum(a); end; s))
c("holder_sliced", :(v = copy(x); rows = [v, 2 .* x]; rows = rows[1:1]; push!(v, 1.0); sum(rows[1])))
c("captured_grown_in_do", :(v = copy(x); rows = [v]; n = map(1:2) do i; push!(v, 1.0); i; end; sum(rows[1])))
c("push_to_get", :(d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); push!(get(d, 1, Float64[]), 1.0); sum(d[1])))
c("push_get_stored", :(d = Dict{Int,Vector{Float64}}(); for k in 1:4; d[1] = push!(get(d, 1, Float64[]), x[k]); end; sum(d[1])))
c("dict_stored_again", :(d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); w = d[1]; push!(w, 1.0); d[1] = w; sum(d[1])))
c("dict_stored_twice", :(d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); w = d[1]; push!(w, 1.0); d[1] = w; push!(w, 2.0); d[1] = w; sum(d[1])))
c("dict_new_or_old", :(d = Dict{Int,Vector{Float64}}(); for k in 1:4; g = k > 2 ? 1 : 2; w = haskey(d, g) ? d[g] : Float64[]; push!(w, x[k]); d[g] = w; end; sum(d[1])))
c("dict_get_or_new", :(d = Dict{Int,Vector{Float64}}(); for k in 1:4; g = k > 2 ? 1 : 2; w = get(d, g, Float64[]); push!(w, x[k]); d[g] = w; end; sum(d[1])))
c("rows_stored_again", :(rows = [copy(x), 2 .* x]; w = rows[1]; push!(w, 1.0); rows[1] = w; sum(rows[1])))
c("dict_stored_then_other", :(d = Dict{Int,Vector{Float64}}(); w = copy(x); d[1] = w; w = copy(x); push!(w, 1.0); d[2] = w; sum(d[1]) + 10sum(d[2])))
c("k_named_copy", :(v = copy(x); w = copy(v); push!(v, 1.0); sum(w)))
c("k_other_name", :(v = Float64[]; w = v; push!(w, 1.0); sum(v)))
c("k_view", :(v = copy(x); w = view(v, 1:2); push!(v, 1.0); sum(w)))
c("k_slice", :(v = copy(x); w = v[1:2]; push!(v, 1.0); sum(w)))
c("k_not_read", :(v = copy(x); rows = [v]; push!(v, 1.0); sum(v)))
c("k_loop_push", :(rows = Vector{Float64}[]; for k in 1:3; v = Float64[]; for j in 1:k; push!(v, x[j]); end; push!(rows, v); end; sum(rows[3]) + length(rows)))
c("k_reused", :(rows = Vector{Float64}[]; v = Float64[]; for k in 1:3; push!(v, x[k]); push!(rows, copy(v)); end; sum(rows[1]) + 10sum(rows[3])))
c("k_new_each", :(rows = Vector{Float64}[]; v = Float64[]; for k in 1:4; push!(v, x[k]); if k % 2 == 0; push!(rows, v); v = Float64[]; end; end; sum(rows[1]) + 10sum(rows[2])))
c("k_lists", :(rows = [Float64[] for k in 1:2]; for q in rows; push!(q, 1.0); end; sum(rows[1])))
c("k_two", :(a = Float64[]; b = Int[]; for k in 1:4; push!(a, x[k]); push!(b, k); end; st = (; a = a, b = b); sum(st.a) + sum(st.b)))
c("k_numbers", :(v = copy(x); s = [q for q in v]; push!(v, 1.0); sum(s) + v[5]))
c("k_max", :(v = copy(x); m = maximum(v); t = (m, v[1]); push!(v, 1.0); t[1] + t[2]))
c("k_dict_values", :(d = Dict{Int,Vector{Float64}}(); d[1] = copy(x); for q in values(d); push!(q, 1.0); end; sum(d[1])))
c("k_while", :(rows = [copy(x)]; k = 1; while k < 3; w = rows[1]; push!(w, 1.0); k += 1; end; sum(rows[1])))
c("k_ternary_grow", :(v = copy(x); rows = [v]; x[1] > 0 && push!(v, 1.0); sum(rows[1])))
c("k_filter", :(v = copy(x); st = (; v = v); filter!(q -> q > 0, v); sum(st.v)))
c("k_append", :(v = copy(x); st = (; v = v); append!(v, x); sum(st.v)))
c("k_pushed_twice", :(v = Float64[]; push!(push!(v, 1.0), 2.0); sum(v)))
c("m_helper_same", :(v = copy(x); t = same_vector(v); push!(v, 1.0); sum(t)))
c("m_helper_same_grown", :(v = copy(x); t = same_vector(v); push!(t, 1.0); sum(v)))
c("m_helper_grows", :(v = copy(x); rows = [v]; longer!(v); sum(rows[1])))
c("m_helper_grows_record", :(v = copy(x); st = (; v = v, n = 1); longer!(v); sum(st.v)))
c("m_helper_grows_alone", :(v = copy(x); longer!(v); sum(v)))
c("m_helper_grows_entry", :(rows = [copy(x), 2 .* x]; longer!(rows[1]); sum(rows[1])))
c("m_helper_grows_row", :(rows = [copy(x), 2 .* x]; grown_row!(rows); sum(rows[1])))
c("m_helper_record", :(v = copy(x); st = record_of(v); push!(v, 1.0); sum(st.v)))
c("m_closure", :(v = Float64[]; add!(t) = push!(v, t); add!(x[1]); add!(x[2]); sum(v)))
c("m_closure_held", :(v = Float64[]; st = (; v = v); add!(t) = push!(v, t); add!(x[1]); sum(st.v) + length(v)))
c("m_sizehint", :(v = Float64[]; rows = [v]; push!(sizehint!(v, 3), 1.0); sum(rows[1])))
c("m_sizehint_alone", :(v = Float64[]; push!(sizehint!(v, 3), 1.0); sum(v)))
c("m_unique", :(v = Float64[]; push!(v, x[1]); push!(v, x[1]); st = (; v = v); unique!(v); sum(st.v)))
c("m_unique_alone", :(v = Float64[]; push!(v, x[1]); push!(v, x[1]); unique!(v); sum(v)))
c("m_vec", :(v = copy(x); w = vec(v); push!(v, 1.0); sum(w)))
c("m_let", :(v = copy(x); rows = [v]; let u = v; push!(u, 1.0); end; sum(rows[1])))
c("m_while_list", :(v = Float64[]; k = 1; while length(v) < 3; push!(v, x[k]); k += 1; end; st = (; v); sum(st.v)))
c("m_arg_read_first", :(rows = [copy(x)]; v = rows[1]; w = Float64[]; push!(w, sum(rows[1])); sum(w) + sum(v)))
c("m_growing_reads_holder", :(v = copy(x); rows = [v]; push!(v, sum(rows[1])); sum(v)))
c("m_set", :(s = Set{Int}(); for k in 1:3; push!(s, k % 2); end; length(s) + 0.0))
c("m_set_held", :(s = Set{Int}(); st = (; s = s); push!(s, 1); length(st.s) + 0.0))
c("m_dict_grows", :(d = Dict{Int,Float64}(); st = (; d = d); d[1] = 2.0; st.d[1]))
c("m_ragged_build", :(rows = Vector{Float64}[]; cur = Float64[]; for k in 1:4; push!(cur, x[k]); if x[k] > 1; push!(rows, cur); cur = Float64[]; end; end; push!(rows, cur); sum(rows[1]) + 10length(rows)))
c("m_returned_both", :(a = Float64[]; b = Float64[]; for k in 1:4; if x[k] > 0; push!(a, x[k]); else; push!(b, x[k]); end; end; t = (a, b); sum(t[1]) + 10sum(t[2])))
c("m_append_other", :(a = copy(x); b = Float64[]; append!(b, a); append!(b, a); push!(a, 1.0); sum(b) + 100length(a)))
c("m_tuple_then_new", :(v = Float64[]; push!(v, 1.0); t = (v, 1); v = Float64[]; push!(v, 5.0); sum(t[1]) + 10sum(v)))
c("m_struct_slice", :(s = (; t = copy(x), y = 2 .* x); t = s.t[2:3]; push!(t, 9.0); sum(t) + sum(s.t)))
c("m_findall", :(s = 0.0; for ix in [findall(x .> k) for k in 0:1]; push!(ix, 1); s += sum(ix); end; s))
CASES = NamedTuple[]
for (name, body) in PROGRAMS
    body = Meta.isexpr(body, :toplevel) ? Expr(:block, body.args...) : body
    println("NAMES ", name, ": ", first(report(body), 300))
    f = Symbol(:gv_, name)
    try
        @eval @traceable $f(x) = $body
        k = @eval @kernel $(Symbol(:kgv_, name))(s::Float64, x::V) = begin
            q = $f(x)
            total = s * q
        end
        src = jax_source(k; have = (:s, :x), want = :total, data = (:x,))
        push!(CASES, (; name, kernel = k, src))
    catch err
        println("VERDICT ", name, err isa JAXEmissionError ? " refused: " : " CRASH ", first(replace(sprint(showerror, err), "\n" => " "), 400))
    end
end
gots = rk_jax_evaluate_cases([(; c.src, args = (2.0, X), grad = false, prepare = true) for c in CASES])
for (c, got) in zip(CASES, gots)
    native = Base.invokelatest(prepare(c.kernel; want = :total), 2.0, X)
    right = haskey(got, :value) && isapprox(got.value, native; rtol = 1e-10)
    println("VERDICT ", c.name, right ? " right" : haskey(got, :value) ? " WRONG $(got.value) for $native" : " raises $(first(string(got), 200))")
    right || println(match(r"(?s)def prepare_data.*?return[^\n]*", c.src.text))
end
end
error("compare the verdicts with main")
