module Adversarial
# Helpers that hand back a view, a row or a slice of rows. A module must give Julia's
# number, or `jax_source` must refuse: never another number.
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}
const X = [0.5, 1.5, -0.25, 2.0]
@traceable viewed(B) = view(B, :, 1)
@traceable views_macro(B) = @views B[:, 1]
@traceable either(B) = B[1, 1] > 0 ? B[:, 1] : view(B, :, 1)
@traceable slice_of_view(B) = begin v = view(B, :, 1); v[1:2] end
@traceable view_of_slice(B) = begin c = B[:, 1]; view(c, 1:2) end
@traceable first_two(rows) = rows[1:2]
@traceable row_of_slice(rows) = rows[1:2][1]
@traceable named_row(rows) = begin s = rows[1:2]; s[1] end
@traceable held_column(st) = st.m[:, 1]
@traceable held_pair(B) = (; a = B[:, 1], b = B)
@traceable twice_removed(B) = held_pair(B).a
@traceable twice_removed_b(B) = held_pair(B).b
@traceable passed_on(B) = view_of_slice(B)
@traceable renamed(B) = begin C = B; D = C; D[:, 1] end
@traceable rebound(B) = begin C = B[:, 1]; C = B; C end
@traceable zero_first!(rows) = begin rows[1][1] = 50.0; nothing end
@traceable first_entry(st) = st.m[1:1, 1]
mat(x) = :(reshape($x, 2, 2) .* 1)
bodies = (
    put_after_store_eq = :(rows = [copy(x), 2 .* x]; rows[1][1] = 1.0; r = copy(x); rows[2] = r; rows[2][1] = 50.0; r[1] + 10rows[2][1]),
    put_after_store_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); rows[1][1] = 1.0; r = copy(x); rows[2] = r; rows[2][1] = 50.0; r[1] + 10rows[2][1]),
    put_bound_before_eq = :(rows = [copy(x), 2 .* x]; r = copy(x); rows[1][1] = 1.0; rows[2] = r; rows[2][1] = 50.0; r[1] + 10rows[2][1]),
    put_bound_before_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); r = copy(x); rows[1][1] = 1.0; rows[2] = r; rows[2][1] = 50.0; r[1] + 10rows[2][1]),
    push_after_store_eq = :(rows = [copy(x), 2 .* x]; rows[1][1] = 1.0; r = copy(x); push!(rows, r); rows[3][1] = 50.0; r[1] + 10rows[3][1]),
    push_after_store_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); rows[1][1] = 1.0; r = copy(x); push!(rows, r); rows[3][1] = 50.0; r[1] + 10rows[3][1]),
    push_by_name_eq = :(rows = [copy(x), 2 .* x]; r = copy(x); push!(rows, r); r[1] = 50.0; r[1] + 10rows[3][1]),
    push_by_name_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); r = copy(x); push!(rows, r); r[1] = 50.0; r[1] + 10rows[3][1]),
    store_by_name_eq = :(rows = [copy(x), 2 .* x]; rows[1][1] = 1.0; r = copy(x); rows[2] = r; r[1] = 50.0; r[1] + 10rows[2][1]),
    store_by_name_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); rows[1][1] = 1.0; r = copy(x); rows[2] = r; r[1] = 50.0; r[1] + 10rows[2][1]),
    store_by_name_first_eq = :(rows = [copy(x), 2 .* x]; r = copy(x); rows[2] = r; r[1] = 50.0; r[1] + 10rows[2][1]),
    store_by_name_first_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); r = copy(x); rows[2] = r; r[1] = 50.0; r[1] + 10rows[2][1]),
    other_row_then_name_eq = :(rows = [copy(x), 2 .* x]; r = copy(x); rows[1] = r; rows[2][1] = 1.0; r[1] = 50.0; r[2] + 10rows[1][1]),
    other_row_then_name_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); r = copy(x); rows[1] = r; rows[2][1] = 1.0; r[1] = 50.0; r[2] + 10rows[1][1]),
    taken_eq = :(rows = [copy(x), 2 .* x]; rows[1][1] = 1.0; r = rows[1]; rows[1][1] = 50.0; r[1] + 10rows[1][1]),
    taken_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); rows[1][1] = 1.0; r = rows[1]; rows[1][1] = 50.0; r[1] + 10rows[1][1]),
    taken_by_name_eq = :(rows = [copy(x), 2 .* x]; r = rows[1]; r[1] = 50.0; r[2] + 10rows[1][1]),
    taken_by_name_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); r = rows[1]; r[1] = 50.0; r[2] + 10rows[1][1]),
    taken_and_put_eq = :(rows = [copy(x), 2 .* x]; rows[1][1] = 1.0; rows[2] = rows[1]; rows[1][1] = 50.0; rows[2][1] + 10rows[1][1]),
    taken_and_put_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); rows[1][1] = 1.0; rows[2] = rows[1]; rows[1][1] = 50.0; rows[2][1] + 10rows[1][1]),
    second_list_eq = :(rows = [copy(x), 2 .* x]; rows[1][1] = 1.0; other = [rows[1], rows[2]]; rows[1][1] = 50.0; other[1][1] + 10rows[1][1]),
    second_list_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); rows[1][1] = 1.0; other = [rows[1], rows[2]]; rows[1][1] = 50.0; other[1][1] + 10rows[1][1]),
    second_list_copy_eq = :(rows = [copy(x), 2 .* x]; rows[1][1] = 1.0; other = copy(rows); rows[1][1] = 50.0; other[1][1] + 10rows[1][1]),
    second_list_copy_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); rows[1][1] = 1.0; other = copy(rows); rows[1][1] = 50.0; other[1][1] + 10rows[1][1]),
    second_list_slice_eq = :(rows = [copy(x), 2 .* x]; rows[1][1] = 1.0; other = rows[1:2]; rows[1][1] = 50.0; other[1][1] + 10rows[1][1]),
    second_list_slice_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); rows[1][1] = 1.0; other = rows[1:2]; rows[1][1] = 50.0; other[1][1] + 10rows[1][1]),
    second_list_each_eq = :(rows = [copy(x), 2 .* x]; rows[1][1] = 1.0; other = [r for r in rows]; rows[1][1] = 50.0; other[1][1] + 10rows[1][1]),
    second_list_each_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); rows[1][1] = 1.0; other = [r for r in rows]; rows[1][1] = 50.0; other[1][1] + 10rows[1][1]),
    same_list_eq = :(rows = [copy(x), 2 .* x]; other = rows; rows[1][1] = 1.0; rows[1][1] = 50.0; other[1][1] + 10rows[1][1]),
    same_list_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); other = rows; rows[1][1] = 1.0; rows[1][1] = 50.0; other[1][1] + 10rows[1][1]),
    loop_put_eq = :(rows = [copy(x), 2 .* x]; for k in 1:2; r = zeros(4); rows[k] = r; r[1] = 50.0 + k; end; rows[1][1] + 10rows[2][1]),
    loop_put_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); for k in 1:2; r = zeros(4); rows[k] = r; r[1] = 50.0 + k; end; rows[1][1] + 10rows[2][1]),
    loop_put_after_eq = :(rows = [copy(x), 2 .* x]; r = copy(x); s = 0.0; for k in 1:2; rows[1][1] = 50.0 + k; s += r[1]; rows[1] = r; end; s + rows[1][1]),
    loop_put_after_rg = :(rows = Vector{Float64}[]; push!(rows, copy(x)); push!(rows, x[1:2]); r = copy(x); s = 0.0; for k in 1:2; rows[1][1] = 50.0 + k; s += r[1]; rows[1] = r; end; s + rows[1][1]),
    put_after_store_new = :(rows = [zeros(4) for k in 1:2]; rows[1][1] = 1.0; r = copy(x); rows[2] = r; rows[2][1] = 50.0; r[1] + 10rows[2][1]),
    put_bound_before_new = :(rows = [zeros(4) for k in 1:2]; r = copy(x); rows[1][1] = 1.0; rows[2] = r; rows[2][1] = 50.0; r[1] + 10rows[2][1]),
    push_after_store_new = :(rows = [zeros(4) for k in 1:2]; rows[1][1] = 1.0; r = copy(x); push!(rows, r); rows[3][1] = 50.0; r[1] + 10rows[3][1]),
    push_by_name_new = :(rows = [zeros(4) for k in 1:2]; r = copy(x); push!(rows, r); r[1] = 50.0; r[1] + 10rows[3][1]),
    store_by_name_new = :(rows = [zeros(4) for k in 1:2]; rows[1][1] = 1.0; r = copy(x); rows[2] = r; r[1] = 50.0; r[1] + 10rows[2][1]),
    store_by_name_first_new = :(rows = [zeros(4) for k in 1:2]; r = copy(x); rows[2] = r; r[1] = 50.0; r[1] + 10rows[2][1]),
    other_row_then_name_new = :(rows = [zeros(4) for k in 1:2]; r = copy(x); rows[1] = r; rows[2][1] = 1.0; r[1] = 50.0; r[2] + 10rows[1][1]),
    taken_new = :(rows = [zeros(4) for k in 1:2]; rows[1][1] = 1.0; r = rows[1]; rows[1][1] = 50.0; r[1] + 10rows[1][1]),
    taken_by_name_new = :(rows = [zeros(4) for k in 1:2]; r = rows[1]; r[1] = 50.0; r[2] + 10rows[1][1]),
    taken_and_put_new = :(rows = [zeros(4) for k in 1:2]; rows[1][1] = 1.0; rows[2] = rows[1]; rows[1][1] = 50.0; rows[2][1] + 10rows[1][1]),
    second_list_new = :(rows = [zeros(4) for k in 1:2]; rows[1][1] = 1.0; other = [rows[1], rows[2]]; rows[1][1] = 50.0; other[1][1] + 10rows[1][1]),
    second_list_copy_new = :(rows = [zeros(4) for k in 1:2]; rows[1][1] = 1.0; other = copy(rows); rows[1][1] = 50.0; other[1][1] + 10rows[1][1]),
    second_list_slice_new = :(rows = [zeros(4) for k in 1:2]; rows[1][1] = 1.0; other = rows[1:2]; rows[1][1] = 50.0; other[1][1] + 10rows[1][1]),
    second_list_each_new = :(rows = [zeros(4) for k in 1:2]; rows[1][1] = 1.0; other = [r for r in rows]; rows[1][1] = 50.0; other[1][1] + 10rows[1][1]),
    same_list_new = :(rows = [zeros(4) for k in 1:2]; other = rows; rows[1][1] = 1.0; rows[1][1] = 50.0; other[1][1] + 10rows[1][1]),
    loop_put_new = :(rows = [zeros(4) for k in 1:2]; for k in 1:2; r = zeros(4); rows[k] = r; r[1] = 50.0 + k; end; rows[1][1] + 10rows[2][1]),
    loop_put_after_new = :(rows = [zeros(4) for k in 1:2]; r = copy(x); s = 0.0; for k in 1:2; rows[1][1] = 50.0 + k; s += r[1]; rows[1] = r; end; s + rows[1][1]),
    literal_name_eq = :(r = copy(x); rows = [r, 2 .* x]; r[1] = 50.0; r[2] + 10rows[1][1]),
    grown = :(rows = Vector{Float64}[]; for k in 1:2; r = zeros(k + 1); push!(rows, r); r[1] = 50.0 + k; end; rows[1][1] + 10rows[2][1]),
    grown_nested = :(rows = Vector{Float64}[]; for k in 1:2; r = zeros(k + 1); push!(rows, r); rows[k][1] = 50.0 + k; end; rows[1][1] + 10rows[2][1]),
    zeros_put_rg = :(rows = [zeros(k + 1) for k in 1:2]; for k in 1:2; r = zeros(k + 1); rows[k] = r; r[1] = 50.0 + k; end; rows[1][1] + 10rows[2][1]),
    closure_eq = :(rows = [zeros(4) for k in 1:2]; r = copy(x); rows[1] = r; g = () -> rows[1][1]; r[1] = 50.0; g() + 10r[2]),
    helper_put = :(rows = [zeros(4) for k in 1:2]; r = copy(x); rows[1] = r; zero_first!(rows); r[1]),
    helper_put_stack = :(rows = [copy(x), 2 .* x]; r = copy(x); rows[1] = r; zero_first!(rows); r[1]),
    branch_put = :(rows = [zeros(4) for k in 1:2]; r = copy(x); if x[1] > 0; rows[1] = r; end; r[1] = 50.0; rows[1][1] + 10r[2]),
    branch_put_stack = :(rows = [copy(x), 2 .* x]; r = copy(x); if x[1] > 0; rows[1] = r; end; r[1] = 50.0; rows[1][1] + 10r[2]),
    read_only = :(rows = [copy(x), 2 .* x]; r = copy(x); rows[1] = r; q = rows[2]; r[1] + 10rows[1][1] + q[1]),
    grow_then_read = :(rows = Vector{Float64}[]; r = copy(x); push!(rows, r); push!(rows, 2 .* x); s = r[1]; rows[2][1] = 50.0; s + rows[2][1] + r[2]),
    grow_loop_read = :(rows = Vector{Float64}[]; s = 0.0; for k in 1:3; r = zeros(k + 1); push!(rows, r); rows[k][1] = 50.0 + k; s += r[1]; end; s + rows[1][1]),
    appended = :(rows = Vector{Float64}[]; more = [copy(x), 2 .* x]; append!(rows, more); more[1][1] = 50.0; rows[1][1] + 10more[1][1]),
    filled = :(rows = fill(copy(x), 2); rows[1][1] = 50.0; rows[2][1] + 10rows[1][1]),
)
const CASES = NamedTuple[]
for (name, body) in pairs(bodies), data in ((:x,),)
    f = Symbol(:f_, name)
    block = Meta.isexpr(body, :toplevel) ? Expr(:block, body.args...) : body
    @eval @traceable $f(x) = $block
    k = @eval @kernel $(Symbol(:k_, name))(s::Float64, x::V) = begin
        q = $f(x)
        total = s * q
    end
    c = (; name = string(name, isempty(data) ? "_device" : "_host"), kernel = k, args = (2.0, X), have = (:s, :x), data, want = :total, grad = false)
    try
        isempty(data) ? jax_source(k; c.have, c.want) : jax_source(k; c.have, c.want, data)
        push!(CASES, c); 
    catch err
        err isa JAXEmissionError || (println("ADV ", c.name, " crashed: ", first(sprint(showerror, err), 200)); continue)
        println("VERDICT ", c.name, " refused: ", match(r"`[^`]*` writes into[^.]*|.{0,200}$"s, err.message).match)
    end
end
srcs = [jax_source(c.kernel; c.have, c.want, c.data) for c in CASES]
gots = rk_jax_evaluate_cases([(; src, c.args, grad = false, prepare = true) for (src, c) in zip(srcs, CASES)])
for (c, got) in zip(CASES, gots)
    native = prepare(c.kernel; want = c.want, type_stability_level = :rk)(c.args...)
    println("VERDICT ", c.name, haskey(got, :value) ? (isapprox(got.value, native; rtol = 1e-10) ? " right" : " WRONG") : " raises")
end
end
error("compare the verdicts with main")
