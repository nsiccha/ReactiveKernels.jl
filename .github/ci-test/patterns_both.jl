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
    viewed = :(B = zeros(2, 2); B .= reshape(x, 2, 2); t = viewed(B); B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    views_macro = :(B = zeros(2, 2); B .= reshape(x, 2, 2); t = views_macro(B); B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    either = :(B = zeros(2, 2); B .= reshape(x, 2, 2); t = either(B); B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    slice_of_view = :(B = zeros(2, 2); B .= reshape(x, 2, 2); t = slice_of_view(B); B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    view_of_slice = :(B = zeros(2, 2); B .= reshape(x, 2, 2); t = view_of_slice(B); B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    first_two = :(rows = [copy(x), 2 .* x, 3 .* x]; t = first_two(rows); rows[1][1] = 50.0; t[1][1] + 10rows[1][1]),
    first_two_back = :(rows = [copy(x), 2 .* x, 3 .* x]; t = first_two(rows); t[1][1] = 50.0; t[1][1] + 10rows[1][1]),
    first_two_replaced = :(rows = [copy(x), 2 .* x, 3 .* x]; t = first_two(rows); rows[1] = 4 .* x; t[1][1] + 10rows[1][1]),
    row_of_slice = :(rows = [copy(x), 2 .* x, 3 .* x]; t = row_of_slice(rows); t[1] = 50.0; t[1] + 10rows[1][1]),
    row_of_slice_back = :(rows = [copy(x), 2 .* x, 3 .* x]; t = row_of_slice(rows); rows[1][1] = 50.0; t[1] + 10rows[1][1]),
    named_row = :(rows = [copy(x), 2 .* x, 3 .* x]; t = named_row(rows); rows[1][1] = 50.0; t[1] + 10rows[1][1]),
    named_row_back = :(rows = [copy(x), 2 .* x, 3 .* x]; t = named_row(rows); t[1] = 50.0; t[1] + 10rows[1][1]),
    held_column = :(B = zeros(2, 2); B .= reshape(x, 2, 2); st = (; m = B); t = held_column(st); B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    held_pair = :(B = zeros(2, 2); B .= reshape(x, 2, 2); p = held_pair(B); B[1, 1] = 50.0; p.a[1] + 10p.b[1, 1]),
    twice_removed = :(B = zeros(2, 2); B .= reshape(x, 2, 2); t = twice_removed(B); B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    twice_removed_b = :(B = zeros(2, 2); B .= reshape(x, 2, 2); t = twice_removed_b(B); B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    passed_on = :(B = zeros(2, 2); B .= reshape(x, 2, 2); t = passed_on(B); B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    renamed = :(B = zeros(2, 2); B .= reshape(x, 2, 2); t = renamed(B); B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    rebound = :(B = zeros(2, 2); B .= reshape(x, 2, 2); t = rebound(B); B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    result_written = :(B = zeros(2, 2); B .= reshape(x, 2, 2); t = renamed(B); t[1] = 50.0; t[1] + 10B[1, 1]),
    row_named_later = :(r = copy(x); rows = [r, 2 .* x]; q = rows[1]; rows[1][1] = 50.0; q[1] + 10rows[1][1]),
    filled_rows = :(rows = [zeros(2) for k in 1:2]; r = rows[1]; rows[1][1] = 50.0; r[1] + 10rows[2][1] + x[1]),
    record_slice = :(B = zeros(2, 2); B .= reshape(x, 2, 2); st = (; m = B); t = st.m[:, 1]; B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    tuple_slice = :(B = zeros(2, 2); B .= reshape(x, 2, 2); st = (B, 1.0); t = st[1][:, 1]; B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    tuple_named = :(begin B = zeros(2, 2); B .= reshape(x, 2, 2); (C, k) = (B, 1.0); t = C[:, 1]; B[1, 1] = 50.0; t[1] + 10B[1, 1] end),
    nested_record = :(B = zeros(2, 2); B .= reshape(x, 2, 2); st = (; m = B); s2 = (; inner = st); t = first_entry(s2.inner); B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    record_shared = :(B = zeros(2, 2); B .= reshape(x, 2, 2); st = (; m = B); B[1, 1] = 50.0; st.m[1, 1] + 10B[1, 1]),
    list_slice = :(B = zeros(2, 2); B .= reshape(x, 2, 2); Bs = [B, 2 .* B]; t = Bs[1][:, 1]; B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    closure_record = :(B = zeros(2, 2); B .= reshape(x, 2, 2); st = (; m = B); f = j -> st.m[:, j]; t = f(1); B[1, 1] = 50.0; t[1] + 10B[1, 1]),
    row_by_helper = :(r = copy(x); rows = [r, 2 .* x]; zero_first!(rows); r[1] + 10rows[1][1]),
    twice_by_helper = :(r = copy(x); rows = [r, r]; zero_first!(rows); rows[2][1]),
    alone_by_helper = :(r = copy(x); rows = [r, 2 .* x]; zero_first!(rows); rows[1][1] + rows[2][1]),
    loop_row = :(r = copy(x); rows = [r, 2 .* x]; for k in 1:2; rows[k][1] = 50.0; end; r[1] + 10rows[2][1]),
    rows_of_own = :(rows = [copy(x), 2 .* x]; t = rows[1]; t2 = rows[2]; rows[1][1] = 50.0; t2[1] + 10rows[1][1]),
    loop_slice = :(rows = [copy(x), 2 .* x]; s = 0.0; for r in rows; t = r[1:2]; r[1] = 50.0; s += t[1] + 10r[1]; end; s),
    loop_slice_rows = :(rows = [copy(x), 2 .* x]; s = 0.0; for r in rows; t = r[1:2]; rows[1][1] = 50.0; rows[2][1] = 60.0; s += t[1] + 10r[1]; end; s),
    loop_columns = :(B = zeros(2, 2); B .= reshape(x, 2, 2); s = 0.0; for c in eachcol(B); t = c[1:2]; B[1, 1] += 50.0; s += t[1] + 10c[1]; end; s),
    comprehension_rows = :(B = zeros(2, 2); B .= reshape(x, 2, 2); cs = [B[:, j] for j in 1:2]; B[1, 1] = 50.0; cs[1][1] + 10B[1, 1]),
    comprehension_views = :(B = zeros(2, 2); B .= reshape(x, 2, 2); cs = [view(B, :, j) for j in 1:2]; B[1, 1] = 50.0; cs[1][1] + 10B[1, 1]),
    row_put = :(rows = [zeros(4) for k in 1:2]; r = copy(x); rows[1] = r; rows[1][1] = 50.0; r[1] + 10rows[2][1]),
)
const CASES = NamedTuple[]
for (name, body) in pairs(bodies), data in ((:x,), ())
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
        push!(CASES, c); println("ADV ", c.name, " translated")
    catch err
        err isa JAXEmissionError || rethrow()
        println("ADV ", c.name, " refused: ", match(r"`[^`]*` writes into[^.]*|.{0,200}$"s, err.message).match)
    end
end
@testset "a translated case gives Julia's number" begin rk_jax_test_cases(CASES) end
end
error("compare the verdicts with main")
