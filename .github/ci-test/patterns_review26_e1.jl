module R6E1
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable e1_nine(a) = begin a[1] = 9.0; a[2] end
@traceable e1_even(d, k) = k == 0 ? length(d) + 0.0 : e1_odd(d, k - 1)
@traceable e1_odd(d, k) = k == 0 ? get!(d, 7, 0.5) : e1_even(d, k - 1)
@traceable e1_three_a(d, k) = k <= 0 ? 1.0 : e1_three_b(d, k - 1) + e1_three_c(d, k - 2)
@traceable e1_three_b(d, k) = k <= 0 ? 2.0 : e1_three_c(d, k - 1) + e1_three_a(d, k - 2)
@traceable e1_three_c(d, k) = k <= 0 ? get!(d, 9, 3.0) : e1_three_a(d, k - 1)
@traceable e1_grow_a!(v, k) = k <= 0 ? 1.0 : e1_grow_b!(v, k - 1)
@traceable e1_grow_b!(v, k) = begin k <= 0 && push!(v, 4.0); k <= 0 ? 2.0 : e1_grow_a!(v, k - 1) end
@traceable e1_exch!(r) = begin r[1], r[2] = r[2], r[1]; 7.0 end
@traceable e1_exch_sum!(r) = sum([e1_exch!(r), 1.0])
@traceable e1_exch_len!(r) = begin t = sum(begin r[1] = 5 .* r[2]; [1.0, 2.0] end); t end
bodies = (
    m_even = :(begin d = Dict(k => 1.0 for k in 1:2); length(d) + e1_even(d, 3) + 10length(d) end),
    m_odd = :(begin d = Dict(k => 1.0 for k in 1:2); length(d) + e1_odd(d, 2) + 10length(d) end),
    m_both = :(begin d = Dict(k => 1.0 for k in 1:2); length(d) + e1_even(d, 2) + 10(length(d) + e1_odd(d, 2)) + 100(length(d) + e1_even(d, 1)) end),
    m_three = :(begin d = Dict(k => 1.0 for k in 1:2); length(d) + e1_three_a(d, 3) + 10length(d) end),
    m_three_b = :(begin d = Dict(k => 1.0 for k in 1:2); length(d) + e1_three_b(d, 3) + 10length(d) end),
    m_grow = :(begin v = Float64[]; push!(v, 1.0); length(v) + e1_grow_a!(v, 1) + 10length(v) end),
    m_grow_b = :(begin v = Float64[]; push!(v, 1.0); maximum(v) * e1_grow_b!(v, 2) + 10maximum(v) end),
    u_dot = :(begin v = 2 .* x; sum(v .+ sum(q for q in v[1:2]; init = e1_nine(v))) end),
    u_dot2 = :(begin v = 2 .* x; sum(v .* e1_nine(v) .+ sum(q for q in v[1:2])) end),
    u_tuple = :(begin v = 2 .* x; t = (sum(q for q in v[1:2]), e1_nine(v), sum(q for q in v[1:2])); t[1] + 10t[2] + 100t[3] end),
    u_max = :(begin v = 2 .* x; max(sum(q for q in v), e1_nine(v), sum(q for q in v)) end),
    u_vect = :(begin v = 2 .* x; sum([sum(q for q in v), e1_nine(v)]) end),
    u_zip_dot = :(begin v = 2 .* x; sum(p * q for (p, q) in zip(v .+ 1, v); init = e1_nine(v)) end),
    u_enum_zip = :(begin v = 2 .* x; sum(i * p for (i, (p, q)) in enumerate(zip(v[1:3], v)) if q > 0; init = e1_nine(v)) end),
    v_exch_sum = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += e1_exch_sum!(rows); rows[1][2] + 10rows[2][2] end),
    v_exch_len = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += e1_exch_len!(rows); rows[1][2] + 10rows[2][2] end),
    v_exch_end = :(begin rows = [2 .* x, 3 .* x]; rows[1][end] = e1_exch_sum!(rows); rows[1][4] + 10rows[2][4] end),
    v_do = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += sum(map(1:1) do i; rows[i] = 5 .* x; 7.0 end); rows[1][2] end),
    v_map = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += sum(map(i -> (rows[i] = 5 .* x; 7.0), 1:1)); rows[1][2] end),
    v_comp = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += sum([(rows[i] = 5 .* x; 7.0) for i in 1:1]); rows[1][2] end),
    v_for = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += (begin for i in 1:1; rows[i] = 5 .* x; end; 7.0 end); rows[1][2] end),
    v_iife = :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += (() -> begin rows[1] = 5 .* x; 7.0 end)(); rows[1][2] end),
    w_push_natural = :(begin v = copy(x); push!(v, (v = 2 .* v; sum(v))); length(v) + sum(v) end),
    w_push_field = :(begin o = (; v = Float64[]); push!(o.v, 1.0); push!(o.v, 2.0); sum(o.v) end),
)
# Included in a module that defines V, X, `bodies`, `forms` (subset of (:P,:H,:D)) and PRE (prefix for names)
const RTOL = eltype(X) === Float32 ? 1e-9 : 1e-11
whole(b) = b.head === :block ? b : Expr(:block, b)
host_only(body) = (parts = filter(a -> !(a isa LineNumberNode), body.args); Expr(:block, :(h0 = $(Symbol(eltype(X)))[]), :(push!(h0, 0)), parts[1:end-1]..., :(($(parts[end])) + h0[1])))
function runall(bodies, forms, pre)
    M = @__MODULE__
    cases = NamedTuple[]
    for form in forms, (n, b) in pairs(bodies)
        name = Symbol(form, :_, n); body = form === :H ? host_only(whole(b)) : whole(b)
        f = Symbol(pre, :f_, name)
        try
            Core.eval(M, :(@traceable $f(x) = $body))
            k = Core.eval(M, :(@kernel $(Symbol(:k, pre, :f_, name))(s::Float64, x::V) = begin q = $f(x); total = s * q end))
            t0 = time()
            src = jax_source(k; have = (:s, :x), want = :total, data = form === :D ? () : (:x,))
            time() - t0 > 4 && println("SLOW ", name, " ", time() - t0)
            get(ENV, "SHOWSRC", "") == String(n) && println(src)
            push!(cases, (; name, kernel = k, src, prepared = form !== :D))
        catch err
            println("VERDICT ", name, " ", err isa JAXEmissionError ? "refused: " : "CRASH ", first(replace(sprint(showerror, err), "\n" => " "), 170))
        end
    end
    for (c, got) in zip(cases, rk_jax_evaluate_cases([(; c.src, args = (2.0, copy(X)), grad = false, prepare = c.prepared) for c in cases]))
        native = try Base.invokelatest(prepare(c.kernel; want = :total), 2.0, copy(X)) catch e; println("VERDICT ", c.name, " NATIVE THROWS ", first(sprint(showerror, e), 150)); continue end
        println("VERDICT ", c.name, " ", haskey(got, :value) ? (got.value isa Number && isapprox(got.value, native; rtol = RTOL) ? "right" : "WRONG $(got.value) for $native") : "raises $(first(string(got), 260))")
    end
end

runall(bodies, (:H, :D), :e1)
end

error("compare the verdicts with main")
