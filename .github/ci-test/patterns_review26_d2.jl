module R6D2
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable d2_nine(a) = begin a[1] = 9.0; a[2] end
@traceable d2_corner(A) = begin A[1, 1] = 9.0; A[2, 1] end
@traceable d2_first_moved(k) = begin k[1] = 2.0; 7.0 end
# a row of a matrix or a vector, filled with what a helper gives that also writes
bodies = (
    a_len_own = :(begin v = 2 .* x; v[1:length(v)] .= d2_nine(v); sum(v .* (1:4)) end),
    b_len_own = :(begin v = 2 .* x; t = d2_nine(v); v[1:length(v)] .= t; sum(v .* (1:4)) end),
    a_len_other = :(begin v, w = 2 .* x, 3 .* x; v[1:length(w)] .= d2_nine(w); sum(v .* (1:4)) + w[1] end),
    b_len_other = :(begin v, w = 2 .* x, 3 .* x; t = d2_nine(w); v[1:length(w)] .= t; sum(v .* (1:4)) + w[1] end),
    a_len_name = :(begin v, w = 2 .* x, 3 .* x; n = length(w); v[1:n] .= d2_nine(w); sum(v .* (1:4)) + w[1] end),
    a_len_sum = :(begin v, w = 2 .* x, 3 .* x; v[1:length(w)] .= sum(w) .+ d2_nine(w); sum(v .* (1:4)) + w[1] end),
    a_size = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; A[1:size(A, 1), 2] .= d2_corner(A); A[1, 2] + 10A[1, 1] end),
    b_size = :(begin A = [x[i] * j for i in 1:4, j in 1:2]; t = d2_corner(A); A[1:size(A, 1), 2] .= t; A[1, 2] + 10A[1, 1] end),
    a_div = :(begin v = 2 .* x; v[1:div(length(v), 2)] .= d2_nine(v); sum(v .* (1:4)) end),
    a_traced_index = :(begin v = 2 .* x; k = [x[1] + 0.5, 2.0]; v[round(Int, k[1]):3] .= d2_first_moved(k); v[1] + 10v[2] end),
    a_plus = :(begin v = 2 .* x; v[1:length(v)] .+= d2_nine(v); sum(v .* (1:4)) end),
    # nested functions whose closure is stored and pushed
    a_push_sum = :(begin v = copy(x); f = () -> sum(2 .* v); push!(v, f()); sum(v) end),
    a_push_dist = :(begin v = copy(x); m = q -> maximum(abs.(v .- q)); push!(v, m(1.0)); sum(v) end),
    a_push_list = :(begin v = Float64[]; push!(v, 1.0); push!(v, 2.0); f = t -> maximum(v .* t); push!(v, f(2)); sum(v) end),
    a_push_poly = :(begin v = copy(x); f = t -> sum(v .* t .^ (0:3)); push!(v, f(2.0)); sum(v) end),
    a_push_other = :(begin v = copy(x); w = copy(x); f = t -> maximum(v .* t); push!(w, f(2)); push!(v, f(3)); sum(v) + sum(w) end),
    a_push_let = :(begin v = copy(x); push!(v, (let t = 2; maximum(v .* t) end)); sum(v) end),
    a_push_block = :(begin v = copy(x); push!(v, (begin t = 2; maximum(v .* t) end)); sum(v) end),
    a_push_do = :(begin v = copy(x); push!(v, sum(map(1:2) do t; maximum(v .* t) end)); sum(v) end),
    a_push_map = :(begin v = copy(x); append!(v, map(t -> maximum(v .* t), 1:2)); sum(v) end),
    a_push_gen = :(begin v = copy(x); push!(v, sum(maximum(v .* t) for t in 1:2)); sum(v) end),
    a_push_plus = :(begin v = copy(x); f = () -> v + v; append!(v, f()); sum(v) + length(v) end),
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

runall(bodies, (:H, :D), :d2)
end

error("compare the verdicts with main")
