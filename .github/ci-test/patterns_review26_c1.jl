module R6C1
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable c1_nine(a) = begin a[1] = 9.0; a[2] end
@traceable c1_corner(A) = begin A[1, 1] = 9.0; A[2, 1] end
@traceable c1_same(a) = a
@traceable c1_second!(r) = begin r[2] = 5 .* r[2]; 7.0 end
@traceable c1_inner!(r) = begin r[2][1] = 9.0; 7.0 end
@traceable c1_through!(r) = c1_inner!(r)
@traceable c1_h1(h, x) = begin v = copy(x); push!(v, maximum(v .* h(1))); sum(v) + length(v) end
@traceable c1_h2(h, x) = begin v = copy(x); push!(v, maximum(2 .* v .+ h(1))); sum(v) + length(v) end
@traceable c1_h3(h, x) = begin v = copy(x); push!(v, sum(v .* v) * h(1)); sum(v) + length(v) end
@traceable c1_h4(h, x) = begin v = copy(x); append!(v, v .* h(2)); sum(v) + length(v) end
@traceable c1_h5(h, x) = begin v = copy(x); append!(v, [h(1), maximum(v .* h(2))]); sum(v) + length(v) end
@traceable c1_h6(h, x) = begin v = copy(x); push!(v, h(maximum(v .* 2))); sum(v) + length(v) end
@traceable c1_h7(h, x) = begin v = copy(x); push!(v, (v .* h(2))[1]); sum(v) + length(v) end
@traceable c1_h8(h, x) = begin v = [q for q in x]; f = t -> maximum(v .* h(t)); push!(v, f(1)); sum(v) + length(v) end
@traceable c1_h9(h, x) = begin v = copy(x); f = t -> maximum(v .* h(t)); for i in 1:2; push!(v, f(i)); end; sum(v) + length(v) end
@traceable c1_h10(h, x) = begin v = copy(x); f = t -> maximum(v .* h(t)); if x[1] > 0; push!(v, f(2)); end; sum(v) + length(v) end
@traceable c1_h11(h, x) = begin v = 2 .* x; f = t -> v .* h(t); append!(v, f(2)); sum(v) + length(v) end
bodies = Any[
    [Symbol(:h, i) => :($(Symbol(:c1_h, i))(t -> 2t, x)) for i in 1:11]...,
    # the same without a function that is not seen
    :n1 => :(begin v = copy(x); push!(v, maximum(v .* 2)); sum(v) + length(v) end),
    :n2 => :(begin v = copy(x); append!(v, v .* 2); sum(v) + length(v) end),
    :n3 => :(begin v = copy(x); f = t -> maximum(v .* t); push!(v, f(2)); sum(v) + length(v) end),
    :n4 => :(begin v = copy(x); f = t -> maximum(v .* (2t)); push!(v, f(1)); sum(v) + length(v) end),
    :n5 => :(begin v = copy(x); f(t) = maximum(v .* (2t)); push!(v, f(1)); sum(v) + length(v) end),
    :n6 => :(begin v = copy(x); f = t -> v .* 2; append!(v, f(1)); sum(v) + length(v) end),
    # what the pass refuses now, and the order that the parent's pass gives, by hand
    :a_through => :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += c1_through!(rows); rows[1][2] + 10rows[2][1] end),
    :b_through => :(begin rows = [2 .* x, 3 .* x]; old = rows[1][2]; rows[1][2] = old + c1_through!(rows); rows[1][2] + 10rows[2][1] end),
    :a_second => :(begin rows = [2 .* x, 3 .* x]; rows[1][2] += c1_second!(rows); rows[1][2] + 10rows[2][2] end),
    :b_second => :(begin rows = [2 .* x, 3 .* x]; old = rows[1][2]; rows[1][2] = old + c1_second!(rows); rows[1][2] + 10rows[2][2] end),
    :a_other => :(begin rows = [2 .* x, 3 .* x]; i = 2; rows[1][2] += (begin rows[i] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][1] end),
    :b_other => :(begin rows = [2 .* x, 3 .* x]; i = 2; old = rows[1][2]; rows[1][2] = old + (begin rows[i] = 5 .* x; 7.0 end); rows[1][2] + 10rows[2][1] end),
    :a_end_through => :(begin rows = [2 .* x, 3 .* x]; rows[1][end] = c1_through!(rows); rows[1][4] + 10rows[2][1] end),
    :b_end_through => :(begin rows = [2 .* x, 3 .* x]; t = c1_through!(rows); rows[1][end] = t; rows[1][4] + 10rows[2][1] end),
    :c_end_through => :(begin rows = [2 .* x, 3 .* x]; rows[1][4] = c1_through!(rows); rows[1][4] + 10rows[2][1] end),
    :a_end_other => :(begin rows = [2 .* x, 3 .* x]; i = 2; rows[1][end] = (begin rows[i] = 5 .* x; 7.0 end); rows[1][4] + 10rows[2][1] end),
    :c_end_other => :(begin rows = [2 .* x, 3 .* x]; i = 2; rows[1][4] = (begin rows[i] = 5 .* x; 7.0 end); rows[1][4] + 10rows[2][1] end),
    :a_ternary => :(begin v = 2 .* x; sum(q for q in (x[1] > 0 ? v : x); init = c1_nine(v)) end),
    :b_ternary => :(begin v = 2 .* x; s = c1_nine(v); s + sum(q for q in (x[1] > 0 ? v : x)) end),
    :a_vec => :(begin A = [x[i] * j for i in 1:4, j in 1:2]; sum(q for q in vec(A); init = c1_corner(A)) end),
    :b_vec => :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = c1_corner(A); s + sum(q for q in vec(A)) end),
    :a_reshape => :(begin v = 2 .* x; sum(q for q in reshape(v, 2, 2); init = c1_nine(v)) end),
    :b_reshape => :(begin v = 2 .* x; s = c1_nine(v); s + sum(q for q in reshape(v, 2, 2)) end),
    :a_same => :(begin v = 2 .* x; sum(q for q in c1_same(v); init = c1_nine(v)) end),
    :b_same => :(begin v = 2 .* x; s = c1_nine(v); s + sum(q for q in c1_same(v)) end),
    :a_tuple_rows => :(begin v = 2 .* x; sum(sum(q) for q in (v, x); init = c1_nine(v)) end),
    :b_tuple_rows => :(begin v = 2 .* x; s = c1_nine(v); s + sum(sum(q) for q in (v, x)) end),
    :a_vect_rows => :(begin v = 2 .* x; sum(sum(q) for q in [v, x]; init = c1_nine(v)) end),
    :b_vect_rows => :(begin v = 2 .* x; s = c1_nine(v); s + sum(sum(q) for q in [v, x]) end),
    :a_float => :(begin v = 2 .* x; sum(q for q in float(v); init = c1_nine(v)) end),
    :b_float => :(begin v = 2 .* x; s = c1_nine(v); s + sum(q for q in float(v)) end),
    :a_eachrow => :(begin A = [x[i] * j for i in 1:4, j in 1:2]; sum(sum(r) for r in eachrow(A); init = c1_corner(A)) end),
    :b_eachrow => :(begin A = [x[i] * j for i in 1:4, j in 1:2]; s = c1_corner(A); s + sum(sum(r) for r in eachrow(A)) end),
    # push! into a vector that its value replaces; the older order by hand
    :a_push => :(begin v = copy(x); push!(v, (begin v = [1.0]; 2.0 end)); sum(v) + 10length(v) end),
    :b_push => :(begin v = copy(x); old = v; push!(old, (begin v = [1.0]; 2.0 end)); sum(v) + 10length(v) end),
    :a_captured => :(begin rows = [2 .* x, 3 .* x]; sw() = begin rows[1] = 5 .* x; 7.0 end; rows[1][2] += sw(); rows[1][2] end),
    :a_captured_end => :(begin rows = [2 .* x, 3 .* x]; sw() = begin rows[1] = 5 .* x; 7.0 end; rows[1][end] = sw(); rows[1][4] end),
]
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

bodies = (; bodies...)
runall(bodies, (:H, :P), :c1)
end

error("compare the verdicts with main")
