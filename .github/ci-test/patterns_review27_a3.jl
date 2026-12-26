module R7A3
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
# several methods with the same argument names
@traceable r7c_two!(r, i::Int64, a) = 7.0
@traceable r7c_two!(r, i::Float64, a) = begin r[1] = a; 7.0 end
@traceable r7c_twoB!(r, i::Float64, a) = begin r[1] = a; 7.0 end
@traceable r7c_twoB!(r, i::Int64, a) = 7.0
@traceable r7c_tuple!(q, a) = begin t = (q, 1); t[1][1] = a; 7.0 end
@traceable r7c_record!(q, a) = begin t = (; q); t.q[1] = a; 7.0 end
@traceable r7c_ternary!(q, a, c) = begin t = c > 0 ? q : [a, a]; t[1] = a; 7.0 end
@traceable r7c_let!(q, a) = begin let t = q; t[1] = a; end; 7.0 end
@traceable r7c_for!(q, a) = begin for t in (q,); t[1] = a; end; 7.0 end
@traceable r7c_identity!(q, a) = begin t = identity(q); t[1] = a; 7.0 end
@traceable r7c_split!(q, a) = begin t, n = q, 1; t[1] = a; 7.0 end
@traceable r7c_view!(q, a) = begin t = view(q, 1:1); t[1] = a; 7.0 end
@traceable r7c_set!(q, a) = begin setindex!(q, a, 1); 7.0 end
@traceable r7c_same(q) = q
@traceable r7c_through_same!(q, a) = begin t = r7c_same(q); t[1] = a; 7.0 end
@traceable r7c_direct_same!(q, a) = begin r7c_same(q)[1] = a; 7.0 end
@traceable r7c_push!(q, a) = begin pop!(q); pop!(q); push!(q, a); push!(q, 2 .* a); 7.0 end
@traceable r7c_closure!(q, a) = begin put = () -> begin q[1] = a; 7.0 end; put() end
@traceable r7c_given!(h, q, a) = h(q, a)
@traceable r7c_shadow!(q, a) = begin q[2] = a; for q in 1:2; q + 1; end; 7.0 end
@traceable r7c_renamed!(q, a) = begin q = [a, a]; q[1] = 2 .* a; 7.0 end
@traceable r7c_reads(q, i) = begin s = 0.0; for r in q; s += r[i]; end; s end
@traceable r7c_default!(q, a, i = 1) = begin q[i] = a; 7.0 end
@traceable r7c_kwindex!(q, a; i = 1) = begin q[i] = a; 7.0 end
@traceable r7c_vararg!(qs...) = begin qs[1][1] = qs[2]; 7.0 end
@traceable r7c_in_index!(q, a) = begin (q[1] = a)[1] + 1.0 end
@traceable r7c_value(q) = begin z = copy(q); z[1] = [1.0]; 7.0 end
const R7ROW = :(rows = [2 .* x, 3 .* x])
two(call, i = 1) = :(begin rows = [2 .* x, 3 .* x]; rows[$i][2] += $call; rows[1][2] + 10rows[2][2] end)
dot(call, i = 1) = :(begin rows = [2 .* x, 3 .* x]; rows[$i][1:2] .= $call; rows[1][2] + 10rows[2][2] end)
fin(call, i = 1) = :(begin rows = [2 .* x, 3 .* x]; rows[$i][end] = $call; rows[1][4] + 10rows[2][4] end)
bodies = (
    methods = two(:(r7c_two!(rows, 1.0, 5 .* x))), methodsB = two(:(r7c_twoB!(rows, 1.0, 5 .* x))),
    methods_harmless = two(:(r7c_two!(rows, 1, 5 .* x))),
    methods_dot = dot(:(r7c_two!(rows, 1.0, 5 .* x))), methods_end = fin(:(r7c_two!(rows, 1.0, 5 .* x))),
    tuple = two(:(r7c_tuple!(rows, 5 .* x))), record = two(:(r7c_record!(rows, 5 .* x))), ternary = two(:(r7c_ternary!(rows, 5 .* x, x[1]))),
    letb = two(:(r7c_let!(rows, 5 .* x))), forb = two(:(r7c_for!(rows, 5 .* x))), identityb = two(:(r7c_identity!(rows, 5 .* x))),
    split = two(:(r7c_split!(rows, 5 .* x))), view = two(:(r7c_view!(rows, 5 .* x))), set = two(:(r7c_set!(rows, 5 .* x))),
    same = two(:(r7c_through_same!(rows, 5 .* x))), direct = two(:(r7c_direct_same!(rows, 5 .* x))), pushes = two(:(r7c_push!(rows, 5 .* x))),
    closure = two(:(r7c_closure!(rows, 5 .* x))), given = two(:(r7c_given!(r7c_two!, rows, 1.0))), given2 = two(:(r7c_given!((q, a) -> begin q[1] = a; 7.0 end, rows, 5 .* x))),
    given3 = two(:(r7c_given!(r7c_let!, rows, 5 .* x))),
    shadow = two(:(r7c_shadow!(rows, 5 .* x)), 2), renamed = two(:(r7c_renamed!(rows, 5 .* x))), reads = two(:(r7c_reads(rows, 1))),
    default = two(:(r7c_default!(rows, 5 .* x))), default2 = two(:(r7c_default!(rows, 5 .* x, 2)), 2), kwindex = two(:(r7c_kwindex!(rows, 5 .* x))), kwindex2 = two(:(r7c_kwindex!(rows, 5 .* x; i = 2)), 2),
    vararg = two(:(r7c_vararg!(rows, 5 .* x))), in_index = two(:(r7c_in_index!(rows, 5 .* x))), value = two(:(r7c_value(rows))),
    dotted_ref = two(:(sum(r7c_two!.(Ref(rows), 1.0, Ref(5 .* x))))), dotted_default = two(:(sum(r7c_default!.(Ref(rows), Ref(5 .* x), 1:1)))),
    mapped = two(:(sum(map(q -> r7c_let!(q, 5 .* x), (rows,))))), mapped_i = two(:(sum(map(i -> r7c_default!(rows, 5 .* x, i), 1:1)))),
    reduced = two(:(sum(i -> begin rows[i] = 5 .* x; 7.0 end, 1:1))), ntup = two(:(sum(ntuple(i -> begin rows[i] = 5 .* x; 7.0 end, 1)))),
    whilel = two(:(begin i = 0; while i < 1; i += 1; rows[i] = 5 .* x; end; 7.0 end)),
    ifl = two(:(begin if x[1] > 0; rows[1] = 5 .* x; end; 7.0 end)), andl = two(:(begin x[1] > 0 && (rows[1] = 5 .* x); 7.0 end)),
    otherrow_if = two(:(begin if x[1] > 0; rows[2] = 5 .* x; end; 7.0 end)),
    nested_target = two(:(begin ((rows[1], k), l) = ((5 .* x, 1), 2); 7.0 end)),
    swap_inline = two(:(begin rows[1], rows[2] = rows[2], rows[1]; 7.0 end)),
    typed = two(:(begin rows[1]::V = 5 .* x; 7.0 end)),
    reads_only = :(begin rows = [2 .* x, 3 .* x]; for i in 1:2, j in 1:4; rows[i][j] += r7c_reads(rows, j); end; rows[1][2] + 10rows[2][2] end),
    reads_dot = :(begin rows = [2 .* x, 3 .* x]; for i in 1:2; rows[i][2:3] .= r7c_reads(rows, i); end; rows[1][2] + 10rows[2][2] end),
    cumulative = :(begin rows = [zeros(4) for _ in 1:3]; rows[1] .= x; for i in 2:3; rows[i] .= rows[i-1] .+ sum(rows[i-1]); end; sum(rows[3]) end),
    log_store = :(begin rows = [2 .* x, 3 .* x]; n = Ref(0); tick() = begin n[] += 1; n[] end; rows[1][2] += tick(); rows[1][2] + n[] end),
    scratch = :(begin rows = [2 .* x, 3 .* x]; buf = zeros(4); fillb!(a) = begin buf .= a; sum(buf) end; rows[1][2] += fillb!(x); rows[1][2] + buf[1] end),
    scratch_row = :(begin rows = [2 .* x, 3 .* x]; fillb!(a) = begin rows[2] .= a; sum(rows[2]) end; rows[1][2] += fillb!(x); rows[1][2] + 10rows[2][1] end),
    scratch_row2 = :(begin rows = [2 .* x, 3 .* x]; rows[1] .+= (begin rows[2] .= x; sum(rows[2]) end); rows[1][2] + 10rows[2][1] end),
    scratch_same = :(begin rows = [2 .* x, 3 .* x]; rows[1] .+= (begin rows[1] .= x; sum(rows[1]) end); rows[1][2] + 10rows[2][1] end),
    scratch_same_i = :(begin rows = [2 .* x, 3 .* x]; for i in 1:2; rows[i][1:2] .= (begin rows[i][3] = 9.0; sum(rows[i]) end); end; rows[1][2] + 10rows[2][1] end),
    index_shadow = :(begin rows = [2 .* x, 3 .* x]; put!(q, i) = begin q[i] = 5 .* x; 7.0 end; i = 1; rows[2][1] += put!(rows, 2); rows[1][1] + 10rows[2][1] + i end),
    index_shadow2 = :(begin rows = [2 .* x, 3 .* x]; i = 1; g = (q, i) -> begin q[i] = 5 .* x; 7.0 end; rows[2][1] += g(rows, 2); rows[1][1] + 10rows[2][1] + i end),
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

runall(bodies, (:H, :P, :D), :r7c)
end

error("compare the verdicts with main")
