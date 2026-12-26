module R10u2
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
# everyday helpers that begin with a value of their own
@traceable u2_softmax(a) = begin a = a .- maximum(a); a = exp.(a); a ./ sum(a) end
@traceable u2_center(a) = begin a = copy(a); m = sum(a) / length(a); for i in eachindex(a); a[i] -= m; end; a end
@traceable u2_pad(a, n) = begin a = vcat(a, zeros(n)); a[end] = 1.0; a end
@traceable u2_slice(a) = begin a = a[2:end]; a[1] = 9.0; sum(a) end
@traceable u2_col(A) = begin A = A[:, 2]; A[1] = 9.0; sum(A) end
@traceable u2_at(a) = begin a = @. 2a - 1; a[1] = 9.0; sum(a) end
@traceable u2_ident(a) = begin a = identity.(a); a[1] = 9.0; sum(a) end
@traceable u2_float(a) = begin a = float.(a); a[1] = 9.0; sum(a) end
@traceable u2_vec(a) = begin a = Vector{Float64}(a); a[1] = 9.0; sum(a) end
@traceable u2_arr(a) = begin a = Array(a); a[1] = 9.0; sum(a) end
@traceable u2_map(a) = begin a = map(abs, a); a[1] = 9.0; sum(a) end
@traceable u2_sort(a) = begin a = sort(a); a[1] = 9.0; a[end] += 1; sum(a) end
@traceable u2_rev(a) = begin a = reverse(a); a[1] = 9.0; a[2] end
@traceable u2_neg(a) = begin a = -a; a[1] = 9.0; a[2] end
@traceable u2_first(a) = begin a = first(a, 2); a[1] = 9.0; sum(a) end
@traceable u2_mat(A) = begin A = A * 2; A[1, 1] = 9.0; sum(A) end
@traceable u2_matmul(A, B) = begin A = A * B; A[1, 1] = 9.0; sum(A) end
@traceable u2_tr(A) = begin A = permutedims(A); A[1, 2] = 9.0; sum(A) + A[2, 1] end
@traceable u2_tr2(A) = begin A = A'; A[1, 2] = 9.0; A[2, 1] end
@traceable u2_tr3(A) = begin A = copy(A'); A[1, 2] = 9.0; A[2, 1] end
@traceable u2_sym(A) = begin A = (A + A') / 2; for i in 1:2; A[i, i] += 1.0; end; A[1, 2] + A[1, 1] end
@traceable u2_gauss(A, b) = begin A = copy(A); b = copy(b); n = length(b); for k in 1:n-1, i in k+1:n; f = A[i, k] / A[k, k]; for j in k:n; A[i, j] -= f * A[k, j]; end; b[i] -= f * b[k]; end; y = zeros(n); for i in n:-1:1; s = b[i]; for j in i+1:n; s -= A[i, j] * y[j]; end; y[i] = s / A[i, i]; end; y end
@traceable u2_cond(a, c) = begin a = c > 1 ? 2 .* a : 3 .* a; a[1] = 9.0; sum(a) end
@traceable u2_ifel(a, c) = begin a = if c > 1; b = 2 .* a; b .+ 1 else 3 .* a end; a[1] = 9.0; sum(a) end
@traceable u2_ifsame(a, c) = begin a = if c > 1; 2 .* a else a end; a[1] = 9.0; sum(a) end
@traceable u2_inloop(a) = begin a = 2 .* a; for k in 1:3; a = a ./ 2; a[k] = 1.0; end; sum(a) end
@traceable u2_inloop2(a) = begin for k in 1:3; a = a ./ 2; a[k] = 1.0; end; sum(a) end
@traceable u2_inloop3(a) = begin s = 0.0; for k in 1:3; a[k] += 1.0; a = a ./ 2; s += a[k]; end; s end
@traceable u2_wh(a) = begin a = copy(a); while maximum(a) > 1; a .*= 0.5; end; sum(a) end
@traceable u2_rec(a, n) = begin a = 2 .* a; a[1] = n; n <= 0 ? sum(a) : u2_rec(a, n - 1) + a[1] end
@traceable u2_recold(a, n) = begin n <= 0 && return sum(a); a[1] = n; a = 2 .* a; u2_recold(a, n - 1) + a[1] end
@traceable u2_ret(a) = begin a = 2 .* a; a[1] = 9.0; return a end
@traceable u2_retold(a) = begin b = 2 .* a; b[1] = 9.0; return a end
@traceable u2_early(a) = begin sum(a) > 100 && return a; a = 2 .* a; a[1] = 9.0; a end
@traceable u2_acc(a) = begin a = cumsum(a); a[1] = 9.0; a[4] end
@traceable u2_push(a) = begin a = copy(a); push!(a, 5.0); a[1] = 9.0; sum(a) end
@traceable u2_push2(a) = begin a = [q for q in a if q > 0]; push!(a, 5.0); sum(a) + length(a) end
@traceable u2_dotstore(a) = begin a = 2 .* a; a .= a .+ 1; a[2:3] .= 0.0; sum(a) end
@traceable u2_upd(a) = begin a = a .+ 1; a .+= 1; a += a; a[1] = 9.0; sum(a) end
@traceable u2_upd2(a) = begin a += a; a[1] = 9.0; sum(a) end
@traceable u2_upd3(a) = begin a .+= 1; a = 2 .* a; a[1] = 9.0; sum(a) end
@traceable u2_typed(a::Vector{Float64}) = begin a::Vector{Float64} = 2 .* a; a[1] = 9.0; sum(a) end
@traceable u2_typedm(a::Vector{Float64}, c::Int) = begin a = c .* a; a[1] = 9.0; sum(a) end
@traceable u2_typedm(a::Vector{Float64}, c::Float64) = begin a[1] = c; sum(a) end
@traceable u2_inner(a) = begin a = 2 .* a; f!(b) = (b[1] = 0.0; nothing); f!(a); g(i) = a[i]; g(1) + g(2) end
@traceable u2_do(a) = begin a = 2 .* a; b = map(1:2) do i; a[i] + 1 end; a[1] = 9.0; b[1] + a[1] end
@traceable u2_let(a) = begin a = 2 .* a; let b = a; b[1] = 9.0; end; a[1] + a[2] end
@traceable u2_rown(rows) = begin rows = [r ./ sum(r) for r in rows]; rows[1][1] = 9.0; rows[1][1] + rows[2][1] end
@traceable u2_rowrep(rows) = begin rows = copy(rows); rows[1] = 5 .* rows[1]; rows[1][1] + rows[2][1] end
@traceable u2_rowsort(rows) = begin rows = sort(rows; by = sum, rev = true); rows[1][2] end
@traceable u2_rowpush(rows) = begin rows = copy(rows); push!(rows, rows[1] .+ 1); length(rows) + rows[3][1] end
@traceable u2_field(r) = begin a = r.a; a = a .+ 1; a[1] = 9.0; sum(a) end
@traceable u2_merge(r) = begin r = (; r..., a = 2 .* r.a); r.a[1] = 9.0; sum(r.a) end
@traceable u2_merge2(r) = begin r = merge(r, (; n = 3.0)); r.a[1] = 9.0; sum(r.a) + r.n end
@traceable u2_kwn(a; scale = 2.0) = begin a = scale .* a; a[1] = 9.0; sum(a) end
@traceable u2_named(a) = begin a = 2 .* a; r = (; a, b = 1.0); a[1] = 9.0; r.a[1] + r.b end
@traceable u2_named2(a) = begin a = 2 .* a; r = (a = a, b = 1.0); r.a[1] = 9.0; a[1] + r.b end
one(f, more...) = :(begin v = 2 .* x; y = $f(v, $(more...)); y + v[1] + 10v[2] + 100length(v) end)
arr(f, more...) = :(begin v = 2 .* x; y = $f(v, $(more...)); y[1] = y[1] + 3.0; sum(y) + 10v[1] + 100v[2] end)
mat(f, more...) = :(begin A = [x[i] * j for i in 1:2, j in 1:2]; y = $f(A, $(more...)); y + 10A[1, 1] + 100A[1, 2] + 1000A[2, 1] end)
two(f, more...) = :(begin rows = [2 .* x, 3 .* x]; y = $f(rows, $(more...)); y + rows[1][1] + 10rows[2][1] + 100length(rows) end)
rec(f) = :(begin r = (a = 2 .* x, n = 1.0); y = $f(r); y + 10r.a[1] + r.n end)
bodies = (
    softmax = arr(:u2_softmax), center = arr(:u2_center), pad = arr(:u2_pad, 2), slice = one(:u2_slice), col = mat(:u2_col), at = one(:u2_at), ident = one(:u2_ident), floatd = one(:u2_float), vecd = one(:u2_vec), arrd = one(:u2_arr), mapd = one(:u2_map),
    sortd = one(:u2_sort), rev = one(:u2_rev), neg = one(:u2_neg), firstn = one(:u2_first), matd = mat(:u2_mat), matmul = :(begin A = [x[i] * j for i in 1:2, j in 1:2]; y = u2_matmul(A, A); y + 10A[1, 1] end), tr = mat(:u2_tr), tr2 = mat(:u2_tr2), tr3 = mat(:u2_tr3), sym = mat(:u2_sym),
    gauss = :(begin A = [i == j ? 5.0 + x[i] : x[i] * x[j] for i in 1:3, j in 1:3]; b = x[1:3]; y = u2_gauss(A, b); sum(y) + 10A[2, 1] + 100b[2] end),
    cond = one(:u2_cond, 2.0), ifel = one(:u2_ifel, 0.5), ifsame = one(:u2_ifsame, 0.5), ifsame2 = one(:u2_ifsame, 1.5), inloop = one(:u2_inloop), inloop2 = one(:u2_inloop2), inloop3 = one(:u2_inloop3), wh = one(:u2_wh), recn = one(:u2_rec, 3), recold = one(:u2_recold, 3),
    ret = arr(:u2_ret), retold = arr(:u2_retold), early = arr(:u2_early), acc = one(:u2_acc), pushd = one(:u2_push), push2 = one(:u2_push2), dotstore = one(:u2_dotstore), upd = one(:u2_upd), upd2 = one(:u2_upd2), upd3 = one(:u2_upd3), typed = one(:u2_typed), typedm = one(:u2_typedm, 2), typedm2 = one(:u2_typedm, 5.0),
    inner = one(:u2_inner), dod = one(:u2_do), letd = one(:u2_let), rown = two(:u2_rown), rowrep = two(:u2_rowrep), rowsort = two(:u2_rowsort), rowpush = two(:u2_rowpush), field = rec(:u2_field), merged = rec(:u2_merge), merged2 = rec(:u2_merge2), kwn = one(:u2_kwn), kwn2 = :(begin v = 2 .* x; y = u2_kwn(v; scale = 3.0); y + v[1] end), named = one(:u2_named), named2 = one(:u2_named2),
    ints = :(begin v = [1, 2, 3]; y = u2_neg(v .* 1); y + v[1] + x[1] end), f32 = :(begin v = Float32[1, 2, 3, 4]; y = u2_center(v); Float64(y[1] + v[1]) + x[1] end),
    viewin = :(begin v = 2 .* x; y = u2_neg(view(v, 2:4)); y + v[2] end), inputd = :(u2_neg(x) + x[1]), entryd = :(begin rows = [2 .* x, 3 .* x]; u2_neg(rows[1]) + rows[1][1] end),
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

runall(bodies, (:H, :P, :D), :r10u2)
end

error("compare the verdicts with main")
