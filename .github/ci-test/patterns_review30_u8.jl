module R10u8
using ReactiveKernels, Test
include(joinpath(@__DIR__, "..", "..", "test", "jax_python.jl"))
const V = Vector{Float64}; const X = [0.5, 1.5, -0.25, 2.0]
@traceable u8_same(a) = a
@traceable u8_nine!(q) = begin q[1] = 9.0; sum(q) end
@traceable u8_ret!(q) = begin q[1] += 1.0; q end
@traceable u8_h1!(a) = begin f!() = (a[1] = 5.0; nothing); f!(); a = 2 .* a; a[2] = 1.0; a[1] end
@traceable u8_h2!(a) = begin b = a; a = 2 .* a; b[1] = 9.0; a[2] = 1.0; sum(a) end
@traceable u8_h3!(a) = begin b = view(a, 1:2); a = 2 .* a; b[1] = 9.0; a[2] = 1.0; sum(a) end
@traceable u8_h4!(a) = begin for i in 1:2; a[i] += 1; end; a = 2 .* a; a[2] = 1.0; sum(a) end
@traceable u8_h5!(a) = begin u8_nine!(a); a = 2 .* a; a[2] = 1.0; sum(a) end
@traceable u8_h6!(a) = begin foreach(i -> (a[i] += 1.0), 1:2); a = 2 .* a; a[2] = 1.0; sum(a) end
@traceable u8_h7!(a) = begin a = u8_same(a); a[1] += 1; sum(a) end
@traceable u8_h8!(a) = begin let b = a; b[1] += 1; end; a = 2 .* a; a[2] = 1.0; sum(a) end
@traceable u8_h9!(a) = begin y = map(1:2) do i; a[i] += 1.0; end; a = 2 .* a; a[2] = 1.0; sum(a) + y[1] end
@traceable u8_h12!(a) = begin s = a[1] > 0 ? u8_nine!(a) : 0.0; a = 2 .* a; a[2] = 1.0; sum(a) + s end
@traceable u8_h14!(a) = begin c = (a, 1.0); a = 2 .* a; c[1][1] = 9.0; a[2] = 1.0; sum(a) end
@traceable u8_h15!(a) = begin a, b = 2 .* a, a; b[1] = 9.0; a[2] = 1.0; sum(a) end
@traceable u8_h17!(a) = begin a = (a[1] += 1.0; 2 .* a); a[2] = 1.0; sum(a) end
@traceable u8_h18!(a) = begin a = 2 .* (a .+= 1); a[2] = 1.0; sum(a) end
@traceable u8_h19!(a) = begin a = u8_ret!(a) .* 2; a[2] = 1.0; sum(a) end
@traceable u8_h21!(a) = begin a = [u8_nine!(a), a[2], 3.0]; a[1] = 0.0; sum(a) end
@traceable u8_h22!(a) = begin a = map(i -> (a[i] += 1.0; a[i]), 1:4); a[2] = 0.0; sum(a) end
@traceable u8_h24!(a) = begin a = sort!(a) .+ 1; a[2] = 0.0; sum(a) end
@traceable u8_h25!(a) = begin a = u8_nine!(a) .+ a; a[2] = 0.0; sum(a) end
@traceable u8_h26!(a) = begin f = () -> u8_nine!(a); f(); a = 2 .* a; a[2] = 1.0; sum(a) end
@traceable u8_h27!(a) = begin f!(b) = (b[1] = 5.0; nothing); f!(a); a = 2 .* a; f!(a); a[1] + a[2] end
@traceable u8_h28!(a, c) = begin a = c > 0 ? 2 .* a : a; a[1] = 9.0; sum(a) end
@traceable u8_h29!(a) = begin while a[1] < 3; a[1] += 1; end; a = 2 .* a; a[2] = 1.0; sum(a) end
@traceable u8_h30(a) = begin a = 2 .* a; for i in 1:2; a[i] = 1.0; end; sum(a) end
@traceable u8_h31(a) = begin a = a .+ 1; u8_nine!(a) end
@traceable u8_h32(a) = begin a = copy(a); foreach(i -> (a[i] += 1.0), 1:2); sum(a) end
@traceable u8_h33(a) = begin a = a[1:3]; f!(b) = (b[1] = 5.0; nothing); f!(a); sum(a) end
@traceable u8_h34!(a) = begin a = @view a[1:3]; a[1] += 1.0; sum(a) end
@traceable u8_h35!(a) = begin a = reshape(a, 2, 2); a[1, 2] += 1.0; sum(a) end
@traceable u8_h36!(a) = begin b = 2 .* a; a[1] += 1.0; a = b; a[2] = 0.0; sum(a) end
@traceable u8_h37!(a) = begin b = a; a = b .+ 1; b = a; b[1] = 0.0; sum(a) end
@traceable u8_h38!(a) = begin b = a; a = b .+ 1; a[1] = 0.0; a = b; a[1] += 1.0; sum(a) end
hs = [:h1!, :h2!, :h3!, :h4!, :h5!, :h6!, :h7!, :h8!, :h9!, :h12!, :h14!, :h15!, :h17!, :h18!, :h19!, :h21!, :h22!, :h24!, :h25!, :h26!, :h27!, :h29!, :h30, :h31, :h32, :h33, :h34!, :h35!, :h36!, :h37!, :h38!]
fn(h) = Symbol(:u8_, h)
ps = Pair{Symbol,Any}[]
for h in hs
    push!(ps, Symbol(h, :_one) => :(begin v = 2 .* x; s = $(fn(h))(v); s + v[1] + 10v[2] end))
    push!(ps, Symbol(h, :_loop) => :(begin v = 2 .* x; s = 0.0; for k in 1:3; s = 0.5s + $(fn(h))(v); end; s + v[1] + 10v[2] end))
end
push!(ps, :h28_a => :(begin v = 2 .* x; s = 0.0; for k in 1:3; s = 0.5s + u8_h28!(v, x[1]); end; s + v[1] end), :h28_b => :(begin v = 2 .* x; s = 0.0; for k in 1:3; s = 0.5s + u8_h28!(v, x[3]); end; s + v[1] end))
bodies = (; ps...)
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

runall(bodies, (:P, :D), :r10u8)
end

error("compare the verdicts with main")
