module States22
using ReactiveKernels
using ReactiveKernels: Graph, value!, add!
import MutatingFunctions
const VF = Vector{Float64}
struct Data{K}; kernel::K; q::VF; end
struct Deeper{D}; data::D; end
@kernel twice22(x::Float64) = begin y = 2x end
scaled(a) = y -> a .* y
run(name, f) = println("VERDICT ", rpad(name, 34), try; f(); catch e; "ERROR " * first(sprint(showerror, e), 200); end)
for make in (prepare_reactive, prepare_reactive_nonallocating)
    println("== ", make)
    k = prepare(twice22)
    # `held` in the state holds the array that the destination made for `h`.
    kept(name, wrap, open) = run(name, () -> begin
        g = Graph(); m0 = wrap([1.0]); m, h, y, z = value!(g, :m, typeof(m0)), value!(g, :h, VF), value!(g, :y, VF), value!(g, :z, Float64)
        add!(g, h => y, h -> 2 .* h); add!(g, m => z, m -> sum(open(m)))
        program = make(g; have = (m, h), want = (y, z)); a = program(m0, [2.0]); b = copy(a)
        set!(a, m, wrap(get!(b, h))); set!(a, h, [9.0]); copyto!(b, a)
        r = (get!(a, z), get!(b, z), get!(b, y)); r == (2.0, 2.0, [18.0]) ? "right" : "WRONG $r" end)
    kept("kernel beside an array", q -> Data(k, q), m -> m.q)
    kept("kernel deeper", q -> Deeper(Data(k, q)), m -> m.data.q)
    kept("closure", scaled, m -> m([1.0]))
    kept("closure in a tuple", q -> (scaled(q), 1.0), m -> m[1]([1.0]))
    kept("closure of a closure", q -> (s = scaled(q); y -> s(y) .+ 0.0), m -> m([1.0]))
    kept("kernel, array in a tuple", q -> Data(k, q), m -> m.q)
    run("steps, model with data", () -> begin
        g = Graph(); m0 = Data(k, [1.0]); m, h, y = value!(g, :m, typeof(m0)), value!(g, :h, VF), value!(g, :y, VF); add!(g, (m, h) => y, (m, h) -> m.q .* h)
        program = make(g; have = (m, h), want = (y,)); a = program(m0, ones(1000)); b = copy(a); get!(a, y); step(b, a) = (copyto!(b, a); nothing)
        for _ in 1:3; step(b, a); end; (@allocated(step(b, a)), "wants 0") end)
    run("steps, closure", () -> begin
        g = Graph(); m0 = scaled([1.0]); m, h, y = value!(g, :m, typeof(m0)), value!(g, :h, VF), value!(g, :y, VF); add!(g, (m, h) => y, (m, h) -> m(h))
        program = make(g; have = (m, h), want = (y,)); a = program(m0, ones(1000)); b = copy(a); get!(a, y); step(b, a) = (copyto!(b, a); nothing)
        for _ in 1:3; step(b, a); end; (@allocated(step(b, a)), "wants 0") end)
end
end
error("compare the verdicts with main")
