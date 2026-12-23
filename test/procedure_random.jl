# Random methods of calls, branches, loops and overwritten names. `program(seed)`
# is the same method for one seed under every Julia version.
module RandomPrograms
using ReactiveKernels.Procedures
const P = Procedures
function next_random(state)
    state[] = (state[] * 6364136223846793005 + 1442695040888963407) % UInt64
    Int(state[] >> 33)
end
pick(state, choices) = choices[next_random(state) % length(choices) + 1]
const ask = External(:ask; inputs = (Float64,), outputs = (Float64,))
const tell = External(:tell; inputs = (Float64,), outputs = (Float64,))
const ANSWERS = (; ask = x -> cos(3x) + 0.1, tell = x -> sin(x) - 0.2)
call(out, f, args...) = Call(out, FunctionCallee(nameof(f), f), args)
mix(a, b) = sin(a + 2b)
count_of(n, a) = mod(n + (a > 0), 4)
case_of(n) = mod1(n, 3)
above(a, b) = a > b
less(n) = n - 1
positive(n) = n > 0
opposite(b) = !b
const FLOATS, COUNTS = (:a, :b), (:n, :k)
# The test of a `while` asks nothing, always, or in a branch.
asked(s, x, y) = pick(s, (P.Step[], P.Step[Call(x, ask, y)], P.Step[If(:go, [Call(x, tell, y)])]))
block(s, depth) = P.Step[t for _ in 1:next_random(s) % 3 + 1 for t in step(s, depth)]
function step(s, depth)
    kind = next_random(s) % (depth > 0 ? 12 : 7)
    x, y, n, k = pick(s, FLOATS), pick(s, FLOATS), pick(s, COUNTS), pick(s, COUNTS)
    kind <= 1 ? [Call(x, kind == 0 ? ask : tell, y)] :
    kind == 2 ? [call(x, mix, x, y)] :
    kind == 3 ? [call(n, count_of, k, x)] :
    kind == 4 ? [call(:go, above, :a, :b)] :
    kind == 5 ? [call(:go, opposite, :go)] :
    kind == 6 ? [Assign([x], [y])] :
    kind == 7 ? [If(:go, block(s, depth - 1), next_random(s) % 2 == 0 ? P.Step[] : block(s, depth - 1))] :
    kind == 8 ? [call(n, case_of, k), Switch(n, [block(s, depth - 1) for _ in 1:3])] :
    kind == 9 ? [Literal(:left, 3), While([call(:left, less, :left); asked(s, x, y); call(:more, positive, :left)], :more, block(s, depth - 1))] :
    [Repeat(n, block(s, depth - 1); index = pick(s, (nothing, :n, :k)), until = pick(s, (nothing, :go)),
        next = pick(s, (nothing, :n, :k)))]
end
function program(seed)
    s = Ref(UInt64(seed))
    foreach(_ -> next_random(s), 1:3)
    Procedure(Symbol(:random_, seed); inputs = [:a => Float64, :b => Float64, :n => Int, :k => Int, :go => Bool, :left => Int, :more => Bool],
        outputs = (:a, :b, :n, :k, :go, :left, :more), body = [block(s, 3); block(s, 3)])
end
const ARGUMENTS = [(a, b, n, k, go, 1, false) for (a, b) in ((0.3, -0.7), (-1.1, 0.2)) for (n, k) in ((2, 3), (0, 1)) for go in (true, false)]
end
