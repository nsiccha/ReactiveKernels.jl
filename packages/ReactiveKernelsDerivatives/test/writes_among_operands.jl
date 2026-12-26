# A write among the operands of an expression: every way to read an array before it, every kind of write, in a line of the kernel and in a
# function that it calls. The gradient is right, or refused, and never wrong without an error.
using ReactiveKernels, ReactiveKernelsDerivatives, LinearAlgebra, Test
isdefined(@__MODULE__, :verdict) || include("verdicts.jl")

const WRITES = ["(x[1] = 2.0; 2.0)", "(x .= 2.0; 1.0)", "setindex!(x, 2.0, 1)[1]", "(x[1] += 1.0; 1.0)", "fill!(x, 2.0)[1]", "begin; x[1] = q[2]; 1.5; end", "(q[1] > 0 ? (x[1] = 2.0; 2.0) : 1.0)", "(x = 3.0 .* x; x[1])", "(for i in 1:3; x[i] = q[i]^2; end; 1.0)", "changed!(x)", "(y = x; y[1] = 2.0; 1.0)", "(let y = x; y[1] = 2.0; 1.0; end)", "((y, u) = (x, 1.0); y[1] = 2.0; u)", "(y = (x, q); y[1][1] = 2.0; 1.0)", "(for y in (x,); y[1] = 2.0; end; 1.0)",
    "(y = view(x, 1:2); y[1] = 2.0; 1.0)", "(y = x; y .= 2.0; 1.0)", "(y = x; y .+= 2.0; 1.0)", "(y = same(x); y[1] = 2.0; 1.0)", "(y = q[1] > 0 ? x : 2.0 .* x; y[1] = 2.0; 1.0)", "(copyto!(x, q .+ 1.0); 1.0)", "(@. x = 2.0; 1.0)", "[(x[i] = 2.0; 1.0) for i in 1:1][1]",
    "(y = zeros(2); y[1] = q[1]; sum(y))", "(f = () -> (x[1] = 2.0; 1.0); f())"]
const READS = ["sum((3.0 .* x .+ W) .* q)", "x[1] * q[1] + W", "sum(x) * W", "sum(x .* W)", "times(x[1], W) * q[2]", "sum([x[1], W]) * q[1]", "(x[1], W)[1] * q[1] * x[2]", "max(x[1] * q[1], W)", "sum(abs2.(x) .+ W)", "dot(x, q .* W)", "(x[1] < W ? x[1] : x[2]) * q[1]", "sum(view(x, 1:2) .* W) * q[3]",
    "(a = sum(x), b = W).a * q[1]", "x[1]^2 * W * x[1]", "sum(muladd.(x, q, W))", "(z = x .* q; w = W; sum(z) * w * x[1])", "(z = x; w = W; sum(z) * w * q[1])", "-(x[1]) / W * q[2]", "pick(x; k = W) * q[1]", "pick(W; k = x) * q[1]", "pick(k = x, W) * q[1]", "(z = zeros(3); z[(W; 1)] = sum(x); sum(z) * q[1])", "(z = zeros(3); z[1 + (x[1] > 1.0)] = W; sum(z .* x) * q[1])", "(z = copy(x); z .+= x .* W; sum(z) * q[1])"]

const HELPERS = (:(times(a, b) = a * b), :(same(x) = x), :(pick(a; k) = sum(a) * sum(k)), :(changed!(x) = (x[1] = 2.0; 1.0)))
"The verdict on `read` with `write` in the place of its `W`, `called` as a function of the module's."
function verdict_of_a_write(read, write, called)
    m, line = a_module(), string("(x = 1.0 .* q; ", replace(read, "W" => write), ")")
    foreach(h -> Core.eval(m, h), HELPERS)
    called && Core.eval(m, Meta.parse("called(q) = $line"))
    # In a line of a kernel the core itself refuses `(y = (x, q); y[1][1] = 2.0; 1.0)`, since `y[1]` can be the input `q`, and no other of these.
    made = try a_kernel(m, called ? "called(q)" : line) catch e
        !called && occursin("y[1][1]", write) && e isa LoadError && e.error isa ArgumentError && occursin("an input of the kernel", e.error.msg) || rethrow()
        return :refused_by_the_core
    end
    verdict(made...)
end
# An operand before the write gives `x` a second name.
const NAMED_BEFORE = ["sum((3.0 .* x .+ sum((u = x; u)) .+ W) .* q)", "sum((3.0 .* x .+ (u = x; 1.0) .+ W) .* q)", "sum(muladd.(3.0 .* x, (u = x; 1.0), W) .* q)", "sum(((u = x; 1.0) .* (3.0 .* x .+ W)) .* q)",
    "sum(((u = x; 1.0) .+ (3.0 .* x) .* W) .* q)", "(u = x; 1.0) * x[1] * W * x[1]", "times(3.0 .* x, times((u = x; 1.0), W))[1] * q[1]", "dot((u = x; x), q .* W)", "sum([(u = x; 1.0), x[1], W]) * q[1]", "sum(abs2.(x) .+ (u = view(x, 1:2); 1.0) .+ W)"]
const INTO_IT = ["(u[1] = 2.0; 1.0)", "(u .= 2.0; 1.0)", "(u[1] += 1.0; 1.0)", "(v = u; v[1] = 2.0; 1.0)", "(let v = u; v[1] = 2.0; 1.0; end)", "changed!(u)"]
@testset "a write among the operands: $read" for (read, writes) in [[read => WRITES for read in READS]; [read => INTO_IT for read in NAMED_BEFORE]]
    for write in writes, called in (false, true)
        v = verdict_of_a_write(read, write, called)
        # `v` says what is wrong, if something is.
        @test (write, called, v) in ((write, called, :right), (write, called, :refused), (write, called, :throws), (write, called, :refused_by_the_core))
    end
end
